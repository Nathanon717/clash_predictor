"""Verify the historical player migration before restarting collection."""

import argparse
import random
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from clash_predictor.data import players
from clash_predictor.data.battle_store import STORE_PATH, BattleStore, _decompress, _tag_key
from clash_predictor.data.player_backfill import BATCH_SIZE, LEGACY_PATH, _batches, legacy_rows


_reader = _sample = None


def _open_reader(path, sample):
    global _reader, _sample
    _reader = BattleStore(path, readonly=True)
    _sample = sample


def _check_range(bounds):
    tags, sample, decks = set(), [], []
    for deck_id, owner, seen, mode, league, codec, payload in _reader._db.execute(
        """SELECT deck_id, owner, battle_time, mode, battle_league, codec, payload
           FROM decks WHERE deck_id > ? AND deck_id <= ? ORDER BY deck_id""", bounds,
    ):
        deck = _decompress(payload, _reader._codecs[codec])[0]
        stored_owner = deck.get("player") or {}
        opponent = deck.get("opponent") or {}
        arena = (deck.get("arena") or {}).get("name") if mode == "ladder" else None
        tags.add(owner)
        sampled_owner = owner if owner in _sample else None
        sampled_opponent = None
        if sampled_owner is not None:
            sample.append((owner, seen, mode, league, stored_owner, arena))
        if opposing_tag := opponent.get("tag"):
            opposing_key = _tag_key(opposing_tag)
            tags.add(opposing_key)
            if opposing_key in _sample:
                sampled_opponent = opposing_key
                sample.append((opposing_key, seen, mode, league, opponent, arena))
        if sampled_owner is not None or sampled_opponent is not None:
            decks.append((deck_id, codec, sampled_owner, sampled_opponent))
    return tags, sample, decks


def _include(samples, tag, seen, mode, league, participant, arena):
    if seen is None:
        return
    seen_times, names, modes, leagues, trophies, arenas = samples[tag]
    seen_times.append(seen)
    name = participant.get("name")
    if isinstance(name, str) and name:
        clan = participant.get("clan")
        clan = clan if isinstance(clan, dict) else {}
        clan_tag, name_in_clan = clan.get("tag"), clan.get("name")
        names.append((seen, name, clan_tag if isinstance(clan_tag, str) else "",
                      name_in_clan if isinstance(name_in_clan, str) else ""))
    if mode is not None:
        modes.append((seen, mode))
    if mode == "ranked" and league is not None:
        leagues.append((seen, league))
    if mode == "ladder":
        value = participant.get("startingTrophies")
        if type(value) is int and value >= 0:
            trophies.append((seen, value))
        if isinstance(arena, str) and arena.strip():
            arenas.append((seen, arena))


def _sample_fetch_times(store):
    db = store._db
    sightings = {}
    # These are deck IDs gathered in the coverage pass. The unique index on
    # (crawl_id, deck_id) lets us read only their relevant sightings.
    for crawl, payload, codec, owner, opponent in db.execute(
        """SELECT s.crawl_id, s.payload, d.codec, d.owner, d.opponent
           FROM crawls c CROSS JOIN sampled_decks d
           CROSS JOIN sightings s INDEXED BY sqlite_autoindex_sightings_2
           WHERE s.crawl_id = c.crawl_id AND s.deck_id = d.deck_id AND s.payload IS NOT NULL"""
    ):
        owner_side = isinstance(payload, int) and payload < 0
        if isinstance(payload, int):
            payload = store._log_payload(abs(payload))
        data = _decompress(payload, store._codecs[codec])
        tag = owner if owner_side or (data.get("log") or {}).get("side") == "owner" else opponent
        if tag is not None and (time := players.fetch_time(data.get("collected_at"))):
            key = (crawl, tag)
            sightings[key] = max(sightings.get(key, time), time)
    latest = {}
    for (_, tag), time in sightings.items():
        latest[tag] = max(latest.get(tag, time), time)
    return sightings, latest


def verify(path, legacy, workers):
    with BattleStore(path, readonly=True) as store:
        db = store._db
        db.execute("PRAGMA temp_store = MEMORY")
        # A reservoir gives exactly 1,000 uniformly sampled rows without sorting
        # the full table by a random value or loading every stored row.
        rng = random.Random(1729)
        chosen = []
        for index, (tag,) in enumerate(db.execute("SELECT tag FROM players ORDER BY tag")):
            if index < 1000:
                chosen.append(tag)
            elif (slot := rng.randrange(index + 1)) < 1000:
                chosen[slot] = tag
        samples = {tag: ([], [], [], [], [], []) for tag in chosen}
        fallback = {}
        db.execute("""CREATE TEMP TABLE sampled_decks (
            deck_id INTEGER PRIMARY KEY, codec INTEGER, owner, opponent
        )""")
        expected = set()
        limit, = db.execute("SELECT coalesce(max(deck_id), 0) FROM decks").fetchone()
        bounds = ((after, min(after + BATCH_SIZE, limit)) for after in range(0, limit, BATCH_SIZE))
        started = time.monotonic()
        with ProcessPoolExecutor(workers, initializer=_open_reader,
                                 initargs=(path, frozenset(samples))) as pool:
            for window in _batches(bounds, workers * 2):
                for tags, facts, decks in pool.map(_check_range, window):
                    expected.update(tags)
                    db.executemany("INSERT INTO sampled_decks VALUES (?, ?, ?, ?)", decks)
                    for fact in facts:
                        _include(samples, *fact)
                print(f"Checked decks through {window[-1][1]:,} in {time.monotonic() - started:.1f}s",
                      flush=True)

        def include(tag, league):
            expected.add(tag)
            if tag in samples and league is not None:
                fallback[tag] = max(fallback.get(tag, league), league)

        sightings, latest = _sample_fetch_times(store)
        crawl_finishes = dict(db.execute("SELECT crawl_id, finished_at FROM crawls"))
        for crawl, tag, league, state, fetched_at in db.execute(
            "SELECT crawl_id, tag, league, state, fetched_at FROM crawl_players"
        ):
            include(tag, league)
            if tag not in samples:
                continue
            fetched = players.fetch_time(fetched_at)
            if state == "done" and fetched is None and (crawl, tag) not in sightings:
                fetched = players.fetch_time(crawl_finishes[crawl])
            if fetched is not None:
                latest[tag] = max(latest.get(tag, fetched), fetched)
        for tag, league in legacy_rows(legacy):
            include(tag, league)
        missing_source = sum(tag not in expected for tag, in db.execute("SELECT tag FROM players"))
        count, = db.execute("SELECT count(*) FROM players").fetchone()
        assert missing_source == 0 and count == len(expected), (
            f"{count:,} rows, {len(expected):,} source tags, {missing_source:,} rows without a source"
        )
        del expected
        missing_fetch, = db.execute(
            """SELECT count(*) FROM crawl_players cp LEFT JOIN players p ON p.tag = cp.tag
               WHERE cp.state = 'done' AND p.last_fetched_at IS NULL"""
        ).fetchone()
        assert missing_fetch == 0, f"{missing_fetch:,} fetched crawl entries lack a fetched time"
        lookup_name = None
        mismatches = 0
        for tag, (seen, names, modes, leagues, trophies, arenas) in samples.items():
            name_at, name, clan_tag, clan_name = max(names) if names else (None, None, None, None)
            mode_at, mode = max(modes) if modes else (None, None)
            league_at, league = max(leagues) if leagues else (None, fallback.get(tag))
            trophies_at, trophies = max(trophies) if trophies else (None, None)
            arena_at, arena = max(arenas) if arenas else (None, None)
            stored = db.execute(
                """SELECT last_seen_at, name_at, name, clan_tag, clan_name, mode_at, mode,
                          league_at, league, last_fetched_at, trophies_at, trophies,
                          arena_at, arena FROM players WHERE tag = ?""", (tag,),
            ).fetchone()
            wanted = (max(seen, default=None), name_at, name, clan_tag or None, clan_name or None,
                      mode_at, mode, league_at, league, latest.get(tag),
                      trophies_at, trophies, arena_at, arena)
            mismatches += stored != wanted
            if lookup_name is None and name:
                lookup_name = name
        assert mismatches == 0, f"{mismatches:,} sample rows differ from their source facts"
        print(f"Verified {count:,} distinct players, {len(samples):,} sampled rows, "
              "and fetched times for every done crawl entry.")
        if lookup_name is not None:
            start = time.monotonic()
            assert store.lookup_players(lookup_name)
            duration = time.monotonic() - start
            print(f"Name lookup: {duration:.6f}s")
            assert duration < 0.1
        if db.execute("SELECT sqlite_compileoption_used('ENABLE_DBSTAT_VTAB')").fetchone()[0]:
            size, = db.execute(
                "SELECT sum(pgsize) FROM dbstat WHERE name IN ('players', 'players_name')"
            ).fetchone()
            print(f"Players table and name index: {size:,} bytes")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", type=Path, default=STORE_PATH)
    parser.add_argument("--legacy", type=Path, default=LEGACY_PATH)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    verify(args.store, args.legacy, args.workers)


if __name__ == "__main__":
    main()

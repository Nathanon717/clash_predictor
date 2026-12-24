"""One-off migration of historical player facts. Stop collections before running."""

import argparse
import csv
import gzip
import time
from concurrent.futures import ProcessPoolExecutor
from itertools import islice
from pathlib import Path

from clash_predictor.config import DATA_DIR
from clash_predictor.data import players
from clash_predictor.data.battle_store import STORE_PATH, BattleStore, _decompress, _tag_key
from clash_predictor.data.collection_state import output_lock


LEGACY_PATH = Path(DATA_DIR) / "raw" / "legacy_queued_players_20261224.tsv.gz"
BATCH_SIZE = 50_000
_reader = None


def _batches(rows, size):
    rows = iter(rows)
    while batch := list(islice(rows, size)):
        yield batch


def _open_reader(path):
    global _reader
    _reader = BattleStore(path, readonly=True)


def _decks(task, *, ladder_only=False):
    _, after, through = task
    facts = set()
    ladder_filter = "AND mode = 'ladder'" if ladder_only else ""
    for seen_at, owner, mode, league, arena, codec, payload in _reader._db.execute(
        f"""SELECT battle_time, owner, mode, battle_league, arena, codec, payload FROM decks
            WHERE deck_id > ? AND deck_id <= ? {ladder_filter} ORDER BY deck_id""", (after, through),
    ):
        deck, _ = _decompress(payload, _reader._codecs[codec])
        facts.add(players.battle_facts(owner, deck.get("player") or {}, seen_at, mode, league, arena))
        opponent = deck.get("opponent") or {}
        if tag := opponent.get("tag"):
            facts.add(players.battle_facts(_tag_key(tag), opponent, seen_at, mode, league, arena))
    # Writes to nearby keys touch fewer pages on a full-size store.
    return sorted(facts, key=lambda row: (isinstance(row[0], str), row[0]))


def _ladder(task):
    return _decks(task, ladder_only=True)


def _sightings(task):
    crawl, after, through = task
    fetched = {}
    for sighting, owner, codec, payload in _reader._db.execute(
        """SELECT s.payload, d.owner, d.codec, CASE WHEN s.payload < 0 THEN NULL ELSE d.payload END
           FROM sightings s JOIN decks d USING (deck_id)
           WHERE crawl_id = ? AND seq > ? AND seq <= ? AND s.payload IS NOT NULL
           ORDER BY seq""", (crawl, after, through),
    ):
        dictionary = _reader._codecs[codec]
        side_is_owner = isinstance(sighting, int) and sighting < 0
        if isinstance(sighting, int):
            sighting = _reader._log_payload(abs(sighting))
        metadata = _decompress(sighting, dictionary)
        collected = players.fetch_time(metadata.get("collected_at"))
        if collected is None:
            continue
        if side_is_owner or (metadata.get("log") or {}).get("side") == "owner":
            tag = owner
        else:
            deck, _ = _decompress(payload, dictionary)
            opponent = (deck.get("opponent") or {}).get("tag")
            if not opponent:
                continue
            tag = _tag_key(opponent)
        if tag not in fetched or collected > fetched[tag]:
            fetched[tag] = collected
    return fetched


def _ranges(source, through):
    return [(source, after, min(after + BATCH_SIZE, through))
            for after in range(0, through, BATCH_SIZE)]


def _done(db, stage, task):
    return db.execute("SELECT 1 FROM player_backfill_progress WHERE (stage, source, after, through)"
                      " = (?, ?, ?, ?)", (stage, *task)).fetchone() is not None


def _mark(db, stage, task):
    db.execute("INSERT INTO player_backfill_progress VALUES (?, ?, ?, ?)", (stage, *task))


def _apply_sightings(db, crawl, rows, needs_fallback):
    db.executemany(players.FETCH_UPSERT, ((tag, time, None, time) for tag, time in rows.items()))
    if needs_fallback:
        db.executemany(
            """INSERT INTO player_backfill_seen (crawl, tag) VALUES (?, ?)
               ON CONFLICT(crawl, tag) DO NOTHING""",
            ((crawl, tag) for tag in rows),
        )


def _apply_queue(db, task, finished, started):
    rows = db.execute(
        """SELECT p.tag, p.league, p.state, p.fetched_at, s.tag IS NOT NULL
           FROM crawl_players p LEFT JOIN player_backfill_seen s ON s.crawl = p.crawl_id AND s.tag = p.tag
           WHERE p.crawl_id = ? AND p.seq > ? AND p.seq <= ?""", task,
    ).fetchall()
    _apply_leagues(db, ((tag, league) for tag, league, *_ in rows))
    results = []
    for tag, _, state, fetched_at, seen in rows:
        fetched = players.fetch_time(fetched_at)
        if state == "done" and fetched is None and not seen:
            fetched = players.fetch_time(finished)
            if fetched is None:
                raise ValueError(f"crawl {task[0]} has fetched players with no sighting or finish time")
        problem = state if state in ("failed", "invalid") else None
        if fetched or problem:
            result_at = players.fetch_time(finished or started) if problem else fetched
            results.append((tag, fetched, problem, result_at))
    db.executemany(players.FETCH_UPSERT, results)


def _apply_leagues(db, rows):
    db.executemany(
        """INSERT INTO players (tag, league) VALUES (?, ?)
           ON CONFLICT(tag) DO UPDATE SET league = excluded.league
           WHERE league_at IS NULL AND excluded.league IS NOT NULL
             AND (league IS NULL OR excluded.league > league)""", rows,
    )


def legacy_rows(path):
    with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            yield _tag_key(row["tag"]), int(row["league"]) if row["league"] else None


def _apply_legacy(store, path):
    stat = path.stat()
    archive = f"{stat.st_size}/{stat.st_mtime_ns}"
    if not _done(store._db, "archive", (archive, 0, 0)):
        for index, batch in enumerate(_batches(legacy_rows(path), BATCH_SIZE)):
            task = (archive, index, 0)
            if not _done(store._db, "legacy", task):
                with store._write():
                    _apply_leagues(store._db, batch)
                    _mark(store._db, "legacy", task)
        with store._write():
            _mark(store._db, "archive", (archive, 0, 0))


def backfill(path, legacy, workers, *, sample=None):
    path = path.resolve(strict=True)
    if not legacy.is_file():
        raise FileNotFoundError(legacy)
    with output_lock(path.parent / f".{path.name}.locks", "player-backfill"):
        with BattleStore(path) as store:
            db = store._db
            db.execute("PRAGMA cache_size = -262144")
            db.execute("""CREATE TABLE IF NOT EXISTS player_backfill_progress (
                stage TEXT, source, after INTEGER, through INTEGER,
                PRIMARY KEY (stage, source, after, through)
            ) WITHOUT ROWID""")
            db.execute("""CREATE TABLE IF NOT EXISTS player_backfill_seen (
                crawl INTEGER, tag, PRIMARY KEY (crawl, tag)
            ) WITHOUT ROWID""")
            crawls = db.execute(
                """SELECT crawl_id, sightings, started_at, finished_at,
                          (SELECT coalesce(max(seq), 0) FROM crawl_players WHERE crawl_id = c.crawl_id)
                   FROM crawls c ORDER BY crawl_id"""
            ).fetchall()
            fallback = {crawl for crawl, *_ in crawls if db.execute(
                """SELECT 1 FROM crawl_players INDEXED BY crawl_player_queue
                   WHERE crawl_id = ? AND state = 'done' AND fetched_at IS NULL LIMIT 1""", (crawl,),
            ).fetchone()}
            limit, = db.execute("SELECT coalesce(max(deck_id), 0) FROM decks").fetchone()
            deck_tasks, ladder_tasks = [], []
            for task in _ranges(0, limit):
                if not _done(db, "decks", task):
                    deck_tasks.append(task)
                elif not _done(db, "ladder", task):
                    ladder_tasks.append(task)
            sighting_tasks = [task for crawl, sightings, *_ in crawls for task in _ranges(crawl, sightings)
                              if not _done(db, "sightings", task)]
            changes = db.total_changes
            started = time.monotonic()
            with ProcessPoolExecutor(workers, initializer=_open_reader, initargs=(path,)) as pool:
                for stage, process, tasks in (("decks", _decks, deck_tasks),
                                              ("ladder", _ladder, ladder_tasks),
                                              ("sightings", _sightings, sighting_tasks)):
                    done = 0
                    for window in _batches(islice(tasks, sample), workers * 2):
                        for task, result in zip(window, pool.map(process, window), strict=True):
                            with store._write():
                                if stage == "sightings":
                                    _apply_sightings(db, task[0], result, task[0] in fallback)
                                else:
                                    db.executemany(players.BATTLE_UPSERT, result)
                                    if stage == "decks":
                                        _mark(db, "ladder", task)
                                _mark(db, stage, task)
                            done += task[2] - task[1]
                        print(f"{stage}: {done:,} scanned in {time.monotonic() - started:.1f}s", flush=True)
                    started = time.monotonic()
            if sample is not None:
                return
            for crawl, _, started_at, finished_at, last in crawls:
                for task in _ranges(crawl, last):
                    if not _done(db, "queue", task):
                        with store._write():
                            _apply_queue(db, task, finished_at, started_at)
                            _mark(db, "queue", task)
            _apply_legacy(store, legacy)
            # The per-crawl sightings are needed only until all fallback times
            # have been applied. Keep the range markers for an idempotent rerun.
            if db.execute("SELECT 1 FROM player_backfill_seen LIMIT 1").fetchone():
                with store._write():
                    db.execute("DELETE FROM player_backfill_seen")
            print(f"Players: {db.execute('SELECT count(*) FROM players').fetchone()[0]:,}")
            print(f"SQLite changes: {db.total_changes - changes:,}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", type=Path, default=STORE_PATH)
    parser.add_argument("--legacy", type=Path, default=LEGACY_PATH)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--sample", type=int, metavar="BATCHES",
                        help="process at most this many unfinished batches of each read stage")
    args = parser.parse_args()
    if args.workers < 1 or args.sample is not None and args.sample < 1:
        parser.error("--workers and --sample must be positive")
    backfill(args.store, args.legacy, args.workers, sample=args.sample)


if __name__ == "__main__":
    main()

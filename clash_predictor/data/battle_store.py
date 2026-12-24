"""Lossless battle observations shared by independent crawls.

Each connection belongs to one thread. Use a separate connection for each
writer or reader. Cached dictionaries and card versions are insert-only.
"""

import argparse
import json
import os
import re
import sqlite3
import tempfile
import time
import zlib
from contextlib import closing, contextmanager
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

from clash_predictor.config import DATASET_DIR
from clash_predictor.data import players
from clash_predictor.data.observations import canonical_source_line
from clash_predictor.data.population import BattleFields


STORE_PATH = Path(DATASET_DIR) / "battles.sqlite3"
BUSY_TIMEOUT = 30
_SCHEMA_VERSION = 1
_TAG_ALPHABET = "0289PYLQGRJCUV"
_TAG_DIGITS = {letter: index for index, letter in enumerate(_TAG_ALPHABET)}
_COMPACT_TIME = re.compile(r"[0-9]{8}T[0-9]{6}\.[0-9]{3}Z")
_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
_ITEM_GROUPS = ("cards", "support_cards")
_STATIC_FIELDS = frozenset(("name", "iconUrls", "rarity", "elixirCost", "maxLevel",
                            "maxEvolutionLevel"))
_SIGHTING_FIELDS = ("collected_at", "log")
# Seed the dictionary with the common JSON vocabulary. Store the exact bytes
# with the codec version so later releases can still decode these rows.
_DICTIONARY = (
    b'{"id":"","battle_time":"2026-12-20T12:34:56.789Z","battle_type":"pathOfLegend",'
    b'"game_mode":{"id":72000000,"name":"PathOfLegend"},"deck_selection":"collection",'
    b'"arena":{"id":54000000,"name":"Legendary Arena"},"player":{"tag":"","name":null,'
    b'"startingTrophies":0,"trophyChange":null,"league":null,"leagueNumber":null,'
    b'"crowns":1,"clan":{"tag":"","name":""}},"opponent":{"tag":"","name":null,'
    b'"startingTrophies":0,"trophyChange":null,"league":null,"leagueNumber":null,'
    b'"crowns":0,"clan":null},"league":null,"league_number":null,"result":"win",'
    b'"reported_result":null,"cards":[[1,{"id":26000000,"level":11,"evolutionLevel":null,'
    b'"starLevel":null}]],"support_cards":[[1,{"id":159000000,"level":11,'
    b'"evolutionLevel":null}]],"collected_at":"2026-12-20T12:34:56.789Z",'
    b'"log":{"size":25,"oldest":"2026-12-20T12:34:56.789Z",'
    b'"newest":"2026-12-20T12:34:56.789Z","side":"opponent"}}'
)
_LOG_SCHEMA = """CREATE TABLE IF NOT EXISTS crawl_log_payloads (
    log_id INTEGER PRIMARY KEY,
    crawl_id INTEGER NOT NULL REFERENCES crawls,
    payload BLOB NOT NULL,
    UNIQUE (crawl_id, payload)
)"""
_SCHEMA = (
    """CREATE TABLE codecs (
        version INTEGER PRIMARY KEY, dictionary BLOB NOT NULL
    )""",
    """CREATE TABLE card_versions (
        version INTEGER PRIMARY KEY, details BLOB NOT NULL UNIQUE
    )""",
    """CREATE TABLE totals (
        singleton INTEGER PRIMARY KEY CHECK (singleton = 1), decks INTEGER NOT NULL
    )""",
    """CREATE TABLE crawls (
        crawl_id INTEGER PRIMARY KEY, name TEXT NOT NULL UNIQUE,
        settings TEXT NOT NULL, filters TEXT NOT NULL, stats TEXT NOT NULL,
        started_at TEXT, finished_at TEXT, status TEXT NOT NULL,
        sightings INTEGER NOT NULL DEFAULT 0, new_decks INTEGER NOT NULL DEFAULT 0,
        checkpoint TEXT
    )""",
    """CREATE TABLE decks (
        deck_id INTEGER PRIMARY KEY, identity_time NOT NULL, owner NOT NULL,
        battle_time INTEGER, mode TEXT, battle_type TEXT, arena TEXT, trophies INTEGER,
        owner_league INTEGER, battle_league INTEGER, codec INTEGER NOT NULL REFERENCES codecs,
        payload BLOB NOT NULL, UNIQUE (identity_time, owner)
    )""",
    """CREATE TABLE sightings (
        crawl_id INTEGER NOT NULL REFERENCES crawls,
        seq INTEGER NOT NULL, deck_id INTEGER NOT NULL REFERENCES decks,
        payload BLOB, PRIMARY KEY (crawl_id, seq), UNIQUE (crawl_id, deck_id)
    ) WITHOUT ROWID""",
    """CREATE TABLE crawl_players (
        crawl_id INTEGER NOT NULL REFERENCES crawls, seq INTEGER NOT NULL,
        tag NOT NULL, state TEXT NOT NULL, league INTEGER, fetched_at TEXT,
        PRIMARY KEY (crawl_id, seq), UNIQUE (crawl_id, tag)
    ) WITHOUT ROWID""",
    "CREATE INDEX crawl_player_queue ON crawl_players (crawl_id, state, league, seq)",
)


def _json(value):
    return json.dumps(value, ensure_ascii=True, separators=(",", ":"))


@lru_cache(maxsize=16384)
def _tag_key(tag):
    if not tag.startswith("#") or not 1 <= len(tag[1:]) <= 15:
        return tag
    number = 1  # Leading sentinel preserves the length even for zero digits.
    for letter in tag[1:]:
        digit = _TAG_DIGITS.get(letter)
        if digit is None:
            return tag
        number = (number << 4) + digit
    return number


def _untag_key(key):
    if isinstance(key, str):
        return key
    letters = []
    while key != 1:
        letters.append(_TAG_ALPHABET[key & 15])
        key >>= 4
    return "#" + "".join(reversed(letters))


def _identity_keys(identity):
    owner, separator, time = identity.rpartition("_")
    if not (separator and owner.startswith("#") and len(owner) > 1 and time):
        raise ValueError("expected an observation ID of the form #TAG_<battleTime>")
    if _COMPACT_TIME.fullmatch(time):
        time = int(time[:8] + time[9:15] + time[16:19])
    return time, _tag_key(owner)


def _microseconds(time):
    if time is None:
        return None
    delta = time - _EPOCH
    return (delta.days * 86400 + delta.seconds) * 1_000_000 + delta.microseconds


def _compress(value, dictionary):
    return _compress_json(_json(value), dictionary)


def _compress_json(value, dictionary):
    compressor = zlib.compressobj(6, zdict=dictionary)
    return compressor.compress(value.encode("ascii")) + compressor.flush()


def _decompress(payload, dictionary):
    decompressor = zlib.decompressobj(zdict=dictionary)
    value = decompressor.decompress(payload) + decompressor.flush()
    if not decompressor.eof or decompressor.unused_data:
        raise ValueError("invalid battle store payload")
    return json.loads(value)


class Added(NamedTuple):
    deck_id: int
    new_deck: bool
    new_sighting: bool


class StoredObservation(NamedTuple):
    deck_id: int
    sighting_seq: int | None
    observation: dict


class BattleStore:
    """Open or create the shared store. Readers can use a read-only connection."""

    def __init__(self, path=STORE_PATH, *, readonly=False):
        self.path = Path(path)
        self._card_ids = {}
        self._card_details = {}
        self._log_payload = lru_cache(maxsize=256)(self._load_log_payload)
        if readonly:
            target = self.path.resolve().as_uri() + "?mode=ro"
        else:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            target = str(self.path)
        self._db = sqlite3.connect(target, uri=readonly, timeout=BUSY_TIMEOUT,
                                   isolation_level=None)
        try:
            self._db.execute("PRAGMA foreign_keys = ON")
            if not readonly:
                if target != ":memory:":
                    self._enable_wal()
                self._initialize()
            version, = self._db.execute("PRAGMA user_version").fetchone()
            if version != _SCHEMA_VERSION:
                raise ValueError(f"unsupported battle store schema: {version}")
            self._codecs = dict(self._db.execute("SELECT version, dictionary FROM codecs"))
        except BaseException:
            self.close()
            raise

    def _enable_wal(self):
        deadline = time.monotonic() + BUSY_TIMEOUT
        while True:
            try:
                mode, = self._db.execute("PRAGMA journal_mode").fetchone()
                if mode != "wal":
                    mode, = self._db.execute("PRAGMA journal_mode = WAL").fetchone()
                if mode != "wal":
                    raise RuntimeError("battle store requires WAL")
                return
            except sqlite3.OperationalError as error:
                # SQLite can skip its busy handler when two new connections
                # try to change the journal mode at the same time.
                if str(error) != "database is locked" or time.monotonic() >= deadline:
                    raise
                time.sleep(0.01)

    def _initialize(self):
        version, = self._db.execute("PRAGMA user_version").fetchone()
        if version not in (0, _SCHEMA_VERSION):
            return
        if (version and players.LADDER_COLUMNS.keys() <= self._player_columns()
                and players.SELECTION_INDEXES.keys() <= {row[1] for row in self._db.execute(
                    "PRAGMA index_list(players)"
                )}):
            return
        with self._write():
            if self._db.execute("PRAGMA user_version").fetchone()[0] == 0:
                for statement in _SCHEMA:
                    self._db.execute(statement)
                self._db.execute("INSERT INTO codecs VALUES (1, ?)", (_DICTIONARY,))
                self._db.execute("INSERT INTO totals VALUES (1, 0)")
                self._db.execute(f"PRAGMA user_version = {_SCHEMA_VERSION}")
            for statement in players.SCHEMA:
                self._db.execute(statement)
            columns = self._player_columns()
            for name, kind in players.LADDER_COLUMNS.items():
                if name not in columns:
                    self._db.execute(f"ALTER TABLE players ADD COLUMN {name} {kind}")

            for name, columns in players.SELECTION_INDEXES.items():
                self._db.execute(f"CREATE INDEX IF NOT EXISTS {name} ON players {columns}")

    def _player_columns(self):
        return {row[1] for row in self._db.execute("PRAGMA table_info(players)")}

    def has_player_table(self):
        return self._db.execute(
            "SELECT 1 FROM sqlite_schema WHERE type = 'table' AND name = 'players'"
        ).fetchone() is not None

    def lookup_players(self, name):
        if not self.has_player_table():
            return []
        columns = self._player_columns()
        trophies = "trophies" if "trophies" in columns else "NULL"
        arena = "arena" if "arena" in columns else "NULL"
        rows = self._db.execute(
            f"""SELECT tag, name, clan_tag, clan_name, last_seen_at, mode, league, {trophies}, {arena}
               FROM players WHERE name_key = ? ORDER BY last_seen_at DESC, tag""",
            (players.name_key(name),),
        )
        return [
            {"tag": _untag_key(tag), "name": name, "clan_tag": clan_tag, "clan_name": clan_name,
             "last_seen_at": (_EPOCH + timedelta(microseconds=seen_at)).isoformat().replace("+00:00", "Z")
             if seen_at is not None else None, "mode": mode, "league": league,
             "trophies": trophies, "arena": arena}
            for tag, name, clan_tag, clan_name, seen_at, mode, league, trophies, arena in rows
        ]

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        self._log_payload.cache_clear()
        self._db.close()

    @contextmanager
    def _write(self):
        self._db.execute("BEGIN IMMEDIATE")
        try:
            yield
            self._db.commit()
        except BaseException:
            self._db.rollback()
            raise

    @property
    def deck_count(self):
        return self._db.execute("SELECT decks FROM totals").fetchone()[0]

    @property
    def size_bytes(self):
        """Database pages including indexes, excluding WAL and shared memory."""
        pages, = self._db.execute("PRAGMA page_count").fetchone()
        size, = self._db.execute("PRAGMA page_size").fetchone()
        return pages * size

    def create_crawl(self, name, *, settings=None, filters=None, stats=None,
                     started_at=None, finished_at=None, status="running"):
        cursor = self._db.execute(
            """INSERT INTO crawls
               (name, settings, filters, stats, started_at, finished_at, status)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (name, _json(settings or {}), _json(filters or {}), _json(stats or {}),
             started_at, finished_at, status),
        )
        return cursor.lastrowid

    def _register_cards(self, versions):
        missing = dict.fromkeys(version for version in versions if version not in self._card_ids)
        if not missing:
            return
        # Register immutable details in a short transaction before compressing
        # decks. An interrupted writer may leave a version for a later batch.
        with self._write():
            for details in missing:
                self._db.execute(
                    "INSERT INTO card_versions(details) VALUES (?) ON CONFLICT(details) DO NOTHING",
                    (details,),
                )
                missing[details], = self._db.execute(
                    "SELECT version FROM card_versions WHERE details = ?", (details,)
                ).fetchone()
        self._card_ids.update(missing)

    @staticmethod
    def _split(row, versions):
        sighting = {key: row[key] for key in _SIGHTING_FIELDS if key in row}
        deck = {key: value for key, value in row.items() if key not in _SIGHTING_FIELDS}
        # Only encode normal item lists. Preserve all other values verbatim,
        # including a missing group, null, and unrecognized structures.
        encoded = {}
        for group in _ITEM_GROUPS:
            items = deck.get(group)
            if isinstance(items, list) and all(isinstance(item, dict) for item in items):
                split_items = []
                for item in deck.pop(group):
                    details = canonical_source_line(
                        {key: value for key, value in item.items() if key in _STATIC_FIELDS}
                    )
                    versions.add(details)
                    dynamic = {key: value for key, value in item.items() if key not in _STATIC_FIELDS}
                    split_items.append((details, dynamic))
                encoded[group] = split_items
        return deck, sighting, encoded

    def add(self, crawl_id, observation):
        return self.add_batch(crawl_id, (observation,))[0]

    def add_batch(self, crawl_id, observations):
        """Record a finished batch atomically, retaining only each crawl's first sighting."""
        batch = self._prepare_batch(observations)
        with self._write():
            return self._add_prepared_batch(crawl_id, batch)

    def _prepare_batch(self, observations, *, known=None, share_logs=False):
        versions = set()
        prepared = []
        for row in observations:
            identity = _identity_keys(row["id"])
            deck_id = known.get(row["id"]) if known else None
            if deck_id is not None:
                sighting = {key: row[key] for key in _SIGHTING_FIELDS if key in row}
                prepared.append((deck_id, None, sighting, {}))
                continue
            fields = BattleFields(row)
            battle_type = row.get("battle_type")
            columns = (*identity, _microseconds(fields.battle_time), fields.mode,
                       battle_type if isinstance(battle_type, str) else None,
                       fields.arena, fields.trophies, fields.league, fields.battle_league)
            prepared.append((columns, *self._split(row, versions)))
        self._register_cards(versions)
        dictionary = self._codecs[1]
        compressed_logs = {}

        def encode_sighting(sighting):
            if not sighting:
                return None
            if not share_logs:
                return _compress(sighting, dictionary)
            log = sighting.get("log")
            owner = isinstance(log, dict) and log.get("side") == "owner"
            if owner:
                sighting = {**sighting, "log": {**log, "side": "opponent"}}
            key = _json(sighting)
            if key not in compressed_logs:
                compressed_logs[key] = _compress_json(key, dictionary)
            return compressed_logs[key], owner

        return [
            (columns, None if deck is None else _compress([deck, {
                group: [(self._card_ids[details], dynamic) for details, dynamic in items]
                for group, items in encoded.items()
            }], dictionary), encode_sighting(sighting))
            for columns, deck, sighting, encoded in prepared
        ]

    def _add_prepared_batch(self, crawl_id, batch, *, share_logs=False):
        results = []
        # Live logs yield many decks with identical sighting metadata. An
        # integer payload points to that crawl's shared bytes. Its sign
        # distinguishes owner sightings. Legacy BLOBs are read directly.
        log_ids = {}
        if share_logs:
            self._db.execute(_LOG_SCHEMA)
        crawl = self._db.execute("SELECT sightings FROM crawls WHERE crawl_id = ?",
                                 (crawl_id,)).fetchone()
        if crawl is None:
            raise KeyError(f"unknown crawl: {crawl_id}")
        seq, = crawl
        new_decks = new_sightings = 0
        for columns, payload, sighting in batch:
            if isinstance(columns, int):
                deck_id, new_deck = columns, False
            else:
                inserted = self._db.execute(
                    """INSERT INTO decks
                       (identity_time, owner, battle_time, mode, battle_type, arena, trophies,
                        owner_league, battle_league, codec, payload)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?)
                       ON CONFLICT(identity_time, owner) DO NOTHING""",
                    (*columns, payload),
                )
                new_deck = bool(inserted.rowcount)
                deck_id = inserted.lastrowid if new_deck else self._db.execute(
                    "SELECT deck_id FROM decks WHERE identity_time = ? AND owner = ?", columns[:2]
                ).fetchone()[0]
            if share_logs and sighting is not None:
                sighting, owner = sighting
                if sighting not in log_ids:
                    inserted = self._db.execute(
                        """INSERT INTO crawl_log_payloads(crawl_id, payload) VALUES (?, ?)
                           ON CONFLICT(crawl_id, payload) DO NOTHING""",
                        (crawl_id, sighting),
                    )
                    log_ids[sighting] = inserted.lastrowid if inserted.rowcount else self._db.execute(
                        "SELECT log_id FROM crawl_log_payloads WHERE crawl_id = ? AND payload = ?",
                        (crawl_id, sighting),
                    ).fetchone()[0]
                sighting = -log_ids[sighting] if owner else log_ids[sighting]
            seen = self._db.execute(
                """INSERT INTO sightings VALUES (?, ?, ?, ?)
                   ON CONFLICT(crawl_id, deck_id) DO NOTHING""",
                (crawl_id, seq + 1, deck_id, sighting),
            )
            new_sighting = bool(seen.rowcount)
            seq += new_sighting
            new_sightings += new_sighting
            new_decks += new_deck
            results.append(Added(deck_id, new_deck, new_sighting))
        if new_sightings:
            self._db.execute(
                "UPDATE crawls SET sightings = ?, new_decks = new_decks + ? WHERE crawl_id = ?",
                (seq, new_decks, crawl_id),
            )
        if new_decks:
            self._db.execute("UPDATE totals SET decks = decks + ? WHERE singleton = 1",
                             (new_decks,))
        return results

    def _load_log_payload(self, log_id):
        payload, = self._db.execute(
            "SELECT payload FROM crawl_log_payloads WHERE log_id = ?", (log_id,)
        ).fetchone()
        return payload

    def _decode(self, codec, payload, sighting):
        dictionary = self._codecs[codec]
        deck, groups = _decompress(payload, dictionary)
        for group, items in groups.items():
            restored = []
            for version, dynamic in items:
                if version not in self._card_details:
                    details, = self._db.execute(
                        "SELECT details FROM card_versions WHERE version = ?", (version,)
                    ).fetchone()
                    self._card_details[version] = details
                # A returned row can be mutated without changing subsequent reads.
                restored.append({**json.loads(self._card_details[version]), **dynamic})
            deck[group] = restored
        owner = isinstance(sighting, int) and sighting < 0
        if isinstance(sighting, int):
            sighting = self._log_payload(abs(sighting))
        if sighting is not None:
            deck.update(_decompress(sighting, dictionary))
            if owner:
                deck["log"]["side"] = "owner"
        return deck

    def export_limits(self, names):
        """Capture the deck limit and named crawl prefixes in one short read."""
        self._db.execute("BEGIN")
        try:
            last_deck_id, = self._db.execute("SELECT coalesce(max(deck_id), 0) FROM decks").fetchone()
            crawls = {}
            for name in names:
                row = self._db.execute("SELECT crawl_id, sightings FROM crawls WHERE name = ?",
                                       (name,)).fetchone()
                if row is None:
                    raise ValueError(f"unknown crawl: {name}")
                crawls[name] = row
            return last_deck_id, crawls
        finally:
            self._db.rollback()

    def fetched_players(self, crawl_id):
        """Return fetched player tags in the crawl's original queue order."""
        return [_untag_key(tag) for tag, in self._db.execute(
            "SELECT tag FROM crawl_players WHERE crawl_id = ? AND state = 'done' ORDER BY seq",
            (crawl_id,),
        )]

    def iter_observations(self, crawl_id=None, *, batch_size=1000, through=None):
        """Stream a fixed prefix in insertion or crawl sighting order.

        An unscoped read returns immutable deck observations without sighting
        fields. An explicit prefix ends at the given deck ID or sighting sequence.
        Finish each SELECT before yielding so slow readers release WAL.
        """
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if through is not None and (type(through) is not int or through < 0):
            raise ValueError("through must be a nonnegative integer")
        if crawl_id is None:
            limit, = self._db.execute("SELECT coalesce(max(deck_id), 0) FROM decks").fetchone()
            query = """SELECT deck_id, NULL, codec, payload, NULL FROM decks
                       WHERE deck_id > ? AND deck_id <= ? ORDER BY deck_id LIMIT ?"""
            prefix = ()
        else:
            crawl = self._db.execute("SELECT sightings FROM crawls WHERE crawl_id = ?",
                                     (crawl_id,)).fetchone()
            if crawl is None:
                raise KeyError(f"unknown crawl: {crawl_id}")
            limit, = crawl
            query = """SELECT d.deck_id, s.seq, d.codec, d.payload, s.payload
                       FROM sightings s JOIN decks d USING (deck_id)
                       WHERE s.crawl_id = ? AND s.seq > ? AND s.seq <= ?
                       ORDER BY s.seq LIMIT ?"""
            prefix = (crawl_id,)
        if through is not None:
            limit = min(limit, through)
        after = 0
        while after < limit:
            rows = self._db.execute(query, (*prefix, after, limit, batch_size)).fetchall()
            if not rows:
                break
            for deck_id, seq, codec, deck, sighting in rows:
                yield StoredObservation(deck_id, seq, self._decode(codec, deck, sighting))
            after = deck_id if seq is None else seq


def backup_store(source, destination):
    """Publish a new, consistent SQLite backup without overwriting an existing file."""
    source = Path(source).resolve()
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError(destination)
    if not source.is_file():
        raise FileNotFoundError(source)
    with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as temporary:
        temp_path = Path(temporary.name)
    try:
        with closing(sqlite3.connect(source.as_uri() + "?mode=ro", uri=True,
                                     timeout=BUSY_TIMEOUT)) as live:
            with closing(sqlite3.connect(temp_path, timeout=BUSY_TIMEOUT)) as copy:
                # A single step keeps the snapshot even as other connections commit.
                live.backup(copy, pages=-1)
                copy.execute("PRAGMA journal_mode = DELETE")
        if os.name == "nt":
            # Windows rename fails if the destination appeared during the copy.
            temp_path.rename(destination)
        else:
            os.link(temp_path, destination)
    finally:
        temp_path.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description="Maintain the shared battle store")
    commands = parser.add_subparsers(dest="command", required=True)
    backup = commands.add_parser("backup", help="copy the store while it is in use")
    backup.add_argument("destination", type=Path)
    backup.add_argument("--store", type=Path, default=STORE_PATH)
    lookup = commands.add_parser("lookup-player", help="find all players with this name")
    lookup.add_argument("name")
    lookup.add_argument("--store", type=Path, default=STORE_PATH)
    args = parser.parse_args()
    if args.command == "backup":
        backup_store(args.store, args.destination)
    else:
        import sys

        sys.stdout.reconfigure(encoding="utf-8")
        with BattleStore(args.store, readonly=True) as store:
            for player in store.lookup_players(args.name):
                print(json.dumps(player, ensure_ascii=False))


if __name__ == "__main__":
    main()

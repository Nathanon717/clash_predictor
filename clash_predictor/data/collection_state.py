"""Disk-backed crawl state and export staging."""

import json
import sqlite3
from contextlib import closing, contextmanager


SCHEMA_VERSION = 1

SCHEMA = """
CREATE TABLE config (key TEXT PRIMARY KEY, payload TEXT NOT NULL);
CREATE TABLE players (
    seq INTEGER PRIMARY KEY, tag TEXT NOT NULL UNIQUE,
    state TEXT NOT NULL, league INTEGER
);
CREATE INDEX player_queue ON players (state, seq);
CREATE INDEX player_lane ON players (state, league, seq);
CREATE TABLE seed_pool (tag TEXT PRIMARY KEY, payload TEXT NOT NULL);
CREATE TABLE seen (id TEXT PRIMARY KEY);
CREATE TABLE observations (seq INTEGER PRIMARY KEY, payload TEXT NOT NULL);
CREATE TABLE baseline (seq INTEGER PRIMARY KEY, payload TEXT NOT NULL);
"""


@contextmanager
def output_lock(directory, name):
    """Hold an OS-backed SQLite lock even across separate export transactions."""
    directory.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(directory / f"{name}.lock", timeout=0)) as lock:
        try:
            lock.execute("BEGIN EXCLUSIVE")
        except sqlite3.OperationalError as error:
            if error.sqlite_errorcode == sqlite3.SQLITE_BUSY:
                raise ValueError("another collector owns this output") from error
            raise
        yield


class Work:
    def __init__(self, db):
        self.db = db
        version, = db.execute("PRAGMA user_version").fetchone()
        if version == 0:
            with db:
                db.executescript(f"BEGIN; {SCHEMA} PRAGMA user_version = {SCHEMA_VERSION};")
        elif version != SCHEMA_VERSION:
            raise ValueError(f"unsupported collection state version {version}")
        columns = {row[1] for row in db.execute("PRAGMA table_info(players)")}
        if "league" not in columns:
            # State from before per-league lanes: its queued players start unassigned.
            with db:
                db.execute("ALTER TABLE players ADD COLUMN league INTEGER")
                db.execute("CREATE INDEX player_lane ON players (state, league, seq)")
        self.accepted = db.execute("SELECT count(*) FROM observations").fetchone()[0]

    def get(self, key):
        row = self.db.execute("SELECT payload FROM config WHERE key = ?", (key,)).fetchone()
        return json.loads(row[0]) if row else None

    def put(self, key, value):
        self.db.execute("INSERT OR REPLACE INTO config VALUES (?, ?)", (key, json.dumps(value)))

    def reset(self):
        for table in ("config", "players", "seed_pool", "seen", "observations", "baseline"):
            self.db.execute(f"DELETE FROM {table}")
        self.accepted = 0

    def seed_entries(self):
        return {tag: json.loads(row) for tag, row in self.db.execute("SELECT tag, payload FROM seed_pool")}

    def update_seed_entries(self, entries, changed):
        self.db.executemany("DELETE FROM seed_pool WHERE tag = ?",
                            ((tag,) for tag in changed if tag not in entries))
        self.db.executemany("INSERT OR REPLACE INTO seed_pool VALUES (?, ?)",
                            ((tag, json.dumps(entries[tag])) for tag in changed if tag in entries))

    def has_id(self, identity):
        return self.db.execute("SELECT 1 FROM seen WHERE id = ?", (identity,)).fetchone() is not None

    def remember_id(self, identity):
        self.db.execute("INSERT OR IGNORE INTO seen VALUES (?)", (identity,))

    def append(self, observation):
        self.db.execute("INSERT INTO seen VALUES (?)", (observation["id"],))
        self.db.execute("INSERT INTO observations (payload) VALUES (?)", (json.dumps(observation),))
        self.accepted += 1

    def add_baseline(self, row):
        self.db.execute("INSERT INTO baseline (payload) VALUES (?)", (json.dumps(row),))

    def observation_batches(self, size=256):
        cursor = self.db.execute("SELECT payload FROM observations ORDER BY seq")
        while batch := cursor.fetchmany(size):
            yield [json.loads(payload) for payload, in batch]

    def observations(self):
        for batch in self.observation_batches():
            yield from batch

    def baseline_count(self):
        return self.db.execute("SELECT count(*) FROM baseline").fetchone()[0]

    def baseline(self):
        for payload, in self.db.execute("SELECT payload FROM baseline ORDER BY seq"):
            yield json.loads(payload)

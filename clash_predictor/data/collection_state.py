import hashlib
import json
import sqlite3
import zlib
from contextlib import closing, contextmanager

from clash_predictor.data.battle_store import _identity_keys, _json


@contextmanager
def output_lock(directory, name):
    """Hold an OS-backed SQLite lock even across separate transactions."""
    directory.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(directory / f"{name}.lock", timeout=0)) as lock:
        try:
            lock.execute("BEGIN EXCLUSIVE")
        except sqlite3.OperationalError as error:
            if str(error) == "database is locked":
                raise ValueError("another collector owns this crawl") from error
            raise
        yield


def crawl_lock(store_path, name):
    key = hashlib.sha256(name.encode("utf-8")).hexdigest()
    return output_lock(store_path.parent / f".{store_path.name}.locks", key)


class CrawlState:
    """A named crawl's checkpoint and uncommitted sightings."""

    def __init__(self, store, crawl_id, max_bytes=None, *, count_sightings=False):
        self.store = store
        self.db = store._db
        self.id = crawl_id
        self.max_bytes = max_bytes
        self.count_sightings = count_sightings
        self.limited = False
        progress, self.saved, self.sightings = self.db.execute(
            "SELECT checkpoint, new_decks, sightings FROM crawls WHERE crawl_id = ?", (crawl_id,)
        ).fetchone()
        self.state = json.loads(zlib.decompress(progress)) if progress else {}
        self.accepted = self.saved
        self.pending = {}
        self.check_size()

    @property
    def count(self):
        return self.sightings + len(self.pending) if self.count_sightings else self.accepted

    def check_size(self):
        if self.max_bytes is not None:
            self.limited = self.store.size_bytes > self.max_bytes

    def stage(self, observation):
        """Return whether this is a first sighting and provisionally a new deck."""
        identity = observation["id"]
        if identity in self.pending:
            return False, False
        row = self.db.execute(
            """SELECT d.deck_id, s.deck_id FROM decks d
               LEFT JOIN sightings s ON s.deck_id = d.deck_id AND s.crawl_id = ?
               WHERE d.identity_time = ? AND d.owner = ?""",
            (self.id, *_identity_keys(identity)),
        ).fetchone()
        if row and row[1] is not None:
            return False, False
        self.pending[identity] = (observation, row[0] if row else None)
        new = row is None
        self.accepted += new
        return True, new

    def commit(self, apply_frontier):
        batch = self.store._prepare_batch(
            (observation for observation, _ in self.pending.values()),
            known={key: deck_id for key, (_, deck_id) in self.pending.items() if deck_id is not None},
            share_logs=True,
        ) if self.pending else ()
        checkpoint = zlib.compress(_json(self.state).encode("ascii"), level=1)
        with self.store._write():
            results = self.store._add_prepared_batch(self.id, batch, share_logs=True) if batch else ()
            apply_frontier()
            self.db.execute("UPDATE crawls SET checkpoint = ? WHERE crawl_id = ?",
                            (checkpoint, self.id))
        self.saved += sum(result.new_deck for result in results)
        self.sightings += sum(result.new_sighting for result in results)
        self.accepted = self.saved
        self.pending.clear()
        self.check_size()

    def finish(self, status, stats, finished_at):
        self.db.execute(
            """UPDATE crawls SET status = ?, stats = ?, finished_at = ?,
               checkpoint = CASE WHEN ? IS NULL THEN checkpoint ELSE NULL END WHERE crawl_id = ?""",
            (status, _json(stats), finished_at, finished_at, self.id),
        )
        if finished_at is not None:
            self.clear_queue()

    def clear_queue(self):
        # Repeat on resume if a process exited after marking the crawl finished.
        after = 0
        while True:
            batch = self.db.execute(
                """SELECT seq FROM crawl_players WHERE crawl_id = ? AND seq > ?
                   AND fetched_at IS NULL ORDER BY seq LIMIT 5000""",
                (self.id, after),
            ).fetchall()
            if not batch:
                return
            with self.store._write():
                self.db.executemany("DELETE FROM crawl_players WHERE crawl_id = ? AND seq = ?",
                                    ((self.id, seq) for seq, in batch))
            after = batch[-1][0]

import sqlite3
from contextlib import closing, contextmanager

from clash_predictor.data.battle_store import _identity_keys, _json


@contextmanager
def output_lock(directory, name, message="another collector owns this crawl"):
    """Hold an OS-backed lock between transactions and release it on process exit."""
    directory.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(directory / f"{name}.lock", timeout=0)) as lock:
        try:
            lock.execute("BEGIN EXCLUSIVE")
        except sqlite3.OperationalError as error:
            if str(error) == "database is locked":
                raise ValueError(message) from error
            raise
        yield


def crawl_lock(store_path):
    store_path = store_path.resolve()
    directory = store_path.parent / f".{store_path.name}.locks"
    return output_lock(directory, "collection", "another collector is already crawling this store")


def available_name(store, name):
    candidate, serial = name, 1
    while store._db.execute("SELECT 1 FROM crawls WHERE name = ?", (candidate,)).fetchone():
        serial += 1
        candidate = f"{name}-{serial}"
    return candidate


class CrawlState:
    """Committed totals and staged sightings for one crawl."""

    def __init__(self, store, crawl_id, max_bytes=None, *, count_sightings=False):
        self.store = store
        self.db = store._db
        self.id = crawl_id
        self.max_bytes = max_bytes
        self.count_sightings = count_sightings
        self.limited = False
        self.saved, self.sightings = self.db.execute(
            "SELECT new_decks, sightings FROM crawls WHERE crawl_id = ?", (crawl_id,)
        ).fetchone()
        self.stats = {}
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

    def commit(self, apply_players):
        batch = self.store._prepare_batch(
            (observation for observation, _ in self.pending.values()),
            known={key: deck_id for key, (_, deck_id) in self.pending.items() if deck_id is not None},
            share_logs=True,
        ) if self.pending else ()
        with self.store._write():
            results = self.store._add_prepared_batch(self.id, batch, share_logs=True) if batch else ()
            apply_players()
        self.saved += sum(result.new_deck for result in results)
        self.sightings += sum(result.new_sighting for result in results)
        self.accepted = self.saved
        self.pending.clear()
        self.check_size()

    def finish(self, status, stats, finished_at):
        self.db.execute(
            "UPDATE crawls SET status = ?, stats = ?, finished_at = ? WHERE crawl_id = ?",
            (status, _json(stats), finished_at, self.id),
        )


def close_abandoned_crawls(store, finished_at):
    store._db.execute(
        """UPDATE crawls SET status = 'interrupted', finished_at = ?,
                  stats = json_set(stats, '$.status', 'interrupted', '$.accepted', new_decks,
                                   '$.new_decks', new_decks, '$.sightings', sightings,
                                   '$.known_decks', sightings - new_decks)
           WHERE finished_at IS NULL AND name != 'ranked_20261224'
             AND json_type(settings, '$.fresh_test') IS NULL
             AND json_type(settings, '$.selection') IS NOT NULL""",
        (finished_at,),
    )

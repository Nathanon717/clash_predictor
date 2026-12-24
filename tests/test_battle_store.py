import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing

import pytest

from clash_predictor.data.battle_store import BattleStore, backup_store
from clash_predictor.data.observations import canonical_source_line


def observation(owner="#02", tick=0):
    return {
        "id": f"{owner}_20261220T123456.{tick:03d}Z",
        "battle_time": f"2026-12-20T12:34:56.{tick:03d}Z",
        "battle_type": "pathOfLegend",
        "arena": {"name": "Arena"},
        "player": {"tag": owner, "startingTrophies": 3000, "leagueNumber": None},
        "league_number": 3,
        "cards": [{"id": 42, "name": "Test card", "level": 1}],
    }


def test_exact_round_trip(tmp_path):
    path = tmp_path / "store.sqlite3"
    first = observation()
    first["cards"].extend([
        {"id": 42, "name": None, "iconUrls": {"unknown": "test"}, "other": 1.0},
        {"id": 42, "name": "Test card", "level": False, "elixirCost": 1},
        {"id": 42, "name": "Test card", "level": None, "elixirCost": True},
        {"id": 42, "evolutionLevel": None},
    ])
    first["support_cards"] = None
    first["future"] = {"tags": ["test"], "number": -0.0}
    second = observation("#NO-ENCODING")
    second.update(collected_at=None, log=None)
    third = observation(tick=1)
    third.update(collected_at="2026-12-20T12:45:00Z", log={"future": [None, 1, True]})
    with BattleStore(path) as store:
        crawl = store.create_crawl("test")
        assert all(result.new_deck for result in store.add_batch(crawl, [first, second, third]))
        assert store.deck_count == 3
    with BattleStore(path, readonly=True) as reader:
        rows = list(reader.iter_observations(crawl, batch_size=1))
        assert [canonical_source_line(row.observation) for row in rows] == [
            canonical_source_line(row) for row in (first, second, third)
        ]
        rows[0].observation["cards"][1]["iconUrls"]["unknown"] = "changed"
        assert next(reader.iter_observations(crawl)).observation["cards"][1]["iconUrls"] == {
            "unknown": "test",
        }
        assert "log" not in list(reader.iter_observations())[-1].observation


def test_sightings_and_both_sides(tmp_path):
    with BattleStore(tmp_path / "store.sqlite3") as store:
        first = store.create_crawl("first")
        second = store.create_crawl("second")
        owner = observation()
        opponent = observation("#2")
        owner["log"] = {"side": "owner"}
        opponent["log"] = {"side": "opponent"}
        seen_elsewhere = {**owner, "log": {"side": "opponent", "size": 20}}
        added, other_side, repeated = store.add_batch(first, [owner, opponent, seen_elsewhere])
        again = store.add(second, seen_elsewhere)
        assert tuple(added) == (added.deck_id, True, True)
        assert tuple(other_side) == (other_side.deck_id, True, True)
        assert other_side.deck_id != added.deck_id
        assert tuple(repeated) == (added.deck_id, False, False)
        assert tuple(again) == (added.deck_id, False, True)
        assert store.deck_count == 2
        assert [row.observation for row in store.iter_observations(first)] == [owner, opponent]
        assert [row.observation for row in store.iter_observations(second)] == [seen_elsewhere]


def test_batch_failure_has_no_decks_or_sightings(tmp_path):
    with BattleStore(tmp_path / "store.sqlite3") as store:
        crawl = store.create_crawl("test")
        invalid = observation(tick=1)
        invalid["player"]["startingTrophies"] = 10 ** 30
        with pytest.raises(OverflowError):
            store.add_batch(crawl, [observation(), invalid])
        assert store.deck_count == 0
        assert list(store.iter_observations(crawl)) == []
        assert store.add(crawl, observation()).new_deck


def test_two_writers_progress_with_open_reader(tmp_path):
    path = tmp_path / "store.sqlite3"
    with BattleStore(path) as store:
        first = store.create_crawl("first")
        second = store.create_crawl("second")
        store.add_batch(first, [observation(tick=98), observation(tick=99)])
        barrier = threading.Barrier(2, timeout=10)

        def write(crawl):
            with BattleStore(path) as writer:
                results = []
                for i in range(10):
                    barrier.wait()
                    results.append(writer.add(crawl, observation(tick=i)))
                return results

        with BattleStore(path, readonly=True) as reader, ThreadPoolExecutor(2) as pool:
            rows = reader.iter_observations(first, batch_size=1)
            assert next(rows).sighting_seq == 1
            futures = [pool.submit(write, crawl) for crawl in (first, second)]
            counts = [future.result(timeout=20) for future in futures]
            assert all(all(result.new_sighting for result in results) for results in counts)
            assert sum(result.new_deck for results in counts for result in results) == 10
            assert [row.sighting_seq for row in rows] == [2]
            assert reader.deck_count == 12


def test_two_writers_can_initialize_the_same_store(tmp_path):
    barrier = threading.Barrier(2, timeout=10)
    path = tmp_path / "store.sqlite3"

    def write(name):
        barrier.wait()
        with BattleStore(path) as store:
            return store.add(store.create_crawl(name), observation())

    with ThreadPoolExecutor(2) as pool:
        futures = [pool.submit(write, name) for name in ("first", "second")]
        results = [future.result(timeout=40) for future in futures]
    assert sum(result.new_deck for result in results) == 1
    assert all(result.new_sighting for result in results)


def test_backup_during_write(tmp_path):
    path = tmp_path / "store.sqlite3"
    destination = tmp_path / "copy.sqlite3"
    waiting = threading.Event()
    release = threading.Event()

    with BattleStore(path) as store:
        crawl = store.create_crawl("test")
        store.add(crawl, observation())

        def write():
            with BattleStore(path) as writer:
                # Pause after SQLite has written the batch and before it commits.
                def pause(statement):
                    if statement == "COMMIT":
                        waiting.set()
                        release.wait(10)

                writer._db.set_trace_callback(pause)
                writer.add(crawl, observation(tick=1))

        with ThreadPoolExecutor(1) as pool:
            future = pool.submit(write)
            try:
                assert waiting.wait(10)
                backup_store(path, destination)
            finally:
                release.set()
            future.result(timeout=10)

        assert store.deck_count == 2
        with BattleStore(destination, readonly=True) as reader:
            assert reader.deck_count == 1
            assert [row.observation for row in reader.iter_observations(crawl)] == [observation()]
        with closing(sqlite3.connect(destination)) as db:
            assert db.execute("PRAGMA integrity_check").fetchone() == ("ok",)
        with pytest.raises(FileExistsError):
            backup_store(path, destination)

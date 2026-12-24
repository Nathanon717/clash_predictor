import gzip
import json
import subprocess
import sys

from clash_predictor.data import collection, player_backfill, player_backfill_check, population, seeds
from clash_predictor.data.battle_store import BattleStore, _tag_key
from clash_predictor.data.collection_state import CrawlState


def _battle(tick, *, name=None, clan=None, kind="PvP", league=None):
    return {
        "type": kind, "leagueNumber": league, "deckSelection": "collection",
        "battleTime": f"20261220T123456.{tick:03d}Z",
        "team": [{"tag": "#02", "name": name, "clan": clan}], "opponent": [{"tag": "#08"}],
    }


def _progress(store, name):
    work = CrawlState(store, store.create_crawl(name))
    frontier = collection.Frontier(work, ["#02"])
    selection = population.Population(modes=("clan-war",))
    return collection.CrawlProgress(selection, seeds.SeedPool(selection, "2026-12-24T00:00:00Z"),
                                    frontier, 100, False)


def _player(store, tag):
    cursor = store._db.execute("SELECT * FROM players WHERE tag = ?", (_tag_key(tag),))
    return dict(zip((column[0] for column in cursor.description), cursor.fetchone(), strict=True))


def test_observation_fields_are_independent_and_order_invariant(tmp_path, monkeypatch):
    def run(path, rows, *, batched=False):
        with BattleStore(path) as store:
            progress = _progress(store, "fixtures")
            for row in rows:
                progress.consume("#02", "fetched", [row])
                if not batched:
                    progress.flush()
            progress.flush()
            return _player(store, "#02")

    monkeypatch.setattr(collection, "utc_now", lambda: "2026-12-24T00:00:00.000Z")
    clan = {"tag": "#09", "name": "Old clan"}
    rows = [
        _battle(0, name="Old name", clan=clan),
        _battle(1, name="New name", kind="pathOfLegend", league=4),
        _battle(1, name="New name", kind="pathOfLegend", league=5),
        _battle(2),
    ]
    result = run(tmp_path / "forward", rows)
    assert result == run(tmp_path / "reverse", reversed(rows))
    assert result == run(tmp_path / "batched", reversed(rows), batched=True)
    assert result["name"] == "New name"
    assert result["clan_tag"] is result["clan_name"] is None
    assert (result["mode"], result["league"]) == ("ladder", 5)
    assert result["name_at"] < result["last_seen_at"] == result["mode_at"]
    assert run(tmp_path / "nameless", [rows[3], rows[0]])["name"] == "Old name"


def test_fetch_results_and_unsupported_battle(tmp_path):
    with BattleStore(tmp_path / "store") as store:
        progress = _progress(store, "first")
        two_on_two = _battle(0, kind="2v2")
        two_on_two["opponent"].append({"tag": "#09", "name": "Extra player"})
        progress.consume("#02", "fetched", [two_on_two])
        progress.flush()
        assert store.deck_count == 0
        assert _player(store, "#09")["name"] == "Extra player"
        assert _player(store, "#09")["mode"] is None
        fetched_at = _player(store, "#02")["last_fetched_at"]
        progress.consume("#02", "malformed_response", None)
        progress.consume("#08", "bad_tag", None)
        progress.flush()
        assert _player(store, "#02")["last_fetched_at"] == fetched_at
        assert _player(store, "#02")["fetch_problem"] == "failed"
        assert _player(store, "#08")["last_fetched_at"] is None
        assert _player(store, "#08")["fetch_problem"] == "invalid"
        assert _progress(store, "second").frontier.blocked("#08")
        progress.consume("#22", "empty_log", [])
        progress.flush()
        assert _player(store, "#22")["last_fetched_at"]


def test_trophy_road_facts_use_each_side_and_timestamp(tmp_path, monkeypatch):
    older = _battle(0, name="Echo")
    older["arena"] = {"name": "First Arena"}
    older["team"][0]["startingTrophies"] = 3100
    older["opponent"][0]["startingTrophies"] = 3200
    newer = _battle(1)
    newer["team"][0]["startingTrophies"] = 3300
    same_trophies_time = _battle(1)
    same_trophies_time["team"][0]["startingTrophies"] = 3299
    latest = _battle(2)
    latest["arena"] = {"name": "Second Arena"}
    same_arena_time = _battle(2)
    same_arena_time["arena"] = {"name": "Earlier Arena"}
    ranked = _battle(3, kind="pathOfLegend", league=4)
    war = _battle(4, kind="riverRacePvP")
    for battle in (ranked, war):
        battle["arena"] = {"name": "Legendary Arena"}
        battle["team"][0]["startingTrophies"] = 9000
        battle["opponent"][0]["startingTrophies"] = 9100
    monkeypatch.setattr(collection, "utc_now", lambda: "2026-12-24T00:00:00.000Z")

    def run(path, rows):
        with BattleStore(path) as store:
            progress = _progress(store, "trophy-road")
            for row in rows:
                progress.consume("#02", "fetched", [row])
                progress.flush()
            assert store.lookup_players("echo")[0]["arena"] == "Second Arena"
            assert store.lookup_players("echo")[0]["trophies"] == 3300
            return _player(store, "#02"), _player(store, "#08")

    rows = (older, newer, same_trophies_time, latest, same_arena_time, ranked, war)
    owner, opponent = run(tmp_path / "forward", rows)
    assert (owner, opponent) == run(tmp_path / "reverse", reversed(rows))
    assert (owner["trophies"], opponent["trophies"]) == (3300, 3200)
    assert owner["arena"] == opponent["arena"] == "Second Arena"
    assert opponent["trophies_at"] < owner["trophies_at"] < owner["arena_at"] < owner["last_seen_at"]
    assert owner["arena_at"] == opponent["arena_at"]


def test_player_lookup_matches_all_unicode_names_with_utf8_output(tmp_path):
    path = tmp_path / "store"
    with BattleStore(path) as store:
        progress = _progress(store, "fixtures")
        row = _battle(0, name="ДРАКОН")
        row["opponent"][0]["name"] = "дракон"
        progress.consume("#02", "fetched", [row])
        progress.consume("#02", "fetched", [_battle(1, name="Дракон")])
        progress.flush()
        assert [row["tag"] for row in store.lookup_players("дРаКоН")] == ["#02", "#08"]
    command = [sys.executable, "-m", "clash_predictor.data.battle_store",
               "lookup-player", "дРаКоН", "--store", str(path)]
    output = subprocess.check_output(command).decode("utf-8")
    assert "Дракон" in output
    assert [json.loads(line)["tag"] for line in output.splitlines()] == ["#02", "#08"]


def test_backfill_imported_sightings_queue_archive_and_rerun(tmp_path, capsys):
    path = tmp_path / "store"
    legacy = tmp_path / "archive.tsv.gz"
    with gzip.open(legacy, "wt", encoding="utf-8") as archive:
        archive.write("crawl\tseq\ttag\tstate\tleague\nold\t1\t#29\tother\t5\n")
    with BattleStore(path) as store:
        crawl = store.create_crawl("imported", finished_at="2026-12-24T00:00:00Z")
        store.add(crawl, {
            "id": "#02_20261220T123456.000Z", "battle_time": "2026-12-20T12:34:56.000Z",
            "player": {"tag": "#02", "name": "Echo"}, "opponent": {"tag": "#08", "name": "Other"},
            "battle_type": "pathOfLegend", "league_number": 3,
            "collected_at": "2026-12-21T00:00:00Z", "log": {"size": 1},
        })
        store.add(crawl, {
            "id": "#02_20261220T123457.000Z", "battle_time": "2026-12-20T12:34:57.000Z",
            "player": {"tag": "#02", "startingTrophies": 3740},
            "opponent": {"tag": "#08", "startingTrophies": 3801},
            "battle_type": "PvP", "arena": {"name": "Test Arena"},
        })
        store._db.executemany("INSERT INTO crawl_players VALUES (?, ?, ?, ?, ?, ?)", [
            (crawl, 1, _tag_key("#08"), "done", 7, None),
            (crawl, 2, _tag_key("#09"), "done", 6, None),
            (crawl, 3, _tag_key("#22"), "failed", None, None),
            (crawl, 4, _tag_key("#02"), "done", 7, "2026-12-23T00:00:00Z"),
        ])
        store._db.execute("DROP TABLE players")
    with BattleStore(path, readonly=True) as store:
        assert not store.has_player_table()

    player_backfill.backfill(path, legacy, 1, sample=1)
    with BattleStore(path) as store:
        # A previous build finished these ranges before it tracked Trophy Road facts.
        store._db.execute("DELETE FROM player_backfill_progress WHERE stage = 'ladder'")
        for field in ("trophies", "trophies_at", "arena", "arena_at"):
            store._db.execute(f"ALTER TABLE players DROP COLUMN {field}")
    player_backfill.backfill(path, legacy, 1)
    with BattleStore(path, readonly=True) as store:
        assert store._db.execute("PRAGMA user_version").fetchone() == (1,)
        assert _player(store, "#02")["league"] == 3
        assert _player(store, "#02")["last_fetched_at"].startswith("2026-12-23")
        assert _player(store, "#08")["last_fetched_at"].startswith("2026-12-21")
        assert _player(store, "#09")["last_fetched_at"].startswith("2026-12-24")
        assert _player(store, "#22")["fetch_problem"] == "failed"
        assert _player(store, "#29")["league"] == 5
        assert _player(store, "#02")["trophies"] == 3740
        assert _player(store, "#08")["trophies"] == 3801
        assert _player(store, "#08")["arena"] == "Test Arena"

    player_backfill.backfill(path, legacy, 1)
    assert capsys.readouterr().out.endswith("SQLite changes: 0\n")
    player_backfill_check.verify(path, legacy, 1)
    assert "Verified 5 distinct players, 5 sampled rows" in capsys.readouterr().out

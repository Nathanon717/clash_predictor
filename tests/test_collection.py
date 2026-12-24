import gzip
import json
import runpy
import subprocess
import sys
import threading
from collections import Counter
from copy import deepcopy
from pathlib import Path

import pytest
import requests

from clash_predictor.data import catalogue, collection, dataset, population, seeds
from clash_predictor.data.battle_store import BattleStore, _tag_key
from clash_predictor.data.collection_state import CrawlState, crawl_lock
from clash_predictor.data.observations import build_observation
from clash_predictor.data.preparation import catalogue_mapping
from clash_predictor.vocab import PINNED_MAPPING, evolvable_cards, full_vocab, hash_tokens
from clash_predictor.vocab import token_to_idx, vocab_hash


STAMP = "20261215T000000.000Z"
CARDS = [c for c in full_vocab if not c.startswith("Evo ")][:8]
TOWER = "Tower Princess"


def battle(tag, stamp=STAMP, arena="Selected", *, owner="#AAA"):
    return {
        "type": "PvP",
        "deckSelection": "collection",
        "battleTime": stamp,
        "arena": {"name": arena},
        "team": [{"tag": owner}],
        "opponent": [
            {"tag": tag, "cards": [{"name": c} for c in CARDS],
             "supportCards": [{"name": TOWER}]}
        ],
    }


class Response:
    def __init__(self, status=200, payload=None, headers=None):
        self.status_code = status
        self.payload = payload
        self.headers = headers or {}

    def json(self):
        if isinstance(self.payload, Exception):
            raise self.payload
        return self.payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError


@pytest.fixture(autouse=True)
def isolated_catalogue(monkeypatch, tmp_path):
    directory = tmp_path / "catalogue"
    monkeypatch.setattr(catalogue, "CATALOGUE_DIR", directory)
    monkeypatch.setattr(seeds, "POOL_PATH", tmp_path / "seed_pool.json")
    monkeypatch.setattr(seeds, "HINTS_PATH", tmp_path / "arena_seeds.json")

    def offline(*args, **kwargs):
        raise requests.ConnectionError

    monkeypatch.setattr(catalogue.requests, "get", offline)
    return directory


@pytest.fixture
def api(monkeypatch):
    calls = []

    def install(logs):
        class Session:
            def __enter__(self):
                return self

            def __exit__(self, *_):
                pass

            def get(self, url, *, headers, timeout):
                if "%23" in url:
                    tag = "#" + url.split("%23")[1].split("/")[0]
                else:
                    tag = url.removeprefix(collection.API_BASE).split("?")[0]
                calls.append((tag, timeout, self))
                response = logs[tag]
                return response() if callable(response) else response

        monkeypatch.setattr(collection.requests, "Session", Session)

    monkeypatch.setattr(collection, "get_api_key", lambda: "private-token")
    return install, calls


@pytest.fixture(params=["collect.py", "exp.py"])
def cli(request, monkeypatch, capsys):
    def run(path, *args, automatic=False):
        program = request.param
        command = [program]
        if path is None:
            command.append("diagnose")
        else:
            if program == "exp.py":
                command.append("collect")
            monkeypatch.setattr(collection, "STORE_PATH", path.parent / "battles.sqlite3")
            command.extend(["--name", path.name])
        if not automatic:
            command.extend(["--seed", "#AAA"])
        command.extend(args)
        monkeypatch.setattr(sys, "argv", command)
        with pytest.raises(SystemExit) as exc:
            runpy.run_path(program, run_name="__main__")
        output = capsys.readouterr()
        assert "private-token" not in output.out + output.err
        return exc.value.code, json.loads(output.out)
    return run


def crawl_rows(name):
    with BattleStore(name.parent / "battles.sqlite3", readonly=True) as store:
        _, limits = store.export_limits([name.name])
        return [row.observation for row in store.iter_observations(limits[name.name][0])]


def test_known_decks_retain_sightings_and_discover_opponents(cli, api, tmp_path):
    install, calls = api
    install({
        "#AAA": Response(payload=[battle("#BBB")]),
        "#BBB": Response(payload=[battle("#CCC")]),
        "#CCC": Response(payload=[]),
    })
    first, second, third = (tmp_path / name for name in ("first", "second", "third"))
    assert cli(first, "--target", "1", "--workers", "1")[0] == 0
    calls.clear()

    code, stats = cli(second, "--target", "1", "--workers", "1")
    assert code == 0
    assert (stats["new_decks"], stats["known_decks"], stats["sightings"]) == (1, 1, 2)
    assert [tag for tag, _, _ in calls] == ["#AAA", "#BBB"]
    assert calls[0][2] is calls[1][2]
    decks = crawl_rows(second)
    assert [deck["id"] for deck in decks] == [f"#BBB_{STAMP}", f"#CCC_{STAMP}"]

    code, stats = cli(third, "--target", "1", "--workers", "1")
    assert code == 1
    assert (stats["new_decks"], stats["known_decks"], stats["sightings"]) == (0, 1, 1)
    assert stats["seed_discovery"]["dry_logs"] == 0
    with BattleStore(tmp_path / "battles.sqlite3", readonly=True) as store:
        assert store.deck_count == 2

def test_rejects_malformed_and_out_of_population_rows(cli, api, tmp_path):
    install, _ = api
    reverse = battle("#AAA")
    reverse["team"][0]["tag"] = "#BBB"
    install({
        "#AAA": Response(payload=[
            battle(None), battle("#BBB", stamp="bad"), battle("#CCC", arena="Other"),
            battle("#BBB"), battle("#BBB", stamp="20261215T010000.000Z"),
        ]),
        "#BBB": Response(payload=[reverse]),
        "#CCC": Response(payload=[]),
    })
    path = tmp_path / "decks"
    code, stats = cli(path, "--arena", "Selected", "--target", "3")
    assert code == 0
    assert stats["new_decks"] == 3
    assert stats["rejection_reasons"] == {"malformed_battle": 2, "arena": 1}
    assert {row["id"] for row in crawl_rows(path)} == {
        f"#BBB_{STAMP}", f"#AAA_{STAMP}", "#BBB_20261215T010000.000Z"
    }

@pytest.mark.parametrize("response,max_time,expected,code,outcome,requests", [
    (Response(payload=[]), None, "exhausted", 1, "empty_log", 1),
    (Response(payload=ValueError("private-token")), None, "api_failure", 2, "malformed_response", 1),
    (Response(payload={}), None, "api_failure", 2, "malformed_response", 1),
    (Response(status=403), None, "api_failure", 2, "authentication_failed", 1),
    (Response(status=404), None, "api_failure", 2, "bad_tag", 1),
    (Response(status=429, headers={"Retry-After": "30"}), "2", "timeout", 3, None, 1),
    (Response(status=503, headers={"Retry-After": "30"}), "2", "timeout", 3, None, 1),
    (Response(payload=[]), "0", "timeout", 3, None, 0),
])
def test_failure_preserves_existing(cli, api, tmp_path, monkeypatch, response, max_time,
                                    expected, code, outcome, requests):
    install, calls = api
    install({"#AAA": response})
    path = tmp_path / "decks.gz"
    dataset.save_dataset([collection.extract_deck(battle("#OLD"))], path)
    original = path.read_bytes()
    options = ["--max-time", max_time] if max_time is not None else []
    if max_time == "2":
        now = [100.0]
        monkeypatch.setattr(collection.time, "monotonic", lambda: now[0])

        class ControlledClient(collection.BattleLogClient):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.stopped.wait = self.advance

            def advance(self, delay):
                assert delay == 2
                now[0] += delay

        monkeypatch.setattr(collection, "BattleLogClient", ControlledClient)
    exit_code, stats = cli(path, "--target", "2", "--workers", "1", *options)
    assert exit_code == code
    assert stats["status"] == expected
    assert stats["accepted"] == stats["retries"] == 0
    assert stats["requests"] == len(calls) == requests
    if outcome is not None:
        assert stats["player_outcomes"] == {outcome: 1}
        with BattleStore(tmp_path / "battles.sqlite3", readonly=True) as store:
            fetched, problem = store._db.execute(
                "SELECT last_fetched_at, fetch_problem FROM players WHERE tag = '#AAA'"
            ).fetchone()
        if outcome == "empty_log":
            assert fetched is not None and problem is None
        else:
            assert fetched is None and problem == ("invalid" if outcome == "bad_tag" else "failed")
    if response.status_code in (429, 503):
        key = "throttled" if response.status_code == 429 else "server_error"
        assert stats["api_errors"] == {key: 1}
        assert 0 < calls[0][1] <= float(max_time)
    assert path.read_bytes() == original


def test_partial_crawl_is_closed_and_reused_name_gets_a_suffix(cli, api, tmp_path):
    install, calls = api
    install({"#AAA": Response(payload=[battle("#BBB")]), "#BBB": Response(payload=[])})
    path = tmp_path / "decks.gz"
    code, stats = cli(path, "--target", "3")
    assert code == 1
    assert stats["status"] == "exhausted"
    assert stats["new_decks"] == 1
    original = crawl_rows(path)
    code, stats = cli(path, "--target", "1")
    assert code == 1
    assert stats["crawl"] == f"{path.name}-2"
    assert crawl_rows(path) == original


def test_simultaneous_completions_stop_at_target(cli, api, tmp_path):
    install, calls = api
    simultaneous = threading.Barrier(2)

    def finish(tag):
        simultaneous.wait(timeout=5)
        return Response(payload=[battle(tag), battle(tag, stamp="20261215T010000.000Z")])

    install({
        "#AAA": Response(payload=[battle("#BBB"), battle("#CCC")]),
        "#BBB": lambda: finish("#DDD"),
        "#CCC": lambda: finish("#EEE"),
    })
    path = tmp_path / "decks.gz"
    code, stats = cli(path, "--target", "3", "--workers", "2")
    assert code == 0
    assert stats["accepted"] == len(crawl_rows(path)) == 3
    assert stats["requests"] == 3
    assert Counter(tag for tag, _, _ in calls) == {"#AAA": 1, "#BBB": 1, "#CCC": 1}
    assert stats["players_discovered"] == (stats["players_fetched"] + stats["players_failed"]
                                           + stats["players_queued"] + stats["players_pending"])


def test_late_response_cannot_publish(cli, api, tmp_path, monkeypatch):
    install, calls = api
    now = [100.0]
    monkeypatch.setattr(collection.time, "monotonic", lambda: now[0])

    def late():
        now[0] += 3
        return Response(payload=[battle("#BBB")])

    install({"#AAA": late})
    path = tmp_path / "decks.gz"
    code, stats = cli(path, "--target", "1", "--workers", "1", "--max-time", "2")
    assert code == 3
    assert stats["accepted"] == stats["players_fetched"] == 0
    assert stats["players_pending"] == 1
    assert calls[0][1] == 2
    assert not path.exists()


LADDER_BOARD = "/locations/global/rankings/players"
RANKED_BOARD = "/locations/global/pathoflegend/players"


def rankings(*tags):
    return Response(payload={"items": [{"tag": tag} for tag in tags]})


def test_leaderboard_crawl_reads_only_listed_players(cli, api, tmp_path):
    install, calls = api
    country = "/locations/57000001/pathoflegend/players"
    install({
        "/locations": Response(payload={"items": [
            {"id": 57000001, "isCountry": True}, {"id": 57000000, "isCountry": False},
        ]}),
        RANKED_BOARD: rankings("#ONE", "#TWO"),
        country: rankings("#TWO", "#THREE"),
        "#ONE": Response(payload=[battle("#OPP1"), battle("#TWO", stamp="20261215T010000.000Z")]),
        "#TWO": Response(payload=[battle("#OPP2")]),
        "#THREE": Response(status=404),
    })
    path = tmp_path / "top.gz"
    code, stats = cli(path, "--leaderboard", "countries", "--workers", "1", automatic=True)
    assert code == collection.EXIT_CODES["exhausted"]
    assert stats["status"] == "exhausted"
    assert stats["accepted"] == 3
    assert stats["seed_discovery"]["mode"] == "leaderboard"
    assert stats["seed_discovery"]["leaderboard_players"] == 3
    # Opponents, #OPP1, #OPP2 and #TWO's second appearance, are never queued.
    logs = [tag for tag, _, _ in calls if tag.startswith("#")]
    assert sorted(logs) == ["#ONE", "#THREE", "#TWO"]
    rows = crawl_rows(path)
    assert {row["player"]["tag"] for row in rows} == {"#OPP1", "#OPP2", "#TWO"}


def test_cold_start_uses_leaderboard_and_reuses_probe_logs(cli, api, tmp_path, monkeypatch):
    install, calls = api
    monkeypatch.setattr(collection, "utc_now", lambda: "2026-12-15T12:00:00.000Z")
    install({
        LADDER_BOARD: rankings("#ONE", "#TWO", "#THREE", "#ONE"),
        "#ONE": Response(payload=[battle("#TWO", owner="#ONE"), battle("#WRONG", arena="Other", owner="#ONE")]),
        "#TWO": Response(payload=[battle("#THREE", owner="#TWO")]),
        "#THREE": Response(payload=[battle("#FOUR", owner="#THREE")]),
        "#FOUR": Response(payload=[battle("#FIVE", stamp="20261215T010000.000Z", owner="#FOUR")]),
    })
    path = tmp_path / "cold.gz"
    code, stats = cli(path, "--mode", "ladder", "--arena", "Selected",
                      "--target", "4", "--workers", "1", automatic=True)
    assert code == 0
    assert stats["seed_discovery"]["starting_tags"] == ["#ONE"]
    assert stats["selection_rejections"] == {"arena": 1}
    assert [tag for tag, _, _ in calls] == [LADDER_BOARD, "#ONE", "#TWO", "#THREE", "#FOUR"]
    rows = crawl_rows(path)
    assert {row["player"]["tag"] for row in rows} == {"#TWO", "#THREE", "#FOUR", "#FIVE"}
    assert {row["arena"]["name"] for row in rows} == {"Selected"}

    # A newly discovered, recent opponent steers a different selection on the next run.
    calls.clear()
    install({"#FIVE": Response(payload=[battle("#SIX")])})
    code, stats = cli(tmp_path / "warm.gz", "--arena", "Selected", "--target", "1",
                      automatic=True)
    assert code == 0
    assert stats["seed_discovery"]["probes"] == []
    assert [tag for tag, _, _ in calls] == ["#FIVE"]


def test_arena_crawl_exhausts_after_stale_fallback_hints(cli, api, tmp_path, monkeypatch):
    install, calls = api
    monkeypatch.setattr(collection, "utc_now", lambda: "2026-12-15T12:00:00.000Z")
    seeds.HINTS_PATH.write_text(json.dumps({"Selected": ["stale", "#MOVE"]}), encoding="utf-8")
    install({
        "#STALE": Response(payload=[]),
        "#MOVE": Response(payload=[battle("#BRIDGE", arena="Other")]),
        LADDER_BOARD: Response(status=404),
        "#BRIDGE": Response(payload=[battle("#FOUND")]),
    })
    code, stats = cli(tmp_path / "arena.gz", "--mode", "ladder", "--arena", "Selected",
                      "--target", "1", "--workers", "1", automatic=True)
    assert code == 1
    assert [tag for tag, _, _ in calls] == ["#STALE", "#MOVE", LADDER_BOARD]
    assert stats["selection_rejections"] == {"arena": 1}
    assert stats["seed_discovery"]["probes"][1]["owner_coverage"]["arenas"] == {"Other": 1}
    assert json.loads(seeds.POOL_PATH.read_text())["players"]["#STALE"]["outcome"] == "empty_log"


def test_dry_frontier_reseeds_before_exhausting_it(api, tmp_path, monkeypatch):
    install, calls = api
    monkeypatch.setattr(collection, "STARTUP_REQUESTS", 1)
    monkeypatch.setattr(collection, "RESEED_INTERVAL", 2)
    seeds.HINTS_PATH.write_text(json.dumps({"Selected": ["#START", "#RECOVER"]}), encoding="utf-8")
    install({
        "#START": Response(payload=[battle(f"#DRY{i}", arena="Other") for i in range(5)]),
        "#DRY0": Response(payload=[]),
        "#DRY1": Response(payload=[]),
        "#RECOVER": Response(payload=[battle("#GOOD")]),
    })
    rows, stats, _ = collection.crawl(None, 1, arena="Selected", max_workers=1)
    assert [row["player"]["tag"] for row in rows] == ["#GOOD"]
    assert [tag for tag, _, _ in calls] == ["#START", "#DRY0", "#DRY1", "#RECOVER"]
    assert [probe["stage"] for probe in stats["seed_discovery"]["probes"]] == ["startup", "reseed"]


def test_automatic_exhaustion_respects_request_budget(cli, api, tmp_path):
    install, calls = api
    candidates = [f"#P{i}" for i in range(40)]
    seeds.HINTS_PATH.write_text(json.dumps({"Selected": candidates}), encoding="utf-8")
    install({**dict.fromkeys(candidates, Response(payload=[])),
             LADDER_BOARD: rankings(), RANKED_BOARD: rankings()})
    path = tmp_path / "exhausted.gz"
    code, stats = cli(path, "--arena", "Selected", "--target", "1", automatic=True)
    assert code == 1
    discovery = stats["seed_discovery"]
    assert discovery["exhaustion_reason"] == "discovery_request_limit"
    assert discovery["discovery_requests"] == stats["requests"] == len(calls) == 24
    assert sum(probe["stage"] == "startup" for probe in discovery["probes"]) <= 12
    assert len({tag for tag, _, _ in calls}) == len(calls)
    assert discovery["untried_candidates"] > 0
    assert not path.exists()


def test_automatic_dry_limit_stops_a_live_but_irrelevant_branch(api, monkeypatch):
    install, calls = api
    monkeypatch.setattr(collection, "DRY_LIMIT", 4)
    start = "#START"
    seeds.HINTS_PATH.write_text(json.dumps({"Selected": [start]}), encoding="utf-8")
    install({
        start: Response(payload=[battle("#P0", arena="Other")]),
        **{f"#P{i}": Response(payload=[battle(f"#P{i + 1}", arena="Other")]) for i in range(4)},
    })
    selection = population.Population(modes=("casual",), arenas=("Selected",))
    rows, stats, _ = collection.crawl(None, 1, selection=selection, max_workers=1)
    assert not rows
    assert stats["seed_discovery"]["exhaustion_reason"] == "dry_log_limit"
    assert stats["players_queued"] == 1
    assert [tag for tag, _, _ in calls] == [start, "#P0", "#P1", "#P2", "#P3"]


def test_excluded_tags_are_never_fetched(cli, api, tmp_path, monkeypatch):
    install, calls = api
    monkeypatch.setattr(collection, "EXCLUDED_TAGS", frozenset({"#MINE"}))
    install({
        "#AAA": Response(payload=[battle("#MINE"), battle("#BBB")]),
        "#MINE": Response(payload=[battle("#CCC")]),
        "#BBB": Response(payload=[]),
    })
    code, stats = cli(tmp_path / "excluded.gz", "--seed", "#MINE", "--seed", "#AAA",
                      "--target", "3", "--workers", "1")
    assert [tag for tag, _, _ in calls] == ["#AAA", "#BBB"]
    assert stats["players_discovered"] == 2


def test_manual_seeds_preserve_order_and_disable_fallbacks(cli, api, tmp_path):
    install, calls = api
    install({"#AAA": Response(payload=[]), "#SECOND": Response(payload=[])})
    code, stats = cli(tmp_path / "manual.gz", "--seed", "second", "--seed", "#AAA",
                      "--target", "1", "--workers", "1")
    assert code == 1
    assert [tag for tag, _, _ in calls] == ["#AAA", "#SECOND"]
    report = stats["seed_discovery"]
    assert report["starting_tags"] == ["#AAA", "#SECOND"]
    assert set(report["manual_start_yield"]) == {"#AAA", "#SECOND"}
    assert report["probes"] == report["leaderboards"] == []


@pytest.mark.parametrize("response,code,outcome,credentials", [
    (Response(payload=[battle("#BBB")]), 0, "fetched", "accepted"),
    (Response(status=403), 2, "authentication_failed", "rejected"),
    (Response(status=503), 2, "server_error", "unverified"),
])
def test_diagnose_reports_credentials_and_suitability_without_dataset(
    cli, api, tmp_path, response, code, outcome, credentials
):
    install, calls = api
    board = response if code else rankings()
    seeds.HINTS_PATH.write_text(json.dumps({"Selected": ["#START"]}), encoding="utf-8")
    install({"#START": response, LADDER_BOARD: board, RANKED_BOARD: board})
    exit_code, stats = cli(None, "--arena", "Selected", automatic=True)
    assert exit_code == code
    assert stats["credentials"] == credentials
    assert stats["catalogue"]["status"] == "unavailable"
    probe, = stats["seed_discovery"]["probes"]
    assert (probe["outcome"], probe["eligible"]) == (outcome, int(code == 0))
    assert stats["accepted"] == 0
    assert not (tmp_path / "battles.sqlite3").exists()
    if code == 0:
        assert stats["status"] == "ready"
    if credentials == "rejected":
        assert len(calls) == 1
    if code:
        assert not seeds.POOL_PATH.exists()


def test_seed_pool_bounds_entries_and_retries_old_candidates(monkeypatch):
    monkeypatch.setattr(seeds, "POOL_LIMIT", 4)
    selection = population.Population(arenas=("Selected",))
    now = "2026-12-01T00:00:00.000Z"
    initial = seeds.SeedPool(selection, now)
    initial.record("#OLD", "empty_log", {}, 0, 0, None)
    for i in range(10):
        initial.record(f"#P{i}", "empty_log", {}, 0, 0, None)
    initial.save()
    stored = json.loads(seeds.POOL_PATH.read_text())
    assert len(stored["players"]) == 4
    early = seeds.SeedPool(selection, "2026-12-02T00:00:00.000Z")
    # Before the retry interval, exploring ranks candidates as usual.
    assert early.choose(set(), explore=True) == early.choose(set())
    later = seeds.SeedPool(selection, "2026-12-15T00:00:00.000Z")
    assert later.choose(set(), explore=True) == "#OLD"


@pytest.fixture
def frontier():
    with BattleStore(":memory:") as store:
        yield collection.Frontier(CrawlState(store, store.create_crawl("test")), ())

def test_frontier_rotates_pops_across_ranked_league_lanes(frontier):
    for i in range(3):
        frontier.discover(f"#L1N{i}", relevant=True, league=1)
        frontier.discover(f"#UN{i}", relevant=True)
    frontier.discover("#L7", relevant=True, league=7)
    popped = [frontier.pop() for _ in range(7)]
    # The sparse league gets a turn before the crowded lanes are drained.
    assert popped[:3] == ["#UN0", "#L1N0", "#L7"]
    assert popped[3:] == ["#UN1", "#L1N1", "#UN2", "#L1N2"]
    assert frontier.pop() is None


def test_frontier_focus_pops_only_selected_leagues_until_they_drain(frontier):
    frontier.focus = frozenset({7})
    frontier.discover("#UN", relevant=True)
    frontier.discover("#L1", relevant=True, league=1)
    frontier.discover("#L7A", relevant=True, league=7)
    frontier.discover("#L7B", relevant=True, league=7)
    assert [frontier.pop(), frontier.pop()] == ["#L7A", "#L7B"]
    # With league 7 drained, the other lanes keep the crawl going.
    assert {frontier.pop(), frontier.pop()} == {"#UN", "#L1"}
    assert frontier.pop() is None


def test_frontier_moves_player_to_latest_league_and_refills_from_reserve(frontier):
    frontier.discover("#A", relevant=True, league=3)
    frontier.discover("#A", relevant=False, league=5)
    asked = []

    def reserve(league):
        asked.append(league)
        return ["#R1", "#R2"] if asked.count(5) == 1 and league == 5 else []

    frontier.reserve = reserve
    assert frontier.pop() == "#A"
    # Lane 3 lost its only player to lane 5 and has nothing in reserve.
    assert frontier.pop() == "#R1"
    assert asked == [3, 3, 5]
    assert frontier.pop() == "#R2"
    assert frontier.pending["#R1"] == (True, 5)


def test_seed_pool_keeps_each_league_and_reserves_its_players(monkeypatch):
    monkeypatch.setattr(seeds, "POOL_LIMIT", 2)
    monkeypatch.setattr(seeds, "LEAGUE_POOL_LIMIT", 1)
    pool = seeds.SeedPool(population.Population(), "2026-12-15T00:00:00.000Z")

    def fields(league):
        return population.BattleFields({
            "battle_type": "pathOfLegend" if league else "PvP", "league_number": league,
            "battle_time": STAMP, "player": {},
        })

    # Busy low-league and unranked players are newer than the lone league 7 player.
    pool.discover("#TOP", fields(7), "20261201T000000.000Z")
    for i in range(6):
        pool.discover(f"#LOW{i}", fields(1), f"2026121{i}T000000.000Z")
        pool.discover(f"#LAD{i}", fields(None), f"2026121{i}T000000.000Z")
    pool.save()
    stored = json.loads(seeds.POOL_PATH.read_text())["players"]
    assert "#TOP" in stored and stored["#TOP"]["league"] == 7
    assert len(stored) <= 4
    reloaded = seeds.SeedPool(population.Population(), "2026-12-15T00:00:00.000Z")
    assert reloaded.leagues() == {1, 7}
    assert reloaded.reserve(7) == ["#TOP"]
    assert reloaded.reserve(7) == []


def test_shared_backoff_and_retry_counts(monkeypatch):
    now = [100.0]
    monkeypatch.setattr(collection.time, "monotonic", lambda: now[0])
    client = collection.BattleLogClient(deadline=130, headers={})
    attempts = []

    def advance(delay):
        now[0] += delay

    monkeypatch.setattr(client.stopped, "wait", advance)

    class Session:
        def get(self, url, *, headers, timeout):
            tag = url.split("%23")[1].split("/")[0]
            attempts.append((tag, now[0], timeout))
            if len(attempts) == 1:
                return Response(429, headers={"Retry-After": "4"})
            if len(attempts) == 2:
                return Response(503, headers={"Retry-After": "2"})
            if len(attempts) == 3:
                return Response(429, headers={"Retry-After": "8"})
            return Response(payload=[])

    session = Session()
    first = client.fetch("#AAA", session)
    second = client.fetch("#BBB", session)
    assert first == ("throttled", None)
    assert second == ("empty_log", [])
    assert attempts == [("AAA", 100, 15), ("AAA", 104, 15), ("AAA", 107, 15),
                        ("BBB", 115, 15)]
    assert client.requests == 4
    assert client.retries == 2
    assert client.errors == {"throttled": 2, "server_error": 1}


def test_atomic_write_preserves_previous_file(tmp_path):
    path = tmp_path / "decks.gz"
    row = collection.extract_deck(battle("#BBB"))
    dataset.save_dataset([row], path)
    original = path.read_bytes()

    def interrupted():
        yield row
        raise OSError("simulated write failure")

    with pytest.raises(OSError):
        dataset.save_dataset(interrupted(), path)
    with pytest.raises(FileExistsError):
        dataset.save_dataset([], path, replace=False)
    assert path.read_bytes() == original
    assert list(tmp_path.iterdir()) == [path]


def test_catalogue_and_source_replay(cli, api, isolated_catalogue, monkeypatch, tmp_path, experiment):
    install, _ = api
    vocabulary_file = Path(collection.__file__).resolve().parents[2] / "cards.json"
    original_cards = vocabulary_file.read_bytes()
    original_indices = token_to_idx.copy()
    legacy = tmp_path / "legacy.json.gz"
    dataset.save_dataset([collection.extract_deck(battle("#OLD"))], legacy)
    original_legacy = legacy.read_bytes()
    path = tmp_path / "new.json.gz"
    day_one, day_two, day_three = (
        "2026-12-13T00:00:00.000Z", "2026-12-14T00:00:00.000Z", "2026-12-15T00:00:00.000Z",
    )
    now = [day_one]
    monkeypatch.setattr(catalogue, "utc_now", lambda: now[0])
    monkeypatch.setattr(collection, "utc_now", lambda: now[0])

    names = sorted(evolvable_cards.difference(CARDS))[:2] + CARDS[2:]
    cards = [{"id": i, "name": name, "maxEvolutionLevel": 2 if i == 2 else 1}
             for i, name in enumerate(names, 1)]
    source_v1 = {"items": cards + [{"id": 9, "name": "Removed"}],
                 "supportItems": [{"id": 10, "name": TOWER}]}
    payload = [source_v1]

    def fetch(url, *, headers, timeout):
        assert url.endswith("/cards") and timeout > 0
        return Response(payload=payload[0])

    monkeypatch.setattr(catalogue.requests, "get", fetch)
    first, first_report = catalogue.refresh_catalogue({})
    assert first_report["status"] == "fresh"
    directory = isolated_catalogue / "snapshots"
    first_path = directory / f"{first['snapshot_id']}.json"
    first_bytes = first_path.read_bytes()
    vocab_path = isolated_catalogue / "vocabularies" / f"{vocab_hash}.json"
    assert json.loads(vocab_path.read_bytes())["tokens"] == full_vocab

    now[0] = day_two
    repeated, _ = catalogue.refresh_catalogue({})
    assert repeated == first
    source_v2 = deepcopy(source_v1)
    source_v2["items"][0]["name"] = "Renamed"
    source_v2["items"].pop()
    source_v2["items"].append({"id": 11, "name": "New Catalogue Card"})
    payload[0] = source_v2

    def source_battle(tag):
        row = battle(tag)
        row.update(arena={"id": 42, "name": "Selected"}, gameMode={"id": 20, "name": "Ladder"})
        row["team"][0]["crowns"] = 1
        row["opponent"][0].update(
            cards=[{"id": card["id"], "name": card["name"], "level": 12,
                    "evolutionLevel": level}
                   for card, level in zip(cards, [1, 2, 0, 0, 0, 0, 0, 0])],
            supportCards=[{"id": 10, "name": TOWER, "level": 14}],
            startingTrophies=6000, trophyChange=30, leagueNumber=2, crowns=2,
            name=f"Name{tag}", clan={"tag": "#CLAN", "name": "Clan", "badgeId": 1},
        )
        return row

    unknown, missing, malformed = (source_battle(tag) for tag in ("#CCC", "#DDD", "#EEE"))
    unknown["opponent"][0]["cards"][2].update(
        id=99, name="New Battle Card", variant={"skin": "test"}, maxLevel=16
    )
    unknown["opponent"][0]["supportCards"][0].update(id=100, name="New Tower")
    del missing["opponent"][0]["supportCards"]
    malformed["opponent"][0]["cards"].pop()
    install({"#AAA": Response(payload=[malformed, source_battle("#BBB"), unknown, missing])})

    code, stats = cli(path, "--target", "3", "--workers", "1")
    assert code == 0
    assert stats["new_decks"] == 3
    assert stats["rejection_reasons"] == {"malformed_cards": 1}
    report = stats["catalogue"]
    assert report["status"] == "fresh"
    assert report["changes"]["cards"] == {
        "added": ["11"], "missing": ["9"],
        "renamed": {"1": {"from": names[0], "to": "Renamed"}}, "changed": ["1"],
    }
    second_path = directory / f'{report["snapshot_id"]}.json'
    second_bytes = second_path.read_bytes()
    second = json.loads(second_bytes)
    assert second["first_seen"]["cards"]["1"] == day_one
    assert second["first_seen"]["cards"]["11"] == day_two

    rows = crawl_rows(path)
    assert [row["player"]["tag"] for row in rows] == ["#BBB", "#CCC", "#DDD"]
    good = rows[0]
    assert good["battle_time"] == "2026-12-15T00:00:00.000Z"
    assert good["collected_at"] == day_two
    assert good["log"] == {"size": 4, "oldest": "2026-12-15T00:00:00.000Z",
                           "newest": "2026-12-15T00:00:00.000Z", "side": "opponent"}
    assert all(row["log"] == good["log"] for row in rows)
    assert good["opponent"]["tag"] == "#AAA"
    assert good["player"]["startingTrophies"] == 6000
    assert good["opponent"]["startingTrophies"] is None
    assert good["player"]["leagueNumber"] == 2
    assert good["player"]["name"] == "Name#BBB"
    assert good["player"]["clan"] == {"tag": "#CLAN", "name": "Clan"}
    assert good["opponent"]["name"] is None and good["opponent"]["clan"] is None
    assert good["result"] == "win"
    assert good["battle_type"] == "PvP"
    assert good["deck_selection"] == "collection"
    assert good["arena"] == {"id": 42, "name": "Selected"}
    assert good["game_mode"] == {"id": 20, "name": "Ladder"}
    assert [card["evolutionLevel"] for card in good["cards"][:3]] == [1, 2, 0]
    assert good["cards"][0]["level"] == 12
    assert good["support_cards"][0]["level"] == 14
    assert rows[1]["cards"][2]["variant"] == {"skin": "test"}
    assert rows[1]["cards"][2]["maxLevel"] == 16
    assert rows[1]["support_cards"][0]["id"] == 100
    assert rows[2]["support_cards"] is None
    code, output = experiment("export", "--store", tmp_path / "battles.sqlite3",
                              "--crawl", path.name, "--catalogue", report["snapshot_id"], "--out", path)
    assert code == 0, output.err
    projected, projected_meta = dataset.load_dataset(path, with_meta=True)
    assert projected[0]["cards"][:2] == ["Evo Renamed", f"Evo[2] {names[1]}"]
    current = catalogue_mapping(second, "levels")
    assert projected_meta["vocab_hash"] == current["vocab_hash"] != vocab_hash
    assert {"New Catalogue Card", f"Evo[2] {names[1]}"} <= set(projected_meta["mapping"]["tokens"])
    assert projected_meta["projection_exclusions"] == {
        "unsupported_variant": 1, "missing_support": 1,
    }

    now[0] = day_three
    payload[0] = {"items": source_v2["items"]}
    fallback, invalid = catalogue.refresh_catalogue({})
    assert (fallback, invalid["status"], invalid["error"]) == (second, "stale", "invalid_response")
    payload[0] = {"items": source_v2["items"][:1], "supportItems": source_v2["supportItems"]}
    fallback, truncated = catalogue.refresh_catalogue({})
    assert (fallback, truncated["status"], truncated["error"]) == (second, "stale", "invalid_response")

    def offline(*args, **kwargs):
        raise requests.ConnectionError

    monkeypatch.setattr(catalogue.requests, "get", offline)
    install({"#AAA": Response(payload=[source_battle("#FFF")])})
    code, offline_stats = cli(tmp_path / "offline.json.gz", "--target", "1")
    assert code == 0
    assert offline_stats["new_decks"] == 1
    assert offline_stats["catalogue"] == {
        "status": "stale", "snapshot_id": report["snapshot_id"], "checked_at": day_two,
        "error": "request_failed",
    }
    assert list(sorted(directory.glob("*.json"))) == sorted((first_path, second_path))
    assert first_path.read_bytes() == first_bytes
    assert second_path.read_bytes() == second_bytes
    assert original_legacy == legacy.read_bytes()
    assert original_cards == vocabulary_file.read_bytes()
    assert original_indices == token_to_idx


@pytest.fixture
def experiment(monkeypatch, capsys):
    from clash_predictor.cli import main

    def run(*args):
        monkeypatch.setattr(sys, "argv", ["exp.py", *map(str, args)])
        code = main()
        return code, capsys.readouterr()

    return run


def test_collect_and_export_select_the_same_battle_populations(
    cli, api, experiment, monkeypatch, tmp_path,
):
    clock = []

    def now():
        clock.append("read")
        return "2026-12-15T12:00:00.000Z"

    monkeypatch.setattr(population, "utc_now", now)

    def fight(tag, stamp, trophies, *, ranked=False, arena="Selected", league=None):
        row = battle(tag, stamp, arena)
        if ranked:
            row.update(type="pathOfLegend", gameMode={"name": "Ranked1v1_NewArena"}, leagueNumber=2)
        row["opponent"][0].update(startingTrophies=trophies, leagueNumber=league)
        row["team"][0].update(startingTrophies=6000, leagueNumber=2)
        return row

    start = "20261214T120000.000Z"
    end = "20261215T000000.000Z"
    upper = "20261215T120000.000Z"
    ladder = fight("#LOWER", start, 6000)
    ranked = fight("#UPPER", end, 6500, ranked=True, league=2)
    via = fight("#VIA", "20261215T000000.001Z", 6250, ranked=True, league=3)
    rows = [
        fight("#PATH", STAMP, 6000, arena="Other"),
        ladder,
        fight("#OLD", "20261214T115959.999Z", 6000),
        ranked,
        fight("#NOLEAGUE", end, 6300, ranked=True),
        fight("#NOTROPHIES", end, None, ranked=True, league=2),
        fight("#LOWTROPHIES", end, 5999),
        fight("#WRONGLEAGUE", end, 6300, ranked=True, league=4),
        fight("#ATNOW", upper, 6000),
        fight("#FUTURE", "20261215T120000.001Z", 6000),
        {**fight("#CASUAL", end, 6300), "type": "casual1v1"},
    ]
    logs = {"#AAA": Response(payload=rows), "#PATH": Response(payload=[via])}
    logs.update({row["opponent"][0]["tag"]: Response(payload=[])
                 for row in [*rows[1:], via]})
    install, calls = api
    install(logs)

    broad = tmp_path / "broad.gz"
    code, stats = cli(broad, "--target", str(len(rows) + 1), "--workers", "1")
    assert code == 0
    assert stats["population_coverage"]["ranked_battle_leagues"] == {"2": 5}
    assert stats["population_coverage"]["missing_fields"] == {"trophies": 1, "ranked_league": 1}
    assert clock == []
    source = ("--store", tmp_path / "battles.sqlite3", "--crawl", broad.name)

    filters = [
        "--mode", "PvP", "--mode", "Ladder", "--mode", "pathOfLegend",
        "--arena", "Selected", "--arena", "Never Seen",
        "--trophies", "6000:6500", "--trophies", "6250:7000",
        "--battle-from", "2026-12-14", "--max-battle-age", "1",
    ]
    cases = [
        ([], [ladder, ranked, rows[4], rows[7], rows[8], via],
         {"arena": 1, "battle_time": 2, "missing_trophies": 1, "trophies": 1, "mode": 1}),
        # #NOLEAGUE has no owner league, so its battle's league 2 decides.
        (["--league", "2", "--league", "3", "--battle-to", "2026-12-15T00:00:00Z"],
         [ranked, rows[4]],
         {"arena": 1, "ranked_league": 5,
          "missing_trophies": 1, "trophies": 1, "mode": 1, "battle_time": 1}),
    ]
    monkeypatch.setattr(collection, "REFETCH_AFTER", collection.timedelta(0))
    for i, (extra, expected, rejected) in enumerate(cases):
        calls.clear()
        requested = [*filters, *extra]
        live, replay = (tmp_path / f"{name}-{i}.gz" for name in ("live", "replay"))
        # Exhaust the fixture to compare every exclusion against the offline pass.
        code, stats = cli(live, "--target", "100", "--workers", "1", *requested)
        assert code == 1
        crawled = [tag for tag, _, _ in calls]
        # League lanes take turns, so a Ranked opponent can come before #PATH.
        assert crawled[0] == "#AAA"
        assert "#PATH" in crawled
        assert stats["new_decks"] == 0
        assert stats["known_decks"] == len(expected)
        assert stats["selection_rejections"] == rejected
        assert stats["population_filters"]["modes"] == ["ladder", "ranked"]
        assert stats["population_filters"]["resolved_battle_from"] == "2026-12-14T12:00:00Z"
        assert stats["population_coverage"]["arenas"] == {"Selected": len(expected)}
        live_rows = crawl_rows(live)
        assert [row["id"] for row in live_rows] == [collection.extract_deck(row)["id"] for row in expected]
        code, output = experiment("export", *source, "--out", replay, *requested)
        assert code == 0, output.err
        replay_rows, replay_meta = dataset.load_dataset(replay, with_meta=True)
        assert [row["id"] for row in replay_rows] == [row["id"] for row in live_rows]
        assert replay_meta["source_count"] == len(replay_rows) + sum(rejected.values())
        assert replay_meta["selection_rejections"] == rejected
        for key in ("population_filters", "population_coverage"):
            assert population.printable(replay_meta[key]) == stats[key]
        assert len(clock) == 2 * (i + 1)

    code, output = experiment("export", *source, "--out", tmp_path / "date.gz",
                              "--battle-from", "2026-12-15", "--battle-to", "2026-12-15")
    assert code == 0, output.err
    _, report = dataset.load_dataset(tmp_path / "date.gz", with_meta=True)
    assert report["population_filters"]["resolved_battle_to"] == "2026-12-15T23:59:59.999999Z"
    assert report["population_coverage"]["battle_from"] == "2026-12-15T00:00:00Z"
    assert report["population_coverage"]["battle_to"] == "2026-12-15T12:00:00.001000Z"


@pytest.mark.parametrize("filters,error", [
    (["--mode", "ladder", "--league", "2"], "ranked"),
    (["--battle-to", "2000-01-01", "--max-battle-age", "1"], "do not overlap"),
])
def test_collect_rejects_incompatible_population_filters_before_api(
    cli, api, monkeypatch, tmp_path, filters, error,
):
    monkeypatch.setattr(population, "utc_now", lambda: "2026-12-15T12:00:00Z")
    install, calls = api
    install({})
    path = tmp_path / "invalid.gz"
    code, stats = cli(path, *filters)
    assert code == 2
    assert stats["status"] == "invalid_filters"
    assert error in stats["error"]
    assert not calls
    assert not path.exists()


def test_export_reconciles_rows_and_loads_in_training_and_retrieval(
    tmp_path, experiment, monkeypatch,
):
    from clash_predictor.experiments import training

    stamp = "2026-12-15T00:00:00.000Z"
    names = ["Knight", *CARDS[1:]]
    observations = []
    for i in range(18):
        tag = f"#P{i % 9}"
        row = battle(tag)
        player = row["opponent"][0]
        player["cards"] = [{"name": name} for name in (names if i % 2 == 0 else names[::-1])]
        if i % 3 == 2:
            player["supportCards"] = [{"name": "Cannoneer"}]
        observations.append(build_observation(row, f"{tag}_{i}", tag, "#AAA", stamp, stamp))

    wrong_card, wrong_tower, repeated_base, many_towers, unfamiliar = (
        deepcopy(observations[0]) for _ in range(5)
    )
    wrong_card["cards"][0]["name"] = TOWER
    wrong_tower["support_cards"][0]["name"] = "Knight"
    repeated_base["cards"][1].update(name="Knight", evolutionLevel=1)
    many_towers["support_cards"].append({"name": "Cannoneer"})
    unfamiliar["cards"][0]["heroLevel"] = 1
    for i, rejected in enumerate((wrong_card, wrong_tower, repeated_base, many_towers, unfamiliar)):
        rejected["id"] = f"#REJECTED_{i}"
        observations.append(rejected)

    source = tmp_path / "projection.sqlite3"
    with BattleStore(source) as store:
        store.add_batch(store.create_crawl("projection"), observations)
    first, second, collapsed = (tmp_path / f"{name}.gz" for name in ("first", "second", "collapsed"))
    for out, extra in ((first, []), (second, []), (collapsed, ["--dedupe"])):
        code, output = experiment("export", "--store", source, "--out", out,
                                  "--variants", "strict", *extra)
        assert code == 0, output.err
        _, report = dataset.load_dataset(out, with_meta=True)
        assert report["projection_exclusions"] == {
            "invalid_role": 2, "invalid_deck": 1, "invalid_support": 1, "unsupported_variant": 1,
        }
        assert report["source_count"] == (
            sum(report["projection_exclusions"].values()) + report["deck_count"] + report["collapsed"]
        )

    rows, meta = dataset.load_dataset(first, with_meta=True)
    assert (rows, meta) == dataset.load_dataset(second, with_meta=True)
    assert len(rows) == 18
    assert meta["mapping"]["tokens"] == full_vocab
    assert meta["vocab_hash"] == vocab_hash
    assert [row["id"] for row in dataset.load_dataset(collapsed)] == [rows[0]["id"], rows[2]["id"]]
    assert experiment("export", "--store", source, "--out", first)[0] == 1
    assert dataset.load_dataset(first, with_meta=True) == (rows, meta)

    monkeypatch.setattr(training, "RESULTS_LOG", tmp_path / "results.jsonl")
    assert experiment("run", "--dataset", first, "--backend", "torch", "--hidden", "8",
                      "--batch", "16", "--max-iter", "2")[0] is None
    assert training.read_results()[0]["n_decks"] == 18
    code, output = experiment("predict", "--dataset", first, "--tower", TOWER, "--seen", *names[:7])
    assert code is None
    assert output.out.splitlines() == ["retrieval", f"100.00%  {names[-1]}"]


def test_export_recovers_an_unresolved_card_with_a_new_catalogue_and_vocab(
    tmp_path, experiment, monkeypatch,
):
    stamp = "2026-12-15T00:00:00.000Z"
    payload = {"items": [{"id": i, "name": name} for i, name in enumerate(CARDS, 1)],
               "supportItems": [{"id": 100, "name": TOWER}]}
    monkeypatch.setattr(catalogue, "utc_now", lambda: stamp)
    monkeypatch.setattr(catalogue.requests, "get", lambda *a, **k: Response(payload=payload))
    old, _ = catalogue.refresh_catalogue({})
    payload["items"].append({"id": 200, "name": "New Fixture Card", "maxEvolutionLevel": 1})
    new, _ = catalogue.refresh_catalogue({})

    def forbidden(*args, **kwargs):
        pytest.fail("offline export accessed the API")

    monkeypatch.setattr(catalogue.requests, "get", forbidden)
    data = battle("#BBB")
    data["opponent"][0]["cards"][0] = {"id": 200, "evolutionLevel": 1}
    row = build_observation(data, f"#BBB_{STAMP}", "#BBB", "#AAA", stamp, stamp)
    source, output = tmp_path / "projection.sqlite3", tmp_path / "catalogue.gz"
    with BattleStore(source) as store:
        store.add(store.create_crawl("projection"), row)
    old_output = tmp_path / "old.gz"
    code, stdout = experiment("export", "--store", source, "--out", old_output,
                              "--catalogue", old["snapshot_id"])
    assert code == 0, stdout.err
    assert dataset.load_dataset(old_output, with_meta=True)[1]["projection_exclusions"] == {
        "unresolved_entry": 1,
    }
    pinned_output = tmp_path / "pinned.gz"
    code, stdout = experiment("export", "--store", source, "--out", pinned_output,
                              "--catalogue", new["snapshot_id"], "--variants", "base", "--vocab", "pinned")
    assert code == 0, stdout.err
    assert dataset.load_dataset(pinned_output, with_meta=True)[1]["projection_exclusions"] == {
        "unsupported_tokens": 1,
    }
    code, stdout = experiment("export", "--store", source, "--out", output,
                              "--catalogue", new["snapshot_id"])
    assert code == 0, stdout.err
    rows, meta = dataset.load_dataset(output, with_meta=True)
    assert meta["projection_exclusions"] == {}
    assert rows[0]["cards"] == ["Evo New Fixture Card", *CARDS[1:]]
    assert {"New Fixture Card", "Evo New Fixture Card"} <= set(meta["mapping"]["tokens"])
    assert (meta["mapping"]["variant_policy"], meta["mapping"]["names"]) == ("levels", "catalogue")
    vocab = tmp_path / "custom.json"
    tokens = ["New Fixture Card", *full_vocab]
    vocab.write_text(json.dumps({**PINNED_MAPPING, "tokens": tokens,
                                 "vocab_hash": hash_tokens(tokens),
                                 "playable_tokens": ["New Fixture Card",
                                                     *PINNED_MAPPING["playable_tokens"]]}))
    output = tmp_path / "custom.gz"
    code, stdout = experiment("export", "--store", source, "--out", output,
                              "--catalogue", new["snapshot_id"], "--variants", "base",
                              "--vocab", vocab)
    assert code == 0, stdout.err
    rows, meta = dataset.load_dataset(output, with_meta=True)
    assert rows[0]["cards"] == ["New Fixture Card", *CARDS[1:]]
    assert meta["mapping"]["tokens"] == tokens
    assert meta["vocab_hash"] == hash_tokens(tokens)

def test_inspect_legacy_reports_bad_metadata_without_writing(experiment, tmp_path):
    path = tmp_path / "legacy.gz"
    row = {"id": f"#AAA_{STAMP}", "arena": "Selected", "type": "pathOfLegend",
           "cards": CARDS, "tower_troop": TOWER}
    dataset.save_dataset([row, {**row, "cards": CARDS[::-1]}, {"id": "opaque"}], path,
                         meta={"arena": "Incorrect", "deck_count": 8, "unique_count": 2})
    original = path.read_bytes()
    code, out = experiment("inspect", "--dataset", path)
    report = json.loads(out.out)
    assert code == 0 and path.read_bytes() == original and report["kind"] == "legacy"
    seen = report["observed"]
    assert seen["rows"] == 3 and seen["distinct_builds"] == seen["distinct_players"] == 1
    assert seen["distinct_ids"] == 2 and seen["duplicate_ids"] == seen["duplicate_id_rows"] == 1
    assert seen["population"]["modes"] == {"ranked": 2}
    assert seen["population"]["battle_dates_utc"] == {"2026-12-15": 2}
    assert seen["population"]["missing_fields"]["battle_time"] == 1
    assert {"ranked_league", "trophies"} <= set(seen["unavailable_fields"])
    assert report["coverage"]["catalogue_coverage"] is None
    assert len(report["issues"]) == 4
    assert {issue.split()[0] for issue in report["issues"]} == {
        "deck_count", "unique_count", "recorded", "duplicate",
    }


def test_collection_refuses_concurrent_writer(cli, api, tmp_path):
    _, calls = api
    path = tmp_path / "decks.gz"
    with crawl_lock(tmp_path / "battles.sqlite3"):
        code, stats = cli(path)
    assert code == 4 and "another collector is already crawling this store" in stats["error"]
    assert not calls and not path.exists()

def test_timeout_keeps_finished_logs_and_next_crawl_continues(cli, api, monkeypatch, tmp_path):
    install, calls = api
    clock = [100.0]
    monkeypatch.setattr(collection.time, "monotonic", lambda: clock[0])

    def late():
        clock[0] += 3
        return Response(payload=[battle("#CCC")])

    install({"#AAA": Response(payload=[battle("#BBB")]), "#BBB": late})
    path = tmp_path / "decks.gz"
    code, partial = cli(path, "--target", "2", "--workers", "1", "--max-time", "2")
    assert code == 3 and partial["new_decks"] == 1
    assert [row["id"] for row in crawl_rows(path)] == [f"#BBB_{STAMP}"]

    install({"#BBB": Response(payload=[battle("#BBB", stamp="20261215T010000.000Z"),
                                     battle("#CCC")])})
    code, successor = cli(path, "--target", "2", "--workers", "1", automatic=True)
    assert code == 0 and successor["new_decks"] == 2
    assert [tag for tag, _, _ in calls] == ["#AAA", "#BBB", "#BBB"]
    assert len(crawl_rows(path)) == 1
    assert len(crawl_rows(path.with_name(successor["crawl"]))) == 2


def test_successor_recovers_sqlite_after_process_exit(cli, api, tmp_path):
    path = tmp_path / "process-exit.gz"
    script = """
import os
import runpy
import sys
from pathlib import Path

import requests
from clash_predictor.data import catalogue, collection, seeds

test = runpy.run_path("tests/test_collection.py")
battle, Response = test["battle"], test["Response"]
path = Path(sys.argv[1])
catalogue.CATALOGUE_DIR = path.parent / "catalogue"
seeds.POOL_PATH = path.parent / "seed_pool.json"
seeds.HINTS_PATH = path.parent / "arena_seeds.json"
collection.get_api_key = lambda: "offline"

def offline(*args, **kwargs):
    raise requests.ConnectionError

class Session:
    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    def get(self, url, **kwargs):
        tag = url.split("%23")[1].split("/")[0]
        return Response(payload=[battle({"AAA": "#BBB", "BBB": "#CCC"}[tag])])

catalogue.requests.get = offline
collection.requests.Session = Session
collection.COMMIT_LOGS = 1
normal = collection.CrawlProgress.consume

def crash(self, owner, outcome, battles, **kwargs):
    result = normal(self, owner, outcome, battles, **kwargs)
    if owner == "#BBB":
        os._exit(79)
    return result

collection.CrawlProgress.consume = crash
collection.STORE_PATH = path.parent / "battles.sqlite3"
sys.argv = ["collect.py", "--name", path.name, "--target", "2", "--workers", "1", "--seed", "#AAA"]
runpy.run_path("collect.py", run_name="__main__")
"""
    process = subprocess.run([sys.executable, "-c", script, str(path)], capture_output=True,
                             text=True, timeout=30)
    assert process.returncode == 79, process.stderr
    assert not path.exists()
    with BattleStore(tmp_path / "battles.sqlite3") as store:
        store.create_crawl("ranked_20261224", settings={"selection": {}})
        store.create_crawl("test-ongoing", settings={"selection": {}, "fresh_test": {}})
    install, calls = api
    install({"#BBB": Response(payload=[battle("#DDD")])})
    code, successor = cli(path, "--target", "1", "--workers", "1", automatic=True)
    assert code == 0 and successor["accepted"] == 1 and successor["requests"] == 1
    assert [tag for tag, _, _ in calls] == ["#BBB"]
    assert [row["id"] for row in crawl_rows(path)] == [f"#BBB_{STAMP}"]
    assert [row["id"] for row in crawl_rows(path.with_name(successor["crawl"]))] == [f"#DDD_{STAMP}"]
    with BattleStore(tmp_path / "battles.sqlite3", readonly=True) as store:
        status, finished, checkpoint, new_decks = store._db.execute(
            "SELECT status, finished_at, checkpoint, new_decks FROM crawls WHERE name = ?", (path.name,),
        ).fetchone()
        assert status == "interrupted" and finished and checkpoint is None and new_decks == 1
        assert store._db.execute("SELECT count(*) FROM crawl_players").fetchone() == (0,)
        protected = store._db.execute(
            "SELECT name, finished_at FROM crawls WHERE name IN ('ranked_20261224', 'test-ongoing') ORDER BY name"
        ).fetchall()
        assert protected == [("ranked_20261224", None), ("test-ongoing", None)]


def test_interrupt_keeps_finished_logs_of_an_open_batch(cli, api, monkeypatch, tmp_path):
    install, calls = api
    monkeypatch.setattr(collection, "COMMIT_INTERVAL_S", 1000)
    install({f"#P{n}": Response(payload=[battle(f"#P{n + 1}")]) for n in range(1, 8)}
            | {"#AAA": Response(payload=[battle("#P1")])})
    normal = collection._battle_logs

    def interrupted(*args, **kwargs):
        with collection.closing(normal(*args, **kwargs)) as results:
            for result in results:
                if result[0] == "#P4":
                    raise KeyboardInterrupt
                yield result

    path = tmp_path / "decks.gz"
    with monkeypatch.context() as interrupt:
        interrupt.setattr(collection, "_battle_logs", interrupted)
        code, stopped = cli(path, "--target", "6", "--workers", "1")
    assert code == 130 and stopped["accepted"] == 4
    before = len(calls)
    code, successor = cli(path, "--target", "2", "--workers", "1", automatic=True)
    assert code == 0 and successor["accepted"] == 2
    assert calls[before][0] == "#P4"
    assert len({row["id"] for row in crawl_rows(path) + crawl_rows(path.with_name(successor["crawl"]))}) == 6
    assert stopped["requests"] == stopped["players_fetched"] == 5
    assert stopped["population_coverage"]["modes"] == {"ladder": 4}


def test_stuck_log_does_not_stop_the_crawl(cli, api, tmp_path):
    install, calls = api
    release = threading.Event()
    chain = 12  # more logs than two workers ever keep in flight

    def stuck():
        # Released only by a log that needs every earlier link to be processed.
        assert release.wait(timeout=5)
        return Response(payload=[battle("#END")])

    def last():
        release.set()
        return Response(payload=[])

    install({"#AAA": Response(payload=[battle("#STUCK"), battle("#P0")]), "#STUCK": stuck,
             "#END": Response(payload=[]), f"#P{chain}": last}
            | {f"#P{n}": Response(payload=[battle(f"#P{n + 1}")]) for n in range(chain)})
    code, stats = cli(tmp_path / "decks.gz", "--target", str(chain + 3), "--workers", "2")
    assert code == 0 and stats["accepted"] == chain + 3


def test_concurrency_grows_when_healthy_and_yields_under_pressure():
    level = collection.Concurrency(32)

    def window(outcome, latency, now):
        for _ in range(4 * level.limit):
            level.record(outcome, latency, now)

    assert level.limit == collection.STARTING_CONCURRENCY
    for _ in range(20):
        window("answered", 0.4, 0)
    assert level.limit == 32
    window("answered", 1.0, 0)
    assert level.limit == 24
    window("server_error", 0.4, 0)
    assert level.limit == 18
    # Requests in flight during a cut are throttled too, but cut the limit once.
    for _ in range(5):
        level.record("throttled", 0.1, 100)
    assert level.limit == 9
    window("answered", 0.4, 110)
    assert level.limit == 9
    window("answered", 0.4, 100 + collection.THROTTLE_HOLD_S)
    assert level.limit == 11
    assert collection.Concurrency(1).limit == 1


def test_requests_never_exceed_the_limit():
    client = collection.BattleLogClient(None, {}, 2)
    running, most, lock = 0, 0, threading.Lock()

    class Session:
        def get(self, url, *, headers, timeout):
            nonlocal running, most
            with lock:
                running += 1
                most = max(most, running)
            threading.Event().wait(0.01)
            with lock:
                running -= 1
            return Response(payload=[])

    threads = [threading.Thread(target=client.fetch, args=("#AAA", Session())) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert most == 2 and client.active == 0 and client.requests == 8


def test_each_player_is_saved_once_per_battle_from_either_log(cli, api, tmp_path):
    install, _ = api

    def fight(owner, opponent, stamp):
        side = {"cards": [{"name": c} for c in CARDS], "supportCards": [{"name": TOWER}]}
        value = battle(opponent, stamp=stamp)
        value["team"] = [{"tag": owner, "crowns": 3, **deepcopy(side)}]
        value["opponent"] = [{"tag": opponent, "crowns": 1, **deepcopy(side)}]
        return value

    later = "20261215T010000.000Z"
    # The first battle is in both logs; the second only in #BBB's.
    install({
        "#AAA": Response(payload=[fight("#AAA", "#BBB", STAMP)]),
        "#BBB": Response(payload=[fight("#BBB", "#AAA", STAMP), fight("#BBB", "#CCC", later)]),
        "#CCC": Response(payload=[fight("#CCC", "#BBB", later)]),
    })
    path = tmp_path / "decks.gz"
    code, stats = cli(path, "--target", "10", "--workers", "1")
    assert code == 1 and stats["status"] == "exhausted"
    assert stats["new_decks"] == stats["sightings"] == 4
    rows = crawl_rows(path)
    assert Counter(row["id"] for row in rows) == {
        f"#AAA_{STAMP}": 1, f"#BBB_{STAMP}": 1, f"#BBB_{later}": 1, f"#CCC_{later}": 1}
    by_id = {row["id"]: row for row in rows}
    owner = by_id[f"#AAA_{STAMP}"]
    assert owner["log"]["side"] == "owner" and owner["result"] == "win"
    assert (owner["player"]["tag"], owner["opponent"]["tag"]) == ("#AAA", "#BBB")
    assert by_id[f"#BBB_{STAMP}"]["log"]["side"] == "opponent"
    assert by_id[f"#BBB_{STAMP}"]["result"] == "loss"

    code, again = cli(tmp_path / "again", "--target", "10", "--workers", "1")
    assert code == 1 and again["new_decks"] == 0 and again["known_decks"] == 2


def test_store_size_limit_closes_crawl_at_commit(cli, api, tmp_path, monkeypatch):
    install, calls = api
    install({"#AAA": Response(payload=[battle("#BBB")]),
             "#BBB": Response(payload=[battle("#CCC")])})
    monkeypatch.setattr(BattleStore, "size_bytes", property(lambda store: 50000 + 500 * store.deck_count))
    path = tmp_path / "size"
    code, paused = cli(path, "--target", "2", "--workers", "1", "--max-store-gb", "0.0000501")
    assert code == 0 and paused["status"] == "size_limit"
    assert paused["new_decks"] == 1
    assert [tag for tag, _, _ in calls] == ["#AAA"]
    code, next_crawl = cli(path, "--target", "1", "--workers", "1", "--max-store-gb", "0.000052",
                           automatic=True)
    assert code == 0 and next_crawl["status"] == "target_reached"
    assert next_crawl["new_decks"] == 1
    assert [tag for tag, _, _ in calls] == ["#AAA", "#BBB"]
    with BattleStore(tmp_path / "battles.sqlite3", readonly=True) as store:
        assert store._db.execute("SELECT count(*) FROM crawl_players").fetchone() == (0,)
        assert store._db.execute("SELECT count(*) FROM crawls WHERE finished_at IS NOT NULL").fetchone() == (2,)


def test_unlimited_crawl_retries_api_and_revisits_empty_frontier(cli, api, tmp_path, monkeypatch):
    install, calls = api
    monkeypatch.setattr(BattleStore, "size_bytes", property(lambda store: 50000 + 500 * store.deck_count))
    monkeypatch.setattr(collection, "DRY_LIMIT", 1)
    responses = iter([Response(status=403), Response(payload=[]), Response(payload=[battle("#BBB")])])
    install({"#AAA": lambda: next(responses)})
    waits = []

    def advance(seconds):
        waits.append(seconds)
        if len(waits) == 2:
            monkeypatch.setattr(collection, "REFETCH_AFTER", collection.timedelta(0))

    monkeypatch.setattr(collection.time, "sleep", advance)
    code, stats = cli(tmp_path / "unlimited", "--workers", "1", "--max-store-gb", "0.0000501")
    assert code == 0 and stats["status"] == "size_limit" and stats["new_decks"] == 1
    assert [tag for tag, _, _ in calls] == ["#AAA", "#AAA", "#AAA"]
    assert waits == [collection.RETRY_WAIT_S] * 2


def test_unlimited_crawl_retries_unavailable_bootstrap(cli, api, tmp_path, monkeypatch):
    install, calls = api
    monkeypatch.setattr(BattleStore, "size_bytes", property(lambda store: 50000 + 500 * store.deck_count))
    waits = []
    monkeypatch.setattr(collection.time, "sleep", waits.append)
    boards = iter([Response(status=503), rankings("#START")])
    install({LADDER_BOARD: rankings(), RANKED_BOARD: lambda: next(boards),
             "#START": Response(payload=[battle("#BBB")])})

    code, stats = cli(tmp_path / "bootstrap", "--workers", "1",
                      "--max-store-gb", "0.0000501", automatic=True)
    assert code == 0 and stats["status"] == "size_limit"
    assert stats["new_decks"] == 1
    assert [tag for tag, _, _ in calls] == [LADDER_BOARD, RANKED_BOARD, RANKED_BOARD, "#START"]
    assert waits == [collection.RETRY_WAIT_S]


def test_unlimited_crawl_preserves_large_queue_during_outage(cli, api, tmp_path, monkeypatch):
    install, calls = api
    players = [f"#P{index:04d}" for index in range(500)]
    with BattleStore(tmp_path / "battles.sqlite3") as store:
        add_players(store, [(tag, "ranked", 1, None, None, None) for tag in players])
    monkeypatch.setattr(BattleStore, "size_bytes", property(lambda store: 50000 + 500 * store.deck_count))
    begin_request = collection.BattleLogClient._begin_request
    monkeypatch.setattr(collection.BattleLogClient, "_begin_request",
                        lambda self, ready_at, retry: begin_request(self, 0, retry))
    waits = 0
    recovery_calls = []

    def respond(tag):
        if waits < 12:
            return Response(status=503)
        recovery_calls.append(tag)
        if tag == players[-2]:
            log = battle(players[-1], owner=tag)
            log["type"] = "pathOfLegend"
            log["leagueNumber"] = 1
            return Response(payload=[log])
        return Response(payload=[])

    install({tag: lambda tag=tag: respond(tag) for tag in players} | {RANKED_BOARD: rankings()})

    def wait(seconds):
        nonlocal waits
        assert seconds == collection.RETRY_WAIT_S
        with BattleStore(tmp_path / "battles.sqlite3", readonly=True) as store:
            assert store._db.execute("SELECT count(*) FROM crawl_players").fetchone() == (0,)
            assert store._db.execute("SELECT count(*) FROM players WHERE mode = 'ranked'").fetchone() == (
                len(players),
            )
        assert len({tag for tag, _, _ in calls}) <= (waits + 1) * 7
        waits += 1
        assert waits <= 12

    monkeypatch.setattr(collection.time, "sleep", wait)
    code, stats = cli(tmp_path / "outage", "--mode", "ranked", "--workers", "4",
                      "--max-store-gb", "0.0000501", automatic=True)
    assert code == 0 and stats["status"] == "size_limit"
    assert waits == 12 and stats["new_decks"] == 1
    assert len(recovery_calls) > 400
    assert players[-2] in recovery_calls


def test_unlimited_crawl_skips_a_log_that_always_fails(cli, api, tmp_path, monkeypatch):
    install, calls = api
    players = [f"#P{index:04d}" for index in range(20)]
    monkeypatch.setattr(collection, "leaderboard_players", lambda *_: players)
    monkeypatch.setattr(BattleStore, "size_bytes", property(lambda store: 50000 + 500 * store.deck_count))
    begin_request = collection.BattleLogClient._begin_request
    monkeypatch.setattr(collection.BattleLogClient, "_begin_request",
                        lambda self, ready_at, retry: begin_request(self, 0, retry))
    others = threading.Event()

    def broken():
        assert others.wait(10)
        return Response(status=503)

    def last():
        others.set()
        return Response(payload=[])

    replies = {tag: Response(payload=[]) for tag in players}
    replies[players[0]] = broken
    replies[players[5]] = last
    replies[players[-1]] = lambda: Response(payload=[battle(players[-2])])
    install(replies)
    waits = []

    def wait(seconds):
        waits.append(seconds)
        assert len(waits) <= 3

    monkeypatch.setattr(collection.time, "sleep", wait)
    code, stats = cli(tmp_path / "broken", "--leaderboard", "global", "--workers", "4",
                      "--max-store-gb", "0.0000501", automatic=True)
    assert code == 0 and stats["status"] == "size_limit"
    assert stats["new_decks"] == 1


def test_unlimited_crawl_gives_up_on_a_seed_that_always_fails(cli, api, tmp_path, monkeypatch):
    install, calls = api
    monkeypatch.setattr(BattleStore, "size_bytes", property(lambda store: 50000 + 500 * store.deck_count))
    install({LADDER_BOARD: Response(payload={"items": [{"tag": "#BAD"}, {"tag": "#START"}]}),
             "#BAD": lambda: Response(status=503),
             "#START": Response(payload=[battle("#P1")])})
    waits = []

    def wait(seconds):
        waits.append(seconds)
        assert len(waits) <= collection.SEED_PAUSES + 2, [tag for tag, _, _ in calls]

    monkeypatch.setattr(collection.time, "sleep", wait)
    code, stats = cli(tmp_path / "seed", "--mode", "ladder", "--mode", "ranked",
                      "--max-store-gb", "0.0000501", automatic=True)
    assert code == 0 and stats["status"] == "size_limit"
    assert stats["new_decks"] == 1
    assert "#BAD" in [tag for tag, _, _ in calls]

@pytest.fixture
def fresh_test(tmp_path, monkeypatch):
    from clash_predictor.experiments import fresh_test

    monkeypatch.setattr(fresh_test, "JOURNAL", tmp_path / "events.jsonl")
    monkeypatch.setattr(fresh_test, "_revision", lambda: "test-revision")
    return fresh_test


def fresh_events(fresh_test):
    return [json.loads(line) for line in fresh_test.JOURNAL.read_text().splitlines()]


def test_fresh_comparison_uses_latest_cutoff_and_known_sightings(fresh_test, api, tmp_path):
    import numpy as np
    from clash_predictor.models import train_torch

    pool = tmp_path / "pool.gz"
    dataset.save_dataset([dict(id="#AAA_20261215T000000.000Z", cards=CARDS, tower_troop=TOWER)], pool,
                         meta={"newest_battle_time": "2026-12-15T00:00:00Z"})
    # The model views omit the newest row, as when a test fold is held out.
    from clash_predictor.data.splitting import Corpus, DeckView
    corpus = Corpus([dict(id=f"#AAA_20261215T00000{s}.000Z", cards=CARDS, tower_troop=TOWER)
                     for s in range(3)])
    model = train_torch(DeckView(corpus, np.array([0])), validation_decks=DeckView(corpus, np.array([1])),
                        embed_dim=4, hidden=[8], max_epochs=1, batch=8, device="cpu", log=lambda *args: None)
    checkpoint = tmp_path / "model.pt"
    model.save(checkpoint)
    assert model.meta["newest_battle_time"] == "2026-12-15T00:00:02Z"

    before = battle("#BBB", "20261215T000001.000Z")
    equal = battle("#CCC", "20261215T000002.000Z")
    newer = battle("#DDD", "20261215T000002.001Z")
    ranked = dict(battle("#EEE", "20261215T000003.000Z"), type="pathOfLegend")
    install, _ = api
    install({"#AAA": Response(payload=[before, equal, newer, ranked])})
    store_path = tmp_path / "battles.sqlite3"
    known = build_observation(newer, "#DDD_20261215T000002.001Z", "#DDD", "#AAA",
                              "2026-12-15T00:00:02.001Z", "2026-12-15T00:00:04Z")
    with BattleStore(store_path) as store:
        store.add(store.create_crawl("earlier"), known)
    test = fresh_test.FreshTest(("ladder", "ranked"), 2, "comparison", seeds=("#AAA",), workers=1)
    result = fresh_test.evaluate([
        fresh_test.Contender("hybrid", checkpoint=checkpoint, pool=pool),
        fresh_test.Contender("pool", pool=pool),
        fresh_test.Contender("net", checkpoint=checkpoint),
    ], test, baseline="pool", store_path=store_path)

    assert result["status"] == "completed"
    assert result["known_decks"] == 1
    assert result["overall"]["decks"] == 2
    assert result["overall"]["scores"]["pool"]["mean_recall"] == 1
    assert result["overall"]["comparisons"]["hybrid"]["delta"] == 0
    assert {mode: report["decks"] for mode, report in result["by_mode"].items()} == {"ranked": 1, "ladder": 1}
    with BattleStore(store_path, readonly=True) as store:
        _, limits = store.export_limits(["test-comparison"])
        assert [row.observation["id"] for row in store.iter_observations(limits["test-comparison"][0])] == [
            "#DDD_20261215T000002.001Z", "#EEE_20261215T000003.000Z"]
    events = fresh_events(fresh_test)
    assert [event["status"] for event in events] == ["started", "completed"]
    assert events[0]["cutoff"] == "2026-12-15T00:00:02Z"
    assert events[0]["contenders"][0]["checkpoint"]["sha256"]
    assert "#" not in fresh_test.JOURNAL.read_text()


def test_fresh_leaderboard_ignores_recent_fetches(fresh_test, api, tmp_path, monkeypatch):
    pool = tmp_path / "pool.gz"
    dataset.save_dataset([dict(id="#AAA_20261214T000000.000Z", cards=CARDS, tower_troop=TOWER)], pool)
    arms = [fresh_test.Contender(name, pool=pool) for name in ("a", "b")]
    test = fresh_test.FreshTest(("ladder",), 1, "recent", leaderboard="global", workers=1)
    store_path = tmp_path / "battles.sqlite3"
    with BattleStore(store_path) as store:
        add_players(store, [("#AAA", "ladder", None, collection.players.fetch_time(collection.utc_now()), None, None)])
    monkeypatch.setattr(collection, "leaderboard_players", lambda *_: ["#AAA"])
    install, calls = api
    install({"#AAA": Response(payload=[battle("#BBB")])})
    report = fresh_test.evaluate(arms, test, baseline="b", store_path=store_path)
    assert report["status"] == "completed"
    assert [tag for tag, _, _ in calls] == ["#AAA"]
    with BattleStore(store_path, readonly=True) as store:
        settings = store._db.execute("SELECT settings FROM crawls WHERE name = 'test-recent'").fetchone()[0]
        assert json.loads(settings)["leaderboard"] == {"scope": "global"}


def test_fresh_missing_cutoff_is_logged_without_crawling(fresh_test, api, tmp_path):
    pool = tmp_path / "unknown.gz"
    dataset.save_dataset([dict(cards=CARDS, tower_troop=TOWER)], pool)
    _, calls = api
    arms = [fresh_test.Contender(name, pool=pool) for name in ("a", "b")]
    store = tmp_path / "battles.sqlite3"
    with pytest.raises(ValueError, match="no source cutoff"):
        fresh_test.evaluate(arms, fresh_test.FreshTest(("ladder",), 1), baseline="b", store_path=store)
    assert [event["status"] for event in fresh_events(fresh_test)] == ["started", "failed"]
    assert not calls and not store.exists()


@pytest.mark.parametrize("failure", ["interrupt", "api", "exhausted"])
def test_fresh_short_or_interrupted_crawl_starts_a_new_sample(
    fresh_test, api, tmp_path, monkeypatch, failure,
):
    pool = tmp_path / "pool.gz"
    dataset.save_dataset([dict(id="#AAA_20261214T000000.000Z", cards=CARDS, tower_troop=TOWER)], pool)
    arms = [fresh_test.Contender(name, pool=pool) for name in ("a", "b")]
    test = fresh_test.FreshTest(("ladder",), 2, "fresh", seeds=("#AAA",), workers=1)
    store_path = tmp_path / "battles.sqlite3"
    install, calls = api
    first = battle("#BBB")
    second = battle("#CCC", "20261215T000001.000Z")
    consume = collection.CrawlProgress.consume

    def stop_after_first(self, owner, *args, **kwargs):
        if owner == "#BBB":
            raise KeyboardInterrupt
        return consume(self, owner, *args, **kwargs)

    outcome = Response(status=403) if failure == "api" else Response(payload=[])
    install({"#AAA": Response(payload=[first]), "#BBB": outcome})
    options = dict(baseline="b", store_path=store_path)
    if failure == "interrupt":
        monkeypatch.setattr(collection.CrawlProgress, "consume", stop_after_first)
        with pytest.raises(KeyboardInterrupt):
            fresh_test.evaluate(arms, test, **options)
        monkeypatch.setattr(collection.CrawlProgress, "consume", consume)
    else:
        short = fresh_test.evaluate(arms, test, **options)
        assert short["status"] == "short"
        assert short["crawl_status"] == {"api": "api_failure", "exhausted": "exhausted"}[failure]
        assert "overall" not in short
    assert fresh_events(fresh_test)[-1]["sightings"] == 1
    calls.clear()
    install({"#AAA": Response(payload=[first, second]), "#BBB": Response(payload=[second])})
    report = fresh_test.evaluate(arms, test, **options)
    assert report["status"] == "completed" and report["sightings"] == 2
    assert report["known_decks"] == 1
    assert calls[0][0] == "#AAA"
    assert report["crawl"] == "test-fresh-2"
    with BattleStore(store_path, readonly=True) as store:
        _, limits = store.export_limits(["test-fresh", "test-fresh-2"])
        assert limits["test-fresh"][1] == 1
        assert limits["test-fresh-2"][1] == 2
        assert store.deck_count == 2


def add_players(store, rows):
    store._db.executemany(
        "INSERT INTO players (tag, mode, league, last_fetched_at, arena, trophies) VALUES (?, ?, ?, ?, ?, ?)",
        ((_tag_key(tag), mode, league, fetched, arena, trophies)
         for tag, mode, league, fetched, arena, trophies in rows),
    )


def test_due_players_prefer_never_fetched_then_oldest_and_rotate_leagues(monkeypatch):
    monkeypatch.setattr(collection, "utc_now", lambda: "2026-12-15T12:00:00Z")
    old, older, recent = "2026-12-15T08:00:00.000000Z", "2026-12-14T08:00:00.000000Z", "2026-12-15T08:00:00.000001Z"
    with BattleStore(":memory:") as store:
        add_players(store, [
            ("#OLD", "ranked", 1, old, None, None),
            ("#OLDER", "ranked", 1, older, None, None),
            ("#RECENT", "ranked", 1, recent, None, None),
            ("#BIG", "ranked", 1, None, None, None),
            ("#BIGGER", "ranked", 1, None, None, None),
            ("#SPARSE", "ranked", 8, None, None, None),
            ("#UNKNOWN", None, None, None, None, None),
            ("#LADDER", "ladder", None, None, None, None),
        ])
        work = CrawlState(store, store.create_crawl("queue"))
        frontier = collection.PlayerFrontier(work, population.Population(modes=("ranked",)))
        assert [frontier.pop() for _ in range(7)] == [
            "#BIG", "#SPARSE", "#BIGGER", "#OLDER", "#OLD", "#UNKNOWN", None,
        ]


@pytest.mark.parametrize("flag,value", [("--arena", "Selected"), ("--trophies", "5000:6000")])
def test_ladder_crawls_pick_players_with_matching_stored_facts(cli, api, tmp_path, flag, value):
    with BattleStore(tmp_path / "battles.sqlite3") as store:
        add_players(store, [
            ("#WRONG", "ladder", None, None, "Other", 4000),
            ("#UNKNOWN", None, None, None, None, None),
            ("#MATCH", "ladder", None, None, "Selected", 5500),
        ])
    install, calls = api
    log = battle("#FOUND", owner="#MATCH")
    log["opponent"][0]["startingTrophies"] = 5500
    install({"#MATCH": Response(payload=[log])})
    code, stats = cli(tmp_path / "ladder", "--mode", "ladder", flag, value, "--target", "1",
                      "--workers", "1", automatic=True)
    assert code == 0 and stats["new_decks"] == 1
    assert [tag for tag, _, _ in calls] == ["#MATCH"]


def test_fallback_leaderboard_respects_the_refetch_window(cli, api, tmp_path):
    with BattleStore(tmp_path / "battles.sqlite3") as store:
        recent = collection.players.fetch_time(collection.utc_now())
        add_players(store, [("#RECENT", "ladder", None, recent, None, None)])
    install, calls = api
    install({LADDER_BOARD: rankings("#RECENT", "#NEW"), "#NEW": Response(payload=[battle("#FOUND", owner="#NEW")])})
    code, stats = cli(tmp_path / "reseed", "--mode", "ladder", "--target", "1",
                      "--workers", "1", automatic=True)
    assert code == 0 and stats["new_decks"] == 1
    assert [tag for tag, _, _ in calls] == [LADDER_BOARD, "#NEW"]


def test_league_driver_retry_discards_empty_crawl_records(api, tmp_path):
    import argparse

    parser = argparse.ArgumentParser()
    collection.add_arguments(parser)
    args = parser.parse_args(["--mode", "ranked", "--league", "1", "--target", "1", "--name", "round_L1_1"])
    store_path = tmp_path / "battles.sqlite3"
    install, _ = api
    install({RANKED_BOARD: rankings()})
    assert collection.run(args, store_path=store_path, discard_empty=True) == 1
    assert collection.run(args, store_path=store_path, discard_empty=True) == 1
    with BattleStore(store_path, readonly=True) as store:
        assert store._db.execute("SELECT count(*) FROM crawls").fetchone() == (0,)


def test_player_lookups_use_the_due_index():
    with BattleStore(":memory:") as store:
        add_players(store, [(f"#P{i:04d}", "ranked", 1, None, None, None) for i in range(5000)])
        work = CrawlState(store, store.create_crawl("queue"))
        frontier = collection.PlayerFrontier(work, population.Population(leagues=(7,)))
        for never in (True, False):
            sql, params = frontier.query("ranked", 7, never)
            details = [row[3] for row in store._db.execute("EXPLAIN QUERY PLAN " + sql, params)]
            assert any("SEARCH players USING INDEX players_due_ranked" in detail for detail in details)
            assert all("TEMP B-TREE" not in detail for detail in details)
        steps = [0]

        def step():
            steps[0] += 1

        store._db.set_progress_handler(step, 100)
        assert frontier.pop() is None
        assert steps[0] == 0

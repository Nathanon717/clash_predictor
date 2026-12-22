import gzip
import hashlib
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
from clash_predictor.data.observations import SOURCE_SCHEMA, build_observation
from clash_predictor.data.preparation import catalogue_mapping
from clash_predictor.vocab import PINNED_MAPPING, evolvable_cards, full_vocab, hash_tokens
from clash_predictor.vocab import token_to_idx, vocab_hash


STAMP = "20261215T000000.000Z"
CARDS = [c for c in full_vocab if not c.startswith("Evo ")][:8]
TOWER = "Tower Princess"


def battle(tag, stamp=STAMP, arena="Selected"):
    return {
        "type": "PvP",
        "deckSelection": "collection",
        "battleTime": stamp,
        "arena": {"name": arena},
        "team": [{"tag": "#AAA"}],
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
            command.extend(["--out", str(path)])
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


def test_extend_traverses_saved_observations(cli, api, tmp_path):
    install, calls = api
    install({
        "#AAA": Response(payload=[battle("#BBB")]),
        "#BBB": Response(payload=[battle("#CCC")]),
        "#CCC": Response(payload=[]),
    })
    path = tmp_path / "decks.gz"
    dataset.save_dataset([collection.extract_deck(battle("#BBB"))], path)

    code, stats = cli(path, "--extend", "--target", "1", "--workers", "1")
    assert code == 0
    assert (stats["existing"], stats["requested"], stats["accepted"],
            stats["collapsed"], stats["saved"]) == (1, 1, 1, 0, 2)
    assert stats["battles_skipped_dup"] == 1
    assert (stats["players_discovered"], stats["players_fetched"], stats["players_failed"],
            stats["players_queued"], stats["requests"], stats["retries"]) == (3, 2, 0, 1, 2, 0)
    assert [tag for tag, _, _ in calls] == ["#AAA", "#BBB"]
    assert calls[0][2] is calls[1][2]
    decks, meta = dataset.load_dataset(path, with_meta=True)
    assert [d["id"] for d in decks] == [f"#BBB_{STAMP}", f"#CCC_{STAMP}"]
    assert meta["crawl_stats"]["saved"] == 2


@pytest.mark.parametrize("extra,collapsed", [([], 0), (["--dedupe"], 2)])
def test_both_perspectives_and_repeated_builds(cli, api, tmp_path, extra, collapsed):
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
    path = tmp_path / "decks.gz"
    code, stats = cli(path, "--arena", "Selected", "--target", "3", *extra)
    assert code == 0
    assert stats["accepted"] == 3
    assert stats["collapsed"] == collapsed
    assert stats["saved"] == len(dataset.load_dataset(path)) == 3 - collapsed
    assert stats["rejection_reasons"] == {"malformed_battle": 2, "arena": 1}
    if not collapsed:
        assert {d["id"] for d in dataset.load_dataset(path)} == {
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
            def __init__(self, *args):
                super().__init__(*args)
                self.stopped.wait = self.advance

            def advance(self, delay):
                assert delay == 2
                now[0] += delay

        monkeypatch.setattr(collection, "BattleLogClient", ControlledClient)
    exit_code, stats = cli(path, "--extend", "--target", "2", "--workers", "1", *options)
    assert exit_code == code
    assert stats["status"] == expected
    assert stats["accepted"] == stats["saved"] == stats["retries"] == 0
    assert stats["requests"] == len(calls) == requests
    if outcome is not None:
        assert stats["player_outcomes"] == {outcome: 1}
    if response.status_code in (429, 503):
        key = "throttled" if response.status_code == 429 else "server_error"
        assert stats["api_errors"] == {key: 1}
        assert 0 < calls[0][1] <= float(max_time)
    assert path.read_bytes() == original


def test_partial_is_explicit_and_unflagged_output_is_protected(cli, api, tmp_path):
    install, calls = api
    install({"#AAA": Response(payload=[battle("#BBB")]), "#BBB": Response(payload=[])})
    path = tmp_path / "decks.gz"
    code, stats = cli(path, "--target", "3")
    assert code == 1
    assert stats["status"] == "exhausted"
    assert stats["accepted"] == stats["saved"] == 1
    original = path.read_bytes()
    code, stats = cli(path, "--target", "1")
    assert code == 4
    assert stats["status"] == "output_error"
    assert len(calls) == 2
    assert path.read_bytes() == original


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
    assert stats["accepted"] == stats["saved"] == len(dataset.load_dataset(path)) == 3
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
    assert stats["accepted"] == stats["saved"] == stats["players_fetched"] == 0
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
    rows, meta = dataset.load_dataset(stats["source_path"], with_meta=True)
    assert {row["player"]["tag"] for row in rows} == {"#OPP1", "#OPP2", "#TWO"}
    assert meta["leaderboard"]["scope"] == "countries"
    assert meta["leaderboard"]["players"] == 3


def test_cold_start_uses_leaderboard_and_reuses_probe_logs(cli, api, tmp_path, monkeypatch):
    install, calls = api
    monkeypatch.setattr(collection, "utc_now", lambda: "2026-12-15T12:00:00.000Z")
    install({
        LADDER_BOARD: rankings("#ONE", "#TWO", "#THREE", "#ONE"),
        "#ONE": Response(payload=[battle("#TWO"), battle("#WRONG", arena="Other")]),
        "#TWO": Response(payload=[battle("#TWO"), battle("#THREE")]),
        "#THREE": Response(payload=[battle("#FOUR")]),
        "#FOUR": Response(payload=[battle("#FIVE", stamp="20261215T010000.000Z")]),
    })
    path = tmp_path / "cold.gz"
    code, stats = cli(path, "--mode", "ladder", "--arena", "Selected",
                      "--target", "4", "--workers", "1", automatic=True)
    assert code == 0
    assert stats["seed_discovery"]["starting_tags"] == ["#ONE", "#TWO", "#THREE"]
    assert stats["battles_skipped_dup"] == 1
    assert stats["selection_rejections"] == {"arena": 1}
    assert [tag for tag, _, _ in calls] == [LADDER_BOARD, "#ONE", "#TWO", "#THREE", "#FOUR"]
    rows, meta = dataset.load_dataset(stats["source_path"], with_meta=True)
    assert {row["player"]["tag"] for row in rows} == {"#TWO", "#THREE", "#FOUR", "#FIVE"}
    assert {row["arena"]["name"] for row in rows} == {"Selected"}
    assert meta["starting_tags"] == ["#ONE", "#TWO", "#THREE"]

    # A newly discovered, recent opponent steers a different selection on the next run.
    calls.clear()
    install({"#FIVE": Response(payload=[battle("#SIX")])})
    code, stats = cli(tmp_path / "warm.gz", "--arena", "Selected", "--target", "1",
                      automatic=True)
    assert code == 0
    assert stats["seed_discovery"]["probes"][0]["source"] == "pool"
    assert [tag for tag, _, _ in calls] == ["#FIVE"]


def test_changed_arena_discovery_survives_stale_hints(cli, api, tmp_path, monkeypatch):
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
    assert code == 0
    assert [tag for tag, _, _ in calls] == ["#STALE", "#MOVE", LADDER_BOARD, "#BRIDGE"]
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
    assert not list(tmp_path.rglob("*.gz"))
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


def _frontier():
    import sqlite3
    from clash_predictor.data.collection_state import Work
    return collection.Frontier(Work(sqlite3.connect(":memory:")), ())


def test_frontier_rotates_pops_across_ranked_league_lanes():
    frontier = _frontier()
    for i in range(3):
        frontier.discover(f"#L1N{i}", relevant=True, league=1)
        frontier.discover(f"#UN{i}", relevant=True)
    frontier.discover("#L7", relevant=True, league=7)
    popped = [frontier.pop() for _ in range(7)]
    # The sparse league gets a turn before the crowded lanes are drained.
    assert popped[:3] == ["#UN0", "#L1N0", "#L7"]
    assert popped[3:] == ["#UN1", "#L1N1", "#UN2", "#L1N2"]
    assert frontier.pop() is None


def test_frontier_focus_pops_only_selected_leagues_until_they_drain():
    frontier = _frontier()
    frontier.focus = frozenset({7})
    frontier.discover("#UN", relevant=True)
    frontier.discover("#L1", relevant=True, league=1)
    frontier.discover("#L7A", relevant=True, league=7)
    frontier.discover("#L7B", relevant=True, league=7)
    assert [frontier.pop(), frontier.pop()] == ["#L7A", "#L7B"]
    # With league 7 drained, the other lanes keep the crawl going.
    assert {frontier.pop(), frontier.pop()} == {"#UN", "#L1"}
    assert frontier.pop() is None


def test_frontier_moves_player_to_latest_league_and_refills_from_reserve():
    frontier = _frontier()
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
    assert frontier.db.execute(
        "SELECT league FROM players WHERE tag = '#R1'"
    ).fetchone() == (5,)


def test_state_from_before_league_lanes_gains_the_column():
    import sqlite3
    from clash_predictor.data.collection_state import Work
    db = sqlite3.connect(":memory:")
    db.executescript(
        "CREATE TABLE config (key TEXT PRIMARY KEY, payload TEXT NOT NULL);"
        "CREATE TABLE players (seq INTEGER PRIMARY KEY, tag TEXT NOT NULL UNIQUE, state TEXT NOT NULL);"
        "CREATE INDEX player_queue ON players (state, seq);"
        "CREATE TABLE seed_pool (tag TEXT PRIMARY KEY, payload TEXT NOT NULL);"
        "CREATE TABLE seen (id TEXT PRIMARY KEY);"
        "CREATE TABLE observations (seq INTEGER PRIMARY KEY, payload TEXT NOT NULL);"
        "CREATE TABLE baseline (seq INTEGER PRIMARY KEY, payload TEXT NOT NULL);"
        "INSERT INTO players (tag, state) VALUES ('#OLD', 'relevant');"
        "PRAGMA user_version = 1;"
    )
    frontier = collection.Frontier(Work(db), ())
    frontier.discover("#NEW", relevant=True, league=2)
    assert [frontier.pop(), frontier.pop()] == ["#OLD", "#NEW"]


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


def test_source_survives_training_output_failure(cli, api, monkeypatch, tmp_path):
    install, _ = api
    install({"#AAA": Response(payload=[battle("#BBB")])})
    path = tmp_path / "decks.json.gz"
    dataset.save_dataset([collection.extract_deck(battle("#OLD"))], path)
    original = path.read_bytes()
    project = collection.project_observations

    def checked_projection(observations, snapshot, *args, **kwargs):
        source, = (tmp_path / "observations").glob("*.json.gz")
        assert dataset.load_dataset(source) == observations
        return project(observations, snapshot, *args, **kwargs)

    def save(rows, name, **kwargs):
        if name == path:
            raise OSError("simulated training output failure")
        return dataset.save_dataset(rows, name, **kwargs)

    monkeypatch.setattr(collection, "project_observations", checked_projection)
    monkeypatch.setattr(collection, "save_dataset", save)
    code, stats = cli(path, "--replace", "--target", "1")
    assert code == 4
    assert stats["accepted"] == stats["projected"] == 1
    assert stats["saved"] == 0
    assert Path(stats["source_path"]).exists()
    assert path.read_bytes() == original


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
    assert (stats["accepted"], stats["projected"], stats["saved"]) == (3, 1, 1)
    assert stats["rejection_reasons"] == {"malformed_cards": 1}
    assert stats["projection_exclusions"] == {"unsupported_variant": 1, "missing_support": 1}
    assert stats["catalogue_coverage"] == {
        "unknown_cards": 1, "unknown_towers": 1, "unfamiliar_variants": 1,
    }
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

    rows, meta = dataset.load_dataset(stats["source_path"], with_meta=True)
    assert meta["source_schema"] == "clash-royale-observation-v1"
    assert meta["catalogue_snapshot_id"] == report["snapshot_id"]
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
    projected, projected_meta = dataset.load_dataset(path, with_meta=True)
    assert projected[0]["cards"][:2] == ["Evo Renamed", f"Evo[2] {names[1]}"]
    current = catalogue_mapping(second, "levels")
    assert projected_meta["vocab_hash"] == current["vocab_hash"] != vocab_hash
    assert {"New Catalogue Card", f"Evo[2] {names[1]}"} <= set(projected_meta["mapping"]["tokens"])
    assert (projected_meta["mapping"]["variant_policy"], projected_meta["mapping"]["names"]) == (
        "levels", "catalogue")
    assert projected_meta["source_path"] == stats["source_path"]
    replay = tmp_path / "replay.gz"
    code, output = experiment("prepare", "--source", stats["source_path"], "--out", replay)
    assert code == 0, output.err
    rebuilt, rebuilt_meta = dataset.load_dataset(replay, with_meta=True)
    assert rebuilt == projected
    for key in ("mapping_sha256", "source_rows_sha256", "catalogue_snapshot_id"):
        assert rebuilt_meta[key] == projected_meta[key]
    pinned = tmp_path / "pinned.gz"
    code, output = experiment("prepare", "--source", stats["source_path"], "--out", pinned,
                              "--vocab", "pinned", "--variants", "legacy", "--names", "observed")
    assert code == 0, output.err
    legacy_rows, legacy_meta = dataset.load_dataset(pinned, with_meta=True)
    assert legacy_rows[0]["cards"][:2] == [f"Evo {name}" for name in names[:2]]
    assert legacy_meta["vocab_hash"] == vocab_hash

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
    assert offline_stats["saved"] == 1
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


def test_collect_and_prepare_select_the_same_battle_populations(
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
    broad_source = stats["source_path"]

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
    for i, (extra, expected, rejected) in enumerate(cases):
        calls.clear()
        requested = [*filters, *extra]
        live, replay = (tmp_path / f"{name}-{i}.gz" for name in ("live", "replay"))
        # Exhaust the fixture to compare every exclusion against the offline pass.
        code, stats = cli(live, "--target", "100", "--workers", "1", *requested)
        assert code == 1
        crawled = [tag for tag, _, _ in calls]
        # League lanes take turns, so a Ranked opponent can come before #PATH.
        assert crawled[0] == "#AAA" and "#PATH" in crawled
        assert stats["accepted"] == len(expected)
        assert stats["selection_rejections"] == rejected
        assert stats["population_filters"]["modes"] == ["ladder", "ranked"]
        assert stats["population_filters"]["resolved_battle_from"] == "2026-12-14T12:00:00Z"
        assert stats["population_coverage"]["arenas"] == {"Selected": len(expected)}
        live_rows, live_meta = dataset.load_dataset(live, with_meta=True)
        assert [row["id"] for row in live_rows] == [collection.extract_deck(row)["id"] for row in expected]
        code, output = experiment("prepare", "--source", broad_source, "--out", replay, *requested)
        assert code == 0, output.err
        replay_rows, replay_meta = dataset.load_dataset(replay, with_meta=True)
        assert replay_rows == live_rows
        assert replay_meta["source_count"] == replay_meta["selected"] + sum(rejected.values())
        assert replay_meta["selection_rejections"] == rejected
        _, source_meta = dataset.load_dataset(stats["source_path"], with_meta=True)
        for key in ("population_filters", "population_coverage"):
            assert source_meta[key] == live_meta[key] == replay_meta[key]
            assert population.printable(live_meta[key]) == stats[key]
        assert len(clock) == 2 * (i + 1)

    code, output = experiment("prepare", "--source", broad_source, "--out", tmp_path / "date.gz",
                              "--battle-from", "2026-12-15", "--battle-to", "2026-12-15")
    assert code == 0, output.err
    report = json.loads(output.out)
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


def test_prepare_reconciles_rows_and_loads_in_training_and_retrieval(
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

    source = tmp_path / "source.gz"
    dataset.save_dataset(observations, source, meta={"source_schema": SOURCE_SCHEMA,
                                                     "catalogue_snapshot_id": None})
    original = source.read_bytes()
    first, second, collapsed = (tmp_path / f"{name}.gz" for name in ("first", "second", "collapsed"))
    for out, extra in ((first, []), (second, []), (collapsed, ["--dedupe"])):
        code, output = experiment("prepare", "--source", source, "--out", out,
                                  "--variants", "strict", *extra)
        assert code == 0, output.err
        report = json.loads(output.out)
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
    assert source.read_bytes() == original
    assert experiment("prepare", "--source", source, "--out", source, "--replace")[0] == 1
    assert experiment("prepare", "--source", first, "--out", second, "--replace")[0] == 1
    assert experiment("prepare", "--source", source, "--out", first)[0] == 1
    assert source.read_bytes() == original

    monkeypatch.setattr(training, "RESULTS_LOG", tmp_path / "results.jsonl")
    assert experiment("run", "--dataset", first, "--backend", "torch", "--hidden", "8",
                      "--batch", "16", "--max-iter", "2")[0] is None
    assert training.read_results()[0]["n_decks"] == 18
    code, output = experiment("predict", "--dataset", first, "--tower", TOWER, "--seen", *names[:7])
    assert code is None
    assert output.out.splitlines() == ["retrieval", f"100.00%  {names[-1]}"]


def test_prepare_recovers_an_unresolved_card_with_a_new_catalogue_and_vocab(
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
        pytest.fail("offline preparation accessed the API")

    monkeypatch.setattr(catalogue.requests, "get", forbidden)
    data = battle("#BBB")
    data["opponent"][0]["cards"][0] = {"id": 200, "evolutionLevel": 1}
    row = build_observation(data, f"#BBB_{STAMP}", "#BBB", "#AAA", stamp, stamp)
    source, output = tmp_path / "source.gz", tmp_path / "out.gz"
    dataset.save_dataset([row], source, meta={"source_schema": SOURCE_SCHEMA,
                                             "catalogue_snapshot_id": old["snapshot_id"]})
    code, stdout = experiment("prepare", "--source", source, "--out", output)
    assert code == 0
    assert json.loads(stdout.out)["projection_exclusions"] == {"unresolved_entry": 1}
    code, stdout = experiment("prepare", "--source", source, "--out", output, "--replace",
                              "--catalogue", new["snapshot_id"], "--variants", "base", "--vocab", "pinned")
    assert code == 0
    assert json.loads(stdout.out)["projection_exclusions"] == {"unsupported_tokens": 1}
    code, stdout = experiment("prepare", "--source", source, "--out", output, "--replace",
                              "--catalogue", new["snapshot_id"])
    assert code == 0, stdout.err
    assert json.loads(stdout.out)["projection_exclusions"] == {}
    rows, meta = dataset.load_dataset(output, with_meta=True)
    assert rows[0]["cards"] == ["Evo New Fixture Card", *CARDS[1:]]
    assert {"New Fixture Card", "Evo New Fixture Card"} <= set(meta["mapping"]["tokens"])
    assert (meta["mapping"]["variant_policy"], meta["mapping"]["names"]) == ("levels", "catalogue")
    vocab = tmp_path / "custom.json"
    tokens = ["New Fixture Card", *full_vocab]
    vocab.write_text(json.dumps({**PINNED_MAPPING, "tokens": tokens,
                                 "vocab_hash": hash_tokens(tokens),
                                 "playable_tokens": ["New Fixture Card",
                                                     *PINNED_MAPPING["playable_tokens"]]}))
    code, stdout = experiment("prepare", "--source", source, "--out", output, "--replace",
                              "--catalogue", new["snapshot_id"], "--variants", "base",
                              "--vocab", vocab)
    assert code == 0, stdout.err
    rows, meta = dataset.load_dataset(output, with_meta=True)
    assert rows[0]["cards"] == ["New Fixture Card", *CARDS[1:]]
    assert meta["mapping"]["tokens"] == tokens
    assert meta["vocab_hash"] == hash_tokens(tokens)
    assert meta["catalogue_snapshot_id"] == new["snapshot_id"]

@pytest.mark.parametrize("cut", ["before_checkpoint", "after_checkpoint", "in_flight"])
def test_resume_replays_only_uncommitted_work(cli, api, monkeypatch, tmp_path, cut):
    install, calls = api
    monkeypatch.setattr(collection, "COMMIT_LOGS", 1)
    fixed = "2026-12-15T12:00:00.000Z"
    monkeypatch.setattr(collection, "utc_now", lambda: fixed)
    monkeypatch.setattr(population, "utc_now", lambda: fixed)
    saved_bbb = threading.Event()
    saved_bbb.set()

    def after_bbb():
        assert saved_bbb.wait(timeout=5)
        return Response(payload=[battle("#DDD"), battle("#EEE")])

    logs = {
        "#AAA": Response(payload=[battle("#BBB"), battle("#CCC")]),
        "#BBB": Response(payload=[battle("#DDD"), battle("#CCC"), battle("#OTHER", arena="Other")]),
        "#CCC": after_bbb,
        # With two workers these may be fetched before the interrupt.
        "#DDD": Response(payload=[]),
        "#OTHER": Response(payload=[]),
    }
    install(logs)
    complete = tmp_path / "complete.gz"
    options = ["--arena", "Selected", "--max-battle-age", "1", "--target", "4"]
    code, expected = cli(complete, *options, "--workers", "1")
    assert code == 0
    calls.clear()

    original = collection.CrawlProgress.consume
    battle_logs = collection._battle_logs

    def before_commit(self, owner, outcome, battles, **kwargs):
        result = original(self, owner, outcome, battles, **kwargs)
        if owner == "#BBB":
            raise KeyboardInterrupt
        return result

    def during_batch(*args, **kwargs):
        with collection.closing(battle_logs(*args, **kwargs)) as results:
            for result in results:
                if result[0] == ("#BBB" if cut == "after_checkpoint" else "#CCC"):
                    raise KeyboardInterrupt
                yield result
                if result[0] == "#BBB":
                    saved_bbb.set()

    path = tmp_path / "resumed.gz"
    with monkeypatch.context() as interrupt:
        if cut == "before_checkpoint":
            interrupt.setattr(collection.CrawlProgress, "consume", before_commit)
        else:
            interrupt.setattr(collection, "_battle_logs", during_batch)
            if cut == "in_flight":
                saved_bbb.clear()
        workers = "2" if cut == "in_flight" else "1"
        code, stopped = cli(path, *options, "--workers", workers)
    assert code == 130 and stopped["status"] == "interrupted"
    assert not path.exists()

    requests_before_resume = len(calls)
    code, conflict = cli(path, "--resume", "--arena", "Other")
    assert code == 4 and "--arena differs" in conflict["error"]
    assert len(calls) == requests_before_resume

    monkeypatch.setattr(population, "utc_now", lambda: "2026-12-19T12:00:00Z")
    code, resumed = cli(path, "--resume")
    assert code == 0
    replayed = [tag for tag, _, _ in calls[requests_before_resume:]]
    if cut == "in_flight":
        assert "#CCC" in replayed and not {"#AAA", "#BBB"} & set(replayed)
    else:
        assert replayed == ["#BBB", "#CCC"]
    assert dataset.load_dataset(resumed["source_path"]) == dataset.load_dataset(expected["source_path"])
    assert dataset.load_dataset(path) == dataset.load_dataset(complete)
    if cut != "in_flight":
        assert resumed["requests"] == expected["requests"]
        assert resumed["player_outcomes"] == expected["player_outcomes"]
    for field in ("accepted", "battles_skipped_dup",
                  "rejection_reasons", "population_filters", "population_coverage",
                  "catalogue_coverage", "projection_exclusions"):
        assert resumed[field] == expected[field]


def test_cold_audit_workflow(cli, api, experiment, monkeypatch, tmp_path):
    from clash_predictor.data.inspection import inspect_dataset
    from clash_predictor.vocab import Vocabulary

    fixed = "2026-12-15T12:00:00.000Z"
    monkeypatch.setattr(catalogue, "utc_now", lambda: fixed)
    monkeypatch.setattr(collection, "utc_now", lambda: fixed)
    monkeypatch.setattr(population, "utc_now", lambda: fixed)
    new_card = "Unmapped Audit Card"
    items = [{"name": name, "id": index} for index, name in enumerate(CARDS + [new_card], 1)]
    support = {"name": TOWER, "id": 100}
    monkeypatch.setattr(catalogue.requests, "get", lambda *args, **kwargs: Response(payload={
        "items": items, "supportItems": [support],
    }))

    def fight(tag, *, stamp=STAMP, arena="Selected", unknown=False):
        row = battle(tag, stamp, arena)
        row["gameMode"] = {"name": "Ladder"}
        owner = row["opponent"][0]
        owner.update(cards=items[:7] + [items[-1 if unknown else 7]],
                     supportCards=[support], startingTrophies=6500)
        return row

    install, calls = api
    assert not seeds.POOL_PATH.exists()
    install({
        LADDER_BOARD: rankings("#ONE"),
        "#ONE": Response(payload=[fight("#TWO"), fight("#OTHER", arena="Other")]),
        "#TWO": Response(payload=[fight("#THREE"), fight("#FOUR", unknown=True)]),
        "#THREE": Response(payload=[fight("#FIVE", stamp="20261215T010000.000Z")]),
    })
    consume = collection.CrawlProgress.consume

    def interrupt(self, owner, outcome, battles, **kwargs):
        result = consume(self, owner, outcome, battles, **kwargs)
        if owner == "#TWO":
            raise KeyboardInterrupt
        return result

    output = tmp_path / "collected.gz"
    with monkeypatch.context() as cut:
        cut.setattr(collection.CrawlProgress, "consume", interrupt)
        code, stopped = cli(output, "--target", "4", "--mode", "ladder", "--arena", "Selected",
                            "--trophies", "6500:6500", "--max-battle-age", "1",
                            "--workers", "1", automatic=True)
    assert code == 130 and stopped["status"] == "interrupted" and not output.exists()
    assert [tag for tag, _, _ in calls] == [LADDER_BOARD, "#ONE", "#TWO"]
    calls.clear()
    monkeypatch.setattr(population, "utc_now", lambda: "2026-12-20T12:00:00Z")
    code, resumed = cli(output, "--resume", automatic=True)
    assert code == 0 and resumed["saved"] == 4 and resumed["accepted"] == 4
    assert [tag for tag, _, _ in calls] == ["#TWO", "#THREE"]
    assert resumed["selection_rejections"] == {"arena": 1}
    # The catalogue vocabulary covers the new card that the pinned vocabulary lacks.
    assert resumed["projection_exclusions"] == {}

    with gzip.open(resumed["source_path"], "rt", encoding="utf-8") as file:
        source_meta, *source = map(json.loads, file)
    assert len(source) == 4
    assert {row["id"] for row in source} == {
        f"#TWO_{STAMP}", f"#THREE_{STAMP}", f"#FOUR_{STAMP}", "#FIVE_20261215T010000.000Z",
    }
    assert {(row["arena"]["name"], row["battle_type"], row["player"]["startingTrophies"])
            for row in source} == {("Selected", "PvP", 6500)}
    assert source_meta["population_filters"]["resolved_battle_to"] == "2026-12-15T12:00:00Z"
    encoded = "".join(json.dumps(row, sort_keys=True, ensure_ascii=True) + "\n" for row in source)
    digest = hashlib.sha256(encoded.encode("ascii")).hexdigest()

    code, out = experiment("inspect", "--dataset", resumed["source_path"])
    raw = json.loads(out.out)
    assert code == 0 and raw["kind"] == "raw" and raw["issues"] == []
    assert raw["observed"]["distinct_ids"] == raw["observed"]["distinct_players"] == 4
    assert raw["observed"]["distinct_builds"] == 2 and raw["observed"]["duplicate_ids"] == 0
    assert raw["observed"]["filter_violations"] == {}
    assert raw["observed"]["source_rows_sha256"] == digest
    assert raw["observed"]["population"]["battle_dates_utc"] == {"2026-12-15": 4}
    assert raw["coverage"]["catalogue_coverage"] == {}

    wider = Vocabulary({"cards": [*CARDS, new_card], "evolutions": [], "tower_troops": [TOWER]})
    model_report = inspect_dataset(resumed["source_path"], model_vocab=wider)["coverage"]
    assert model_report["usable"] == model_report["model_coverage"]["usable"] == 4
    narrow = Vocabulary({"cards": CARDS, "evolutions": [], "tower_troops": [TOWER]})
    assert inspect_dataset(resumed["source_path"], model_vocab=narrow)["coverage"][
        "model_coverage"]["usable"] == 3

    prepared = tmp_path / "prepared.gz"
    code, out = experiment("prepare", "--source", resumed["source_path"], "--out", prepared,
                           "--mode", "ladder", "--arena", "Selected", "--battle-to",
                           "2026-12-15T00:00:00Z", "--dedupe")
    assert code == 0, out.err
    with gzip.open(prepared, "rt", encoding="utf-8") as file:
        prepared_meta, *decks = map(json.loads, file)
    assert [deck["id"] for deck in decks] == [f"#TWO_{STAMP}", f"#FOUR_{STAMP}"]
    assert prepared_meta["source_rows_sha256"] == digest
    assert prepared_meta["catalogue_snapshot_id"] == source_meta["catalogue_snapshot_id"]
    assert prepared_meta["source_count"] == 4 and prepared_meta["selected"] == 3
    assert prepared_meta["selection_rejections"] == {"battle_time": 1}
    assert prepared_meta["projected"] == 3 and prepared_meta["collapsed"] == 1
    code, out = experiment("inspect", "--dataset", prepared)
    report = json.loads(out.out)
    assert code == 0 and report["kind"] == "prepared" and report["issues"] == []
    assert report["observed"]["rows"] == report["coverage"]["usable"] == 2
    code, out = experiment("predict", "--dataset", prepared, "--seen", *CARDS[:7], "--tower", TOWER)
    assert code in (None, 0) and out.out.splitlines()[0] == "retrieval" and CARDS[-1] in out.out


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


@pytest.mark.parametrize("failure", [OSError, KeyboardInterrupt])
def test_export_failure_retries_without_crawling(cli, api, monkeypatch, tmp_path, failure):
    install, calls = api
    install({"#AAA": Response(payload=[battle("#BBB")])})
    path = tmp_path / "decks.gz"
    dataset.save_dataset([collection.extract_deck(battle("#OLD"))], path)
    previous = path.read_bytes()

    def fail_with_open_export(rows, name, **kwargs):
        if name != path:
            return dataset.save_dataset(rows, name, **kwargs)

        def stop():
            yield next(iter(rows))
            raise failure("interrupted training export")

        return dataset.save_dataset(stop(), name, **kwargs)

    with monkeypatch.context() as interrupt:
        interrupt.setattr(collection, "save_dataset", fail_with_open_export)
        code, _ = cli(path, "--replace", "--target", "1")
    assert code == (130 if failure is KeyboardInterrupt else 4)
    assert path.read_bytes() == previous
    source, = (tmp_path / "observations").glob("*.json.gz")
    code, stats = cli(path, "--resume")
    assert code == 0 and Path(stats["source_path"]) == source
    assert len(calls) == 1
    assert [row["id"] for row in dataset.load_dataset(path)] == [f"#BBB_{STAMP}"]


def test_extension_skips_unprojectable_and_deduplicated_source_ids(cli, api, tmp_path):
    install, calls = api
    omitted = battle("#CCC")
    del omitted["opponent"][0]["supportCards"]
    old = [battle("#BBB"), omitted, battle("#DDD")]
    install({"#AAA": Response(payload=old)})
    path = tmp_path / "decks.gz"
    code, first = cli(path, "--target", "3", "--arena", "Selected", "--dedupe")
    assert code == 0 and first["saved"] == 1
    code, conflict = cli(path, "--extend", "--target", "1", "--arena", "Other")
    assert code == 4 and "different population selection" in conflict["error"]
    assert len(calls) == 1

    install({"#AAA": Response(payload=[*old, battle("#EEE")])})
    code, second = cli(path, "--extend", "--target", "1", "--arena", "Selected")
    assert code == 0 and second["battles_skipped_dup"] == 3
    assert second["existing"] == 1 and second["saved"] == 2
    _, meta = dataset.load_dataset(path, with_meta=True)
    assert [entry["source_path"] for entry in meta["collection_history"]] == [
        first["source_path"], second["source_path"]
    ]


def test_collection_refuses_concurrent_writer(cli, api, tmp_path):
    _, calls = api
    path = tmp_path / "decks.gz"
    with collection.output_lock(tmp_path / ".collection", path.name):
        code, stats = cli(path, "--replace")
    assert code == 4 and "another collector owns this output" in stats["error"]
    assert not calls and not path.exists()

def test_resume_timeout_reuses_partial_export_and_baseline(cli, api, monkeypatch, tmp_path):
    install, calls = api
    clock = [100.0]
    monkeypatch.setattr(collection.time, "monotonic", lambda: clock[0])

    def late():
        clock[0] += 3
        return Response(payload=[battle("#CCC")])

    install({"#AAA": Response(payload=[battle("#BBB")]), "#BBB": late})
    path = tmp_path / "decks.gz"
    dataset.save_dataset([collection.extract_deck(battle("#OLD"))], path)
    code, partial = cli(path, "--extend", "--target", "2", "--workers", "1", "--max-time", "2")
    assert code == 3 and partial["accepted"] == 1
    assert [row["id"] for row in dataset.load_dataset(path)] == [f"#OLD_{STAMP}", f"#BBB_{STAMP}"]

    install({"#BBB": Response(payload=[battle("#BBB", stamp="20261215T010000.000Z"),
                                     battle("#CCC")])})
    code, resumed = cli(path, "--resume")
    assert code == 0 and resumed["accepted"] == 2 and resumed["existing"] == 1
    assert [tag for tag, _, _ in calls] == ["#AAA", "#BBB", "#BBB"]
    assert len(dataset.load_dataset(partial["source_path"])) == 1
    assert len(dataset.load_dataset(resumed["source_path"])) == 2
    assert len(dataset.load_dataset(path)) == 3


def test_resume_startup_uses_saved_seed_probe_and_budget(cli, api, monkeypatch, tmp_path):
    install, calls = api
    install({
        LADDER_BOARD: rankings("#ONE"),
        "#ONE": Response(payload=[battle("#TWO"), battle("#THREE")]),
    })
    path = tmp_path / "auto.gz"
    normal = collection.CrawlProgress.consume

    def stop(self, owner, outcome, battles, **kwargs):
        if owner == "#ONE":
            raise KeyboardInterrupt
        return normal(self, owner, outcome, battles, **kwargs)

    with monkeypatch.context() as interrupt:
        interrupt.setattr(collection.CrawlProgress, "consume", stop)
        code, result = cli(path, "--mode", "ladder", "--target", "2", automatic=True)
    assert code == 130 and result["accepted"] == 0
    seeds.HINTS_PATH.write_text(json.dumps({"Selected": ["#NEW"]}), encoding="utf-8")
    code, resumed = cli(path, "--resume", automatic=True)
    assert code == 0 and resumed["seed_discovery"]["discovery_requests"] == 2
    assert resumed["seed_discovery"]["starting_tags"] == ["#ONE"]
    assert [tag for tag, _, _ in calls] == [LADDER_BOARD, "#ONE", "#ONE"]


def test_extension_retains_ids_from_raw_only_exhaustion(cli, api, tmp_path):
    install, _ = api
    omitted = battle("#BBB")
    del omitted["opponent"][0]["supportCards"]
    install({"#AAA": Response(payload=[omitted]), "#BBB": Response(payload=[])})
    path = tmp_path / "raw-only.gz"
    code, raw_only = cli(path, "--target", "2", "--workers", "1")
    assert code == 1 and raw_only["accepted"] == 1 and not path.exists()
    install({"#AAA": Response(payload=[omitted, battle("#CCC")])})
    code, extension = cli(path, "--extend", "--target", "1")
    assert code == 0 and extension["battles_skipped_dup"] == 1
    _, meta = dataset.load_dataset(path, with_meta=True)
    assert [entry["source_path"] for entry in meta["collection_history"]] == [
        raw_only["source_path"], extension["source_path"]
    ]


def test_resume_recovers_sqlite_after_process_exit(cli, api, tmp_path):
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
sys.argv = ["collect.py", "--out", str(path), "--target", "2", "--workers", "1", "--seed", "#AAA"]
runpy.run_path("collect.py", run_name="__main__")
"""
    process = subprocess.run([sys.executable, "-c", script, str(path)], capture_output=True,
                             text=True, timeout=30)
    assert process.returncode == 79, process.stderr
    assert not path.exists()
    install, calls = api
    install({"#BBB": Response(payload=[battle("#DDD")])})
    code, resumed = cli(path, "--resume")
    assert code == 0 and resumed["accepted"] == 2 and resumed["requests"] == 2
    assert [tag for tag, _, _ in calls] == ["#BBB"]
    assert [row["id"] for row in dataset.load_dataset(path)] == [f"#BBB_{STAMP}", f"#DDD_{STAMP}"]


def test_extend_grows_the_catalogue_vocabulary(cli, api, monkeypatch, tmp_path):
    install, _ = api
    payload = [{"items": [{"id": i, "name": name} for i, name in enumerate([*CARDS, "Old Card"], 1)],
                "supportItems": [{"id": 100, "name": TOWER}]}]
    monkeypatch.setattr(catalogue.requests, "get", lambda *a, **k: Response(payload=payload[0]))
    path = tmp_path / "grown.gz"
    install({"#AAA": Response(payload=[battle("#BBB")])})
    code, first = cli(path, "--target", "1", "--workers", "1")
    assert code == 0 and first["saved"] == 1
    _, first_meta = dataset.load_dataset(path, with_meta=True)
    assert "Old Card" in first_meta["mapping"]["tokens"]

    payload[0] = {"items": [{"id": i, "name": name} for i, name in enumerate(CARDS, 1)]
                  + [{"id": 11, "name": "New Card", "maxEvolutionLevel": 1}],
                  "supportItems": [{"id": 100, "name": TOWER}]}
    install({"#AAA": Response(payload=[battle("#BBB"), battle("#CCC")]),
             "#CCC": Response(payload=[])})
    code, second = cli(path, "--extend", "--target", "1", "--workers", "1")
    assert code == 0 and second["saved"] == 2
    rows, meta = dataset.load_dataset(path, with_meta=True)
    assert [row["id"] for row in rows] == [f"#BBB_{STAMP}", f"#CCC_{STAMP}"]
    tokens = set(meta["mapping"]["tokens"])
    assert {"Old Card", "New Card", "Evo New Card"} <= tokens
    assert meta["vocab_hash"] != first_meta["vocab_hash"]
    assert (meta["mapping"]["variant_policy"], meta["mapping"]["names"]) == ("levels", "catalogue")


def test_extend_keeps_a_pinned_baseline_on_the_pinned_vocabulary(cli, api, monkeypatch, tmp_path):
    install, _ = api
    payload = {"items": [{"id": i, "name": name} for i, name in enumerate(CARDS, 1)],
               "supportItems": [{"id": 100, "name": TOWER}]}
    monkeypatch.setattr(catalogue.requests, "get", lambda *a, **k: Response(payload=payload))
    path = tmp_path / "pinned.gz"
    dataset.save_dataset([collection.extract_deck(battle("#OLD"))], path)
    install({"#AAA": Response(payload=[battle("#BBB")])})
    code, stats = cli(path, "--extend", "--target", "1", "--workers", "1")
    assert code == 0 and stats["saved"] == 2
    _, meta = dataset.load_dataset(path, with_meta=True)
    assert meta["vocab_hash"] == vocab_hash
    assert meta["mapping"]["variant_policy"] == "legacy"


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
    code, resumed = cli(path, "--resume", "--workers", "2")
    assert code == 0 and resumed["accepted"] == 6
    assert calls[before][0] == "#P4"
    assert len({row["id"] for row in dataset.load_dataset(path)}) == 6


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
    assert stats["accepted"] == 4 and stats["battles_skipped_dup"] == 4
    rows = [row for row in dataset.load_dataset(stats["source_path"])]
    assert Counter(row["id"] for row in rows) == {
        f"#AAA_{STAMP}": 1, f"#BBB_{STAMP}": 1, f"#BBB_{later}": 1, f"#CCC_{later}": 1}
    by_id = {row["id"]: row for row in rows}
    owner = by_id[f"#AAA_{STAMP}"]
    assert owner["log"]["side"] == "owner" and owner["result"] == "win"
    assert (owner["player"]["tag"], owner["opponent"]["tag"]) == ("#AAA", "#BBB")
    assert by_id[f"#BBB_{STAMP}"]["log"]["side"] == "opponent"
    assert by_id[f"#BBB_{STAMP}"]["result"] == "loss"

    code, again = cli(path, "--extend", "--target", "10", "--workers", "1")
    assert again["accepted"] == 0

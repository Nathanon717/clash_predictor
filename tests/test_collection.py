import json
import runpy
import sys
import threading
from collections import Counter
from copy import deepcopy
from pathlib import Path

import pytest
import requests

from clash_predictor.data import catalogue, collection, dataset
from clash_predictor.vocab import evolvable_cards, full_vocab, token_to_idx, vocab_hash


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
                tag = "#" + url.split("%23")[1].split("/")[0]
                calls.append((tag, timeout, self))
                response = logs[tag]
                return response() if callable(response) else response

        monkeypatch.setattr(collection.requests, "Session", Session)

    monkeypatch.setattr(collection, "get_api_key", lambda: "private-token")
    return install, calls


@pytest.fixture(params=["collect.py", "exp.py"])
def cli(request, monkeypatch, capsys):
    def run(path, *args):
        program = request.param
        command = [program, "--out", str(path), "--seed", "#AAA", *args]
        if program == "exp.py":
            command.insert(1, "collect")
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
            def __init__(self, deadline, headers):
                super().__init__(deadline, headers)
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

    def checked_projection(observations, snapshot):
        source, = (tmp_path / "observations").glob("*.json.gz")
        assert dataset.load_dataset(source) == observations
        return project(observations, snapshot)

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


def test_catalogue_and_source_replay(cli, api, isolated_catalogue, monkeypatch, tmp_path):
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
    cards = [{"id": i, "name": name, "maxEvolutionLevel": 1}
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
    assert stats["projection_exclusions"] == {"unsupported_tokens": 1, "missing_support": 1}
    assert stats["catalogue_coverage"] == {
        "unknown_cards": 1, "unknown_towers": 1, "unfamiliar_variants": 4,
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
    assert good["opponent"]["tag"] == "#AAA"
    assert good["player"]["startingTrophies"] == 6000
    assert good["opponent"]["startingTrophies"] is None
    assert good["player"]["leagueNumber"] == 2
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
    assert projected[0]["cards"][:2] == [f"Evo {name}" for name in names[:2]]
    assert projected_meta["vocab_hash"] == vocab_hash
    assert projected_meta["source_path"] == stats["source_path"]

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

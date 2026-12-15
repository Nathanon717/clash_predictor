import json
import runpy
import sys
import threading
from collections import Counter

import pytest

from clash_predictor.data import collection, dataset
from clash_predictor.vocab import full_vocab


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

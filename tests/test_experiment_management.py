"""Exercise the actual CLI, journal, dataset reader and CPU trainer together."""

import copy
import json
import sys

import pytest

from clash_predictor import cli, models
from clash_predictor.data.dataset import save_dataset
from clash_predictor.data.splitting import Corpus
from clash_predictor.experiments import archive, management, registry, training
from tests.decks import make_decks


@pytest.fixture
def command(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(training, "MODEL_DIR", tmp_path / "models")
    monkeypatch.setattr(training, "RESULTS_LOG", tmp_path / "journal.jsonl")
    path = save_dataset(make_decks(30), tmp_path / "d.gz")

    def invoke(cmd, *args, code=None):
        options = []
        if cmd in ("run", "sweep"):
            options = ["--dataset", str(path), "--max-iter", "1",
                       "--embed", "8", "--device", "cpu"]
        monkeypatch.setattr(sys, "argv", ["exp.py", cmd, *options, *map(str, args)])
        result = cli.main()
        capture = capsys.readouterr()
        assert result == code, capture.err + capture.out
        return capture.err if code else capture.out
    return invoke


def test_journal_torn_tail_duplicates_and_unfinished(tmp_path, capsys):
    path = tmp_path / "log"
    old = dict(id="old", backend="sklearn", dataset="d", metrics={"top1": .5})
    path.write_bytes(json.dumps(old).encode() + b'\n{}\n\xff\n{"id":')
    registry.append(path, dict(old, id="unfinished", status="started"))
    registry.append(path, dict(old, metrics={"top1": .9}))
    assert [r["status"] for r in registry.read(path, "all")] == ["completed", "started"]
    assert registry.read(path)[0]["metrics"]["top1"] == .5
    errors = capsys.readouterr().err
    assert "log:4:" in errors and "duplicate run ID" in errors
    with pytest.raises(ValueError):
        registry.append(path, dict(old, score=float("nan")))


def test_replay_integrity_and_artifact_ownership(command, tmp_path, monkeypatch):
    command("run", "--save", "trial/a.pt", "--tag", "trial", "--deterministic")
    row, = training.read_results()
    path = registry.verify_artifact(row)
    assert models.load_model(path).meta["experiment"]["id"] == row["id"]
    assert json.loads(command("show", row["id"][:10], "--verify")) == row
    assert "already exists" in command("run", "--save", "trial/a.pt", code=1)
    assert "under models" in command("run", "--save", "../outside.pt", code=1)
    assert "match exactly" in command("replay", row["id"])
    replay = training.read_results()[-1]
    assert replay["replay_of"] == row["id"] and replay["model_file"] is None
    assert replay["config_sha256"] == row["config_sha256"]
    assert len(json.loads(command("list", "--comparable", row["id"], "--json"))) == 2
    assert "verified" in command("models", "--verify")
    path.write_bytes(b"other")
    command("models", "--verify", code=1)
    assert "digest differs" in command("show", row["id"], "--verify", code=1)
    other = save_dataset(make_decks(31), tmp_path / "other.gz")
    assert "dataset" in command("replay", row["id"], "--dataset", other, code=1)
    monkeypatch.setattr(registry, "provenance", lambda: {"source_sha256": "new"})
    assert "source" in command("replay", row["id"], code=1)
    assert len(training.read_results()) == 2


def test_preflight_validates_entire_grid(command):
    assert "duplicate" in command("sweep", "--lr", ".01,0.01", code=1)
    assert "positive" in command("sweep", "--batch", "16,0", code=1)
    assert "divisible" in command("sweep", "--backend", "transformer", "--heads", "2,3",
                                  code=1)
    assert "max-runs" in command("sweep", "--seed", "1,2", "--max-runs", 1, code=1)
    assert "2 run(s)" in command("sweep", "--seed", "1,2", "--dry-run")
    assert not training.RESULTS_LOG.exists()


def test_retry_partial_sweep_and_guard_against_drift(command, monkeypatch):
    original = models.train_torch
    calls = []

    def fail_once(*args, **kwargs):
        calls.append(kwargs["seed"])
        if len(calls) == 2:
            raise ValueError("fixture failure")
        return original(*args, **kwargs)

    monkeypatch.setattr(models, "train_torch", fail_once)
    grid = ("--seed", "1,2", "--save", "m{index}.pt")
    assert "fixture failure" in command("sweep", *grid, code=1)
    failed, = json.loads(command("list", "--status", "failed", "--json"))
    sid = failed["sweep"]["id"]
    resume = (*grid, "--resume-sweep", sid)
    assert "changed" in command("sweep", *resume, "--lr", ".02", code=1)
    assert "seeds=(1, 2)" in command("sweep", *resume)
    assert "2 already complete" in command("sweep", *resume)
    assert calls == [1, 2, 2]
    assert len(training.read_results("all")) == 3
    assert "sample SD" in command("list", "--sweep", sid, "--summary")
    training.model_path("m1.pt").write_bytes(b"changed")
    assert "digest differs" in command("sweep", *resume, code=1)


def test_interrupted_attempt(command, monkeypatch):
    def stop(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(models, "train_torch", stop)
    command("run", code=130)
    assert training.read_results() == []
    row, = training.read_results("interrupted")
    assert row["finished"] >= row["ts"] and "KeyboardInterrupt" in row["error"]


def test_protocol_groups_and_partition_reuse(command, monkeypatch, capsys):
    calls = []
    original = Corpus.partition

    def track(self, **kwargs):
        calls.append(kwargs)
        return original(self, **kwargs)

    monkeypatch.setattr(Corpus, "partition", track)
    command("sweep", "--lr", ".001,.002", "--seed", "4,5")
    assert len(calls) == 1
    rows = training.read_results()
    management.summarize(rows[:-1], "mean_recall")
    assert capsys.readouterr().out.count("Ranked by") == 2
    with pytest.raises(ValueError, match="duplicate training seed"):
        management.summarize(rows + rows[:1], "top1")
    row = rows[0]
    key = registry.protocol(row)
    assert key and all(registry.protocol(r) == key for r in rows)
    for group, field in (("metrics", "eval_mask_seed"), ("metrics", "n_scored_decks"),
                         ("environment", "source_sha256"), ("partition", "rows_sha256")):
        altered = copy.deepcopy(row)
        altered[group][field] = 1 if field == "eval_mask_seed" else 0
        assert registry.protocol(altered) != key
    assert registry.protocol(dict(row, evaluated="test")) != key
    assert registry.protocol(dict(row, evo_mode="ignore")) != key


def test_history_preserves_original_units_and_source(command, tmp_path):
    notebook = tmp_path / "research.md"
    notebook.write_text("### #7 Quality")
    (tmp_path / "old.csv").write_text("run,label,test\n1,A,42%\n")
    (tmp_path / "experiments.json").write_text('[{"id":"g","runs":[{"label":"A","test_acc":0.42}]}]')
    items = list(archive.evidence(tmp_path, notebook))
    assert {i["kind"] for i in items} == {"notebook", "csv", "web"}
    assert next(i for i in items if i["kind"] == "csv")["data"]["test"] == "42%"
    assert next(i for i in items if i["kind"] == "web")["group"] == "g"
    assert not training.RESULTS_LOG.exists()


def test_recipe_overrides_and_record_corruption(command, tmp_path, capsys):
    recipe = tmp_path / "recipe.json"
    recipe.write_text(json.dumps({"lr": ".02,.03", "seed": 12, "last-only": True, "hidden": "linear"}))
    command("run", "--config", recipe, "--lr", ".04")
    row, = training.read_results()
    assert row["params"]["lr"] == .04 and row["params"]["seed"] == 12
    assert "mean_recall" not in row["metrics"]
    journal = training.RESULTS_LOG
    events = journal.read_text().splitlines()
    damaged = json.loads(events[-1])
    damaged["metrics"]["top1"] = .123
    journal.write_text(events[0] + "\n" + json.dumps(damaged))
    assert training.read_results() == []
    assert "digest differs" in capsys.readouterr().err
    assert training.read_results("started")[0]["id"] == row["id"]
    recipe.write_text('{"lr":[1,2]}')
    assert "config option" in command("run", "--config", recipe, code=1)

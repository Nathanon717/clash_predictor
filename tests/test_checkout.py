"""Exercise the same entry points researchers run from a source checkout."""

import json
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

import pytest

from clash_predictor import cli, config
from clash_predictor.data.dataset import dataset_path
from clash_predictor.experiments import registry, training
import smoke


def test_fresh_checkout(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[1]
    for name in ("cards.json", "exp.py"):
        shutil.copyfile(root / name, tmp_path / name)
    shutil.copytree(root / "clash_predictor", tmp_path / "clash_predictor",
                    ignore=shutil.ignore_patterns("__pycache__"))
    monkeypatch.setattr(smoke, "ENTRY", tmp_path / "exp.py")
    smoke.check(tmp_path)


def test_local_log_preserves_existing_history(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    old = dict(id="old", backend="sklearn", dataset="old.gz", metrics={})
    registry.append(config.LEGACY_RESULTS_LOG, old)
    original = Path(config.LEGACY_RESULTS_LOG).read_bytes()
    training.log_result(dict(old, id="new"))
    assert [row["id"] for row in training.read_results()] == ["old", "new"]
    assert Path(config.LEGACY_RESULTS_LOG).read_bytes() == original
    assert json.loads(Path(config.RESULTS_LOG).read_bytes())["id"] == "new"


def test_invalid_recipes(tmp_path, capsys):
    recipe = tmp_path / "options.json"
    recipe.write_text('{"seed": 1, "seed": 2}')
    option = ["--config", str(recipe)]
    assert cli.main(["run", *option]) == 1
    assert "duplicate config option" in capsys.readouterr().err
    assert cli.main(["sweep", *option, *option]) == 1
    assert "only once" in capsys.readouterr().err


def test_help_and_full_options(capsys):
    help_text = cli.build_parser().format_help()
    for name in ("run", "sweep", "predict", "eval", "list", "show", "collect", "diagnose",
                 "prepare", "inspect", "datasets", "models", "replay", "split", "benchmark", "history"):
        assert f"    {name} " in help_text
        with pytest.raises(SystemExit) as exc:
            cli.main([name, "--help"])
        assert exc.value.code == 0
        assert "usage:" in capsys.readouterr().out
    with pytest.raises(SystemExit) as exc:
        cli.main(["models", "--ver"])
    assert exc.value.code == 2
    assert "unrecognized arguments" in capsys.readouterr().err


def test_credential_precedence_and_placeholder(monkeypatch):
    monkeypatch.setitem(sys.modules, "secret", SimpleNamespace(API_KEY="..."))
    monkeypatch.delenv("CR_API_KEY")
    with pytest.raises(RuntimeError, match="CR_API_KEY"):
        config.get_api_key()
    monkeypatch.setattr(sys.modules["secret"], "API_KEY", "local")
    assert config.get_api_key() == "local"
    monkeypatch.setenv("CR_API_KEY", " env ")
    assert config.get_api_key() == "env"
    monkeypatch.setenv("CR_API_KEY", " ")
    with pytest.raises(RuntimeError, match="CR_API_KEY"):
        config.get_api_key()


def test_output_conflicts_precede_corpus_loading(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert dataset_path("data/datasets/demo.json.gz") == dataset_path("demo.json.gz")
    report = tmp_path / "report.json"
    shared = ["--dataset", "missing.gz"]
    split = ["split", *shared, "--benchmark-out", str(report), "--train-out"]
    assert cli.main([*split, str(report)]) == 1
    assert "different paths" in capsys.readouterr().err
    report.write_text("original")
    assert cli.main([*split, "demo.json.gz"]) == 1
    assert "already exists" in capsys.readouterr().err
    assert cli.main(["benchmark", *shared, "--manifest", "fixed.json", "--out", str(report)]) == 1
    assert "already exists" in capsys.readouterr().err
    assert report.read_text() == "original"
    assert not dataset_path("demo.json.gz").exists()

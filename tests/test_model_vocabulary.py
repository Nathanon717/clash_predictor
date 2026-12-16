import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest

from clash_predictor import models
from clash_predictor.data.dataset import save_dataset
from clash_predictor.experiments.evaluation import full_report
from clash_predictor.prediction.retrieval import predict
from clash_predictor.vocab import PINNED_VOCAB, Vocabulary


ROOT = Path(__file__).resolve().parents[1]
TOWER = "Tower Princess"


def _legacy(model, path, vocab_hash):
    meta = {k: v for k, v in model.meta.items() if k not in ("mapping", "mapping_sha256", "model_version")}
    meta["vocab_hash"] = vocab_hash
    import torch

    state = model.net.state_dict()
    # The original heads also had rows for towers, even at arbitrary IDs.
    head = "head" if model.kind == "transformer" else "mlp.3"
    vocab = model.vocabulary
    playing = [i for i, t in enumerate(vocab.tokens) if t in vocab.playable]
    for suffix in ("weight", "bias"):
        key = f"{head}.{suffix}"
        compact = state[key]
        state[key] = compact.new_zeros((vocab.size, *compact.shape[1:]))
        state[key][playing] = compact
    if model.kind == "transformer":
        state["type_embed.weight"] = torch.zeros(2, meta["d_model"])
    torch.save({"state_dict": state, "meta": meta}, path)


@pytest.mark.parametrize("kind", ["torch", "transformer"])
def test_snapshot_bound_models_across_catalogue_changes(tmp_path, kind):
    pytest.importorskip("torch")
    train_args = {"max_epochs": 1, "log": lambda *_: None}
    train_args.update({"embed_dim": 8, "hidden": (8,)} if kind == "torch"
                      else {"d_model": 8, "nhead": 2, "num_layers": 1})
    train = getattr(models, f"train_{kind}")
    baseline = json.loads((ROOT / "cards.json").read_text(encoding="utf-8"))
    renamed = next(c for c in sorted(baseline["cards"]) if c not in baseline["evolutions"])
    cards = [renamed, "Evo Knight"]
    cards += [c for c in sorted(baseline["cards"]) if c not in (renamed, "Knight")][:6]
    decks = [{"cards": cards, "tower_troop": TOWER}] * 20
    # Reverse the existing order at the same width so a dimension check cannot recover it.
    snapshot = PINNED_VOCAB.export()
    snapshot.pop("vocab_hash")
    snapshot["tokens"].reverse()
    old_vocab = Vocabulary(snapshot)
    reordered = tmp_path / "reordered.json"
    reordered.write_text(json.dumps(old_vocab.export()), encoding="utf-8")
    model = train(decks, vocabulary=old_vocab, evo_mode="both", batch=32, **train_args)
    path = model.save(tmp_path / "model.pt")
    path.with_suffix(".meta.json").unlink()
    legacy = tmp_path / "legacy.pt"
    _legacy(model, legacy, old_vocab.hash)
    with pytest.raises(ValueError, match="unknown checkpoint vocabulary"):
        models.load_model(legacy)
    with pytest.raises(ValueError, match="does not match snapshot"):
        models.load_model(legacy, snapshot=ROOT / "cards.json")

    reference = tmp_path / "reference.npz"
    probs, target_ids = model.proba(decks[:1])
    assert old_vocab.size == PINNED_VOCAB.size
    assert old_vocab.indices[renamed] != PINNED_VOCAB.indices[renamed]
    np.savez(reference, probs=probs, ids=target_ids)
    assert [old_vocab.tokens[i] for i in target_ids] == cards

    shutil.copytree(ROOT / "clash_predictor", tmp_path / "clash_predictor",
                    ignore=shutil.ignore_patterns("__pycache__"))
    baseline["cards"].remove(renamed)
    baseline["cards"].extend(["AAA Inserted Card", "Renamed Fixture Card"])
    (tmp_path / "cards.json").write_text(json.dumps(baseline), encoding="utf-8")
    (tmp_path / "input.json").write_text(json.dumps(decks[0]), encoding="utf-8")
    child = """
import json
from pathlib import Path
import sys

import numpy as np
from clash_predictor.models import load_model
from clash_predictor.prediction.retrieval import predict
from clash_predictor.vocab import PINNED_VOCAB, resolve_model_vocabulary

deck = json.loads(Path("input.json").read_text(encoding="utf-8"))
assert PINNED_VOCAB.tokens[0] == "AAA Inserted Card"
assert deck["cards"][0] not in PINNED_VOCAB.indices
assert deck["cards"][0] in resolve_model_vocabulary({"vocab_hash": sys.argv[3]}).indices
expected = np.load("reference.npz")
for path, snapshot in ((sys.argv[1], None), (sys.argv[2], "reordered.json")):
    model = load_model(path, snapshot=snapshot)
    assert model.meta["evo_mode"] == "both"
    probs, ids = model.proba([deck])
    np.testing.assert_array_equal(ids, expected["ids"])
    assert [model.vocabulary.tokens[i] for i in ids] == deck["cards"]
    np.testing.assert_allclose(probs, expected["probs"], rtol=1e-5, atol=1e-6)
    source, results = predict(deck["cards"][:2], deck["tower_troop"], model=path, snapshot=snapshot)
    assert source == "model" and results
    assert all(c in model.vocabulary.playable for c, _ in results)
"""
    proc = subprocess.run(
        [sys.executable, "-c", child, path.name, legacy.name, PINNED_VOCAB.hash],
        cwd=tmp_path, env={**os.environ, "OMP_NUM_THREADS": "1"}, capture_output=True, text=True,
        timeout=45,
    )
    assert proc.returncode == 0, proc.stderr
    _legacy(model, legacy, None)
    with pytest.raises(ValueError, match="no verifiable vocabulary hash"):
        models.load_model(legacy, snapshot=reordered)

    new_vocab = Vocabulary.read(tmp_path / "cards.json")
    new_deck = {**decks[0], "cards": ["AAA Inserted Card", *cards[1:]]}
    updated = train([new_deck] * 20, vocabulary=new_vocab, batch=32, **train_args)
    new_probs, new_ids = updated.proba([new_deck])
    assert new_probs.shape == (8, old_vocab.size + 1)
    assert new_vocab.tokens[new_ids[0]] == "AAA Inserted Card"
    with pytest.raises(ValueError, match="unsupported inputs.*AAA Inserted Card"):
        predict(["AAA Inserted Card"], TOWER, model=path)
    report = full_report(model, [decks[0], new_deck, {"cards": []}])
    assert (report["n_input_decks"], report["n_scored_decks"], report["n_samples"]) == (3, 1, 8)
    assert report["n_unsupported_decks"] == 1
    assert report["n_invalid_decks"] == 1
    assert report["unsupported_tokens"] == ["AAA Inserted Card"]
    empty = full_report(model, [new_deck])
    assert empty["top1"] is empty["ece"] is empty["robust@k2"] is None


def test_cli_uses_prepared_mapping_for_retrieval_and_opt_in_training(tmp_path, monkeypatch, capsys):
    from clash_predictor import cli
    from clash_predictor.experiments import training

    new_card = "Fixture New Card"
    mapping = PINNED_VOCAB.export()
    mapping.pop("vocab_hash")
    mapping["tokens"].insert(0, new_card)
    mapping["playable_tokens"].append(new_card)
    mapping["variant_policy"] = "strict"
    vocabulary = Vocabulary(mapping)
    deck = {"cards": [new_card, "Knight", "Zap", "P.E.K.K.A", "Fireball", "Arrows",
                      "Miner", "Poison"], "tower_troop": TOWER}
    path = tmp_path / "prepared.json.gz"
    save_dataset([deck] * 25, path, meta=vocabulary.metadata())

    monkeypatch.setattr(sys, "argv", ["exp.py", "predict", "--dataset", str(path),
                                    "--seen", new_card, "--tower", TOWER])
    assert cli.main() is None
    assert capsys.readouterr().out.startswith("retrieval\n")

    monkeypatch.setattr(training, "RESULTS_LOG", tmp_path / "runs.jsonl")
    monkeypatch.setattr(sys, "argv", ["exp.py", "run", "--dataset", str(path), "--vocab", "dataset",
                                    "--backend", "torch", "--hidden", "8", "--max-iter", "1"])
    assert cli.main() is None
    records = training.read_results()
    assert len(records) == 1
    assert records[0]["mapping"] == vocabulary.export()
    assert records[0]["evaluated"] == "validation"
    assert records[0]["metrics"]["n_scored_decks"] == records[0]["n_validation"] == 2


def test_vocabulary_digest_detects_changed_roles():
    from clash_predictor.vocab import vocabulary_from_metadata

    meta = PINNED_VOCAB.metadata()
    meta["mapping"]["tower_troops"].remove(TOWER)
    meta["mapping"]["playable_tokens"].append(TOWER)
    with pytest.raises(ValueError, match="mapping digest"):
        vocabulary_from_metadata(meta)


def test_training_vocabulary_defaults_to_the_dataset_mapping():
    from clash_predictor.cli import _vocabulary
    from clash_predictor.vocab import PINNED_VOCAB, Vocabulary

    tokens = ["Archers", "Knight", "Tower Princess"]
    mapping = Vocabulary({"tokens": tokens, "playable_tokens": tokens[:2],
                          "tower_troops": tokens[2:]}).export()
    meta = {"vocab_hash": mapping["vocab_hash"], "mapping": mapping}
    assert _vocabulary(meta, "auto").tokens == tuple(tokens)
    assert _vocabulary({}, "auto") is PINNED_VOCAB
    assert _vocabulary(meta, "pinned") is PINNED_VOCAB

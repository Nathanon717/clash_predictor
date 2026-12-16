"""Numerical, architectural and persistence checks independent of deck quality."""

import hashlib
import json

import numpy as np
import pytest
import torch

from clash_predictor import models
from clash_predictor.models import historical, training
from clash_predictor.models.mlp import _build_net
from clash_predictor.models.transformer import _build_transformer
from clash_predictor.vocab import PINNED_VOCAB, hash_tokens
from tests.test_encoding import CARDS, DECK, VOCAB, partial
from tests.test_pipeline import make_decks


def test_last_cls_query_matches_full_encoder_outputs_and_gradients():
    torch.manual_seed(7)
    net = _build_transformer(12, 3, 3, 19, 0, size=10).double()
    a, b = net.encoder.layers[:2]
    for attr in ("self_attn.in_proj_weight", "linear1.weight"):
        assert not torch.equal(a.get_parameter(attr), b.get_parameter(attr))
    assert net.type_embed is None
    ids = torch.tensor([[1, 2, 10, 4], [3, 4, 8, 2]])
    result = net(ids)
    inputs = torch.cat((torch.full((2, 1), net.cls_idx), ids), dim=1)
    h = net.embed(inputs)
    for layer in net.encoder.layers:
        h = layer(h, src_key_padding_mask=inputs == net.pad_idx)
    full = net.head(net.norm(h[:, 0]))
    torch.testing.assert_close(result, full)
    for actual, expected in zip(torch.autograd.grad(result.sum(), net.parameters()),
                                torch.autograd.grad(full.sum(), net.parameters())):
        torch.testing.assert_close(actual, expected)
        assert torch.isfinite(actual).all()


@pytest.mark.parametrize("kind", ["torch", "transformer"])
def test_compact_layout_preserves_public_columns_and_set_semantics(kind, tmp_path):
    options = dict(task="multilabel", evo_mode="ignore", vocabulary=VOCAB, device="cpu",
                   max_epochs=1, dropout=.3, validation_decks=[DECK])
    if kind == "torch":
        model = models.train_torch([DECK] * 5, hidden=(), embed_dim=8, **options)
    else:
        model = models.train_transformer([DECK] * 5, d_model=8, num_layers=2, **options)
    net = model.net
    assert net.output_size == 9  # A through I, even though I is unseen
    assert net.embed.padding_idx == 9 + len(VOCAB.towers)
    assert not net.embed.weight[net.embed.padding_idx].any()
    assert model.meta["n_params"] == sum(p.numel() for p in net.parameters())
    model.net.train()
    short = partial(["Evo A"])
    alone = model.score_partial([short])[0]
    together = model.score_partial([partial(CARDS[:7]), partial(["A"])])[1]
    np.testing.assert_allclose(alone, together, atol=1e-6)
    assert {t for t, p in zip(VOCAB.tokens, alone) if p} == set("BCDEFGH")
    assert not net.training
    x = np.array([[VOCAB.indices[c] for c in ("A", "B", "West")] + [VOCAB.size]])
    expected = model.score_contexts(x)
    np.testing.assert_allclose(expected, model.score_contexts(x[:, ::-1]), atol=1e-6)
    path = model.save(tmp_path / "model.pt")
    before = torch.random.get_rng_state()
    restored = models.load_model(path)
    assert torch.equal(before, torch.random.get_rng_state())
    np.testing.assert_array_equal(restored.score_contexts(x), expected)
    for bad in ([[1.5, 2]], [[-1]], [[VOCAB.size + 1]], np.zeros((2, 3, 1))):
        with pytest.raises(ValueError, match="context"):
            restored.score_contexts(bad)


@pytest.mark.parametrize("task", ["loo", "multilabel"])
def test_extreme_logits_have_finite_losses_and_exclude_nonfinite_padding(task):
    logits = torch.tensor([[1000., -1000., torch.inf, -torch.inf, torch.nan]], requires_grad=True)
    mask = torch.tensor([[True, True, False, False, False]])
    y = torch.tensor([1] if task == "loo" else [[1, 5]])
    loss = training._loss(logits, mask, y)
    assert loss.item() == pytest.approx(2000 if task == "loo" else 1000)
    loss.backward()
    assert torch.isfinite(logits.grad).all()
    assert not logits.grad[~mask].any()
    # A confident correct prediction still carries a small positive BCE.
    if task == "multilabel":
        tail = training._loss(torch.tensor([[-30., 30.]]), mask[:, :2], torch.tensor([[1]]))
        assert tail.item() == pytest.approx(np.log1p(np.exp(-30)), abs=1e-18)


@pytest.mark.parametrize("options", [
    {"embed_dim": 0}, {"hidden": [0]}, {"dropout": 1.}, {"dropout": float("nan")},
    {"batch": 0}, {"max_epochs": 0}, {"patience": 0}, {"lr": float("inf")}, {"lr": 0}, {"seed": -1},
])
def test_bad_training_config(options):
    with pytest.raises(ValueError):
        models.train_torch([], **options)


@pytest.mark.parametrize("options", [{"d_model": 1, "nhead": 1}, {"nhead": 0},
                                     {"num_layers": 0}, {"dim_ff": 0}])
def test_degenerate_attention_config(options):
    with pytest.raises(ValueError):
        models.train_transformer([], **options)


def test_early_stopping_restores_true_minimum_and_records_work(monkeypatch):
    # A sub-tolerance gain is still the best available model.
    losses = iter([1., .999999, 1.01])
    original = training._loss

    def controlled(logits, allowed, y):
        return original(logits, allowed, y) if torch.is_grad_enabled() else logits.new_tensor(next(losses))

    monkeypatch.setattr(training, "_loss", controlled)
    args = dict(hidden=(8,), embed_dim=4, device="cpu", batch=17, patience=2)
    decks = make_decks(10)
    fitted = models.train_torch(decks, max_epochs=6, **args)
    assert fitted.meta["epochs"] == 3 and fitted.meta["best_epoch"] == 2
    assert fitted.meta["stop_reason"] == "early_stopping"
    assert fitted.meta["best_val_loss"] == pytest.approx(.999999)
    assert fitted.meta["examples_per_epoch"] == 72
    assert fitted.meta["optimizer_steps"] == 15
    losses = iter([1., .999999])
    reference = models.train_torch(decks, max_epochs=2, **args)
    for a, b in zip(fitted.net.parameters(), reference.net.parameters()):
        assert torch.equal(a, b)


def test_rejects_nonfinite_training_and_prediction(monkeypatch):
    model = models.train_torch(make_decks(8), hidden=(), max_epochs=1, device="cpu")
    with torch.no_grad():
        model.net.mlp[0].bias.fill_(torch.nan)
    with pytest.raises(ValueError, match="nonfinite model"):
        model.proba(make_decks(1))
    monkeypatch.setattr(training, "_loss", lambda out, *_: out.mean() * float("nan"))
    with pytest.raises(ValueError, match="nonfinite training"):
        models.train_torch(make_decks(8), max_epochs=1, device="cpu")


def test_checkpoint_corruption_and_atomic_replacement(tmp_path, monkeypatch):
    model = models.train_transformer(make_decks(12), d_model=8, nhead=2, num_layers=1,
                                     dim_ff=21, max_epochs=1, device="cpu")
    path = model.save(tmp_path / "file.pt")
    payload = torch.load(path, weights_only=True)
    assert payload["meta"] == json.loads(path.with_suffix(".meta.json").read_text())
    bad = tmp_path / "bad.pt"
    for update, error in [({"model_version": 128}, "model version"),
                          ({"nhead": 4}, "metadata digest"), ({"task": "multilabel"}, "metadata digest")]:
        torch.save({**payload, "meta": {**payload["meta"], **update}}, bad)
        with pytest.raises(ValueError, match=error):
            models.load_model(bad)
    for weight, error in [(torch.ones(2), "architecture"), (torch.tensor([torch.nan]), "finite")]:
        torch.save({**payload, "state_dict": {**payload["state_dict"], "head.bias": weight}}, bad)
        with pytest.raises(ValueError, match=error):
            models.load_model(bad)
    torch.save({"meta": {"opaque": object()}, "state_dict": {}}, bad)
    with pytest.raises(ValueError, match="weights-only"):
        models.load_model(bad)
    with pytest.raises(ValueError, match="pt"):
        models.load_model(tmp_path / "old.pkl")
    old = path.read_bytes()

    def interrupt(payload, file):
        file.write(b"incomplete")
        raise OSError("disk full")

    monkeypatch.setattr(torch, "save", interrupt)
    with pytest.raises(OSError, match="disk full"):
        model.save(path)
    assert path.read_bytes() == old
    assert set(tmp_path.iterdir()) == {path, bad, path.with_suffix(".meta.json")}


def test_legacy_transformer_uses_both_learned_offsets(tmp_path):
    net = _build_transformer(8, 2, 2, 16, 0, size=VOCAB.size, legacy=True)
    meta = {**VOCAB.metadata(), "kind": "transformer", "d_model": 8, "nhead": 2,
            "num_layers": 2, "dim_ff": 16, "dropout": 0}
    path = tmp_path / "old.pt"
    torch.save({"meta": meta, "state_dict": net.state_dict()}, path)
    loaded = models.load_model(path)
    x = torch.tensor([[0, 3, VOCAB.size], [1, 3, 5]])
    ids = torch.cat([x.new_full((2, 1), VOCAB.size + 1), x], dim=1)
    types = torch.zeros_like(ids)
    types[:, 0] = 1
    h = net.embed(ids) + net.type_embed(types)
    for layer in net.encoder.layers:
        h = layer(h, src_key_padding_mask=ids == VOCAB.size)
    torch.testing.assert_close(loaded.net(x), net.head(net.norm(h[:, 0])))


def test_historical_pair_matches_raw_forward_and_pins_order(tmp_path, monkeypatch):
    tokens = list(reversed(PINNED_VOCAB.tokens))
    (tmp_path / "vocab.json").write_text(json.dumps(tokens))
    monkeypatch.setattr(historical, "HISTORY", tmp_path)
    monkeypatch.setattr(historical, "VOCAB_HASH", hash_tokens(tokens))
    tower = "Tower Princess"
    for name, n in [(historical.ML, 6), (historical.CE, 7)]:
        cards = ["Knight", "Zap", "Fireball", "Skeletons", "Ice Spirit", "Hog Rider", "The Log"][:n]
        path = tmp_path / name
        net = _build_net(64, (256, 128), .2, size=len(tokens)).eval()
        state = net.state_dict()
        if n == 7:
            state["embed.weight"] = state["embed.weight"][:-1]
        torch.save(state, path)
        monkeypatch.setitem(historical.SHA256, name, hashlib.sha256(path.read_bytes()).hexdigest())
        logits = net(torch.tensor([[tokens.index(c) for c in [*cards, tower]]]))[0]
        for i, t in enumerate(tokens):
            if t in historical.TOWERS or t.removeprefix("Evo ") in cards:
                logits[i] = -torch.inf
        scores = logits.softmax(0) if n == 7 else logits.sigmoid()
        actual = historical.historical_scores(tuple(cards), tower)
        assert actual == pytest.approx({t: s for t, s in zip(tokens, scores.tolist())
                                        if t not in historical.TOWERS})
    historical._load.cache_clear()
    (tmp_path / "vocab.json").write_text(json.dumps(tokens[::-1]))
    with pytest.raises(ValueError, match="hash"):
        historical.historical_scores(cards, tower)
    with pytest.raises(ValueError, match="distinct"):
        historical.historical_scores(["Knight", "Evo Knight"], tower)


def test_frozen_embeddings_match_a_standalone_last_card_fit(tmp_path):
    decks = make_decks(24)
    opts = dict(device="cpu", embed_dim=8, hidden=(12,), validation_decks=decks[20:], batch=13)
    source = models.train_torch(decks[:20], seed=43, max_epochs=2, **opts)
    result = models.train_torch(decks[:20], seed=42, task="multilabel", pretrain_epochs=2,
                                max_epochs=3, **opts)
    restored = models.load_model(result.save(tmp_path / "frozen.pt"))
    for model in (result, restored):
        assert torch.equal(model.net.embed.weight, source.net.embed.weight)
        assert not model.net.embed.weight.requires_grad
        assert model.meta["n_params"] - model.meta["n_trainable_params"] == model.net.embed.weight.numel()
        assert model.meta["optimizer_steps"] == 6
        stage = model.meta["pretraining"]
        assert stage["seed"] == 43 and stage["optimizer_steps"] == 26
        assert stage["best_val_loss"] == source.meta["best_val_loss"]
        assert not torch.equal(model.net.mlp[0].weight, source.net.mlp[0].weight)


def test_cli_model_specific_options_and_records(tmp_path, monkeypatch, capsys):
    import sys
    from clash_predictor import cli
    from clash_predictor.data.dataset import save_dataset
    from clash_predictor.experiments import training as runner

    path = save_dataset(make_decks(30), tmp_path / "data.gz")
    records = []
    monkeypatch.setattr(runner, "log_result", records.append)

    def invoke(*args, expected=None):
        monkeypatch.setattr(sys, "argv", ["exp.py", "run", "--device", "cpu", "--dataset", str(path),
                                         "--max-iter", "1", "--evaluate", "validation", *args])
        assert cli.main() == expected
        return capsys.readouterr().err

    assert "use sweep" in invoke("--embed", "8,16", expected=1)
    assert "only to transformer" in invoke("--heads", "2", expected=1)
    assert "only to torch" in invoke("--backend", "transformer", "--hidden", "16", expected=1)
    assert "multilabel" in invoke("--pretrain-epochs", "2", expected=1)
    assert ".pt" in invoke("--save", "bad.pkl", expected=1)
    invoke("--backend", "transformer", "--embed", "8", "--layers", "1", "--dim-ff", "13")
    invoke("--task", "multilabel", "--hidden", "linear", "--pretrain-epochs", "1")
    tf, linear = records
    assert tf["params"]["dim_ff"] == 13 and "hidden" not in tf["params"]
    assert linear["params"]["hidden"] == () and "heads" not in linear["params"]
    assert linear["pretraining"]["examples_per_epoch"] == 8 * linear["examples_per_epoch"]
    assert linear["n_trainable_params"] < linear["n_params"]
    for rec in records:
        assert rec["model_version"] == 2 and rec["best_epoch"] == 1
        assert np.isfinite(rec["best_val_loss"])


def test_large_scoring_batches_and_input_contract():
    model = models.train_torch(make_decks(10), hidden=(12,), embed_dim=8, device="cpu", max_epochs=1)
    x = [[0, 1, PINNED_VOCAB.indices["Tower Princess"]]] * 4097
    p = model.score_contexts(x)
    assert p.shape == (4097, PINNED_VOCAB.size)
    np.testing.assert_allclose(p[0], p[-1], atol=1e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_fused_embedding_sum_matches_cpu_with_repeats_and_padding():
    net = _build_net(5, (), 0., size=9)
    x = torch.tensor([[2, 1, 4], [4, 9, 2], [9, 3, 9]])
    expected = net(x)
    expected.sum().backward()
    gradients = [p.grad.clone() for p in net.parameters()]
    net.zero_grad(set_to_none=True)
    actual = net.cuda()(x.cuda())
    actual.sum().backward()
    torch.testing.assert_close(actual.cpu(), expected)
    for param, grad in zip(net.parameters(), gradients):
        torch.testing.assert_close(param.grad.cpu(), grad)


@pytest.mark.parametrize("field, bad", [
    ("train_target_ids", [0] * 8),
    ("train_input_ids", [-1]),
    ("train_input_ids", list(range(VOCAB.size))),
    ("train_target_ids", [VOCAB.indices[c] for c in CARDS[:-1]]),
])
def test_training_coverage_must_agree_with_roles_and_mode(field, bad):
    ids = [VOCAB.indices[c] for c in CARDS]
    meta = {**VOCAB.metadata(), "train_target_ids": ids,
            "train_input_ids": [*ids, VOCAB.indices["West"]], field: bad}
    with pytest.raises(ValueError, match="training"):
        models.TorchModel(_build_net(4, (), 0., size=VOCAB.size), meta)

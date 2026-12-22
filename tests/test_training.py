"""Training policy, accounting, validation parity and real interruption recovery."""

import sys
from dataclasses import replace

import numpy as np
import pytest
import torch

from clash_predictor import cli, models
from clash_predictor.data.dataset import save_dataset
from clash_predictor.experiments import evaluation, training as runner
from clash_predictor.experiments.benchmark import _configuration
from clash_predictor.models import TrainingOptions, train_torch, train_transformer
from clash_predictor.models import training
from clash_predictor.models.mlp import _build_net
from tests.decks import DECK, VOCAB, make_decks


def test_schedule_endpoints_and_decay_groups():
    opts = TrainingOptions(optimizer="adamw", weight_decay=.04, warmup_steps=2, schedule="cosine")
    assert [opts.learning_rate(1, i, 4) for i in range(1, 5)] == pytest.approx([.5, 1, .505, .01])
    cold = replace(opts, warmup_steps=0)
    assert cold.learning_rate(.2, 1, 1) == .2
    assert cold.learning_rate(1, 1, 2) == 1
    assert cold.learning_rate(1, 2, 2) == .01
    net = _build_net(4, (7,), .2)
    net.embed.requires_grad_(False)
    opt = opts.build_optimizer(net, .003)
    assert isinstance(opt, torch.optim.AdamW)
    decay = {p: g["weight_decay"] for g in opt.param_groups for p in g["params"]}
    assert net.embed.weight not in decay
    assert decay == {p: .04 if p.ndim > 1 else 0 for p in net.mlp.parameters()}


@pytest.mark.parametrize("change", [
    {"optimizer": "invalid"}, {"schedule": "invalid"}, {"monitor": "test"},
    {"min_delta": float("nan")}, {"weight_decay": -1}, {"clip_grad": 0},
    {"precision": "bf16"}, {"precision": "fp8"}, {"micro_batch": 0}, {"micro_batch": 10000},
    {"val_batch": -1}, {"warmup_steps": 2}, {"warmup_steps": -1}, {"masks_per_deck": 2},
])
def test_bad_options(change):
    with pytest.raises(ValueError):
        train_torch(make_decks(5), device="cpu", max_epochs=1, training=TrainingOptions(**change))


@pytest.mark.parametrize("task", ["loo", "multilabel"])
def test_micro_batch_uses_true_example_weights_and_clips_once(task, monkeypatch):
    decks = make_decks(17)
    args = dict(embed_dim=8, hidden=(), dropout=0, batch=13, device="cpu", task=task,
                validation_decks=decks[15:], max_epochs=1)
    masks = 3 if task == "multilabel" else 1
    opts = TrainingOptions(clip_grad=.001, masks_per_deck=masks, schedule="cosine")
    direct = train_torch(decks[:15], training=opts, **args)
    norms = []
    clip = torch.nn.utils.clip_grad_norm_

    def capture(*args, **kwargs):
        norm = clip(*args, **kwargs)
        norms.append(norm.item())
        return norm

    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", capture)
    micro = train_torch(decks[:15], training=replace(opts, micro_batch=5), **args)
    for p, q in zip(direct.net.parameters(), micro.net.parameters()):
        torch.testing.assert_close(p, q, atol=2e-6, rtol=1e-5)
    row, = micro.meta["history"]
    assert row["train_loss"] == pytest.approx(direct.meta["history"][0]["train_loss"])
    assert row["max_grad_norm"] == max(norms) > .001
    assert row["optimizer_steps"] == len(norms) == (6 if masks == 3 else 10)
    assert row["last_lr"] == pytest.approx(1e-5)
    assert micro.meta["examples_per_epoch"] == (45 if masks == 3 else 120)


@pytest.mark.parametrize("task", ["loo", "multilabel"])
def test_recall_monitor_matches_report_across_holes_variants_and_ties(task):
    alt = dict(DECK, cards=["I", *DECK["cards"][1:]])
    missing = dict(DECK, tower_troop="unknown")
    holdout = [alt, missing, DECK, alt, DECK]
    opts = TrainingOptions(monitor="mean_recall", val_batch=2)
    model = train_torch([DECK] * 5, validation_decks=holdout, evo_mode="both", task=task,
                        vocabulary=VOCAB, embed_dim=5, hidden=(), max_epochs=3,
                        training=opts, device="cpu")
    report = evaluation.full_report(model, holdout)
    best = model.meta["history"][model.meta["best_epoch"] - 1]
    assert best["mean_recall"] == model.meta["best_score"] == report["mean_recall"]
    assert best["recall_by_hidden"] == [report[f"recall_h{h}"] for h in range(1, 8)]
    assert report["n_unseen_targets"] > 0 and report["n_skipped_decks"] == 1
    # Force exact ties on every possible label, also exercising the streaming fallback.
    for p in model.net.parameters():
        p.detach().zero_()
    packed = evaluation.PackedDecks(holdout, "both", VOCAB)
    val = training.Validation(packed, task == "multilabel", opts, torch.device("cpu"))
    val.cache = None
    measured = val.measure(model.net, packed.labels.torch_candidates("cpu"),
                           torch.tensor(model.support), torch.tensor(np.argsort(VOCAB.tokens)), training._loss)
    assert measured["mean_recall"] == evaluation.full_report(model, holdout)["mean_recall"]


def test_patience_tracks_monitor_separately_from_loss_and_warmup(monkeypatch):
    def fit(budget):
        metrics = iter(zip([.5, .4, .45, .500001, .5], [4., 3., 1., 2., 2.]))

        def controlled(*args):
            recall, loss = next(metrics)
            return dict(mean_recall=recall, val_loss=loss, val_precision1=.5)

        monkeypatch.setattr(training.Validation, "measure", controlled)
        return train_torch(make_decks(8), device="cpu", max_epochs=budget, patience=2, hidden=(),
                           training=TrainingOptions(monitor="mean_recall", warmup_steps=3))

    result = fit(10)
    assert result.meta["epochs"] == 5 and result.meta["stop_reason"] == "early_stopping"
    assert result.meta["best_epoch"] == 4 and result.meta["best_val_loss"] == 1.
    assert result.meta["selected_val_loss"] == 2.
    for p, q in zip(result.net.parameters(), fit(4).net.parameters()):
        assert torch.equal(p, q)


def _trajectory(meta):
    return [{k: v for k, v in row.items() if k not in ("examples_per_s", "train_s", "validation_s")}
            for row in meta["history"]]


@pytest.mark.parametrize("kind,interrupt", [("loo", 1), ("transformer", 2), ("transfer", 1),
                                            ("transfer", 2), ("transfer", 3), ("transfer", 5)])
def test_resume_is_exact_and_isolates_global_rng(tmp_path, kind, interrupt):
    data = make_decks(19)
    path = tmp_path / "epoch.train"
    trainer = train_transformer if kind == "transformer" else train_torch
    arch = dict(d_model=8, nhead=2, num_layers=2) if kind == "transformer" else dict(embed_dim=8, hidden=(9,))
    if kind == "transfer":
        arch.update(pretrain_epochs=2)
    opts = TrainingOptions(optimizer="adamw", weight_decay=.1, warmup_steps=2, schedule="cosine",
                           deterministic=True, monitor="mean_recall", micro_batch=9,
                           masks_per_deck=1 if kind == "loo" else 2)
    kwargs = dict(device="cpu", batch=15, max_epochs=3, task="loo" if kind == "loo" else "multilabel",
                  validation_decks=data[15:], training=opts, **arch)
    count = 0

    def stop(message):
        nonlocal count
        if message.startswith("epoch"):
            count += 1
            if count == interrupt:
                raise KeyboardInterrupt

    state = torch.random.get_rng_state()
    mode = torch.get_deterministic_debug_mode()
    with pytest.raises(KeyboardInterrupt):
        trainer(data[:15], log=stop, state_path=path, **kwargs)
    assert torch.equal(state, torch.random.get_rng_state())
    assert torch.get_deterministic_debug_mode() == mode
    resumed = trainer(data[:15], state_path=path, resume=True, **kwargs)
    reference = trainer(data[:15], **kwargs)
    assert torch.equal(state, torch.random.get_rng_state())
    assert _trajectory(resumed.meta) == _trajectory(reference.meta)
    if kind == "transfer":
        assert _trajectory(resumed.meta["pretraining"]) == _trajectory(reference.meta["pretraining"])
    assert resumed.meta["best_epoch"] == reference.meta["best_epoch"]
    assert resumed.meta["optimizer_steps"] == reference.meta["optimizer_steps"]
    for a, b in zip(resumed.net.parameters(), reference.net.parameters()):
        assert torch.equal(a, b)


def test_atomic_recovery_rejects_mismatched_data_and_config(tmp_path, monkeypatch):
    rows = make_decks(15)
    path = tmp_path / "run.train"
    opts = dict(device="cpu", max_epochs=3, state_path=path, hidden=())
    save = torch.save

    def fail_second(payload, file):
        if len(payload["progress"]["history"]) == 2:
            file.write(b"incomplete")
            raise OSError("disk full")
        save(payload, file)

    with monkeypatch.context() as scoped:
        scoped.setattr(torch, "save", fail_second)
        with pytest.raises(OSError, match="disk full"):
            train_torch(rows, **opts)
    assert list(tmp_path.iterdir()) == [path]
    assert len(torch.load(path, weights_only=True)["progress"]["history"]) == 1
    with pytest.raises(ValueError, match="already exists"):
        train_torch(rows, **opts)
    for data, overrides in [(rows[::-1], {}), ([dict(rows[0], id="new"), *rows[1:]], {}),
                            (rows, {"lr": .1}), (rows, {"training": TrainingOptions(optimizer="adamw")})]:
        with pytest.raises(ValueError, match="differs"):
            train_torch(data, **opts, resume=True, **overrides)
    assert train_torch(rows, resume=True, **opts).meta["epochs"] == 3
    state = torch.load(path, weights_only=True)
    state["progress"]["stale"] += 1
    torch.save(state, path)
    with pytest.raises(ValueError, match="digest"):
        train_torch(rows, resume=True, **opts)


def test_resume_preserves_stale_epochs_and_best_before_interruption(tmp_path, monkeypatch):
    rows = make_decks(12)
    args = dict(device="cpu", batch=17, hidden=(), max_epochs=8, patience=2)
    scores = iter([1., 2., 3., 1.])

    def controlled(*args):
        return dict(val_loss=next(scores), val_precision1=.5)

    def stop(message):
        if message.startswith("epoch   2"):
            raise KeyboardInterrupt

    monkeypatch.setattr(training.Validation, "measure", controlled)
    path = tmp_path / "stale.train"
    with pytest.raises(KeyboardInterrupt):
        train_torch(rows, state_path=path, log=stop, **args)
    model = train_torch(rows, state_path=path, resume=True, **args)
    first = train_torch(rows, **{**args, "max_epochs": 1})
    assert model.meta["epochs"] == 3 and model.meta["best_epoch"] == 1
    assert model.meta["stop_reason"] == "early_stopping"
    for p, q in zip(model.net.parameters(), first.net.parameters()):
        assert torch.equal(p, q)


def test_mask_passes_are_independent_and_replay_across_batch_sizes():
    from clash_predictor.vocab import PINNED_VOCAB
    data = evaluation.PackedDecks(make_decks(17), "default", PINNED_VOCAB)
    settings = training.task_settings("multilabel", mask_seed=19)

    def contexts(batch, passes):
        batches = training.training_batches(data, settings, batch, None, 2, passes, torch.device("cpu"))
        return [(x[x != data.size].tolist(), y[y != data.size].tolist())
                for inputs, targets in batches for x, y in zip(inputs, targets)]

    contexts3 = contexts(4, 3)
    assert contexts3 == contexts(9, 3)
    assert contexts3[:17] == contexts(17, 1)
    assert contexts3[:17] != contexts3[17:34] != contexts3[34:]


def test_cli_policy_defaults_sweeps_and_recovery(tmp_path, monkeypatch):
    path = save_dataset(make_decks(30), tmp_path / "data.gz")
    monkeypatch.setattr(runner, "MODEL_DIR", tmp_path)
    monkeypatch.setattr(runner, "RESULTS_LOG", tmp_path / "results.jsonl")

    def invoke(cmd, *extra):
        monkeypatch.setattr(sys, "argv", ["exp.py", cmd, "--dataset", str(path), "--max-iter", "1",
                                         "--device", "cpu", "--embed", "8", *extra])
        return cli.main()

    args = ("--backend", "transformer", "--layers", "1", "--monitor", "mean_recall")
    assert invoke("run", *args, "--state", "tf.train") is None
    assert invoke("run", *args, "--resume", "tf.train", "--save", "tf.pt") is None
    assert invoke("run", *args, "--last-only") == 1
    assert invoke("sweep", "--optimizer", "adam,adamw", "--hidden", "linear",
                  "--weight-decay", ".01", "--save", "net{index}.pt") is None
    tf, resumed, a, b = runner.read_results()
    assert tf["evaluated"] == "validation" and tf["history"] == resumed["history"]
    assert tf["params"]["lr"] == .001 and tf["params"]["dropout"] == .2
    assert tf["best_score"] == tf["metrics"]["mean_recall"]
    assert resumed["resumed"] and models.load_model(tmp_path / "tf.pt").meta["history"] == tf["history"]
    assert a["params"]["lr"] == .001 and a["params"]["dropout"] == .2
    assert a["training"]["optimizer"] == "adam" and b["training"]["optimizer"] == "adamw"
    assert _configuration(models.load_model(tmp_path / "net1.pt").meta) != _configuration(
        models.load_model(tmp_path / "net2.pt").meta)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_autocast_recovery_retains_float_weights(tmp_path):
    if torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("requires native BF16")
    data = make_decks(24)
    opts = dict(device="cuda", d_model=16, num_layers=2, batch=13, max_epochs=2,
                state_path=tmp_path / "cuda.train", task="multilabel",
                training=TrainingOptions(precision="bf16", clip_grad=1.))
    state = torch.cuda.get_rng_state()

    def stop(message):
        if message.startswith("epoch"):
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        train_transformer(data, log=stop, **opts)
    model = train_transformer(data, resume=True, **opts)
    assert torch.equal(state, torch.cuda.get_rng_state())
    assert model.meta["epochs"] == 2
    assert all(p.dtype == torch.float32 and p.device.type == "cpu" for p in model.net.parameters())
    assert np.isfinite(model.meta["best_val_loss"])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_fast_mlp_fused_relu_dropout_and_mask_table():
    from clash_predictor.models.fast_mlp import _FusedReLUDropout, _get_mask_table

    dev = torch.device("cuda", 0)
    table = _get_mask_table(dev)
    assert table.shape == (1960, 8) and table.dtype == torch.bool
    for h in range(1, 8):
        block = table[(h - 1) * 280:h * 280]
        assert torch.all(block.sum(dim=1) == 8 - h)
        # Every subset of size 8-h appears with equal multiplicity.
        bits = (block.long() * (1 << torch.arange(8, device=dev))).sum(dim=1)
        _, counts = torch.unique(bits, return_counts=True)
        assert torch.all(counts == counts[0])

    x = torch.randn(64, 128, device=dev, requires_grad=True)
    g = torch.randn_like(x)
    y = _FusedReLUDropout.apply(x.clone(), 0.1)
    y.backward(g)
    expected_grad = torch.where(y > 0, g / 0.9, 0.0)
    torch.testing.assert_close(x.grad, expected_grad)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("precision", ["fp32", "bf16", "fp8"])
@pytest.mark.parametrize("evo_mode", ["default", "ignore", "both"])
def test_fast_mlp_cuda_graph_precision_modes_and_recovery(tmp_path, precision, evo_mode):
    cap = torch.cuda.get_device_capability()
    if precision == "bf16" and cap[0] < 8:
        pytest.skip("requires native BF16")
    if precision == "fp8" and cap < (8, 9):
        pytest.skip("requires native FP8")
    # 72 decks with batch=16 triggers n_full=4 -> CUDA Graph capture + rem=8 tail batch.
    data = make_decks(80)
    train_d, val_d = data[:72], data[72:]
    state_path = tmp_path / f"fast_{precision}_{evo_mode}.train"
    opts = TrainingOptions(optimizer="adamw", weight_decay=0.01, schedule="cosine",
                           warmup_steps=2, clip_grad=1.0, masks_per_deck=2, precision=precision)
    kwargs = dict(device="cuda", embed_dim=32, hidden=(64, 32), dropout=0.1, batch=16,
                  max_epochs=2, task="multilabel", evo_mode=evo_mode,
                  validation_decks=val_d, training=opts, state_path=state_path)
    state_rng = torch.cuda.get_rng_state()

    def stop(message):
        if message.startswith("epoch"):
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        train_torch(train_d, log=stop, **kwargs)
    assert torch.equal(state_rng, torch.cuda.get_rng_state())
    model = train_torch(train_d, resume=True, **kwargs)
    assert torch.equal(state_rng, torch.cuda.get_rng_state())
    assert model.meta["epochs"] == 2
    assert model.meta["optimizer_steps"] == 2 * 2 * 5
    assert all(p.dtype == torch.float32 and p.device.type == "cpu" for p in model.net.parameters())
    assert not model.net.embed.weight[model.net.embed.padding_idx].any()
    assert np.isfinite(model.meta["best_val_loss"])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("game_mode", ["embedding", "binary"])
def test_fast_mlp_cuda_game_modes_linear_and_frozen_embed(game_mode):
    from clash_predictor.data.splitting import Corpus, DeckView

    raw = [{**d, "type": "pathOfLegend" if i % 2 else "PvP"} for i, d in enumerate(make_decks(80))]
    corpus = Corpus(raw)
    train_v = DeckView(corpus, np.arange(72))
    val_v = DeckView(corpus, np.arange(72, 80))
    precision = "bf16" if torch.cuda.get_device_capability()[0] >= 8 else "fp32"
    opts = TrainingOptions(optimizer="adamw", weight_decay=0.01, precision=precision)
    model = train_torch(train_v, validation_decks=val_v, device="cuda", task="multilabel",
                        embed_dim=16, hidden=(32,), batch=16, max_epochs=2,
                        game_mode=game_mode, hidden_weights=[0, 0, 2, 0, 0, 0, 0], training=opts)
    assert model.meta["epochs"] == 2 and np.isfinite(model.meta["best_val_loss"])
    assert not model.net.embed.weight[model.net.embed.padding_idx].any()
    # Also test linear (hidden=()) and pretrain_epochs (frozen embeddings) on CUDA fast path.
    if game_mode == "embedding":
        frozen = train_torch(train_v, validation_decks=val_v, device="cuda", task="multilabel",
                             embed_dim=16, hidden=(), batch=16, pretrain_epochs=1, max_epochs=2,
                             training=opts)
        assert not frozen.net.embed.weight.requires_grad
        assert frozen.meta["epochs"] == 2 and np.isfinite(frozen.meta["best_val_loss"])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_fast_mlp_fp8_exact_multiple_of_batch():
    if torch.cuda.get_device_capability() < (8, 9):
        pytest.skip("requires native FP8")
    # N=64 with batch=16 gives rem==0, exercising the reserved FP8 refresh tail path.
    data = make_decks(72)
    opts = TrainingOptions(optimizer="adamw", weight_decay=0.01, precision="fp8", masks_per_deck=2)
    model = train_torch(data[:64], validation_decks=data[64:], device="cuda", task="multilabel",
                        embed_dim=128, hidden=(128, 128), dropout=0.1, batch=16, max_epochs=2,
                        training=opts)
    assert model.meta["epochs"] == 2 and model.meta["optimizer_steps"] == 16
    assert np.isfinite(model.meta["best_val_loss"])

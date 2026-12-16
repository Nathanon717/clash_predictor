"""Protocol invariants independent of model quality or a local dataset."""

from itertools import combinations

import numpy as np
import pytest

from clash_predictor import models
from clash_predictor.data import encoding as enc
from clash_predictor.data.splitting import Corpus, DeckView
from clash_predictor.data.task import LabelSpace, task_settings
from clash_predictor.experiments import evaluation
from clash_predictor.prediction.inference import score_partial
from clash_predictor.prediction.retrieval import predict
from clash_predictor.vocab import Vocabulary, strip_evo


CARDS = ["Evo[2] A", "Evo B", "C", "D", "E", "F", "G", "H"]
DECK = {"cards": CARDS, "tower_troop": "West"}
TOKENS = list("ABCDEFGHI") + ["Evo A", "Evo[2] A", "Evo B", "Evo C"]
VOCAB = Vocabulary({"tokens": ["East", *reversed(TOKENS), "West"],
                    "tower_troops": ["West", "East"], "playable_tokens": TOKENS,
                    "variant_policy": "levels"})


def names(row, vocab=VOCAB):
    return [vocab.tokens[i] for i in row if i != vocab.size]


def partial(cards):
    return {"cards": cards, "tower_troop": "West"}


@pytest.mark.parametrize("mode", ["default", "both", "ignore"])
def test_all_254_nontrivial_masks_partition_card_families(mode):
    packed = enc.PackedDecks([DECK], mode, VOCAB)
    cards = list(map(strip_evo, CARDS)) if mode == "ignore" else CARDS
    for h in range(1, 8):
        subsets = list(combinations(range(8), h))
        # Ranks apply to canonical base order A..H.
        draws = np.array([[int(i in subset) for i in range(8)] for subset in subsets])
        x, y = packed.masked(np.repeat(packed.rows, len(draws), axis=0), draws, h)
        assert y.shape == (len(subsets), h)
        assert x.dtype == y.dtype == np.int64
        valid = packed.labels.sparse_candidates(enc.sparse_contexts(x, VOCAB.size))
        for ctx, labels, allowed, subset in zip(x, y, valid, subsets):
            hidden = {cards[i] for i in subset}
            shown = set(cards) - hidden
            extras = {strip_evo(c) for c in shown} if mode == "both" else set()
            assert sorted(names(ctx)) == sorted(shown | extras | {"West"})
            assert set(names(labels)) == hidden
            assert allowed[labels].all()
            assert set(names(np.flatnonzero(allowed))) == {
                t for t in TOKENS if strip_evo(t) not in set(map(strip_evo, shown))
                and (mode != "ignore" or strip_evo(t) == t)
            }


@pytest.mark.parametrize("mode", ["default", "both", "ignore"])
def test_packed_matches_reference_and_partial_inputs(mode):
    data = [DECK, partial(CARDS[::-1]), partial(["A", "B", *CARDS[2:]])]
    packed = enc.PackedDecks(iter(data), mode, VOCAB)
    assert packed.rows.nbytes == 9 * len(data)
    expected = enc.encode_sequences(data, mode, VOCAB)
    seqs = [(x[x != packed.size].tolist(), y) for xs, ys in packed.batches(5)
            for x, y in zip(xs, ys)]
    assert seqs == expected
    shuffled = [(x[x != packed.size].tolist(), y)
                for xs, ys in packed.batches(7, np.random.default_rng(42)) for x, y in zip(xs, ys)]
    assert sorted(shuffled) == sorted(expected)
    sparse, targets = enc.encode_sparse(iter(data), mode, VOCAB)
    assert sparse.has_canonical_format and (sparse.data == 1).all()
    for i, (ctx, target) in enumerate(expected):
        assert sorted(ctx) == sparse[i].indices.tolist() and target == targets[i]

    class Capture:
        vocabulary, meta, kind = VOCAB, {"evo_mode": mode}, "torch"

        def score_contexts(self, x):
            return [row[row != packed.size].tolist() for row in x]

    contexts = [partial(d["cards"][:i] + d["cards"][i+1:]) for d in data for i in range(8)]
    assert score_partial(Capture(), contexts) == [ctx for ctx, _ in expected]


def test_masks_reproducible_across_batch_sizes_slot_order_and_mappings():
    def masks(batch, seed, deck=DECK, vocab=VOCAB, weights=None):
        data = enc.PackedDecks([deck] * 100, "both", vocab)
        return [(names(x, vocab), names(y, vocab))
                for xs, ys in data.masked_batches(batch, np.random.default_rng(seed), hidden_weights=weights)
                for x, y in zip(xs, ys)]

    expected = masks(13, 45)
    other = Vocabulary({"tokens": sorted(VOCAB.tokens), "tower_troops": ["East", "West"],
                        "playable_tokens": TOKENS})
    assert masks(1, 45, partial(CARDS[::-1]), other) == expected
    assert masks(64, 46) != expected
    assert {len(y) for x, y in expected} == set(range(1, 8))
    assert {len(y) for x, y in masks(3, 42, weights=[0, 0, 2, 0, 0, 0, 0])} == {3}


@pytest.mark.parametrize("weights", [[], [0] * 7, [-1] * 7, [np.nan] * 7, [np.inf] * 7, [1] * 8])
def test_bad_mask_settings(weights):
    with pytest.raises(ValueError, match="weights"):
        task_settings("multilabel", hidden_weights=weights)
    with pytest.raises(ValueError, match="multilabel"):
        task_settings("loo", hidden_weights=weights)


def test_roles_coverage_and_padding_boundary():
    wide = Vocabulary({"cards": [str(i) for i in range(255)], "evolutions": [], "tower_troops": ["T"]})
    data = [{"cards": list("12345678"), "tower_troop": t} for t in ["T", "2"]]
    packed = enc.PackedDecks(data, "default", wide)
    assert packed.rows.dtype == np.uint16 and packed.rows[0, 8] == 255
    assert packed.unsupported == {"2"}
    assert enc.encode_sparse([], vocabulary=wide)[0].shape == (0, 256)
    for bad in ["Evo[0] A", "Evo[1] A", "Evo[02] A", "Evo Evo A", "East"]:
        assert enc.unsupported_tokens([bad], "West", "ignore", VOCAB)
    assert not enc.unsupported_tokens(["Evo[10] A"], "West", "ignore", VOCAB)
    with pytest.raises(ValueError, match="evolution mode"):
        enc.deck_indices(["A"], "West", "oops", VOCAB)
    with pytest.raises(ValueError, match="base"):
        Vocabulary({"tokens": ["A", "Evo A", "Evo Evo A", "T"],
                    "playable_tokens": ["A", "Evo A", "Evo Evo A"], "tower_troops": ["T"]})


def test_partial_rejects_malformed_and_unsupported_instead_of_dropping_features():
    class Model:
        meta, vocabulary = {}, VOCAB

    for bad in [None, {}, partial([]), partial(CARDS), partial("A"), partial([None]),
                partial(["A", "Evo[2] A"]), partial(["Evo A", "Evo[2] A"]),
                partial(["West"]), partial(["J"]), {"cards": ["A"], "tower_troop": "B"}]:
        with pytest.raises(ValueError):
            score_partial(Model(), [bad])
    with pytest.raises(ValueError, match="differs"):
        score_partial(Model(), [partial(["A"])], "both")
    assert predict(["A"], "West", [DECK], vocabulary=VOCAB) == ("no match", [])
    source, results = predict(["A"], "West", [DECK], vocabulary=VOCAB, retrieval_evo="ignore")
    assert source == "retrieval" and results == [(c, 1.) for c in "BCDEFGH"]


class Oracle:
    """The eight actual tokens tie. Tower, base extras and decoy score zero."""
    meta, vocabulary, kind = {"evo_mode": "both"}, VOCAB, "torch"

    def score_contexts(self, x):
        allowed = LabelSpace(VOCAB, "both").sparse_candidates(enc.sparse_contexts(x, VOCAB.size))
        return allowed * np.array([float(c in CARDS) for c in VOCAB.tokens])


def test_recall_counts_every_hidden_label_and_uses_actual_denominators():
    data = [DECK, partial(["X", *CARDS[1:]]), partial(CARDS[:-1]), DECK]
    report = evaluation.full_report(Oracle(), iter(data))
    assert report["n_samples"] == 16 and report["n_contexts_per_reveal"] == 6
    assert report["n_invalid_decks"] == report["n_unsupported_decks"] == 1
    assert report["unsupported_tokens"] == ["X"]
    assert report["top1"] == report["mean_recall"] == 1 and report["ece"] == 0
    for h in range(1, 8):
        assert report[f"precision1_h{h}"] == report[f"recall_h{h}"] == 1
        assert report[f"robust@k{8-h}"] == min(1., 5/h)
    empty = evaluation.full_report(Oracle(), data[1:3])
    assert empty["mean_recall"] is empty["precision1_h7"] is empty["top1"] is None
    for kw in (dict(ks=[8]), dict(ks=[0]), dict(n_contexts=0)):
        with pytest.raises(ValueError):
            evaluation.robustness_curve(Oracle(), [DECK], **kw)


def test_ties_use_names_and_zero_never_fills_shortlist():
    p = np.zeros((1, VOCAB.size))
    p[0, [VOCAB.indices["C"], VOCAB.indices["B"]]] = .5
    ranked = evaluation._rank(p, 3, VOCAB)[0]
    assert names(ranked[:2]) == ["B", "C"] and ranked[2] == -1
    assert p.sum() == 1


def test_projection_disagreement_cannot_silently_change_labels():
    c = Corpus([DECK], {"mapping": {"variant_policy": "legacy"}})
    with pytest.raises(ValueError, match="variant policy"):
        evaluation.full_report(Oracle(), DeckView(c, np.arange(1)))
    base = Vocabulary({**VOCAB.export(), "variant_policy": "base"})
    assert not enc.encode_sequences([DECK], "default", base)
    assert len(enc.encode_sequences([DECK], "ignore", base)) == 8


def test_bce_and_ce_gradients_exclude_illegal_logits():
    torch = pytest.importorskip("torch")
    from clash_predictor.models.base import _loss

    # Last column is not eligible. The second BCE row has one sentinel pad.
    allowed = torch.tensor([[True, True, True, False], [True, False, True, False]])
    logits = torch.zeros((2, 4), requires_grad=True)
    bce = _loss(logits, allowed, torch.tensor([[0, 1], [2, 4]]))
    assert bce.item() == pytest.approx(np.log(2))
    bce.backward()
    np.testing.assert_allclose(logits.grad.numpy(), [[-1/12, -1/12, 1/12, 0], [1/8, 0, -1/8, 0]])
    logits.grad = None
    ce = _loss(logits, allowed, torch.tensor([1, 0]))
    assert ce.item() == pytest.approx((np.log(3) + np.log(2)) / 2)
    ce.backward()
    assert torch.all(logits.grad[~allowed] == 0)


@pytest.mark.parametrize("kind,task", [("torch", "multilabel"), ("transformer", "multilabel"),
                                       ("torch", "loo"), ("sklearn", "loo")])
def test_scores_round_trip_and_match_live_prediction(tmp_path, kind, task):
    decks = [DECK, partial(["A", "B", *CARDS[2:]]), partial(["Evo A", "B", *CARDS[2:]])] * 6
    kwargs = dict(evo_mode="both", vocabulary=VOCAB, batch=7, validation_decks=decks[:2])
    if kind == "sklearn":
        model = models.train_sklearn(decks, **kwargs, max_iter=1, hidden=(8,))
    else:
        pytest.importorskip("torch")
        opts = (dict(embed_dim=8, hidden=(8,)) if kind == "torch"
                else dict(d_model=8, nhead=2, num_layers=1))
        model = getattr(models, "train_" + kind)(decks, **kwargs, **opts, task=task, max_epochs=1)
    path = model.save(tmp_path / ("m.pkl" if kind == "sklearn" else "m.pt"))
    restored = models.load_model(path)
    assert restored.meta["task"] == task
    p, y = restored.proba([DECK])
    assert names(y) == CARDS
    contexts = [partial(CARDS[:i] + CARDS[i+1:]) for i in range(8)]
    np.testing.assert_allclose(p, score_partial(model, contexts), atol=1e-6)
    partials = [partial(CARDS[:i]) for i in range(1, 8)]
    scores = score_partial(restored, partials)
    reversed_cards = [partial(d["cards"][::-1]) for d in partials]
    np.testing.assert_allclose(scores, score_partial(model, reversed_cards), atol=1e-6)
    assert score_partial(restored, []).shape == (0, VOCAB.size)
    for i, row in enumerate(scores, 1):
        excluded = set(VOCAB.towers) | {"I", "Evo C"}
        excluded.update(c for c in TOKENS if strip_evo(c) in set(map(strip_evo, CARDS[:i])))
        assert all(row[VOCAB.indices[t]] == 0 for t in excluded)
        assert np.isfinite(row).all() and (row > 0).any()
    if task == "loo":
        np.testing.assert_allclose(scores.sum(1), 1, atol=1e-6)
    else:
        assert not np.allclose(scores.sum(1), 1)
    report = evaluation.full_report(restored, [partial([*CARDS[:-1], "I"])])
    assert report["n_unseen_targets"] == 1
    assert report["n_unseen_input_samples"] == 7
    alerts = []
    score_partial(restored, [{"cards": ["I"], "tower_troop": "East"}], notice=alerts.append)
    assert alerts and "East, I" in alerts[0]
    assert report["top5"] == pytest.approx(7/8)
    with pytest.raises(ValueError, match="differs"):
        restored.proba(decks, "ignore")


def test_masks_stay_paired_across_coverage_and_batch_boundaries(monkeypatch):
    class Capture(Oracle):
        def __init__(self):
            self.inputs = []

        def score_contexts(self, x):
            self.inputs.extend(names(row) for row in x)
            return super().score_contexts(x)

    decks = [DECK] * 8
    reference = Capture()
    evaluation.robustness_curve(reference, decks, ks=[2])
    decks[2] = partial(["Missing", *CARDS[1:]])
    split = Capture()
    original = evaluation._batches
    monkeypatch.setattr(evaluation, "_batches", lambda rows: original(rows, size=2))
    evaluation.robustness_curve(split, iter(decks), ks=[2])
    assert split.inputs == reference.inputs[:6] + reference.inputs[9:]
    view = DeckView(Corpus(decks), np.arange(len(decks)))
    compact = Capture()
    evaluation.robustness_curve(compact, view, ks=[2])
    assert compact.inputs == split.inputs


def test_cli_multilabel_training_eval_and_predict(tmp_path, monkeypatch, capsys):
    import sys
    pytest.importorskip("torch")
    from clash_predictor import cli
    from clash_predictor.data.dataset import save_dataset
    from clash_predictor.experiments import training

    path = save_dataset([DECK] * 25, tmp_path / "decks.gz", meta=VOCAB.metadata())
    monkeypatch.setattr(training, "RESULTS_LOG", tmp_path / "experiments.jsonl")
    monkeypatch.setattr(training, "MODEL_DIR", tmp_path)

    def invoke(*args, expected=None):
        monkeypatch.setattr(sys, "argv", ["exp.py", *map(str, args)])
        assert cli.main() == expected
        capture = capsys.readouterr()
        return capture.err if expected else capture.out

    options = ["--dataset", path, "--vocab", "dataset", "--task", "multilabel", "--evo", "both",
               "--mask-seed", 30, "--hidden-weights", "4,3,2,1,1,1,1", "--embed", 8,
               "--hidden", 8, "--max-iter", 1]
    model = tmp_path / "multi.pt"
    assert "mean_recall=" in invoke("run", *options, "--save", model.name, "--evaluate", "validation")
    record, = training.read_results()
    saved = models.load_model(model)
    for key in ["mask_seed", "hidden_weights", "task", "task_version", "train_target_ids"]:
        assert saved.meta[key] == record[key]
    assert record["mask_seed"] == 30 and record["hidden_weights"] == [4, 3, 2, 1, 1, 1, 1]
    assert record["metrics"]["mean_recall"] == 1
    assert record["examples_per_epoch"] == record["n_train_scored"]
    assert record["optimizer_steps"] == record["epochs"] == 1
    assert "mean_recall" in invoke("eval", "--dataset", path, "--model", model, "--partition", "validation")
    assert "multilabel" in invoke("list", "--task", "multilabel", "--sort", "mean_recall", "--stale-ok")
    assert invoke("predict", "--model", model, "--seen", *CARDS[:7], "--tower", "West").endswith("  H\n")
    assert "requires" in invoke("run", *options, "--backend", "sklearn", expected=1)
    sweep = invoke("sweep", *options, "--evo", "both,ignore")
    assert sweep.count("Ranked by mean_recall") == 2
    assert "base targets" in sweep and "exact targets" in sweep
    pool = tmp_path / "pool.gz"
    invoke("split", "--dataset", path, "--train-out", pool, "--evo", "ignore")
    assert invoke("predict", "--dataset", pool, "--seen", *CARDS[1:], "--tower", "West").endswith("  A\n")


def test_legacy_logits_condition_on_legal_candidates_and_respect_ignore():
    torch = pytest.importorskip("torch")
    from clash_predictor.models.mlp import _build_net

    net = _build_net(4, (), 0., size=VOCAB.size)
    with torch.no_grad():
        for param in net.parameters():
            param.zero_()
        # A tower, a collapsed level and a seen variant would win a raw softmax.
        net.mlp[-1].bias[[VOCAB.indices[c] for c in ("West", "Evo B", "Evo[2] A")]] = 1000
    legacy = models.TorchModel(net, {**VOCAB.metadata(), "evo_mode": "ignore"})
    p = score_partial(legacy, [partial(["Evo[9] A"])])[0]
    assert set(names(np.flatnonzero(p))) == set("BCDEFGHI")
    np.testing.assert_allclose(p[p > 0], 1/8)
    with pytest.raises(ValueError, match="task version"):
        models.TorchModel(net, {**legacy.meta, "task_version": 100})


def test_unseen_input_counts_distinguish_tower_and_extra_base():
    class Limited(Oracle):
        meta = {**Oracle.meta, "train_input_ids": [VOCAB.indices[c] for c in [*CARDS, "A", "B"]]}

    # Every mask has the tower, which is absent from the model's training set.
    assert evaluation.full_report(Limited(), [DECK])["n_unseen_input_samples"] == 8

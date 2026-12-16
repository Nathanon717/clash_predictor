"""Bounded evaluation of last-card accuracy and partial-deck retrieval."""

from itertools import islice

import numpy as np

from clash_predictor.data.encoding import PackedDecks
from clash_predictor.data.splitting import DeckView
from clash_predictor.data.task import EVAL_SEED, model_mode
from clash_predictor.prediction.inference import score_encoded_contexts, score_packed
from clash_predictor.vocab import Vocabulary


def _rank(probs, k, vocabulary=None):
    """Match predict's descending score, alphabetical ties and positive scores only."""
    width = min(k, probs.shape[1])
    order = (np.argsort(vocabulary.tokens) if isinstance(vocabulary, Vocabulary)
             else np.arange(probs.shape[1]))
    scores = np.ascontiguousarray(probs[:, order])
    rows = np.arange(len(scores))
    ranked = np.empty((len(scores), width), dtype=np.int64)
    for i in range(width):
        best = scores.argmax(axis=1)
        ranked[:, i] = np.where(scores[rows, best] > 0, order[best], -1)
        scores[rows, best] = 0
    return ranked


def basic_metrics(model, test_decks, evo_mode=None):
    report = full_report(model, test_decks, evo_mode, robustness=False)
    return {k: report[k] for k in ("top1", "top3", "top5", "n_samples")}


def calibration_error(model, test_decks, evo_mode=None, bins=10):
    return full_report(model, test_decks, evo_mode, robustness=False, bins=bins)["ece"]


def _batches(rows, size=512):
    if isinstance(rows, DeckView):
        for start in range(0, len(rows), size):
            yield DeckView(rows.corpus, rows.indices[start:start + size])
    else:
        rows = iter(rows)
        while batch := list(islice(rows, size)):
            yield batch


class _Robustness:
    """Independent random stream per reveal count, shared across models and batch sizes."""

    def __init__(self, ks, n_contexts=3, seed=EVAL_SEED):
        ks = tuple(ks)
        if not ks or any(type(k) is not int or not 1 <= k <= 7 for k in ks):
            raise ValueError("expected reveal counts from 1 to 7")
        if type(n_contexts) is not int or n_contexts < 1:
            raise ValueError("n_contexts must be positive")
        self.rngs = {k: np.random.default_rng([seed, k]) for k in ks}
        self.hits = {k: np.zeros(3, dtype=np.int64) for k in ks}
        self.n_contexts = n_contexts
        self.n = 0

    def add(self, model, packed):
        rows = np.repeat(packed.rows, self.n_contexts, axis=0)
        self.n += len(rows)
        for k, rng in self.rngs.items():
            # Draw even for skipped rows to pair masks on the common population.
            draws = rng.random((packed.n_input, self.n_contexts, 8))
            if not len(rows):
                continue
            if packed.positions is not None:
                draws = draws[packed.positions]
            h = 8 - k
            x, y = packed.masked(rows, draws.reshape(-1, 8), h)
            probs = score_encoded_contexts(model, x)
            top = _rank(probs, max(h, 5), model.vocabulary)
            correct = (top[:, :, None] == y[:, None, :]).any(axis=2)
            self.hits[k] += [correct[:, 0].sum(), correct[:, :h].sum(), correct[:, :5].sum()]

    def report(self, *, detailed=False):
        result = {}
        for k, (first, matched, five) in self.hits.items():
            h = 8 - k
            result[f"robust@k{k}"] = float(five / (self.n * h)) if self.n else None
            if detailed:
                result[f"precision1_h{h}"] = float(first / self.n) if self.n else None
                result[f"recall_h{h}"] = float(matched / (self.n * h)) if self.n else None
        return result


def robustness_curve(model, test_decks, ks=(2, 4, 6), n_contexts=3, seed=EVAL_SEED, evo_mode=None):
    """Expected top-five hit on a uniform hidden target, averaging all hidden labels."""
    mode = model_mode(model.meta, evo_mode)
    robust = _Robustness(ks, n_contexts, seed)
    for batch in _batches(test_decks):
        robust.add(model, PackedDecks(batch, mode, model.vocabulary, allow_empty=True))
    return robust.report()


def full_report(model, test_decks, evo_mode=None, robustness=True, *, bins=10):
    """Compute global calibration bins and coverage over one pass through the holdout."""
    mode = model_mode(model.meta, evo_mode)
    vocab = getattr(model, "vocabulary", None)
    if type(bins) is not int or bins < 1:
        raise ValueError("bins must be positive")
    hits = dict.fromkeys((1, 3, 5), 0)
    robust = _Robustness(range(1, 7)) if robustness else None
    residual = np.zeros(bins)
    edges = np.linspace(0, 1, bins + 1)
    total = n = invalid = unseen = unseen_inputs = 0
    names = set()
    seen_ids = model.meta.get("train_target_ids")
    input_ids = model.meta.get("train_input_ids")
    for batch in _batches(test_decks):
        total += len(batch)
        if isinstance(vocab, Vocabulary) and hasattr(model, "score_contexts"):
            packed = PackedDecks(batch, mode, vocab, allow_empty=True)
            probs, y = score_packed(model, packed)
            if input_ids is not None:
                # A lone unseen card is a feature in seven of the eight LOO rows.
                missing = ~np.isin(packed.rows, input_ids)
                unseen_inputs += int((8 * missing.any(axis=1)
                                      - ((missing.sum(axis=1) == 1) & ~missing[:, 8])).sum())
            invalid += packed.invalid
            names.update(packed.unsupported)
            if robust:
                robust.add(model, packed)
        else:
            # Compatibility for external LOO estimators exposing only proba().
            if robust:
                raise ValueError("partial evaluation requires a vocabulary and context scorer")
            probs, y = model.proba(batch, mode)
        if not len(y):
            continue
        n += len(y)
        if seen_ids is not None:
            unseen += int((~np.isin(y, seen_ids)).sum())
        ranked = _rank(probs, 5, vocab)
        correct = ranked == y[:, None]
        for k in hits:
            hits[k] += int(correct[:, :k].any(axis=1).sum())
        confidence = probs.max(axis=1)
        index = np.searchsorted(edges[1:-1], confidence, side="right")
        residual += np.bincount(index, weights=correct[:, 0] - confidence.astype(float), minlength=bins)

    m = {f"top{k}": count / n if n else None for k, count in hits.items()}
    m.update(n_samples=n, ece=float(abs(residual).sum() / n) if n else None,
             n_input_decks=total, n_scored_decks=n // 8, n_skipped_decks=total - n // 8,
             n_invalid_decks=invalid, n_unsupported_decks=total - n // 8 - invalid,
             n_unseen_input_samples=unseen_inputs if input_ids is not None else None,
             unsupported_tokens=sorted(names), n_unseen_targets=unseen if seen_ids is not None else None)
    if robust:
        m.update(robust.report(detailed=True))
        # All eight last-card masks are already scored exactly.
        m.update(recall_h1=m["top1"], precision1_h1=m["top1"], **{"robust@k7": m["top5"]})
        m["mean_recall"] = sum(m[f"recall_h{h}"] for h in range(1, 8)) / 7 if n else None
        m["n_contexts_per_reveal"] = robust.n
        m["eval_mask_seed"] = EVAL_SEED
    return m

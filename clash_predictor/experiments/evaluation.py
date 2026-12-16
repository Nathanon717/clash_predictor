# eval.py — held-out metrics for a trained model.
#
# Every run reports the full set; which one to optimize is a later decision.
#   top1 / top3 / top5   leave-one-out accuracy on held-out decks
#   robust@k             top-5 accuracy given only k revealed cards (+ tower)
#   ece                  expected calibration error of the top prediction

from itertools import islice

import numpy as np

from clash_predictor.data.dataset import is_deck_record
from clash_predictor.data.encoding import iter_encoded_decks, unsupported_tokens
from clash_predictor.prediction.inference import score_encoded_contexts


def _topk_hits(probs, y, k):
    k = min(k, probs.shape[1])
    top = np.argpartition(probs, -k, axis=1)[:, -k:]
    return (top == np.asarray(y)[:, None]).any(axis=1)


def basic_metrics(model, test_decks, evo_mode=None):
    probs, y = model.proba(test_decks, evo_mode)
    return _accuracy(probs, y)


def _accuracy(probs, y):
    if not len(y):
        return {"top1": None, "top3": None, "top5": None, "n_samples": 0}
    return {
        "top1": float(_topk_hits(probs, y, 1).mean()),
        "top3": float(_topk_hits(probs, y, 3).mean()),
        "top5": float(_topk_hits(probs, y, 5).mean()),
        "n_samples": int(len(y)),
    }


def calibration_error(model, test_decks, evo_mode=None, bins=10):
    probs, y = model.proba(test_decks, evo_mode)
    return _calibration(probs, y, bins)


def _calibration(probs, y, bins=10):
    if not len(y):
        return None
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    correct = (pred == y).astype(float)
    edges = np.linspace(0, 1, bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf >= lo) & (conf < hi if hi < 1 else conf <= hi)
        if m.sum():
            ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(ece)


def _batches(rows, size=512):
    rows = iter(rows)
    while batch := list(islice(rows, size)):
        yield batch


class _Robustness:
    """Seed each reveal count independently so batches do not change the masks."""
    def __init__(self, ks=(2, 4, 6), n_contexts=3, seed=0):
        self.rngs = {k: np.random.default_rng([seed, k]) for k in ks}
        self.hits = dict.fromkeys(self.rngs, 0)
        self.n_contexts = n_contexts
        self.n = 0

    def add(self, model, decks, evo_mode):
        valid = list(iter_encoded_decks(decks, evo_mode, model.vocabulary))
        if not valid:
            return
        self.n += len(valid) * self.n_contexts
        for k, rng in self.rngs.items():
            contexts, targets = [], []
            for cards, tower, extras in valid:
                for _ in range(self.n_contexts):
                    perm = rng.permutation(8)
                    revealed = perm[:k]
                    contexts.append([cards[i] for i in revealed] + [tower]
                                    + [extras[i] for i in revealed if extras[i] is not None])
                    targets.append(cards[perm[k]])
            probs = score_encoded_contexts(model, contexts)
            self.hits[k] += int(_topk_hits(probs, targets, 5).sum())

    def report(self):
        return {f"robust@k{k}": count / self.n if self.n else None
                for k, count in self.hits.items()}


def robustness_curve(model, test_decks, ks=(2, 4, 6), n_contexts=3, seed=0, evo_mode=None):
    """Top-5 hits on a random hidden target after k reveals, in bounded batches."""
    evo_mode = model.meta.get("evo_mode", "default") if evo_mode is None else evo_mode
    robust = _Robustness(ks, n_contexts, seed)
    for batch in _batches(test_decks):
        robust.add(model, batch, evo_mode)
    return robust.report()


def full_report(model, test_decks, evo_mode=None, robustness=True):
    """Aggregate counts and calibration bins globally, never average batch ECEs."""
    evo_mode = model.meta.get("evo_mode", "default") if evo_mode is None else evo_mode
    hits = dict.fromkeys((1, 3, 5), 0)
    robust = _Robustness() if robustness else None
    residual = np.zeros(10)
    edges = np.linspace(0, 1, 11)
    total = n = invalid = unsupported = 0
    names = set()
    for batch in _batches(test_decks):
        probs, y = model.proba(batch, evo_mode)
        total += len(batch)
        n += len(y)
        if len(y):
            for k in hits:
                hits[k] += int(_topk_hits(probs, y, k).sum())
            confidence = probs.max(axis=1)
            correct = probs.argmax(axis=1) == y
            bins = np.searchsorted(edges[1:-1], confidence, side="right")
            residual += np.bincount(bins, weights=correct - confidence.astype(float), minlength=10)
        if robust:
            robust.add(model, batch, evo_mode)
        if len(y) != 8 * len(batch):
            for deck in batch:
                if not is_deck_record(deck):
                    invalid += 1
                    continue
                missing = unsupported_tokens(deck["cards"], deck["tower_troop"], evo_mode,
                                             model.vocabulary)
                unsupported += bool(missing)
                names.update(missing)
    m = {f"top{k}": count / n if n else None for k, count in hits.items()}
    m.update(n_samples=n, ece=float(abs(residual).sum() / n) if n else None,
             n_input_decks=total, n_scored_decks=n // 8, n_skipped_decks=total - n // 8,
             n_invalid_decks=invalid, n_unsupported_decks=unsupported,
             unsupported_tokens=sorted(names))
    if robust:
        m.update(robust.report())
    return m

# eval.py — held-out metrics for a trained model.
#
# Every run reports the full set; which one to optimize is a later decision.
#   top1 / top3 / top5   leave-one-out accuracy on held-out decks
#   robust@k             top-5 accuracy given only k revealed cards (+ tower)
#   ece                  expected calibration error of the top prediction

import numpy as np

from clash_predictor.data.dataset import is_deck_record
from clash_predictor.data.encoding import iter_encoded_decks, unsupported_tokens
from clash_predictor.prediction.inference import score_encoded_contexts


def _topk_hits(probs, y, k):
    k = min(k, probs.shape[1])
    top = np.argpartition(probs, -k, axis=1)[:, -k:]
    return np.array([y[i] in top[i] for i in range(len(y))])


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


def robustness_curve(model, test_decks, ks=(2, 4, 6), n_contexts=3, seed=0, evo_mode=None):
    """Top-5 accuracy as a function of how many cards are already revealed.

    Builds a partial
    'deck' of the revealed cards; targets are drawn from the hidden remainder.
    """
    evo_mode = model.meta.get("evo_mode", "default") if evo_mode is None else evo_mode
    rng = np.random.default_rng(seed)
    valid = list(iter_encoded_decks(test_decks, evo_mode, model.vocabulary))

    out = {}
    for k in ks:
        contexts, targets = [], []
        for cards, tower, extras in valid:
            for _ in range(n_contexts):
                perm = rng.permutation(8)
                revealed = perm[:k]
                contexts.append([cards[i] for i in revealed] + [tower]
                                + [extras[i] for i in revealed if extras[i] is not None])
                targets.append(cards[perm[k]])
        probs = score_encoded_contexts(model, contexts)
        out[f"robust@k{k}"] = float(_topk_hits(probs, targets, 5).mean()) if targets else None
    return out


def full_report(model, test_decks, evo_mode=None, robustness=True):
    evo_mode = model.meta.get("evo_mode", "default") if evo_mode is None else evo_mode
    probs, y = model.proba(test_decks, evo_mode)
    m = _accuracy(probs, y)
    m["ece"] = _calibration(probs, y)
    n_scored = len(y) // 8
    m.update(n_input_decks=len(test_decks), n_scored_decks=n_scored,
             n_skipped_decks=len(test_decks) - n_scored)
    if m["n_skipped_decks"] > 0:
        unsupported, invalid, names = 0, 0, set()
        for deck in test_decks:
            if not is_deck_record(deck):
                invalid += 1
                continue
            missing = unsupported_tokens(deck["cards"], deck["tower_troop"], evo_mode, model.vocabulary)
            unsupported += bool(missing)
            names.update(missing)
        m.update(n_invalid_decks=invalid, n_unsupported_decks=unsupported,
                 unsupported_tokens=sorted(names))
    else:
        m.update(n_invalid_decks=0, n_unsupported_decks=0, unsupported_tokens=[])
    del probs, y
    if robustness:
        m.update(robustness_curve(model, test_decks, evo_mode=evo_mode))
    return m

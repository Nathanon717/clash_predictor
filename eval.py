# eval.py — held-out metrics for a trained model.
#
# Every run reports the full set; which one to optimize is a later decision.
#   top1 / top3 / top5   leave-one-out accuracy on held-out decks
#   robust@k             top-5 accuracy given only k revealed cards (+ tower)
#   ece                  expected calibration error of the top prediction

import numpy as np

from vocab import token_to_idx, idx_to_token, vocab_size


def _topk_hits(probs, y, k):
    k = min(k, probs.shape[1])
    top = np.argpartition(probs, -k, axis=1)[:, -k:]
    return np.array([y[i] in top[i] for i in range(len(y))])


def basic_metrics(model, test_decks, evo_mode="default"):
    probs, y = model.proba(test_decks, evo_mode)
    return {
        "top1": float(_topk_hits(probs, y, 1).mean()),
        "top3": float(_topk_hits(probs, y, 3).mean()),
        "top5": float(_topk_hits(probs, y, 5).mean()),
        "n_samples": int(len(y)),
    }


def calibration_error(model, test_decks, evo_mode="default", bins=10):
    probs, y = model.proba(test_decks, evo_mode)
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


def robustness_curve(model, test_decks, ks=(2, 4, 6), n_contexts=3, seed=0):
    """Top-5 accuracy as a function of how many cards are already revealed.

    Builds synthetic partial-reveal decks and reuses model.proba by faking a
    'deck' of the revealed cards; targets are drawn from the hidden remainder.
    """
    rng = np.random.default_rng(seed)
    valid = []
    for d in test_decks:
        try:
            p = [token_to_idx[c] for c in d["cards"]]
            t = token_to_idx[d["tower_troop"]]
        except (KeyError, TypeError):
            continue
        if len(p) == 8:
            valid.append((p, t))

    out = {}
    for k in ks:
        decks_k, targets = [], []
        for p, t in valid:
            for _ in range(n_contexts):
                perm = rng.permutation(8)
                revealed = [p[i] for i in perm[:k]]
                target = p[perm[k]]
                # pad revealed up to 7 by repeating is wrong; instead pass a deck
                # whose 'cards' are the revealed ones + placeholders we then mask
                decks_k.append({
                    "cards": [idx_to_token[i] for i in revealed],
                    "tower_troop": idx_to_token[t],
                    "_target": target,
                })
                targets.append(target)
        probs = _proba_partial(model, decks_k)
        hits = _topk_hits(probs, np.array(targets), 5)
        out[f"robust@k{k}"] = float(hits.mean())
    return out


def _proba_partial(model, decks):
    """Score partial decks: multi-hot the revealed cards + tower, one row each."""
    idxs_list = []
    for d in decks:
        ctx = [token_to_idx[c] for c in d["cards"]] + [token_to_idx[d["tower_troop"]]]
        idxs_list.append(ctx)

    if model.kind == "sklearn":
        from scipy.sparse import csr_matrix
        r, c = [], []
        for i, ctx in enumerate(idxs_list):
            for j in set(ctx):
                r.append(i)
                c.append(j)
        X = csr_matrix((np.ones(len(r), np.float32), (r, c)),
                       shape=(len(idxs_list), vocab_size), dtype=np.float32)
        if X.shape[1] != model.clf.n_features_in_:
            X = X[:, : model.clf.n_features_in_]
        p = model.clf.predict_proba(X)
        full = np.zeros((p.shape[0], vocab_size), dtype=np.float32)
        full[:, model.clf.classes_] = p
        return full
    else:
        logits = model._batched_logits(idxs_list)
        logits -= logits.max(axis=1, keepdims=True)
        e = np.exp(logits)
        return e / e.sum(axis=1, keepdims=True)


def full_report(model, test_decks, evo_mode="default", robustness=True):
    m = basic_metrics(model, test_decks, evo_mode)
    m["ece"] = calibration_error(model, test_decks, evo_mode)
    if robustness:
        m.update(robustness_curve(model, test_decks))
    return m

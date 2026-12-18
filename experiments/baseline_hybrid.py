"""Baseline v1 with retrieval first. Run from repo root after experiments.baseline.

For each reveal count, a context goes to exact pooled retrieval when at least
k training observations contain every revealed card, otherwise to the mean of
the three baseline v1 seeds' recall. k = 0 means the model alone. The route
for each reveal count is chosen on validation and then applied to test.

Two retrieval pools: "model" is the 553,654 decks the model trained on, "all"
is every Ranked and Trophy Road deck from 10 to 16 December (2.3M). Both end
before validation. Uses the same contexts as experiments.baseline.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from experiments import baseline as b
from experiments import mode_scale
from experiments.mode_results import paired

OUT = b.OUT / "hybrid"
KEY = "e128_h2048-1024_d0.1_lr0.003_b2048_adamw_wd0.01_cosine_w1000"
SEEDS = (11, 22, 33)
KS = (1, 2, 3, 5, 10, 20, 50)
POOLS = ("model", "all")


def score(data, split, pool):
    from clash_predictor.data.encoding import PackedDecks
    from clash_predictor.data.splitting import DeckView
    from clash_predictor.experiments.evaluation import RevealMetrics
    from clash_predictor.experiments.references import References
    from clash_predictor.models.mlp import TorchModel
    out = OUT / f"{split}_{pool}.npz"
    if out.exists():
        return
    if pool == "model":
        train = data.train
    else:
        train = DeckView(data.corpus, np.concatenate([data.pools[m, d] for m in mode_scale.TARGETS
                                                      for d in mode_scale.DAYS]))
    times = data.corpus.data["time"]
    assert times[train.indices].max() < times[data.val.indices].min()
    refs = References(PackedDecks(train, "default", data.vocab))
    models = [TorchModel.load(b.OUT / "models" / f"{KEY}_s{s}.pt", device="cuda") for s in SEEDS]
    ks = KS if split == "val" else (1,)
    n = len(getattr(data, split))
    # recall[k] holds per-deck recall by reveal count, averaged over seeds; k = 0 is the model alone.
    recall = {k: np.empty((n, 7)) for k in (0, *ks)}
    match, model_hit, retrieval_hit = (np.empty(7) for _ in range(3))
    for r, x, y in data.contexts(split):
        per_k = {k: [] for k in recall}
        hits, retrieval_recall = [], []
        for s in range(0, len(x), 8192):
            xs, ys = x[s:s + 8192], y[s:s + 8192]
            scores, support = refs.score(xs, with_support=True)
            support = support["retrieval"]
            hits.append(support > 0)
            retrieval_recall.append(RevealMetrics(r).add(scores["retrieval"], ys, data.vocab, calibrate=True))
            outputs = [m.score_contexts(xs) for m in models]
            for k in recall:
                use = support >= k if k else np.zeros(len(xs), bool)
                per_k[k].append(np.mean([RevealMetrics(r).add(np.where(use[:, None], scores["retrieval"], p), ys,
                                                              data.vocab, calibrate=True) for p in outputs], axis=0))
        hit = np.concatenate(hits)
        model = np.concatenate(per_k[0])
        for k, parts in per_k.items():
            recall[k][:, r - 1] = np.concatenate(parts).reshape(n, -1).mean(1)
        match[r - 1] = hit.mean()
        model_hit[r - 1] = model[hit].mean() if hit.any() else np.nan
        retrieval_hit[r - 1] = np.concatenate(retrieval_recall)[hit].mean() if hit.any() else np.nan
        print(f"  {split} {pool} reveal {r}: {100 * hit.mean():.1f}% matched", flush=True)
    view = getattr(data, split)
    np.savez(out, ks=np.array([0, *ks]), recall=np.stack([recall[k] for k in (0, *ks)]), match=match,
             model_hit=model_hit, retrieval_hit=retrieval_hit, owners=data.corpus.data["owner"][view.indices])


def report():
    lines = {}
    for pool in POOLS:
        with np.load(OUT / f"val_{pool}.npz") as v, np.load(OUT / f"test_{pool}.npz") as t:
            vk, vr = list(v["ks"]), 100 * v["recall"]
            tk, tr = list(t["ks"]), 100 * t["recall"]
            groups = np.unique(t["owners"], return_inverse=True)[1]
            route = [vk[int(np.argmax(vr[:, :, r].mean(axis=1)))] for r in range(7)]
            if any(k not in tk for k in route):
                raise SystemExit(f"test was scored only for k in {tk}; the validation route needs {route}")
            model = tr[tk.index(0)]
            arms = {"retrieval first": tr[tk.index(1)],
                    "validation route": np.stack([tr[tk.index(k), :, r] for r, k in enumerate(route)], axis=1)}
            print(f"\npool {pool}: route by reveal count (0 = model, k = retrieval with at least k matches): {route}")
            print(f"  validation, every k:")
            for i, k in enumerate(vk):
                print(f"    k={k:<3d} {vr[i].mean():7.3f}  " + " ".join(f"{x:6.2f}" for x in vr[i].mean(axis=0)))
            print(f"  test       mean     change  95% interval        reveal 1..7")
            print(f"    model             {model.mean():7.3f}            " + " ".join(f"{x:6.2f}" for x in model.mean(axis=0)))
            for name, arm in arms.items():
                d, lo, hi = paired(arm.mean(axis=1) - model.mean(axis=1), groups)
                print(f"    {name:16s} {arm.mean():7.3f} {d:+7.3f} [{lo:+.3f}, {hi:+.3f}] "
                      + " ".join(f"{x:6.2f}" for x in arm.mean(axis=0)))
            print("  test match %       " + " ".join(f"{100 * x:6.1f}" for x in t["match"]))
            print("  matched: model     " + " ".join(f"{100 * x:6.2f}" for x in t["model_hit"]))
            print("  matched: retrieval " + " ".join(f"{100 * x:6.2f}" for x in t["retrieval_hit"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", nargs="?", default="all", choices=("all", "report"))
    args = parser.parse_args()
    if args.action == "all":
        OUT.mkdir(parents=True, exist_ok=True)
        data = b.Data()
        data.pools = mode_scale.load()[1]
        for split in ("val", "test"):
            for pool in POOLS:
                score(data, split, pool)
    report()

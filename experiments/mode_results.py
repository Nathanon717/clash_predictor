"""Summarize paired mode comparisons without publishing individual predictions."""

import argparse
import csv
import json

import numpy as np

from experiments.mode_study import ROOT, SEEDS


def paired(delta, groups):
    """Approximate paired 95% interval conditional on these fits, clustered by owner."""
    center = delta.mean()
    sums = np.bincount(groups, weights=delta - center)
    se = np.linalg.norm(sums) / len(delta)
    return center, center - 1.96 * se, center + 1.96 * se


def summarize(arms, split):
    with np.load(ROOT / f"balanced_{SEEDS[0]}.{split}.npz") as reference:
        ids = reference["ids"]
        owners = reference["owners"]
    assert len(np.unique(ids)) == len(ids)
    groups = np.unique(owners, return_inverse=True)[1]
    print(split, len(ids), "rows", len(np.unique(owners)), "owners")

    def read(arm):
        scores, calibration = [], []
        for seed in SEEDS:
            path = ROOT / f"{arm}_{seed}.{split}.npz"
            with np.load(path) as run:
                np.testing.assert_array_equal(run["ids"], ids)
                np.testing.assert_array_equal(run["owners"], owners)
                recall = run["recall"]
            metrics = json.loads(path.with_suffix(".json").read_text())
            expected = [metrics[str(r)]["recall_at_hidden"] for r in range(1, 8)]
            np.testing.assert_allclose(recall.mean(axis=0), expected)
            scores.append(100 * recall)
            calibration.append(100 * np.mean([m["ece"] for m in metrics.values()]))
        return np.stack(scores), np.mean(calibration)

    baseline, _ = read("balanced")
    rows = []
    for arm in arms:
        runs, ece = read(arm)
        recall = runs.mean(axis=0)
        ranked, ladder = recall.reshape(2, -1).mean(axis=1)
        delta = (runs - baseline).mean(axis=2)
        diff, low, high = paired(delta.mean(axis=0), groups)
        row = dict(arm=arm, ranked=ranked, ladder=ladder, mean=recall.mean(), delta=diff,
                   low=low, high=high, ece=ece)
        row.update({f"delta_{seed}": d for seed, d in zip(SEEDS, delta.mean(axis=1))})
        row.update({f"reveal_{r}": value for r, value in enumerate(recall.mean(axis=0), 1)})
        rows.append(row)
        print(arm.ljust(16), " ".join(f"{n:6.3f}" for n in list(row.values())[1:11]))
    with (ROOT / f"{split}.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("val", "test"))
    parser.add_argument("arms", nargs="+")
    args = parser.parse_args()
    summarize(args.arms, args.split)

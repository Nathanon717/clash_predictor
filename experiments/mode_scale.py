"""Full-scale game mode study, trained to a plateau. Run from repo root.

The 16 December study fixed 40,000 decks and 6,400 updates. This one combines
the 2M broad crawl with the 17 December Trophy Road and Ranked crawls:

  train       December 10 to 16 UTC
  validation  December 17, 00:00 to 05:00 UTC, 10,000 decks per mode
  test        December 17, 05:00 to 12:35 UTC, 25,000 decks per mode
              (the Trophy Road crawl ends at 12:35, so both modes share it)

Arm ranked-NN draws NN% Ranked and the rest Trophy Road. Every ranked-NN arm
has the same size and the same daily totals: each day holds as many decks as
that day has Trophy Road decks, so ranked-0 uses all of them once. Arm "all"
uses every training deck of both modes once.

Every fit gets the same maximum update budget, validates about every 2,000
updates and stops when validation loss stops improving.
"""

import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np

from clash_predictor.data.splitting import Corpus, DeckView
from experiments.mode_results import paired
from experiments.mode_study import vocabulary

OUT = Path("experiments/local/modes_scale")
POOL = OUT / "pool.gz"  # shared data, even when --out moves the models
SOURCES = (Path("data/datasets/broad_20261216.json.gz"),
           Path("data/datasets/ladder_20261217.json.gz"),
           Path("data/datasets/ranked_20261217.json.gz"))
TYPES = {"pathOfLegend": "ranked", "PvP": "ladder"}
TARGETS = ("ranked", "ladder")
DAYS = tuple(f"2026-12-{day}" for day in range(10, 17))
HOLDOUT = {"val": ("2026-12-17", "2026-12-17T05", 10_000),
           "test": ("2026-12-17T05", "2026-12-17T12:35:06", 25_000)}
ARMS = ("ranked-0", "ranked-15", "ranked-25", "ranked-35", "ranked-50", "ranked-75",
        "ranked-95", "ranked-100", "all")
REFERENCE = "ranked-50"
SEEDS = (11, 22, 33)
BUDGET = 300_000       # maximum optimizer updates per fit
EPOCH_UPDATES = 2_000  # validation cadence in updates
PATIENCE = 10          # validations without improvement (about 20,000 updates)


def prepare():
    """Write one pool of Ranked and Trophy Road rows from all three crawls."""
    POOL.parent.mkdir(parents=True, exist_ok=True)
    end = HOLDOUT["test"][1]
    counts = {}
    with gzip.open(POOL.with_suffix(".tmp"), "wb", compresslevel=2) as dst:
        for path in SOURCES:
            seen = counts[path.name] = {}
            with gzip.open(path) as src:
                header = json.loads(next(src))
                assert header["vocab_hash"] == "674a698a818d", path
                for line in src:
                    row = json.loads(line)
                    stamp = row["id"].split("_")[1]
                    when = f"{stamp[:4]}-{stamp[4:6]}-{stamp[6:8]}T{stamp[9:11]}:{stamp[11:13]}:{stamp[13:15]}"
                    if row["type"] not in TYPES or not "2026-12-10" <= when < end:
                        continue
                    dst.write(line)
                    key = f"{TYPES[row['type']]} {when[:10]}"
                    seen[key] = seen.get(key, 0) + 1
    POOL.with_suffix(".tmp").replace(POOL)
    (POOL.parent / "sources.json").write_text(json.dumps(counts, indent=2, sort_keys=True))
    print(json.dumps(counts, indent=2, sort_keys=True), flush=True)


def load():
    def rows():
        with gzip.open(POOL) as src:
            for line in src:
                row = json.loads(line)
                row["type"] = TYPES[row["type"]]
                yield row

    corpus = Corpus(rows())
    assert not corpus.counts["invalid"] and not corpus.counts["missing_player_time"], corpus.counts
    dates = corpus.data["time"].astype("datetime64[ms]")
    days = dates.astype("datetime64[D]")
    modes = corpus.data["battle_type"]
    pools = {}
    for mode in TARGETS:
        selected = modes == corpus.types.index(mode)
        for day in DAYS:
            pools[mode, day] = np.flatnonzero(selected & (days == np.datetime64(day)))
        for split, (start, end, size) in HOLDOUT.items():
            ix = np.flatnonzero(selected & (dates >= np.datetime64(start)) & (dates < np.datetime64(end)))
            pools[mode, split] = np.sort(np.random.default_rng(42).choice(ix, size, replace=False))
    print(corpus.counts, {m: [len(pools[m, d]) for d in DAYS] for m in TARGETS}, flush=True)
    return corpus, pools


def holdout(corpus, pools, split):
    return DeckView(corpus, np.concatenate([pools[m, split] for m in TARGETS]))


def sample(corpus, pools, arm, seed):
    parts = []
    for i, day in enumerate(DAYS):
        ranked, ladder = pools["ranked", day], pools["ladder", day]
        if arm == "all":
            parts += [ranked, ladder]
            continue
        n = len(ladder)
        k = round(n * int(arm.split("-")[1]) / 100)
        rng = np.random.default_rng([seed, i])
        if k > len(ranked):
            raise ValueError(f"{day} needs {k} Ranked decks, only {len(ranked)} available")
        parts += [rng.permutation(ranked)[:k], rng.permutation(ladder)[:n - k]]
    indices = np.random.default_rng(seed).permutation(np.concatenate(parts))
    assert len(np.unique(indices)) == len(indices)
    return DeckView(corpus, indices)


def fit(arms, seeds, budget):
    from clash_predictor.models.mlp import train_torch
    from clash_predictor.models.optimization import TrainingOptions
    corpus, pools = load()
    val = holdout(corpus, pools, "val")
    test = holdout(corpus, pools, "test")
    times = corpus.data["time"]
    assert times[val.indices].max() < times[test.indices].min()
    jobs = [(seed, arm) for seed in seeds for arm in arms]
    for number, (seed, arm) in enumerate(jobs, 1):
            path = OUT / f"{arm}_{seed}.pt"
            if path.exists():
                continue
            train = sample(corpus, pools, arm, seed)
            assert times[train.indices].max() < times[val.indices].min()
            steps = -(-len(train) // 1024)
            masks = max(1, round(EPOCH_UPDATES / steps))
            epochs = -(-budget // (masks * steps))
            state = path.with_suffix(".train")
            print(f"[fit {number}/{len(jobs)}] {arm} seed {seed}: {len(train):,} decks, {masks} masks per deck, "
                  f"{masks * steps:,} updates per epoch, at most {epochs} epochs", flush=True)
            model = train_torch(train, validation_decks=val, vocabulary=vocabulary(), task="multilabel",
                                hidden=(512, 256), seed=seed, max_epochs=epochs, patience=PATIENCE,
                                training=TrainingOptions(masks_per_deck=masks), state_path=state,
                                resume=state.exists(),
                                log=lambda line: print(f"  [{arm} {seed}] {line}", flush=True))
            meta = model.meta
            meta["mode_scale"] = dict(arm=arm, decks=len(train), masks_per_deck=masks, budget=budget)
            model.save(path)
            state.unlink(missing_ok=True)
            print(f"Done {arm} {seed}: best epoch {meta['best_epoch']} of {meta['epochs']} "
                  f"({meta['stop_reason']}), {meta['optimizer_steps']:,} updates, "
                  f"{meta['train_time_s']:.0f} s", flush=True)


def score(arms, seeds, split):
    from clash_predictor.data.encoding import PackedDecks
    from clash_predictor.experiments.evaluation import Masks, RevealMetrics
    from clash_predictor.models.mlp import TorchModel
    corpus, pools = load()
    view = holdout(corpus, pools, split)
    vocab = vocabulary()
    packed = PackedDecks(view, "default", vocab)
    assert len(packed.rows) == len(view)
    masks = list(Masks().contexts(packed))
    for seed in seeds:
        for arm in arms:
            path = OUT / f"{arm}_{seed}.pt"
            out = path.with_suffix(f".{split}.npz")
            if out.exists() or not path.exists():
                continue
            model = TorchModel.load(path, device="cuda")
            assert model.vocabulary.tokens == vocab.tokens
            by_reveal, report = [], {}
            for r, x, y in masks:
                metrics = RevealMetrics(r)
                recalls = [metrics.add(model.score_contexts(x[s:s + 8192]), y[s:s + 8192], vocab, calibrate=True)
                           for s in range(0, len(x), 8192)]
                by_reveal.append(np.concatenate(recalls).reshape(len(view), -1).mean(1))
                report[r] = metrics.report()
            recall = np.stack(by_reveal, axis=1)
            np.savez(out, recall=recall, owners=corpus.data["owner"][view.indices],
                     ids=corpus.data["identity"][view.indices])
            out.with_suffix(".json").write_text(json.dumps(report, indent=2))
            print(arm, seed, split, round(100 * recall.mean(), 3), flush=True)


def report(arms, seeds, split):
    runs = {arm: found for arm in arms
            if (found := [p for s in seeds if (p := OUT / f"{arm}_{s}.{split}.npz").exists()])}
    if not runs:
        return
    reference = REFERENCE if REFERENCE in runs else next(iter(runs))
    with np.load(runs[reference][0]) as first:
        ids, owners = first["ids"], first["owners"]
    groups = np.unique(owners, return_inverse=True)[1]
    scores, eces = {}, {}
    for arm, paths in runs.items():
        recalls = []
        for path in paths:
            with np.load(path) as run:
                np.testing.assert_array_equal(run["ids"], ids)
                recalls.append(100 * run["recall"])
        scores[arm] = np.mean(recalls, axis=0)
        eces[arm] = 100 * np.mean([m["ece"] for p in paths
                                   for m in json.loads(p.with_suffix(".json").read_text()).values()])
    half = len(ids) // 2  # the holdout lists Ranked decks first, then Trophy Road
    lines = [["arm", "seeds", "ranked", "trophy_road", "mean", f"delta_vs_{reference}", "low", "high", "ece",
              *(f"reveal_{r}" for r in range(1, 8))]]
    for arm, s in sorted(scores.items(), key=lambda item: -item[1].mean()):
        d, lo, hi = paired(s.mean(axis=1) - scores[reference].mean(axis=1), groups)
        lines.append([arm, len(runs[arm]), s[:half].mean(), s[half:].mean(), s.mean(), d, lo, hi, eces[arm],
                      *s.mean(axis=0)])
    with open(OUT / f"{split}.csv", "w", newline="") as f:
        csv.writer(f).writerows(lines)
    print(f"\n{split}: {len(ids):,} decks, mean Recall@H %, paired owner-clustered 95% interval vs {reference}")
    print(f"{'arm':12s} {'seeds':>5s} {'ranked':>7s} {'trophy':>7s} {'mean':>7s} {'delta':>7s} {'interval':>17s} {'ece':>6s}")
    for row in lines[1:]:
        print(f"{row[0]:12s} {row[1]:5d} {row[2]:7.3f} {row[3]:7.3f} {row[4]:7.3f} {row[5]:+7.3f} "
              f"[{row[6]:+.3f}, {row[7]:+.3f}] {row[8]:6.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("prepare", "fit", "val", "test", "report", "all"))
    parser.add_argument("arms", nargs="*", default=list(ARMS))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--budget", type=int, default=BUDGET, help="maximum optimizer updates per fit")
    parser.add_argument("--out", type=Path, default=OUT, help="model and result folder (for smoke runs)")
    args = parser.parse_args()
    OUT = args.out
    OUT.mkdir(parents=True, exist_ok=True)
    if args.action == "prepare" or (args.action == "all" and not POOL.exists()):
        prepare()
    if args.action in ("fit", "all"):
        fit(args.arms, args.seeds, args.budget)
    for split in ("val", "test"):
        if args.action in (split, "all"):
            score(args.arms, args.seeds, split)
    if args.action in ("report", "all"):
        for split in ("val", "test"):
            report(args.arms, args.seeds, split)

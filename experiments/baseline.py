"""Find baseline v1 for the multilabel sum MLP. Run from repo root.

Fixed: the 17 December scale-study split (experiments/mode_scale.py), its
50/50 Ranked/Trophy Road arm drawn once with seed 11 (553,654 decks), the
multilabel task, 4 masks per deck per epoch and 46 epochs, which is
99,544 updates at batch 1,024. Every fit runs the whole budget (no early
stopping) so cosine schedules decay fully. Each fit restores its lowest
validation loss epoch. Configurations are ranked by validation Mean Recall@H.

Stages build on the best configuration found so far (coordinate descent):

  opt       learning rate x constant or cosine schedule
  capacity  hidden widths x embedding size, learning rate x0.5, x1, x2
  reg       dropout x AdamW weight decay
  batch     batch 2,048 and 4,096 at the same epochs, learning rate x1, x2, x4
  confirm   the two best configurations and the old defaults, seeds 22 and 33
  test      the winner and the old defaults on the untouched test fold

Screening uses seed 11. Seeds change initialization, dropout and masks only;
the training decks stay the same.

The published December 18 fits used FP32. New fits use FP8 where the GPU
supports it, which matched them at every reveal count (docs/baseline.md).
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from experiments import mode_scale
from experiments.mode_results import paired
from experiments.mode_study import vocabulary

OUT = Path("experiments/local/baseline")
RESULTS = OUT / "results.jsonl"
ARM, DATA_SEED = "ranked-50", 11
EPOCHS, MASKS = 46, 4
SCREEN_SEED, CONFIRM_SEEDS = 11, (22, 33)
WARMUP_EXAMPLES = 2_000 * 1024
DEFAULTS = dict(embed=64, hidden=[512, 256], dropout=0.2, lr=1e-3, batch=1024,
                optimizer="adam", weight_decay=0.0, schedule="constant", warmup=0)
STAGES = ("opt", "capacity", "reg", "batch", "confirm", "test")


def key(cfg):
    return (f"e{cfg['embed']}_h{'-'.join(map(str, cfg['hidden']))}_d{cfg['dropout']:g}_lr{cfg['lr']:.3g}"
            f"_b{cfg['batch']}_{cfg['optimizer']}_wd{cfg['weight_decay']:g}_{cfg['schedule']}_w{cfg['warmup']}")


def results():
    if not RESULTS.exists():
        return []
    return [json.loads(line) for line in RESULTS.read_text().splitlines() if line.strip()]


def ranking(seed=SCREEN_SEED):
    rows = {r["key"]: r for r in results() if r["seed"] == seed}
    return sorted(rows.values(), key=lambda r: -r["val_recall"])


def best():
    return dict(ranking()[0]["config"])


def with_(base, **changes):
    cfg = dict(base, **changes)
    if cfg["weight_decay"] == 0:
        cfg["optimizer"] = "adam"  # AdamW without decay is Adam
    cfg["warmup"] = WARMUP_EXAMPLES // cfg["batch"] if cfg["schedule"] == "cosine" else 0
    return cfg


def grid(stage):
    if stage == "opt":
        return [with_(DEFAULTS, lr=lr, schedule=s) for s in ("constant", "cosine") for lr in (3e-4, 1e-3, 3e-3, 1e-2)]
    b = best()
    if stage == "capacity":
        return [with_(b, hidden=h, embed=e, lr=b["lr"] * f) for h in ([512, 256], [1024, 512], [2048, 1024])
                for e in (64, 128) for f in (0.5, 1, 2)]
    if stage == "reg":
        return [with_(b, dropout=d, weight_decay=wd, optimizer="adamw")
                for d in (0.0, 0.1, 0.2, 0.3) for wd in (0.0, 0.01, 0.1)]
    if stage == "batch":
        return [with_(b, batch=n, lr=b["lr"] * f) for n in (2048, 4096) for f in (1, 2, 4)]
    raise ValueError(stage)


class Data:
    def __init__(self):
        self.corpus, pools = mode_scale.load()
        self.pools = pools
        self.train = mode_scale.sample(self.corpus, pools, ARM, DATA_SEED)
        self.val = mode_scale.holdout(self.corpus, pools, "val")
        self.test = mode_scale.holdout(self.corpus, pools, "test")
        times = self.corpus.data["time"]
        assert times[self.train.indices].max() < times[self.val.indices].min()
        assert times[self.val.indices].max() < times[self.test.indices].min()
        self.vocab = vocabulary()
        self.masks = {}

    def contexts(self, split):
        from clash_predictor.data.encoding import PackedDecks
        from clash_predictor.experiments.evaluation import Masks
        if split not in self.masks:
            view = getattr(self, split)
            packed = PackedDecks(view, "default", self.vocab)
            assert len(packed.rows) == len(view)
            self.masks[split] = list(Masks().contexts(packed))
        return self.masks[split]


def score(data, model, split, out, *, game_modes=None):
    """Per-deck recall at each reveal count, as in mode_scale.score."""
    from clash_predictor.experiments.evaluation import RevealMetrics
    view = getattr(data, split)
    by_reveal, report = [], {}
    for r, x, y in data.contexts(split):
        metrics = RevealMetrics(r)
        # Masks keeps every deck's draws contiguous, including all eight LOO cases.
        modes = None if game_modes is None else np.repeat(game_modes, len(x) // len(view))
        recalls = []
        for s in range(0, len(x), 8192):
            batch = slice(s, s + 8192)
            p = model.score_contexts(x[batch], game_modes=None if modes is None else modes[batch])
            recalls.append(metrics.add(p, y[batch], data.vocab, calibrate=True))
        by_reveal.append(np.concatenate(recalls).reshape(len(view), -1).mean(1))
        report[r] = metrics.report()
    recall = np.stack(by_reveal, axis=1)
    np.savez(out, recall=recall, owners=data.corpus.data["owner"][view.indices],
             ids=data.corpus.data["identity"][view.indices])
    out.with_suffix(".json").write_text(json.dumps(report, indent=2))
    return recall


def precision(device=None):
    """FP8 on Ada or newer GPUs, BF16 on Ampere, FP32 elsewhere."""
    import torch
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if dev.type != "cuda":
        return "fp32"
    capability = torch.cuda.get_device_capability(dev)
    return "fp8" if capability >= (8, 9) else "bf16" if capability[0] >= 8 else "fp32"


def train(data, cfg, seed, path, *, game_mode=None, device=None):
    from clash_predictor.models.mlp import train_torch
    from clash_predictor.models.optimization import TrainingOptions
    state = path.with_suffix(".train")
    path.parent.mkdir(parents=True, exist_ok=True)
    options = TrainingOptions(masks_per_deck=MASKS, optimizer=cfg["optimizer"], weight_decay=cfg["weight_decay"],
                              schedule=cfg["schedule"], warmup_steps=cfg["warmup"],
                              precision=precision(device))
    model = train_torch(data.train, validation_decks=data.val, vocabulary=data.vocab, task="multilabel",
                        embed_dim=cfg["embed"], hidden=tuple(cfg["hidden"]), dropout=cfg["dropout"],
                        lr=cfg["lr"], batch=cfg["batch"], seed=seed, max_epochs=EPOCHS, patience=EPOCHS + 1,
                        training=options, state_path=state, resume=state.exists(), game_mode=game_mode, device=device,
                        log=lambda line: print(f"  {line}", flush=True))
    model.save(path)
    state.unlink(missing_ok=True)
    return model


def fit(data, cfg, seed, stage):
    name = f"{key(cfg)}_s{seed}"
    if any(r["key"] == key(cfg) and r["seed"] == seed for r in results()):
        return
    path = OUT / "models" / f"{name}.pt"
    print(f"[{stage}] {name}", flush=True)
    started = time.time()
    model = train(data, cfg, seed, path)
    recall = score(data, model, "val", path.with_suffix(".val.npz"))
    meta = model.meta
    row = dict(stage=stage, key=key(cfg), seed=seed, config=cfg, val_recall=100 * recall.mean(),
               val_by_reveal=list(100 * recall.mean(axis=0)), best_epoch=meta["best_epoch"],
               epochs=meta["epochs"], updates=meta["optimizer_steps"],
               val_loss=meta.get("selected_val_loss", meta.get("best_val_loss")),
               seconds=round(time.time() - started))
    with open(RESULTS, "a") as f:
        f.write(json.dumps(row) + "\n")
    print(f"  -> val recall {row['val_recall']:.3f}, best epoch {row['best_epoch']}/{row['epochs']}, "
          f"{row['updates']:,} updates, {row['seconds']} s", flush=True)


def finalists():
    """The two best screened configurations plus the old defaults."""
    ranked = [r["config"] for r in ranking()]
    old = with_(DEFAULTS)
    return ranked[:2] + ([old] if key(old) not in {key(c) for c in ranked[:2]} else [])


def seeds_of(cfg):
    return sorted(r["seed"] for r in results() if r["key"] == key(cfg))


def summary(split="val"):
    if split == "val":
        print(f"\nScreening, seed {SCREEN_SEED}, top 15 of {len(ranking())} by validation Mean Recall@H %")
        for r in ranking()[:15]:
            print(f"  {r['val_recall']:7.3f}  {r['stage']:9s} {r['key']}  (best epoch {r['best_epoch']}, {r['seconds']} s)")
    old = key(with_(DEFAULTS))
    seeds = (SCREEN_SEED, *CONFIRM_SEEDS)

    def load(k):
        paths = [OUT / "models" / f"{k}_s{s}.{split}.npz" for s in seeds]
        if not all(p.exists() for p in paths):
            return None
        runs = []
        for p in paths:
            with np.load(p) as run:
                runs.append((100 * run["recall"], run["owners"]))
        return runs

    ref = load(old)
    if ref is None:
        return
    groups = np.unique(ref[0][1], return_inverse=True)[1]
    ref_mean = np.mean([r for r, _ in ref], axis=0).mean(axis=1)
    print(f"\n{split}: three seeds, mean +- seed std, paired owner-clustered 95% interval vs old defaults")
    for cfg in finalists():
        runs = load(key(cfg))
        if runs is None:
            continue
        per_seed = [r.mean() for r, _ in runs]
        d, lo, hi = paired(np.mean([r for r, _ in runs], axis=0).mean(axis=1) - ref_mean, groups)
        print(f"  {np.mean(per_seed):7.3f} +- {np.std(per_seed, ddof=1):.3f}  {d:+.3f} [{lo:+.3f}, {hi:+.3f}]  {key(cfg)}")


def run(stages):
    OUT.mkdir(parents=True, exist_ok=True)
    data = Data()
    for stage in stages:
        if stage in ("opt", "capacity", "reg", "batch"):
            for cfg in grid(stage):
                fit(data, cfg, SCREEN_SEED, stage)
        elif stage == "confirm":
            for cfg in finalists():
                for seed in CONFIRM_SEEDS:
                    fit(data, cfg, seed, stage)
            summary("val")
        elif stage == "test":
            from clash_predictor.models.mlp import TorchModel
            winner = None
            val_means = {key(c): np.mean([r["val_recall"] for r in results() if r["key"] == key(c)])
                         for c in finalists() if len(seeds_of(c)) == 3}
            winner = max(val_means, key=val_means.get)
            for k in {winner, key(with_(DEFAULTS))}:
                for seed in (SCREEN_SEED, *CONFIRM_SEEDS):
                    path = OUT / "models" / f"{k}_s{seed}.pt"
                    out = path.with_suffix(".test.npz")
                    if not out.exists():
                        score(data, TorchModel.load(path, device="cuda"), "test", out)
            print(f"\nWinner by three-seed validation mean: {winner}")
            summary("test")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stages", nargs="*", choices=(*STAGES, "summary"), help="default: every stage")
    args = parser.parse_args()
    if args.stages == ["summary"]:
        summary("val")
        summary("test")
    else:
        run(args.stages or list(STAGES))

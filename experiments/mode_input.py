"""Compare a summed mode embedding and a binary mode feature against Baseline v1."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from clash_predictor.data.encoding import game_mode_ids, view_digest
from clash_predictor.models.mlp import TorchModel
from experiments import baseline
from experiments.mode_results import paired


V1 = dict(embed=128, hidden=[2048, 1024], dropout=0.1, lr=0.003, batch=2048,
          optimizer="adamw", weight_decay=0.01, schedule="cosine", warmup=1000)
RATES = (0.0015, 0.003, 0.006)
VARIANTS = ("embedding", "binary")
SEEDS = (baseline.SCREEN_SEED, *baseline.CONFIRM_SEEDS)


def reference(seed):
    return baseline.OUT / "models" / f"{baseline.key(V1)}_s{seed}.pt"


def check_model(data, meta, variant, lr, seed, cfg=None):
    cfg = cfg or V1  # read at call time, so a patched V1 applies
    expected = dict(game_mode=variant, lr=lr, seed=seed, task="multilabel", mask_seed=0,
                    embed_dim=cfg["embed"], hidden=cfg["hidden"], dropout=cfg["dropout"],
                    batch=cfg["batch"], epochs=baseline.EPOCHS, evo_mode="default",
                    mapping_sha256=data.vocab.metadata()["mapping_sha256"],
                    train_sha256=view_digest(data.train), validation_sha256=view_digest(data.val))
    for k, v in expected.items():
        if meta.get(k) != v:
            raise ValueError(f"{variant or 'baseline'} seed {seed} differs on {k}")
    training = dict(optimizer=cfg["optimizer"], weight_decay=cfg["weight_decay"], schedule=cfg["schedule"],
                    warmup_steps=cfg["warmup"], masks_per_deck=baseline.MASKS, monitor="val_loss")
    if any(meta["training"][k] != v for k, v in training.items()):
        raise ValueError(f"{variant or 'baseline'} seed {seed} has different training settings")


def check_rows(view, run):
    for name, field in (("ids", "identity"), ("owners", "owner")):
        np.testing.assert_array_equal(run[name], view.corpus.data[field][view.indices])


def preflight(data):
    for view in (data.train, data.val, data.test):
        if set(np.unique(game_mode_ids(view))) != {0, 1}:
            raise ValueError("each split must include Ranked and Ladder")
    for seed in SEEDS:
        path = reference(seed)
        check_model(data, json.loads(path.with_suffix(".meta.json").read_text()), None, V1["lr"], seed)
        for split in ("val", "test"):
            scores = path.with_suffix(f".{split}.npz")
            with np.load(scores) as run:
                check_rows(getattr(data, split), run)
            if not scores.with_suffix(".json").is_file():
                raise FileNotFoundError(scores.with_suffix(".json"))
    print("Baseline v1 training data, vocabulary and paired holdouts verified.", flush=True)


def fit(data, out, variant, lr, seed, device):
    path = out / f"{variant}_lr{lr:g}_s{seed}.pt"
    if path.exists():
        model = TorchModel.load(path, device=device)
    else:
        print(f"Training {path.stem}", flush=True)
        model = baseline.train(data, dict(V1, lr=lr), seed, path, game_mode=variant, device=device)
        model.net.to(device)
    check_model(data, model.meta, variant, lr, seed)
    recall = baseline.score(data, model, "val", path.with_suffix(".val.npz"),
                            game_modes=game_mode_ids(data.val))
    score = 100 * recall.mean()
    print(f"{path.stem} validation {score:.4f}%", flush=True)
    return path, score


def read_scores(view, paths):
    recalls, calibration = [], []
    for path in paths:
        with np.load(path) as run:
            check_rows(view, run)
            recall = run["recall"]
        metrics = json.loads(path.with_suffix(".json").read_text())
        np.testing.assert_allclose(recall.mean(axis=0), [metrics[str(r)]["recall_at_hidden"] for r in range(1, 8)])
        recalls.append(100 * recall)
        calibration.extend(100 * m["ece"] for m in metrics.values())
    return np.stack(recalls), np.mean(calibration)


def summarize(view, paths):
    modes = game_mode_ids(view)
    owners = view.corpus.data["owner"][view.indices]
    slices = {"overall": np.ones(len(view), dtype=bool), "ranked": modes == 1, "ladder": modes == 0}
    scores, report = {}, {}
    for name, files in paths.items():
        runs, ece = read_scores(view, files)
        scores[name] = runs.mean(axis=0)
        report[name] = dict(by_seed=runs.mean(axis=(1, 2)).tolist(), ece=ece,
                            by_reveal=scores[name].mean(axis=0).tolist(),
                            **{k: scores[name][mask].mean() for k, mask in slices.items()})

    comparisons = {}
    pairs = [(v, "baseline") for v in VARIANTS] + [("embedding", "binary")]
    pairs += [(v, v + "_flipped") for v in VARIANTS if v + "_flipped" in scores]
    for a, b in pairs:
        diff = scores[a] - scores[b]
        row = dict(by_reveal=diff.mean(axis=0).tolist())
        for k, mask in slices.items():
            groups = np.unique(owners[mask], return_inverse=True)[1]
            row[k] = paired(diff[mask].mean(axis=1), groups)
        comparisons[f"{a} - {b}"] = row
    return dict(scores=report, differences_pp=comparisons)


def display(split, result):
    print(f"\n{split} Mean Recall@H (%) and top suggestion ECE (%)")
    print(f"{'model':20}  overall   ranked   ladder      ECE    reveals 1 through 7")
    for name, row in result["scores"].items():
        curve = " ".join(f"{r:.3f}" for r in row["by_reveal"])
        print(f"{name:20} {row['overall']:8.3f} {row['ranked']:8.3f} {row['ladder']:8.3f} {row['ece']:8.3f}    {curve}")
    print("Paired changes in percentage points [owner-clustered 95% interval]")
    for name, row in result["differences_pp"].items():
        d, low, high = row["overall"]
        print(f"{name:32} {d:+.3f} [{low:+.3f}, {high:+.3f}]")


def run(data, out, device="cuda"):
    preflight(data)
    out.mkdir(parents=True, exist_ok=True)
    summary = {"screen": {}, "selected_lr": {}, "seeds": SEEDS}
    finalists = {}
    for variant in VARIANTS:
        screen = {lr: fit(data, out, variant, lr, SEEDS[0], device) for lr in RATES}
        summary["screen"][variant] = {str(lr): s for lr, (_, s) in screen.items()}
        winner = max(screen, key=lambda lr: screen[lr][1])
        summary["selected_lr"][variant] = winner
        print(f"Selected {variant} lr={winner:g} on seed {SEEDS[0]} validation", flush=True)
        finalists[variant] = [screen[winner][0]]
        for seed in SEEDS[1:]:
            finalists[variant].append(fit(data, out, variant, winner, seed, device)[0])

    models = {"baseline": [reference(s) for s in SEEDS], **finalists}
    for split in ("val", "test"):
        paths = {k: [p.with_suffix(f".{split}.npz") for p in files] for k, files in models.items()}
        view = getattr(data, split)
        if split == "test":
            modes = game_mode_ids(view)
            for name, files in finalists.items():
                flipped = paths[name + "_flipped"] = []
                for path, target in zip(files, paths[name]):
                    model = TorchModel.load(path, device=device)
                    baseline.score(data, model, split, target, game_modes=modes)
                    flipped.append(path.with_suffix(".flipped.npz"))
                    baseline.score(data, model, split, flipped[-1], game_modes=1 - modes)
        summary[split] = summarize(view, paths)
        display(split, summary[split])
    target = out / "summary.json"
    target.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(f"Results saved to {target}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", type=Path, default=Path("experiments/local/mode_input"),
                        help="directory for resumable training states, checkpoints and scores")
    parser.add_argument("--check", action="store_true", help="verify the data and saved baseline without training")
    args = parser.parse_args()
    if not torch.cuda.is_available() and not args.check:
        parser.error("this experiment requires CUDA for the one-hour budget")
    print("Loading the frozen scale study pool...", flush=True)
    data = baseline.Data()
    if args.check:
        preflight(data)
    else:
        run(data, args.state)


if __name__ == "__main__":
    main()

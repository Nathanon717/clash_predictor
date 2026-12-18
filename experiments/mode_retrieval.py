"""Compare pooled, same-mode-only and same-mode-first retrieval on the full training pool."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from clash_predictor.data.encoding import PackedDecks, game_mode_id, game_mode_ids, view_digest
from clash_predictor.data.splitting import DeckView
from clash_predictor.data.task import EVAL_DRAWS, EVAL_SEED
from clash_predictor.experiments.evaluation import RevealMetrics
from clash_predictor.models.checkpoint import _atomic_write
from clash_predictor.models.mlp import TorchModel
from clash_predictor.prediction.index import RetrievalIndex
from experiments import baseline, mode_input, mode_scale
from experiments.mode_results import paired

MODELS = Path("experiments/local/mode_input")
ARMS = ("model", "pooled", "same_only", "same_first")


def prepare(data, device):
    digest = hashlib.sha256(f"v1:{EVAL_SEED}:{EVAL_DRAWS}".encode())
    lr = json.loads((MODELS / "summary.json").read_text())["selected_lr"]["embedding"]
    models = []
    for seed in mode_input.SEEDS:
        path = MODELS / f"embedding_lr{lr:g}_s{seed}.pt"
        model = TorchModel.load(path, device=device)
        mode_input.check_model(data, model.meta, "embedding", lr, seed)
        digest.update(path.read_bytes())
        models.append(model)

    indexes = {}
    times = data.corpus.data["time"]
    for mode in mode_scale.TARGETS:
        indices = np.concatenate([data.pools[mode, day] for day in mode_scale.DAYS])
        if times[indices].max() >= times[data.val.indices].min():
            raise ValueError("retrieval pool overlaps the holdout period")
        view = DeckView(data.corpus, indices)
        digest.update(view_digest(view).encode())
        packed = PackedDecks(view, "default", data.vocab)
        if len(packed.rows) != len(view):
            raise ValueError("unsupported cards in the retrieval pool")
        indexes[game_mode_id(mode)] = RetrievalIndex(packed)
        print(f"Indexed {len(view):,} {mode} decks", flush=True)
    return models, indexes, digest.hexdigest()


def score_batch(models, indexes, x, y, modes, vocab):
    """Return per-context recalls and the subset where only the other mode matched."""
    def recall(scores):
        return RevealMetrics(x.shape[1] - 1).add(scores, y, vocab, calibrate=False)

    neural = np.mean([recall(m.score_contexts(x, game_modes=modes)) for m in models], axis=0)
    ladder, nl = indexes[0].score(x)
    ranked, nr = indexes[1].score(x)
    same = np.where(modes == 1, nr, nl) > 0
    any_match = nl + nr > 0
    # Recover integer votes before combining to preserve exact ties and observation weights.
    votes = np.rint(ladder * nl[:, None]) + np.rint(ranked * nr[:, None])
    pooled = recall(votes / np.maximum(nl + nr, 1)[:, None])
    local = recall(np.where(modes[:, None] == 1, ranked, ladder))
    pooled = np.where(any_match, pooled, neural)
    only = np.where(same, local, neural)
    first = np.where(same, local, pooled)
    return np.stack((neural, pooled, only, first)), any_match & ~same


def score(data, split, models, indexes, signature, state):
    view = getattr(data, split)
    modes = game_mode_ids(view)
    signature += view_digest(view)
    scores, fallback = [], []
    for r, x, y in data.contexts(split):
        path = state / f"{split}_{r}.npz"
        if not path.exists():
            repeated = np.repeat(modes, len(x) // len(view))
            batches = []
            for start in range(0, len(x), 8192):
                b = slice(start, start + 8192)
                batches.append(score_batch(models, indexes, x[b], y[b], repeated[b], data.vocab))
            recalls, other = zip(*batches)
            recalls, other = np.concatenate(recalls, axis=1), np.concatenate(other)
            _atomic_write(path, lambda f: np.savez(f, signature=signature, recalls=recalls, other=other))
        with np.load(path) as saved:
            if saved["signature"].item() != signature:
                raise ValueError(f"{path} differs from this data or models. Choose a fresh --state directory.")
            recalls, other = saved["recalls"], saved["other"]
        scores.append(recalls.reshape(len(ARMS), len(view), -1).mean(axis=2))
        row = dict(revealed=r, contexts=len(x), other_only=int(other.sum()))
        if other.any():
            row.update(model=100 * recalls[0, other].mean(), other_mode=100 * recalls[3, other].mean())
        fallback.append(row)
        print(f"{split} reveal {r}: {other.sum():,}/{len(x):,} other-mode-only matches", flush=True)
    return 100 * np.stack(scores, axis=2), fallback


def report(view, scores, route):
    arms = dict(zip(ARMS, scores))
    arms["validation_route"] = np.column_stack([arms[name][:, i] for i, name in enumerate(route)])
    modes = game_mode_ids(view)
    groups = np.unique(view.corpus.data["owner"][view.indices], return_inverse=True)[1]
    results = {}
    print("Mean Recall@H (%)     mean  ranked  ladder   reveals 1 through 7")
    for name, a in arms.items():
        row = dict(mean=a.mean(), ranked=a[modes == 1].mean(), ladder=a[modes == 0].mean(),
                   by_reveal=a.mean(axis=0).tolist())
        results[name] = row
        curve = " ".join(f"{n:6.2f}" for n in row["by_reveal"])
        print(f"{name:18} {row['mean']:7.3f} {row['ranked']:7.3f} {row['ladder']:7.3f}  {curve}")
    changes = {}
    for a, b in (("same_first", "same_only"), ("same_first", "pooled"),
                 ("same_only", "pooled"), ("validation_route", "pooled")):
        diff = (arms[a] - arms[b]).mean(axis=1)
        d, low, high = changes[f"{a} - {b}"] = paired(diff, groups)
        print(f"{a} - {b}: {d:+.3f} pp [{low:+.3f}, {high:+.3f}]")
    return dict(scores=results, differences_pp=changes)


def run(data, state, device="cuda"):
    state.mkdir(parents=True, exist_ok=True)
    models, indexes, signature = prepare(data, device)
    summary = {}
    for split in ("val", "test"):
        scores, fallback = score(data, split, models, indexes, signature, state)
        if split == "val":
            route = [ARMS[i] for i in scores.mean(axis=1).argmax(axis=0)]
            summary["route"] = route
            print("Validation choices for 1 to 7 reveals:", ", ".join(route))
        summary[split] = report(getattr(data, split), scores, route)
        summary[split]["fallback"] = fallback
        for row in fallback:
            if row["other_only"]:
                print(f"  {row['revealed']} reveals, other-mode matches only: "
                      f"retrieval {row['other_mode']:.3f}% vs model {row['model']:.3f}%")
    target = state / "summary.json"
    target.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(f"Results saved to {target}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", type=Path, default=Path("experiments/local/mode_retrieval"),
                        help="resume completed reveal counts from this directory")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("CUDA required for the saved embedding models in this benchmark")
    print("Loading the frozen scale study pool...", flush=True)
    run(baseline.Data(), args.state)

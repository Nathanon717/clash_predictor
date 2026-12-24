"""Can a model that adds up evidence card by card replace the MLP as the chain's last rung?

  python -m experiments.additive_rungs fit       train the linear rung (logistic regression)
  python -m experiments.additive_rungs compare   score every last rung on the validation fold

Both take --state DIR, default experiments/local/additive_rungs. Fits resume
from it after Ctrl+C, and finished fits are reused.

The backoff chain (experiments/backoff_chain.py) leaves the MLP only the
contexts that no pool deck matches. This study puts simpler models in its
place. They are listed in order of how they combine the revealed cards,
tower and mode:

  popularity   ignores the reveals and uses only the tower and mode.
  naive Bayes  adds a fixed log-odds term for each reveal, each measured on its own,
               so two cards that always come together count twice.
  linear       logistic regression. The same kind of terms, fitted jointly.
  MLP          the mode-aware MLP. Its hidden layers let one card's effect depend on the others.

The decks sharing the most reveals, the earlier comparison, also run. The
linear rung is the MLP's network without hidden layers. Its embedding is
wider than the 211-token vocabulary, so it can represent any logistic
regression on the reveals, tower and mode. Naive Bayes, popularity, the
linear rung and the MLP all count or train on the MLP's 553,654 training
decks. A second naive Bayes counts every pool deck, as a deployed one would.

Decision rule, fixed before any of these rungs was scored:

  Primary endpoint: validation miss recall, MLP minus each additive rung
  (naive Bayes and linear), with three-seed means for learned rungs and an
  owner-clustered 95% interval. One point of miss recall is worth about
  0.14 points of Mean Recall@H. With a margin of one point:
    the upper bound is below 1    the rung matches the MLP
    the lower bound is above 1    the MLP is clearly better
    otherwise                     unresolved
  The gap from naive Bayes to linear measures the cost of counting the same
  evidence twice. The gap from linear to the MLP measures what the hidden
  layers add. Chain Mean Recall@H with strict backoff and k = 1 is secondary.

This is validation-only development, and the MLP's learning rate was also
chosen on this fold. Confirm on a fresh test only if a rung matches the MLP.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from clash_predictor.data.task import LabelSpace
from experiments import backoff_chain, baseline, mode_input
from experiments.mode_results import paired

OUT = Path("experiments/local/additive_rungs")
EMBED = 224  # at least the 211 vocabulary tokens, and a multiple of 16
LINEAR = dict(mode_input.V1, embed=EMBED, hidden=[], dropout=0.0)
RATES = (0.003, 0.01, 0.03, 0.1)
SEEDS = mode_input.SEEDS
ALPHA = 1.0
MARGIN = 1.0
RUNGS = ("popularity", "nearest decks", "naive Bayes", "naive Bayes, all pool decks", "linear", "MLP")


class NaiveBayes:
    """Log-odds that each card is in the deck: a prior plus one fixed term per reveal, the tower and the mode.

    Each term is log P(feature | card in deck) - log P(feature | card not in deck),
    counted on training decks with alpha added to every cell. A reveal or tower
    never seen in training adds nothing. Cards never seen in training, and
    revealed cards and their variants, score zero. With reveals=False only the
    tower and mode count, which is popularity within that tower and mode.
    """

    def __init__(self, rows, modes, vocab, device, *, alpha=ALPHA, reveals=True):
        size, n = vocab.size, len(rows)
        cards, tower = rows[:, :8].astype(np.int64), rows[:, 8].astype(np.int64)
        modes = np.asarray(modes, dtype=np.int64)
        both = np.zeros(size * size)
        for s in range(0, n, 100_000):
            c = cards[s:s + 100_000]
            both += np.bincount((c[:, :, None] * size + c[:, None, :]).ravel(), minlength=size * size)
        both = both.reshape(size, size)  # decks holding the row and column tokens
        has = both.diagonal().copy()

        def terms(joint, total, categories):
            inside = (joint + alpha) / (has + categories * alpha)
            outside = (total[:, None] - joint + alpha) / (n - has + categories * alpha)
            out = np.log(inside) - np.log(outside)
            out[total == 0] = 0
            return out

        towers = np.bincount(tower, minlength=size)
        by_tower = np.bincount((tower[:, None] * size + cards).ravel(), minlength=size * size).reshape(size, size)
        by_mode = np.bincount((modes[:, None] * size + cards).ravel(), minlength=2 * size).reshape(2, size)
        as_tensor = lambda a: torch.as_tensor(a, dtype=torch.float64, device=device)
        self.prior = as_tensor(np.log((has + alpha) / (n - has + alpha)))
        self.reveal = as_tensor(terms(both, has, 2) if reveals else np.zeros((size, size)))
        self.tower = as_tensor(terms(by_tower, towers, len(vocab.towers)))
        self.mode = as_tensor(terms(by_mode, np.bincount(modes, minlength=2), 2))
        self.legal = LabelSpace(vocab, "default").torch_candidates(device)
        self.seen = torch.as_tensor(has > 0, device=device)
        self.device = device
        self.queries = self.saturated = 0

    def logits(self, x, modes):
        return self.prior + self.reveal[x[:, :-1]].sum(dim=1) + self.tower[x[:, -1]] + self.mode[modes]

    def __call__(self, x, modes):
        x = torch.as_tensor(np.asarray(x), dtype=torch.int64, device=self.device)
        modes = torch.as_tensor(np.asarray(modes), dtype=torch.int64, device=self.device)
        p = self.logits(x, modes).sigmoid() * (self.legal(x) & self.seen)
        # Probabilities that round to one tie, and ties break alphabetically.
        self.queries += len(p)
        self.saturated += int((p == 1).sum(dim=1).gt(1).sum())
        return p


def linear_path(lr, seed):
    return OUT / f"linear_lr{lr:g}_s{seed}.pt"


def fit_linear(data, lr, seed, device):
    from clash_predictor.data.encoding import game_mode_ids
    from clash_predictor.models.mlp import TorchModel
    path = linear_path(lr, seed)
    if path.exists():
        model = TorchModel.load(path, device=device)
    else:
        print(f"Training {path.stem}", flush=True)
        model = baseline.train(data, dict(LINEAR, lr=lr), seed, path, game_mode="embedding", device=device)
        model.net.to(device)
    mode_input.check_model(data, model.meta, "embedding", lr, seed, cfg=LINEAR)
    scores = path.with_suffix(".val.npz")
    if scores.exists():
        with np.load(scores) as run:
            recall = run["recall"]
    else:
        recall = baseline.score(data, model, "val", scores, game_modes=game_mode_ids(data.val))
    print(f"{path.stem} validation Mean Recall@H {100 * recall.mean():.4f}%", flush=True)
    return 100 * recall.mean()


def fit(device="cuda"):
    """Screen learning rates on the first seed, as the MLP's were, then fit the other seeds."""
    print("Loading the frozen scale study pool...", flush=True)
    data = baseline.Data()
    OUT.mkdir(parents=True, exist_ok=True)
    screen = {lr: fit_linear(data, lr, SEEDS[0], device) for lr in RATES}
    best = max(screen, key=screen.get)
    print(f"Selected lr={best:g} on seed {SEEDS[0]} validation", flush=True)
    for seed in SEEDS[1:]:
        fit_linear(data, best, seed, device)
    summary = dict(screen={f"{lr:g}": s for lr, s in screen.items()}, selected_lr=best, seeds=SEEDS)
    (OUT / "linear.json").write_text(json.dumps(summary, indent=2) + "\n")


def linear_models(vocab, device):
    from clash_predictor.models.mlp import TorchModel
    lr = json.loads((OUT / "linear.json").read_text())["selected_lr"]
    models = [TorchModel.load(linear_path(lr, s), device=device) for s in SEEDS]
    if any(m.vocabulary.tokens != vocab.tokens or m.meta["hidden"] for m in models):
        raise ValueError("the linear checkpoints use another vocabulary or have hidden layers")
    return models


def last_rungs(data, vocab, device):
    """Map each rung to a function of (cards and tower, modes, nearest-deck scores) giving score lists."""
    counted = [NaiveBayes(data["train_rows"], data["train_modes"], vocab, device, reveals=False),
               NaiveBayes(data["train_rows"], data["train_modes"], vocab, device),
               NaiveBayes(data["rows"], data["row_modes"], vocab, device)]
    learned = [linear_models(vocab, device), backoff_chain.mode_models(vocab, device)]
    rungs = {"nearest decks": lambda x, modes, nearest: [nearest]}
    for name, model in zip(("popularity", "naive Bayes", "naive Bayes, all pool decks"), counted):
        rungs[name] = lambda x, modes, nearest, model=model: [model(x, modes)]
    for name, models in zip(("linear", "MLP"), learned):
        rungs[name] = lambda x, modes, nearest, models=models: backoff_chain.model_scores(models, x, modes, device)
    return {name: rungs[name] for name in RUNGS}, counted


def arms(rungs):
    chain, strict = backoff_chain.chain, backoff_chain.KS[0]

    def score(r, x, modes, votes, matches, nearest):
        out = {}
        for name, rung in rungs.items():
            ps = rung(x, modes, nearest)
            out[f"{name} alone"] = ps
            out[f"{name} last, strict"] = [chain(votes, matches, p, strict) for p in ps]
            out[f"{name} last, k=1"] = [chain(votes, matches, p, 1) for p in ps]
        return out
    return score


def verdict(low, high):
    return "matches the MLP" if high < MARGIN else "MLP clearly better" if low > MARGIN else "unresolved"


def compare(device="cuda"):
    from clash_predictor.experiments.registry import provenance
    data, vocab = backoff_chain.prepare(device)
    rungs, counted = last_rungs(data, vocab, device)
    recalls, on_misses = backoff_chain.evaluate(data, vocab, arms(rungs), device)
    groups = data["groups"]
    misses = {name: backoff_chain.from_misses(on_misses[f"{name} alone"], data) for name in RUNGS}
    table = {name: dict(misses=misses[name].mean(), alone=recalls[f"{name} alone"].mean(),
                        strict=recalls[f"{name} last, strict"].mean(), k1=recalls[f"{name} last, k=1"].mean())
             for name in RUNGS}
    print("\nValidation, % (miss recall, then Mean Recall@H alone and as the chain's last rung)")
    print(f"  {'last rung':30s} misses   alone  strict     k=1")
    for name, row in table.items():
        print(f"  {name:30s}" + " ".join(f"{row[k]:7.3f}" for k in ("misses", "alone", "strict", "k1")))

    def change(a, b):
        return dict(zip(("change", "low", "high"), paired(a - b, groups)))

    primary = {}
    print(f"\nPrimary: MLP lead on miss recall, owner-clustered 95% interval, margin {MARGIN:g}")
    for name in ("naive Bayes", "linear"):
        row = primary[name] = change(misses["MLP"], misses[name])
        row["verdict"] = verdict(row["low"], row["high"])
        print("  over {:12s} {change:+.3f} [{low:+.3f}, {high:+.3f}]  {verdict}".format(name, **row))
    steps = {}
    print("\nLadder steps on miss recall")
    for lower, upper in (("popularity", "naive Bayes"), ("naive Bayes", "linear"), ("linear", "MLP"),
                         ("nearest decks", "MLP"), ("naive Bayes", "naive Bayes, all pool decks")):
        row = steps[f"{upper} - {lower}"] = change(misses[upper], misses[lower])
        print("  {:42s} {change:+.3f} [{low:+.3f}, {high:+.3f}]".format(f"{upper} - {lower}", **row))
    chains = {}
    print("\nSecondary: chain Mean Recall@H, change from the MLP as the last rung")
    for name in RUNGS[:-1]:
        for arm in ("strict", "k=1"):
            row = chains[f"{name}, {arm}"] = change(recalls[f"{name} last, {arm}"].mean(axis=1),
                                                    recalls[f"MLP last, {arm}"].mean(axis=1))
            print("  {:42s} {change:+.3f} [{low:+.3f}, {high:+.3f}]".format(f"{name}, {arm}", **row))
    ties = {name: dict(queries=m.queries, with_tied_ones=m.saturated)
            for name, m in zip(("popularity", "naive Bayes", "naive Bayes, all pool decks"), counted)}
    print("\nQueries where two or more naive Bayes scores round to one:",
          ", ".join(f"{k} {v['with_tied_ones']:,}/{v['queries']:,}" for k, v in ties.items()))
    summary = dict(table=table, primary=primary, steps=steps, chains=chains, ties=ties,
                   by_reveal={k: v.mean(axis=0).tolist() for k, v in recalls.items()},
                   linear=json.loads((OUT / "linear.json").read_text()), alpha=ALPHA, margin=MARGIN,
                   environment=provenance())
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(f"Results saved to {OUT / 'summary.json'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("fit", "compare"))
    parser.add_argument("--state", type=Path, default=OUT,
                        help="directory for resumable fits, checkpoints and scores")
    args = parser.parse_args()
    OUT = args.state
    if not torch.cuda.is_available():
        parser.error("CUDA required for the scale study fits and the full pool")
    if args.command == "fit":
        fit()
    else:
        compare()

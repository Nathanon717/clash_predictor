"""Backoff chain: retrieve from the most similar decks first, widen on a miss, use the MLP last.

  python -m experiments.backoff_chain                      compare the chain with earlier routes
  python -m experiments.backoff_chain misses CHECKPOINT... miss recall of any MLP checkpoints

Run from the repo root with CUDA, the scale study pool and the mode_input fits.
Rungs are same mode and tower, same mode, any deck, then the mode-aware MLP.
Each rung scores (votes + k * next rung) / (matches + k), so a small k is a
strict backoff and k = 1 gives the next rung the weight of one deck.

Miss recall is Recall@H on contexts that no pool deck matches, the only ones
the chain leaves to the MLP. Contexts carry the weight they have in Mean
Recall@H, so a gain of d points on a miss share s adds d * s points overall.

Only the validation fold is scored (docs/backoff_chain.md). The first run
packs the pool and contexts into experiments/local/backoff_chain/.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from clash_predictor.data.task import EVAL_DRAWS, EVAL_SEED, LabelSpace
from experiments import mode_scale
from experiments.mode_results import paired
from experiments.mode_study import vocabulary

OUT = Path("experiments/local/backoff_chain")
MODELS = Path("experiments/local/mode_input")
SEEDS = (11, 22, 33)
REVEALS = range(1, 8)
KS = (0.001, 1, 3, 10, 30)
CHUNK = {1: 64, 2: 128, 3: 256}  # frequent cards match many decks, so early queries use small batches
# The route mode_retrieval chose on validation, by reveal count.
EARLIER = ("model", "model", "mode", "mode", "mode", "mode then any", "mode then any")


class Pool:
    """Distinct (cards, tower, mode) builds with their number of battles."""

    def __init__(self, rows, modes, size, device):
        builds, count = np.unique(np.column_stack((np.sort(rows[:, :8], axis=1), rows[:, 8], modes)),
                                  axis=0, return_counts=True)
        builds = torch.as_tensor(builds.astype(np.int64), device=device)
        self.cards, self.tower, self.mode = builds[:, :8], builds[:, 8], builds[:, 9]
        self.count = torch.as_tensor(count, dtype=torch.float32, device=device)
        self.size = size
        # Overlaps are at most 8, so half precision is exact.
        dtype = torch.float16 if torch.device(device).type == "cuda" else torch.float32
        self.member = torch.zeros((len(builds), size), dtype=dtype, device=device).scatter_(1, self.cards, 1)

    def overlap(self, x):
        query = torch.zeros((len(x), self.size), dtype=self.member.dtype, device=x.device)
        return query.scatter_(1, x[:, :-1], 1) @ self.member.T

    def matched(self, x):
        return self.overlap(x).amax(dim=1) == x.shape[1] - 1

    def votes(self, x, modes):
        """Votes and matches for the three rungs, then for the decks sharing the most reveals."""
        overlap = self.overlap(x)
        best = overlap.amax(dim=1)
        row, build = (overlap == best[:, None]).nonzero(as_tuple=True)
        del overlap
        exact = best[row] == x.shape[1] - 1
        mode = exact & (self.mode[build] == modes[row])
        tower = mode & (self.tower[build] == x[row, -1])
        cell = (row[:, None] * self.size + self.cards[build]).ravel()
        votes = torch.zeros((4, len(x) * self.size), device=x.device)
        matches = torch.zeros((4, len(x)), device=x.device)
        for i, keep in enumerate((tower, mode, exact, torch.ones_like(exact))):
            weight = self.count[build] * keep
            matches[i].index_add_(0, row, weight)
            votes[i].index_add_(0, cell, weight.repeat_interleave(8))
        return votes.view(4, len(x), self.size), matches


def chain(votes, matches, last, k):
    """Work up from the widest rung. Each rung treats the next one as k decks' worth of votes."""
    for v, n in zip(votes.flip(0), matches.flip(0)):
        last = (v + k * last) / (n[:, None] + k)
    return last


def first_match(votes, matches, last):
    """Hard switch to the first rung with a match. Cards without votes score zero."""
    for v, n in zip(votes.flip(0), matches.flip(0)):
        last = torch.where(n[:, None] > 0, v / n[:, None].clamp(min=1), last)
    return last


def top_cards(scores, hidden, tie_order):
    """Best cards by score, then token name. Zero scores give -1, as in RevealMetrics."""
    scores = scores[:, tie_order]
    index = scores.argsort(dim=1, descending=True, stable=True)[:, :hidden]
    return torch.where(scores.gather(1, index) > 0, tie_order[index], -1)


def hits(top, y):
    return (top[:, :, None] == y[:, None, :]).any(dim=2).float().mean(dim=1)


def miss_recall(recall, missed):
    """Per-deck contributions whose mean is recall over missed contexts.

    Both arguments hold one (decks, contexts) array per reveal count. Dividing
    by the overall miss share keeps values paired by deck for intervals.
    """
    share = np.mean([m.mean() for m in missed])
    if not share:
        raise ValueError("every context matches the pool")
    return np.mean([(r * m).mean(axis=1) for r, m in zip(recall, missed)], axis=0) / share


def prepare(device):
    """Packed training-period pool, the MLP's training decks and validation contexts.

    Rebuilt when the source pool changes.
    """
    path, vocab = OUT / "validation.npz", vocabulary()
    stat = mode_scale.POOL.stat()
    stamp = f"2:{stat.st_size}:{stat.st_mtime_ns}:{EVAL_SEED}:{EVAL_DRAWS}:{vocab.metadata()['mapping_sha256']}"
    if path.exists():
        with np.load(path) as saved:
            if saved["stamp"].item() == stamp:
                return dict(saved), vocab
    from clash_predictor.data.encoding import PackedDecks, game_mode_ids
    from clash_predictor.data.splitting import DeckView
    from experiments import baseline
    print("Packing the scale study pool and validation contexts...", flush=True)
    data = baseline.Data()
    view = DeckView(data.corpus, np.concatenate([data.pools[m, d] for m in mode_scale.TARGETS for d in mode_scale.DAYS]))
    times = data.corpus.data["time"]
    if times[view.indices].max() >= times[data.val.indices].min():
        raise ValueError("retrieval pool overlaps the validation period")
    packed, train = PackedDecks(view, "default", vocab), PackedDecks(data.train, "default", vocab)
    if len(packed.rows) != len(view) or len(train.rows) != len(data.train):
        raise ValueError("unsupported cards in the retrieval pool")
    owners = data.corpus.data["owner"][data.val.indices]
    out = dict(stamp=stamp, rows=packed.rows, row_modes=game_mode_ids(view), modes=game_mode_ids(data.val),
               train_rows=train.rows, train_modes=game_mode_ids(data.train),
               groups=np.unique(owners, return_inverse=True)[1])
    pool = Pool(out["rows"], out["row_modes"], vocab.size, device)
    for r, x, y in data.contexts("val"):
        found = [pool.matched(torch.as_tensor(x[s:s + 512], device=device)).cpu() for s in range(0, len(x), 512)]
        out.update({f"x{r}": x.astype(np.uint8), f"y{r}": y.astype(np.uint8), f"missed{r}": ~torch.cat(found).numpy()})
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(path, **out)
    return out, vocab


def evaluate(data, vocab, arms, device):
    """Recall@H by arm, deck and reveal count, and the part of it from misses.

    arms(r, cards_and_tower, modes, rungs, matches, nearest) returns one list of
    score arrays per arm. Recall is averaged over each list, for example over seeds.
    Both results map each arm to a (decks, 7) array. The second averages recall
    times the miss indicator over each deck's contexts; see from_misses.
    """
    pool = Pool(data["rows"], data["row_modes"], vocab.size, device)
    candidates = LabelSpace(vocab, "default").torch_candidates(device)
    ties = torch.as_tensor(np.argsort(vocab.tokens), device=device)
    decks, recalls, on_misses = len(data["modes"]), {}, {}
    for r in REVEALS:
        x, y = data[f"x{r}"].astype(np.int64), torch.as_tensor(data[f"y{r}"].astype(np.int64), device=device)
        modes = np.repeat(data["modes"], len(x) // decks)
        # Every arm depends only on the revealed set, tower and mode, so score each query once.
        queries, inverse = np.unique(np.column_stack((np.sort(x[:, :-1], axis=1), x[:, -1], modes)),
                                     axis=0, return_inverse=True)
        inverse = torch.as_tensor(inverse.ravel(), device=device)
        tops, missed = {}, []
        size = CHUNK.get(r, 512)
        for s in range(0, len(queries), size):
            q = queries[s:s + size]
            qx, qm = torch.as_tensor(q[:, :-1], device=device), torch.as_tensor(q[:, -1], device=device)
            votes, matches = pool.votes(qx, qm)
            allowed = candidates(qx)
            missed.append(matches[2] == 0)
            scored = arms(r, q[:, :-1], q[:, -1], votes[:3] * allowed, matches[:3],
                          votes[3] * allowed / matches[3][:, None])
            for name, runs in scored.items():
                tops.setdefault(name, []).append(torch.stack([top_cards(p, 8 - r, ties) for p in runs]))
        missed = torch.cat(missed)[inverse].cpu().numpy()
        if not np.array_equal(missed, data[f"missed{r}"]):
            raise ValueError("saved misses disagree with the pool")
        for name, parts in tops.items():
            runs = torch.cat(parts, dim=1)
            score = 100 * sum(hits(top[inverse], y) for top in runs).cpu().numpy() / len(runs)
            recalls.setdefault(name, np.empty((decks, 7)))[:, r - 1] = score.reshape(decks, -1).mean(axis=1)
            on_misses.setdefault(name, np.empty((decks, 7)))[:, r - 1] = (score * missed).reshape(decks, -1).mean(axis=1)
        print(f"  {r} revealed: {len(queries):,} distinct queries, {100 * missed.mean():.1f}% missed", flush=True)
    return recalls, on_misses


def from_misses(on_misses, data):
    """Per-deck miss recall from evaluate's miss parts, weighted as in miss_recall."""
    share = np.mean([data[f"missed{r}"].mean() for r in REVEALS])
    if not share:
        raise ValueError("every context matches the pool")
    return on_misses.mean(axis=1) / share


def earlier_route(r, rungs, matches, p):
    return {"model": lambda: p, "mode": lambda: first_match(rungs[1:2], matches[1:2], p),
            "mode then any": lambda: first_match(rungs[1:], matches[1:], p)}[EARLIER[r - 1]]()


def model_scores(models, x, modes, device):
    return [torch.as_tensor(m.score_contexts(x, game_modes=modes), device=device).float() for m in models]


def study_arms(models, device):
    def arms(r, x, modes, rungs, matches, nearest):
        ps = model_scores(models, x, modes, device)
        return {"chain, nearest decks last": [chain(rungs, matches, nearest, KS[0])],
                "MLP alone": ps, "earlier route": [earlier_route(r, rungs, matches, p) for p in ps],
                **{f"chain k={k:g}": [chain(rungs, matches, p, k) for p in ps] for k in KS}}
    return arms


def mode_models(vocab, device):
    from clash_predictor.models.mlp import TorchModel
    lr = json.loads((MODELS / "summary.json").read_text())["selected_lr"]["embedding"]
    models = [TorchModel.load(MODELS / f"embedding_lr{lr:g}_s{s}.pt", device=device) for s in SEEDS]
    if any(m.vocabulary.tokens != vocab.tokens for m in models):
        raise ValueError("the MLP checkpoints use another vocabulary")
    return models


def cross_fit(recalls, groups):
    """Choose k per reveal count on half the owners and score it on the other half."""
    half = np.random.default_rng(0).permutation(groups.max() + 1)[groups] % 2
    arms = np.stack([recalls[f"chain k={k:g}"] for k in KS])
    out = np.zeros_like(arms[0])
    for h in (0, 1):
        choice = arms[:, half != h].mean(axis=1).argmax(axis=0)
        for r, i in enumerate(choice):
            out[half == h, r] = arms[i, half == h, r]
    return out


def compare(device="cuda"):
    data, vocab = prepare(device)
    recalls, _ = evaluate(data, vocab, study_arms(mode_models(vocab, device), device), device)
    recalls["chain, k cross-fitted"] = cross_fit(recalls, data["groups"])
    reference, summary = recalls["earlier route"], {}
    print("\nValidation Mean Recall@H %, change from the earlier route with a paired owner-clustered 95% interval")
    for name, a in recalls.items():
        d, low, high = paired((a - reference).mean(axis=1), data["groups"])
        summary[name] = dict(mean=a.mean(), change=d, low=low, high=high, by_reveal=a.mean(axis=0).tolist())
        print(f"  {name:26s}{a.mean():7.3f} {d:+7.3f} [{low:+.3f}, {high:+.3f}]  "
              + " ".join(f"{v:6.2f}" for v in a.mean(axis=0)))
    worth = paired((recalls[f"chain k={KS[0]:g}"] - recalls["chain, nearest decks last"]).mean(axis=1), data["groups"])
    summary["mlp_over_nearest_decks"] = worth
    print("  MLP over nearest decks as the last rung: {:+.3f} [{:+.3f}, {:+.3f}]".format(*worth))
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


def misses(paths, device="cuda"):
    """Overall and miss recall for each checkpoint, with changes from the first one."""
    from clash_predictor.models.mlp import TorchModel
    data, vocab = prepare(device)
    ties, decks = torch.as_tensor(np.argsort(vocab.tokens), device=device), len(data["modes"])
    missed = [data[f"missed{r}"].reshape(decks, -1) for r in REVEALS]
    print("Missed contexts % by reveal count: " + " ".join(f"{100 * m.mean():.1f}" for m in missed)
          + f"  (mean {100 * np.mean([m.mean() for m in missed]):.1f})")
    print("overall  misses  change on misses, paired owner-clustered 95% interval")
    first, rows = None, []
    for path in paths:
        model = TorchModel.load(path, device=device)
        if model.vocabulary.tokens != vocab.tokens:
            raise ValueError(f"{path} uses another vocabulary")
        recall = []
        for r in REVEALS:
            x, y = data[f"x{r}"].astype(np.int64), torch.as_tensor(data[f"y{r}"].astype(np.int64), device=device)
            modes = np.repeat(data["modes"], len(x) // decks) if model.meta.get("game_mode") else None
            parts = []
            for s in range(0, len(x), 16384):
                b = slice(s, s + 16384)
                p = model.score_contexts(x[b], game_modes=None if modes is None else modes[b])
                parts.append(hits(top_cards(torch.as_tensor(p, device=device), 8 - r, ties), y[b]))
            recall.append(100 * torch.cat(parts).cpu().numpy().reshape(decks, -1))
        score = miss_recall(recall, missed)
        first = score if first is None else first
        rows.append((np.mean([r.mean() for r in recall]), score.mean(), *paired(score - first, data["groups"])))
        print("{:7.2f} {:7.2f}  {:+.2f} [{:+.2f}, {:+.2f}]".format(*rows[-1]), f" {Path(path).stem}", flush=True)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command")
    commands.add_parser("misses", help="score checkpoints on retrieval misses").add_argument("checkpoints", nargs="+", type=Path)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("CUDA required to search the full pool")
    if args.command == "misses":
        misses(args.checkpoints)
    else:
        compare()

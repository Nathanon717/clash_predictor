"""One confirmatory look at the sealed dec17_late window. Run from the repo root.

  python -m experiments.confirm_dec17 rehearse   score validation instead, where results are known
  python -m experiments.confirm_dec17 plan       freeze the sample rule and artifact hashes (once)
  python -m experiments.confirm_dec17 score      score the sealed window (once, from a clean tree)

docs/sealed_test.md holds the decision rule and the look log. Commit both the
rule and the plan before scoring. The sample is the 25,000 battles per mode
with the lowest keyed hash of their ID, so nobody chooses it.
"""

import argparse
import gzip
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from experiments import backoff_chain as bc
from experiments import mode_scale, seal
from experiments.mode_input import reference

NAME = "dec17_late"
PLAN = Path(f"experiments/sealed/{NAME}_plan.json")
RESULT = Path(f"experiments/sealed/{NAME}_result.json")
PER_MODE = 25_000
K = 1
# Two-sided 95% confidence shared by three comparisons (Bonferroni): 98.33% intervals.
Z = 2.39398
COMPARISONS = {
    "mode input": ("mode-aware MLP", "Baseline v1"),
    "same-mode retrieval": ("same mode, any, MLP", "any, MLP"),
    "backoff chain": ("chain k=1", "earlier route"),
}
ROW = re.compile(rb'"id":\s*"([^"]+)".*?"type":\s*"([^"]+)"|"type":\s*"([^"]+)".*?"id":\s*"([^"]+)"')


def arms(aware, plain, device):
    def score(r, x, modes, rungs, matches, nearest):
        ps = bc.model_scores(aware, x, modes, device)
        return {
            "Baseline v1": bc.model_scores(plain, x, None, device),
            "mode-aware MLP": ps,
            "any, MLP": [bc.first_match(rungs[2:], matches[2:], p) for p in ps],
            "same mode, any, MLP": [bc.first_match(rungs[1:], matches[1:], p) for p in ps],
            "earlier route": [bc.earlier_route(r, rungs, matches, p) for p in ps],
            "chain k=1": [bc.chain(rungs, matches, p, K) for p in ps],
        }
    return score


def interval(delta, groups, z=Z):
    """Paired interval clustered by player, as in mode_results.paired with a chosen width."""
    center = delta.mean()
    se = np.linalg.norm(np.bincount(groups, weights=delta - center)) / len(delta)
    return center, center - z * se, center + z * se


def decide(recalls, modes, groups):
    out = {}
    for name, (candidate, ref) in COMPARISONS.items():
        delta = recalls[candidate] - recalls[ref]
        change, low, high = interval(delta.mean(axis=1), groups)
        out[name] = dict(candidate=candidate, reference=ref, change=change, low=low, high=high,
                         confirmed=bool(low > 0), by_reveal=delta.mean(axis=0).tolist(),
                         ranked=delta[modes == 1].mean(), ladder=delta[modes == 0].mean())
    return out


def report(recalls, decisions):
    print("\nMean Recall@H %, then recall at 1 to 7 reveals")
    for name, a in recalls.items():
        print(f"  {name:20s}{a.mean():7.3f}  " + " ".join(f"{v:6.2f}" for v in a.mean(axis=0)))
    print("Paired change with a player-clustered 98.33% interval")
    for name, d in decisions.items():
        print(f"  {name:20s}{d['change']:+.3f} [{d['low']:+.3f}, {d['high']:+.3f}]  "
              f"{'above zero' if d['confirmed'] else 'NOT above zero'}  "
              f"(Ranked {d['ranked']:+.3f}, Trophy Road {d['ladder']:+.3f})")


def order(identity):
    """Fixed pseudo-random rank of a battle ID."""
    return hashlib.blake2b(identity, digest_size=8, key=b"dec17_late look 1").digest()


def sample(path, sealed, per_mode):
    """The per_mode sealed battles of each mode with the lowest rank, fully parsed, Ranked first."""
    # Prefilter by rank so that only a few raw lines stay in memory.
    share = min(1, 4 * per_mode * len(seal.TYPES) / len(sealed)) if len(sealed) > 1000 else 1
    limit = int(share * (2**64 - 1)).to_bytes(8, "big")
    kept, seen = {"ranked": [], "ladder": []}, set()
    with gzip.open(path) as src:
        next(src)
        for line in src:
            found = ROW.search(line)
            identity, kind = (found[1], found[2]) if found[1] else (found[4], found[3])
            if identity not in sealed or identity in seen:
                continue
            seen.add(identity)
            rank = order(identity)
            if rank <= limit:
                kept[seal.TYPES[kind.decode()]].append((rank, line))
    if len(seen) != len(sealed):
        raise ValueError(f"found {len(seen):,} of {len(sealed):,} sealed battles")
    rows = []
    for mode, lines in kept.items():
        if len(lines) < per_mode:
            raise ValueError(f"only {len(lines):,} {mode} battles passed the prefilter")
        rows += [dict(json.loads(line), type=mode) for _, line in sorted(lines)[:per_mode]]
    return rows


def contexts(rows, vocab):
    """The standard evaluation contexts, with the counts of anything that had to be left out."""
    from clash_predictor.data.encoding import PackedDecks, game_mode_ids
    from clash_predictor.data.splitting import Corpus, DeckView
    from clash_predictor.experiments.evaluation import Masks
    corpus = Corpus(rows)
    view = DeckView(corpus, np.arange(len(corpus.data)))
    packed = PackedDecks(view, "default", vocab)
    dropped = len(rows) - len(packed.rows)
    if dropped > 0.001 * len(rows):
        raise ValueError(f"{dropped} of {len(rows)} battles are invalid or use cards the models do not know")
    keep = slice(None) if packed.positions is None else packed.positions
    out = dict(modes=game_mode_ids(view)[keep],
               groups=np.unique(corpus.data["owner"][keep], return_inverse=True)[1])
    for r, x, y in Masks().contexts(packed):
        out.update({f"x{r}": x.astype(np.uint8), f"y{r}": y.astype(np.uint8)})
    return out, dropped


def artifacts():
    """Everything the look depends on: six checkpoints, the retrieval pool and the sealed IDs."""
    lr = json.loads((bc.MODELS / "summary.json").read_text())["selected_lr"]["embedding"]
    paths = [reference(s) for s in bc.SEEDS] + [bc.MODELS / f"embedding_lr{lr:g}_s{s}.pt" for s in bc.SEEDS]
    return {p.as_posix(): seal.file_sha256(p) for p in (*paths, mode_scale.POOL, seal.manifest_path(NAME))}


def settings():
    return dict(window=NAME, per_mode=PER_MODE, k=K, z=Z, comparisons=COMPARISONS,
                metric="Mean Recall@H over 1 to 7 reveals, equal weight per mode",
                masks=dict(seed=bc.EVAL_SEED, draws=bc.EVAL_DRAWS), artifacts=artifacts())


def load_models(vocab, device):
    from clash_predictor.models.mlp import TorchModel
    plain = [TorchModel.load(reference(s), device=device) for s in bc.SEEDS]
    if any(m.vocabulary.tokens != vocab.tokens or m.meta.get("game_mode") for m in plain):
        raise ValueError("unexpected Baseline v1 checkpoints")
    return bc.mode_models(vocab, device), plain


def rehearse(device="cuda"):
    data, vocab = bc.prepare(device)
    recalls = bc.evaluate(data, vocab, arms(*load_models(vocab, device), device), device)
    report(recalls, decide(recalls, data["modes"], data["groups"]))


def plan():
    if PLAN.exists():
        raise SystemExit(f"{PLAN} is already frozen")
    PLAN.write_text(json.dumps(settings(), indent=2) + "\n")
    print(PLAN.read_text())


def score(device="cuda"):
    if RESULT.exists():
        raise SystemExit(f"{RESULT} exists. The window is scored once.")
    revision = seal.revision()
    if revision.endswith("-dirty"):
        raise SystemExit("commit the rule, plan and code first")
    if json.loads(PLAN.read_text()) != json.loads(json.dumps(settings())):
        raise SystemExit("settings or artifacts differ from the frozen plan")
    ids, manifest = seal.load(NAME)
    source = Path(manifest["source"]["path"])
    if seal.file_sha256(source) != manifest["source"]["sha256"]:
        raise SystemExit(f"{source} changed since the window was sealed")
    training, vocab = bc.prepare(device)
    models = load_models(vocab, device)
    rows = sample(source, {i.encode("ascii") for i in ids}, PER_MODE)
    digest = seal.ids_sha256(sorted(r["id"] for r in rows))
    data, dropped = contexts(rows, vocab)
    data.update(rows=training["rows"], row_modes=training["row_modes"])
    print(f"Scoring {len(data['modes']):,} sealed battles from {data['groups'].max() + 1:,} players, {dropped} dropped", flush=True)
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    recalls = bc.evaluate(data, vocab, arms(*models, device), device)
    decisions = decide(recalls, data["modes"], data["groups"])
    RESULT.write_text(json.dumps(dict(
        scored_at=started, code_revision=revision, battles=len(data["modes"]), dropped=dropped,
        players=int(data["groups"].max() + 1), sample_ids_sha256=digest,
        scores={k: dict(mean=v.mean(), by_reveal=v.mean(axis=0).tolist()) for k, v in recalls.items()},
        comparisons=decisions), indent=2, allow_nan=False) + "\n")
    report(recalls, decisions)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("rehearse", "plan", "score"))
    args = parser.parse_args()
    if args.action != "plan" and not torch.cuda.is_available():
        parser.error("CUDA required to search the full pool")
    {"rehearse": rehearse, "plan": plan, "score": score}[args.action]()

"""Per-league Ranked study: dedicated models per league, pooled references. Run from repo root.

  python -m experiments.league_study run      fold, fit, score and report (rerun to resume)
  python -m experiments.league_study status   progress, timings and time left
  python -m experiments.league_study report   reprint the report from finished scores

Data: leagues_L1..L7.json.gz, through Dec 20 UTC. Every league gets the
same time boundaries, then a random sample per fold (seed 11) down to the
smallest league, so all seven folds have equal sizes:

  train       before Dec 20 18:00 UTC     287,009 decks per league
  validation  Dec 20 18:00 to 21:00       56,696
  test        Dec 20 21:00 to Dec 21 00:00 50,178

Arms, Baseline v1 hyperparameters, three seeds, about 102M training contexts
each (the Baseline v1 budget), no early stopping, lowest validation loss kept.
The published fits used FP32; new fits use baseline.precision():

  D1..D7     one model per league, validated on its own league
  Pm         pooled at the same size: 41,001 or 41,002 decks from each league
  Pf         pooled at full size: every league's training fold, 2,009,063 decks

Scoring uses the studies' contexts (uniform random reveals, 3 draws per count
1-6, all eight last-card cases). Each D model is scored on every league's test
fold (cross-league matrix). References per league: card popularity and exact
retrieval with popularity fallback, from that league's training fold. Hybrids
(retrieval first when at least k observations match, else the model) take
their route per reveal count from validation, with the model's own training
set as the pool.

Pre-registered hypotheses (Holm over the four):
  H1 model recall rises with league number (slope of D_j on test j over j)
  H2 the model's gain over popularity falls with league number
  H3 a dedicated model beats Pm on its own league (mean over leagues)
  H4 the cross-league penalty D_i - D_j on test j grows with |i - j|
Intervals are conditional on the fits, owner-clustered across all test folds.
"""

import argparse
import ctypes
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from itertools import permutations
from pathlib import Path

import numpy as np

from clash_predictor.data.dataset import open_dataset
from experiments.baseline import precision

LEAGUES = tuple(range(1, 8))
SOURCES = {n: Path(f"data/datasets/leagues_L{n}.json.gz") for n in LEAGUES}
VAL_START, TEST_START, TEST_END = "2026-12-20T18:00:00", "2026-12-20T21:00:00", "2026-12-21T00:00:00"
SIZES = {"train": 287_009, "val": 56_696, "test": 50_178}
FOLD_SEED = 11
SEEDS = (11, 22, 33)
ARMS = (*(f"D{n}" for n in LEAGUES), "Pm", "Pf")
KS = (1, 2, 3, 5, 10, 20, 50)
# Baseline v1: 46 epochs x 4 masks x 553,654 decks.
CONTEXTS = 46 * 4 * 553_654
MASKS = 4
CONFIG = dict(embed=128, hidden=(2048, 1024), dropout=0.1, lr=0.003, batch=2048,
              optimizer="adamw", weight_decay=0.01, schedule="cosine", warmup=1000)
OUT = Path("experiments/local/leagues")


def ms(stamp):
    return int(np.datetime64(stamp, "ms").astype(np.int64))


def epochs_for(n):
    return max(1, round(CONTEXTS / (MASKS * n)))


# Progress ---------------------------------------------------------------------

class Progress:
    """Work units in OUT/progress.json, rewritten atomically after every change."""

    def __init__(self, path):
        self.path = path
        self.state = json.loads(path.read_text()) if path.exists() else {}
        self.state.update(pid=os.getpid(), started=self.state.get("started") or time.time(),
                          run_started=time.time(), finished=None, error=None)
        self.state.setdefault("units", {})
        for name, unit in self.state["units"].items():
            if unit["status"] == "running":  # left behind by a stopped run
                self.state["units"][name] = dict(kind=unit["kind"], status="pending")
        self.save()

    def save(self):
        self.state["heartbeat"] = time.time()
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state, indent=1))
        for _ in range(20):
            try:
                os.replace(tmp, self.path)
                return
            except PermissionError:  # a reader has the file open
                time.sleep(0.1)

    def plan(self, kind, names):
        for name in names:
            self.state["units"].setdefault(name, dict(kind=kind, status="pending"))
        self.save()

    def start(self, name, **detail):
        unit = self.state["units"][name] = dict(kind=self.state["units"][name]["kind"])
        unit.update(status="running", start=time.time(), **detail)
        self.state["current"] = name
        self.save()

    def update(self, name, **detail):
        self.state["units"][name].update(detail)
        self.save()

    def done(self, name, **detail):
        unit = self.state["units"][name]
        if unit["status"] != "done":
            skipped = unit["status"] == "pending"  # finished by an earlier run
            unit.update(status="done", end=time.time(), skipped=skipped, **detail)
            unit.setdefault("start", unit["end"])
        self.state["current"] = None
        self.save()


# Data -------------------------------------------------------------------------

class Data:
    def __init__(self, sizes=SIZES):
        from clash_predictor.data.splitting import Corpus, DeckView
        from experiments.mode_study import vocabulary
        self.league_of = []
        counts = {}

        end_stamp = TEST_END.replace("-", "").replace(":", "")

        def rows():
            for league, path in SOURCES.items():
                kept = 0
                with open_dataset(path) as (header, source):
                    if not header:
                        raise ValueError(f"missing dataset header: {path}")
                    for row in source:
                        if row["id"].rsplit("_", 1)[1] >= end_stamp:
                            continue
                        assert row["type"] == "pathOfLegend", row["id"]
                        row["type"] = "ranked"
                        self.league_of.append(league)
                        kept += 1
                        yield row
                counts[league] = kept

        self.corpus = Corpus(rows())
        assert not self.corpus.counts["invalid"] and not self.corpus.counts["missing_player_time"]
        self.league_of = np.array(self.league_of, dtype=np.int8)
        data = self.corpus.data
        league = self.league_of[data["ordinal"]]
        times = data["time"]
        assert times.max() < ms(TEST_END)
        bounds = {"train": (None, ms(VAL_START)), "val": (ms(VAL_START), ms(TEST_START)),
                  "test": (ms(TEST_START), ms(TEST_END))}
        self.folds = {}
        for n in LEAGUES:
            for fold, (lo, hi) in bounds.items():
                ix = np.flatnonzero((league == n) & (times < hi) & ((times >= lo) if lo else True))
                if len(ix) < sizes[fold]:
                    raise SystemExit(f"L{n} {fold} has {len(ix):,} rows, needs {sizes[fold]:,}")
                rng = np.random.default_rng([FOLD_SEED, n, list(bounds).index(fold)])
                self.folds[fold, n] = np.sort(rng.choice(ix, sizes[fold], replace=False))
        assert all(times[self.folds["train", n]].max() < times[self.folds["val", n]].min()
                   and times[self.folds["val", n]].max() < times[self.folds["test", n]].min()
                   for n in LEAGUES)
        # Pm: an equal share of each league's training fold.
        share = np.array_split(np.arange(sizes["train"]), len(LEAGUES))
        rng = np.random.default_rng([FOLD_SEED, 99])
        self.train_sets = {f"D{n}": self.folds["train", n] for n in LEAGUES}
        self.train_sets["Pm"] = np.sort(np.concatenate(
            [rng.permutation(self.folds["train", n])[:len(s)] for n, s in zip(LEAGUES, share)]))
        self.train_sets["Pf"] = np.sort(np.concatenate([self.folds["train", n] for n in LEAGUES]))
        self.pooled_val = np.sort(np.concatenate([self.folds["val", n] for n in LEAGUES]))
        self.view = lambda ix: DeckView(self.corpus, ix)
        self.vocab = vocabulary()
        self.source_counts = counts
        self._contexts = {}

    def owners(self, fold, n):
        return self.corpus.data["owner"][self.folds[fold, n]]

    def contexts(self, fold, n):
        """[(reveals, x, y)] with every deck's contexts contiguous, identical for every arm."""
        from clash_predictor.data.encoding import PackedDecks
        from clash_predictor.experiments.evaluation import Masks
        if (fold, n) not in self._contexts:
            packed = PackedDecks(self.view(self.folds[fold, n]), "default", self.vocab)
            assert len(packed.rows) == len(self.folds[fold, n])
            self._contexts[fold, n] = list(Masks().contexts(packed))
        return self._contexts[fold, n]

    def save_folds(self, path):
        data = self.corpus.data
        np.savez_compressed(path, **{f"{fold}_L{n}": data["identity"][ix] for (fold, n), ix in self.folds.items()},
                            **{f"train_{arm}": data["identity"][ix] for arm, ix in self.train_sets.items()})

    def concentration(self, n):
        tokens = self.corpus.data["tokens"][self.folds["train", n]][:, :8]
        decks = np.unique(np.sort(tokens, axis=1), axis=0, return_counts=True)[1]
        cards = np.bincount(tokens.ravel())
        p, q = decks / decks.sum(), cards[cards > 0] / cards.sum()
        deck_entropy = float(-(p * np.log(p)).sum())
        return dict(unique_deck_share=len(decks) / len(tokens), effective_decks=math.exp(deck_entropy),
                    card_entropy_bits=float(-(q * np.log2(q)).sum()),
                    top10_deck_share=float(np.sort(p)[::-1][:10].sum()),
                    owners=int(len(np.unique(self.corpus.data["owner"][self.folds["train", n]]))))


# Fit --------------------------------------------------------------------------

def fit_name(arm, seed):
    return f"fit {arm} s{seed}"


def fit_all(data, progress, seeds, epochs_override=None):
    from clash_predictor.models.mlp import train_torch
    from clash_predictor.models.optimization import TrainingOptions
    progress.plan("fit", [fit_name(a, s) for s in seeds for a in ARMS])
    for seed in seeds:
        for arm in ARMS:
            name, path = fit_name(arm, seed), OUT / "models" / f"{arm}_s{seed}.pt"
            if path.exists():
                progress.done(name)
                continue
            train = data.view(data.train_sets[arm])
            val_ix = data.folds["val", int(arm[1])] if arm.startswith("D") else data.pooled_val
            epochs = epochs_override or epochs_for(len(train))
            state = path.with_suffix(".train")
            path.parent.mkdir(parents=True, exist_ok=True)
            progress.start(name, epochs=epochs, epoch=0, decks=len(train))
            print(f"[{name}] {len(train):,} decks, {epochs} epochs, validation {len(val_ix):,}", flush=True)

            def log(line, name=name):
                print(f"  [{name}] {line}", flush=True)
                if line.startswith("epoch"):
                    progress.update(name, epoch=int(line.split()[1]), epoch_time=time.time())
                elif line.startswith("Resuming"):
                    progress.update(name, epoch=int(line.split()[-1]), resumed_from=int(line.split()[-1]),
                                    resume_time=time.time())

            options = TrainingOptions(masks_per_deck=MASKS, optimizer=CONFIG["optimizer"],
                                      weight_decay=CONFIG["weight_decay"], schedule=CONFIG["schedule"],
                                      precision=precision(),
                                      # Smoke runs have fewer updates than the warmup.
                                      warmup_steps=min(CONFIG["warmup"],
                                                       epochs * -(-len(train) * MASKS // CONFIG["batch"]) // 2))
            model = train_torch(train, validation_decks=data.view(val_ix), vocabulary=data.vocab,
                                task="multilabel", embed_dim=CONFIG["embed"], hidden=CONFIG["hidden"],
                                dropout=CONFIG["dropout"], lr=CONFIG["lr"], batch=CONFIG["batch"], seed=seed,
                                max_epochs=epochs, patience=epochs + 1, training=options, state_path=state,
                                resume=state.exists(), log=log)
            model.meta["league_study"] = dict(arm=arm, decks=len(train), epochs=epochs, seed=seed)
            model.save(path)
            state.unlink(missing_ok=True)
            meta = model.meta
            progress.done(name, best_epoch=meta.get("best_epoch"))
            print(f"  -> best epoch {meta.get('best_epoch')} of {meta.get('epochs')}, "
                  f"{meta.get('optimizer_steps', 0):,} updates, {meta.get('train_time_s', 0):.0f} s", flush=True)


# Score ------------------------------------------------------------------------

def model_folds(arm):
    """(fold, league, keep per-context recall for hybrids)"""
    if arm.startswith("D"):
        own = int(arm[1])
        return [("val", own, True)] + [("test", n, n == own) for n in LEAGUES]
    return [(fold, n, True) for fold in ("val", "test") for n in LEAGUES]


def score_models(data, progress, seeds):
    from clash_predictor.experiments.evaluation import RevealMetrics
    from clash_predictor.models.mlp import TorchModel
    names = [f"score {arm}" for arm in ARMS]
    progress.plan("score", names)
    for arm, name in zip(ARMS, names):
        todo = [(f, n, c) for f, n, c in model_folds(arm) if not (OUT / "scores" / f"{arm}.{f}{n}.npz").exists()]
        if not todo:
            progress.done(name)
            continue
        first = len(model_folds(arm)) - len(todo)
        progress.start(name, parts=len(model_folds(arm)), part=first, first_part=first)
        models = [TorchModel.load(OUT / "models" / f"{arm}_s{s}.pt", device="cuda") for s in seeds]
        assert all(m.vocabulary.tokens == data.vocab.tokens for m in models)
        for fold, n, keep in todo:
            out = OUT / "scores" / f"{arm}.{fold}{n}.npz"
            out.parent.mkdir(parents=True, exist_ok=True)
            decks = len(data.folds[fold, n])
            per_seed = np.empty((len(models), decks, 7))
            ctx = {}
            for r, x, y in data.contexts(fold, n):
                recalls = np.stack([np.concatenate([RevealMetrics(r).add(m.score_contexts(x[s:s + 8192]),
                                                                          y[s:s + 8192], data.vocab, calibrate=True)
                                                    for s in range(0, len(x), 8192)]) for m in models])
                per_seed[:, :, r - 1] = recalls.reshape(len(models), decks, -1).mean(2)
                if keep:
                    ctx[f"ctx{r}"] = recalls.mean(0).astype(np.float32)
            np.savez(out, recall=per_seed, **ctx)
            progress.update(name, part=progress.state["units"][name]["part"] + 1, part_time=time.time())
            print(f"[{name}] {fold} L{n}: {100 * per_seed.mean():.3f}", flush=True)
        progress.done(name)


def ref_folds(pool):
    if pool.startswith("L"):
        return [(f, int(pool[1])) for f in ("val", "test")]
    return [(f, n) for f in ("val", "test") for n in LEAGUES]


def score_refs(data, progress):
    from clash_predictor.data.encoding import PackedDecks
    from clash_predictor.experiments.evaluation import RevealMetrics
    from clash_predictor.experiments.references import References
    pools = [*(f"L{n}" for n in LEAGUES), "Pm", "Pf"]
    names = [f"refs {p}" for p in pools]
    progress.plan("refs", names)
    for pool, name in zip(pools, names):
        todo = [(f, n) for f, n in ref_folds(pool) if not (OUT / "refs" / f"{pool}.{f}{n}.npz").exists()]
        if not todo:
            progress.done(name)
            continue
        first = len(ref_folds(pool)) - len(todo)
        progress.start(name, parts=len(ref_folds(pool)), part=first, first_part=first)
        ix = data.train_sets[f"D{pool[1]}" if pool.startswith("L") else pool]
        refs = References(PackedDecks(data.view(ix), "default", data.vocab))
        for fold, n in todo:
            out = OUT / "refs" / f"{pool}.{fold}{n}.npz"
            out.parent.mkdir(parents=True, exist_ok=True)
            arrays = {}
            for r, x, y in data.contexts(fold, n):
                pop, ret, sup = [], [], []
                for s in range(0, len(x), 8192):
                    scores, support = refs.score(x[s:s + 8192], with_support=True)
                    ys = y[s:s + 8192]
                    pop.append(RevealMetrics(r).add(scores["popular"], ys, data.vocab, calibrate=True))
                    ret.append(RevealMetrics(r).add(scores["retrieval"], ys, data.vocab, calibrate=True))
                    sup.append(support["retrieval"])
                arrays[f"pop{r}"] = np.concatenate(pop).astype(np.float32)
                arrays[f"ret{r}"] = np.concatenate(ret).astype(np.float32)
                arrays[f"sup{r}"] = np.concatenate(sup).astype(np.int32)
            np.savez(out, **arrays)
            progress.update(name, part=progress.state["units"][name]["part"] + 1, part_time=time.time())
            print(f"[{name}] {fold} L{n}", flush=True)
        progress.done(name)


# Report -----------------------------------------------------------------------

def _owner_codes(data):
    """One integer per owner, shared by every test fold (owners recur across leagues)."""
    keys = np.concatenate([data.owners("test", n) for n in LEAGUES])
    codes = np.unique(keys, return_inverse=True)[1]
    bounds = np.cumsum([0, *(len(data.folds["test", n]) for n in LEAGUES)])
    return {n: codes[bounds[i]:bounds[i + 1]] for i, n in enumerate(LEAGUES)}


def contrast(terms, owners):
    """Estimate and owner-clustered SE of sum_i w_i * mean(v_i), each v_i per deck on test fold n_i."""
    estimate = sum(w * v.mean() for w, v, _ in terms)
    size = max(c.max() for c in owners.values()) + 1
    sums = np.zeros(size)
    for w, v, n in terms:
        sums += np.bincount(owners[n], weights=w * (v - v.mean()) / len(v), minlength=size)
    g = np.count_nonzero(sums)
    se = float(np.sqrt(g / max(g - 1, 1) * (sums @ sums)))
    return float(estimate), se


def p_two_sided(estimate, se):
    return math.erfc(abs(estimate / se) / math.sqrt(2)) if se > 0 else 0.0


def spearman_exact(y):
    x = np.arange(len(y))
    ranks = np.argsort(np.argsort(y))
    rho = 1 - 6 * ((ranks - x) ** 2).sum() / (len(y) * (len(y) ** 2 - 1))
    perms = [1 - 6 * ((np.array(p) - x) ** 2).sum() / (len(y) * (len(y) ** 2 - 1)) for p in permutations(x)]
    return float(rho), float(np.mean([abs(q) >= abs(rho) - 1e-12 for q in perms]))


def holm(pvalues):
    order = sorted(pvalues, key=pvalues.get)
    adjusted, running = {}, 0.0
    for i, key in enumerate(order):
        running = max(running, min(1.0, (len(order) - i) * pvalues[key]))
        adjusted[key] = running
    return adjusted


def route(val_model, val_ret, val_sup):
    """Per reveal count, the k (0 = model alone) with the best mean validation recall."""
    choice = []
    for r in range(1, 8):
        best = max((0, *KS), key=lambda k: (np.where(val_sup[r] >= k, val_ret[r], val_model[r]) if k else
                                            val_model[r]).mean())
        choice.append(best)
    return choice


def hybrid_decks(model, ret, sup, ks, decks):
    out = np.empty((decks, 7))
    for r in range(1, 8):
        k = ks[r - 1]
        values = np.where(sup[r] >= k, ret[r], model[r]) if k else model[r]
        out[:, r - 1] = values.reshape(decks, -1).mean(1)
    return out


def ctx_decks(values, decks):
    return np.stack([values[r].reshape(decks, -1).mean(1) for r in range(1, 8)], axis=1)


def load_npz(path, prefix):
    with np.load(path) as z:
        return {r: z[f"{prefix}{r}"] for r in range(1, 8)}


def report(data, seeds):
    owners = _owner_codes(data)
    test_n = {n: len(data.folds["test", n]) for n in LEAGUES}
    res = {"leagues": {}, "seeds": list(seeds), "sizes": SIZES,
           "boundaries": dict(val=VAL_START, test=TEST_START, test_end=TEST_END)}
    model_test = {}   # (arm, n) -> per-deck recall (decks, 7), seed mean
    seed_means = {}   # (arm, n) -> per-seed Mean Recall@H
    for arm in ARMS:
        for fold, n, _ in model_folds(arm):
            if fold == "test":
                with np.load(OUT / "scores" / f"{arm}.test{n}.npz") as z:
                    model_test[arm, n] = 100 * z["recall"].mean(0)
                    seed_means[arm, n] = list(100 * z["recall"].mean(axis=(1, 2)))
    arms_by_league = {}
    for n in LEAGUES:
        d = test_n[n]
        own = load_npz(OUT / "refs" / f"L{n}.test{n}.npz", "pop"), load_npz(OUT / "refs" / f"L{n}.test{n}.npz", "ret"), \
            load_npz(OUT / "refs" / f"L{n}.test{n}.npz", "sup")
        pop, ret, sup = own
        arms = {"popularity": 100 * ctx_decks(pop, d),
                "retrieval, popularity fallback": 100 * ctx_decks(
                    {r: np.where(sup[r] > 0, ret[r], pop[r]) for r in range(1, 8)}, d)}
        routes = {}
        for arm, pool in ((f"D{n}", f"L{n}"), ("Pm", "Pm"), ("Pf", "Pf")):
            val_model = load_npz(OUT / "scores" / f"{arm}.val{n}.npz", "ctx")
            val_ret = load_npz(OUT / "refs" / f"{pool}.val{n}.npz", "ret")
            val_sup = load_npz(OUT / "refs" / f"{pool}.val{n}.npz", "sup")
            ks = route(val_model, val_ret, val_sup)
            t_model = load_npz(OUT / "scores" / f"{arm}.test{n}.npz", "ctx")
            t_ret = load_npz(OUT / "refs" / f"{pool}.test{n}.npz", "ret")
            t_sup = load_npz(OUT / "refs" / f"{pool}.test{n}.npz", "sup")
            label = "dedicated" if arm.startswith("D") else arm
            arms[f"{label} model"] = model_test[arm, n]
            arms[f"{label} hybrid"] = 100 * hybrid_decks(t_model, t_ret, t_sup, ks, d)
            routes[label] = ks
        match = [float((sup[r] > 0).mean()) for r in range(1, 8)]
        arms_by_league[n] = arms
        league = res["leagues"][f"L{n}"] = dict(
            routes=routes, retrieval_match=match, concentration=data.concentration(n),
            test_decks=d, test_owners=int(len(np.unique(owners[n]))),
            dedicated_seeds=seed_means[f"D{n}", n], arms={})
        for name, values in arms.items():
            est, se = contrast([(1, values.mean(1), n)], owners)
            league["arms"][name] = dict(mean=est, se=se, by_reveal=list(values.mean(0)))
        for name, ref in (("dedicated - popularity", "popularity"), ("dedicated - Pm", "Pm model"),
                          ("dedicated - Pf", "Pf model"), ("dedicated hybrid - Pm hybrid", "Pm hybrid"),
                          ("dedicated hybrid - Pf hybrid", "Pf hybrid")):
            a = arms["dedicated hybrid"] if "hybrid" in name else arms["dedicated model"]
            est, se = contrast([(1, a.mean(1) - arms[ref].mean(1), n)], owners)
            league.setdefault("paired", {})[name] = dict(delta=est, se=se)
    # Cross-league matrix: D_i scored on test j.
    res["cross"] = {f"D{i}": {f"L{j}": float(model_test[f"D{i}", j].mean()) for j in LEAGUES} for i in LEAGUES}
    # Hypotheses.
    x = np.array(LEAGUES, float)
    slope_w = (x - x.mean()) / ((x - x.mean()) ** 2).sum()
    h = {}
    h["H1"] = contrast([(w, model_test[f"D{n}", n].mean(1), n) for w, n in zip(slope_w, LEAGUES)], owners)
    gains = {n: model_test[f"D{n}", n].mean(1) - arms_by_league[n]["popularity"].mean(1) for n in LEAGUES}
    h["H2"] = contrast([(w, gains[n], n) for w, n in zip(slope_w, LEAGUES)], owners)
    h["H3"] = contrast([(1 / 7, model_test[f"D{n}", n].mean(1) - model_test["Pm", n].mean(1), n)
                        for n in LEAGUES], owners)
    cells = [(i, j) for i in LEAGUES for j in LEAGUES if i != j]
    dist = np.array([abs(i - j) for i, j in cells], float)
    dist_w = (dist - dist.mean()) / ((dist - dist.mean()) ** 2).sum()
    h["H4"] = contrast([(w, model_test[f"D{i}", j].mean(1) - model_test[f"D{j}", j].mean(1), j)
                        for w, (i, j) in zip(dist_w, cells)], owners)
    expected = {"H1": 1, "H2": -1, "H3": 1, "H4": -1}
    pvals = {k: p_two_sided(*v) for k, v in h.items()}
    adjusted = holm(pvals)
    spearman = {"H1": spearman_exact([model_test[f"D{n}", n].mean() for n in LEAGUES]),
                "H2": spearman_exact([gains[n].mean() for n in LEAGUES])}
    res["hypotheses"] = {k: dict(estimate=h[k][0], se=h[k][1], p=pvals[k], p_holm=adjusted[k],
                                 expected_sign=expected[k], spearman=spearman.get(k),
                                 supported=bool(adjusted[k] < 0.05 and np.sign(h[k][0]) == expected[k]))
                         for k in h}
    (OUT / "results.json").write_text(json.dumps(res, indent=1, default=float))
    text = render(res)
    (OUT / "report.md").write_text(text, encoding="utf-8")
    print(text)


def render(res):
    lines = ["# Per-league study, test folds", "",
             "Mean Recall@H %, three-seed mean; +- is the owner-clustered standard error.", ""]
    names = list(res["leagues"]["L1"]["arms"])
    lines.append("| Arm | " + " | ".join(res["leagues"]) + " |")
    lines.append("|---|" + "---:|" * len(res["leagues"]))
    for name in names:
        lines.append(f"| {name} | " + " | ".join(f"{v['arms'][name]['mean']:.2f} +- {v['arms'][name]['se']:.2f}"
                                                 for v in res["leagues"].values()) + " |")
    lines += ["", "Paired changes (points, +- SE):", "",
              "| Comparison | " + " | ".join(res["leagues"]) + " |", "|---|" + "---:|" * 7]
    for name in res["leagues"]["L1"]["paired"]:
        lines.append(f"| {name} | " + " | ".join(f"{v['paired'][name]['delta']:+.2f} +- {v['paired'][name]['se']:.2f}"
                                                 for v in res["leagues"].values()) + " |")
    lines += ["", "Dedicated model by reveal count:", "", "| League | " + " | ".join(map(str, range(1, 8))) + " |",
              "|---|" + "---:|" * 7]
    for league, v in res["leagues"].items():
        lines.append(f"| {league} | " + " | ".join(f"{x:.2f}" for x in v["arms"]["dedicated model"]["by_reveal"]) + " |")
    lines += ["", "Meta concentration (training fold) and retrieval match rate (test, reveals 1-7):", "",
              "| League | Owners | Unique decks | Effective decks | Top-10 deck share | Card entropy, bits | Match % by reveal |",
              "|---|---:|---:|---:|---:|---:|---|"]
    for league, v in res["leagues"].items():
        c = v["concentration"]
        lines.append(f"| {league} | {c['owners']:,} | {100 * c['unique_deck_share']:.1f}% | {c['effective_decks']:,.0f} | "
                     f"{100 * c['top10_deck_share']:.1f}% | {c['card_entropy_bits']:.2f} | "
                     + " ".join(f"{100 * m:.0f}" for m in v["retrieval_match"]) + " |")
    lines += ["", "Routes chosen on validation (k per reveal count 1-7, 0 = model):", ""]
    for league, v in res["leagues"].items():
        lines.append(f"- {league}: " + "; ".join(f"{k} {r}" for k, r in v["routes"].items()))
    lines += ["", "Cross-league matrix, model alone (row: trained on, column: tested on):", "",
              "| | " + " | ".join(f"L{j}" for j in LEAGUES) + " |", "|---|" + "---:|" * 7]
    for arm, row in res["cross"].items():
        lines.append(f"| {arm} | " + " | ".join(f"{x:.2f}" for x in row.values()) + " |")
    lines += ["", "Hypotheses (Holm over four; estimates in points, slopes per league step):", "",
              "| | Estimate | SE | p | Holm p | Expected sign | Spearman rho (exact p) | Supported |",
              "|---|---:|---:|---:|---:|:---:|---|:---:|"]
    for k, v in res["hypotheses"].items():
        sp = f"{v['spearman'][0]:+.2f} ({v['spearman'][1]:.3f})" if v["spearman"] else ""
        lines.append(f"| {k} | {v['estimate']:+.3f} | {v['se']:.3f} | {v['p']:.2g} | {v['p_holm']:.2g} | "
                     f"{'+' if v['expected_sign'] > 0 else '-'} | {sp} | {'yes' if v['supported'] else 'no'} |")
    lines += ["", "Intervals are conditional on these fits; seed spread is in results.json "
              "(dedicated_seeds). Every result here is from the study's own test fold; confirmation "
              "needs a fresh test on battles collected after the study data.", ""]
    return "\n".join(lines)


# Status -----------------------------------------------------------------------

def _alive(pid):
    if sys.platform != "win32":
        try:
            os.kill(pid, 0)
            return True
        except OSError:
            return False
    kernel = ctypes.windll.kernel32
    handle = kernel.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
    if not handle:
        return False
    code = ctypes.c_ulong()
    kernel.GetExitCodeProcess(handle, ctypes.byref(code))
    kernel.CloseHandle(handle)
    return code.value == 259  # STILL_ACTIVE


def _hms(seconds):
    if seconds is None:
        return "?"
    seconds = int(max(0, seconds))
    return f"{seconds // 3600}:{seconds // 60 % 60:02d}:{seconds % 60:02d}"


def status():
    path = OUT / "progress.json"
    if not path.exists():
        print("The league study has not started.")
        return
    for _ in range(20):
        try:
            state = json.loads(path.read_text())
            break
        except (json.JSONDecodeError, PermissionError):
            time.sleep(0.1)
    now = time.time()
    units = state["units"]
    alive = _alive(state["pid"])
    finished = state.get("finished")
    if finished:
        health = "finished"
    elif state.get("error"):
        health = f"FAILED: {state['error']}"
    elif alive:
        health = f"running (pid {state['pid']}, last update {int(now - state['heartbeat'])} s ago)"
    else:
        health = "STOPPED: the process is gone; restart it to resume"
    local = lambda t: datetime.fromtimestamp(t).strftime("%a %H:%M")
    print(f"League study  started {local(state['started'])}  elapsed {_hms((finished or now) - state['started'])}")
    print(f"Status        {health}\n")

    def duration(u):
        return u["end"] - u["start"]

    def running_left(u, avg):
        """Seconds left on a running unit: from its epoch or part rate, else the stage average."""
        if u["kind"] == "fit" and u.get("epoch", 0) > u.get("resumed_from", 0):
            since = u.get("resume_time", u["start"])
            per = (u["epoch_time"] - since) / (u["epoch"] - u.get("resumed_from", 0))
            return max(0.0, per * (u["epochs"] - u["epoch"]) - (now - u["epoch_time"]))
        if u.get("parts") and u.get("part", 0) > u.get("first_part", 0):
            per = (u["part_time"] - u["start"]) / (u["part"] - u.get("first_part", 0))
            return max(0.0, per * (u["parts"] - u["part"]) - (now - u["part_time"]))
        return None if avg is None else max(0.0, avg - (now - u["start"]))

    total_left, unknown = 0.0, []
    print(f"{'Stage':8s} {'Done':>7s} {'Time spent':>11s} {'Avg each':>9s} {'Est. left':>10s}")
    for kind in ("prepare", "fit", "score", "refs"):
        group = [u for u in units.values() if u["kind"] == kind]
        timed = [u for u in group if u["status"] == "done" and not u.get("skipped")]
        n_done = sum(u["status"] == "done" for u in group)
        spent = sum(duration(u) for u in timed) + sum(now - u["start"] for u in group if u["status"] == "running")
        avg = float(np.mean([duration(u) for u in timed])) if timed else None
        running = [u for u in group if u["status"] == "running"]
        if avg is None and running:  # project the running unit's total
            r = running_left(running[0], None)
            avg = None if r is None else (now - running[0]["start"]) + r
        left = 0.0
        for u in running:
            r = running_left(u, avg)
            left = None if r is None or left is None else left + r
        pending = sum(u["status"] == "pending" for u in group)
        if pending and left is not None:
            left = None if avg is None else left + pending * avg
        if n_done == len(group):
            shown = "done"
        elif left is None:
            shown, _ = "?", unknown.append(kind)
        else:
            shown, total_left = _hms(left), total_left + left
        print(f"{kind:8s} {n_done:>3d}/{len(group):<3d} {_hms(spent):>11s} {_hms(avg) if avg else '-':>9s} {shown:>10s}")
    current = state.get("current")
    if current and not finished:
        u = units[current]
        if u["kind"] == "fit":
            print(f"\nNow: {current}, epoch {u.get('epoch', 0)}/{u['epochs']} on {u['decks']:,} decks, "
                  f"{_hms(now - u['start'])} in, about {_hms(running_left(u, None))} left")
        else:
            print(f"\nNow: {current}, part {u.get('part', 0)}/{u.get('parts', '?')}, {_hms(now - u['start'])} in")
    if finished:
        print(f"\nDone at {local(finished)}. Report: {(OUT / 'report.md').as_posix()}")
    elif state.get("error") or not alive:
        print("\nNo time estimate while stopped.")
    elif unknown:
        print(f"\nTime left: estimating ({', '.join(unknown)} not timed yet; needs one finished epoch or part)")
    else:
        print(f"\nTime left: about {_hms(total_left)}, finishing around {local(now + total_left)}")
    log = OUT / "run.log"
    if log.exists():
        tail = log.read_text(encoding="utf-8", errors="replace").splitlines()[-1:]
        if tail:
            print(f"Last log line: {tail[0][:150]}")


# Main -------------------------------------------------------------------------

def run(args):
    OUT.mkdir(parents=True, exist_ok=True)
    progress = Progress(OUT / "progress.json")
    try:
        progress.plan("prepare", ["prepare"])
        progress.start("prepare")
        sizes = {k: v // args.shrink for k, v in SIZES.items()}
        data = Data(sizes)
        data.save_folds(OUT / "folds.npz")
        (OUT / "folds.json").write_text(json.dumps(dict(
            sizes=sizes, source_rows=data.source_counts, boundaries=[VAL_START, TEST_START, TEST_END],
            train_sets={a: len(ix) for a, ix in data.train_sets.items()},
            epochs={a: args.epochs or epochs_for(len(ix)) for a, ix in data.train_sets.items()}), indent=1))
        progress.done("prepare")
        # Plan every stage up front so the time estimate covers all of them.
        progress.plan("fit", [fit_name(a, s) for s in args.seeds for a in ARMS])
        progress.plan("score", [f"score {a}" for a in ARMS])
        progress.plan("refs", [f"refs {p}" for p in (*(f"L{n}" for n in LEAGUES), "Pm", "Pf")])
        fit_all(data, progress, args.seeds, args.epochs)
        score_models(data, progress, args.seeds)
        score_refs(data, progress)
        report(data, args.seeds)
        progress.state["finished"] = time.time()
        progress.save()
    except BaseException as error:
        progress.state["error"] = f"{type(error).__name__}: {error}"
        progress.save()
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("run", "status", "report"))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--out", type=Path, default=OUT, help="result folder (for smoke runs)")
    parser.add_argument("--shrink", type=int, default=1, help="divide every fold size (smoke runs)")
    parser.add_argument("--epochs", type=int, help="override the epoch budget (smoke runs)")
    args = parser.parse_args()
    OUT = args.out
    if args.action == "run":
        run(args)
    elif args.action == "status":
        status()
    else:
        report(Data({k: v // args.shrink for k, v in SIZES.items()}), args.seeds)

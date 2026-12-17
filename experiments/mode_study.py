"""Fixed-budget, time-matched December game mode comparison. Run from repo root."""

import argparse
from collections import Counter, defaultdict
from copy import copy
import gzip
import hashlib
import json
from pathlib import Path
import random

import numpy as np

from clash_predictor.data.dataset import is_valid_deck
from clash_predictor.data.splitting import Corpus, DeckView
from clash_predictor.vocab import Vocabulary, variant_token, vocabulary_from_metadata


ROOT = Path("experiments/local/modes")
SOURCE = Path("data/datasets/broad_20261216.json.gz")
DAYS = tuple(f"202612{day}" for day in range(10, 16))
N = 40000
UNKNOWN = "(unreported tower)"
SEEDS = (11, 22, 33)


def vocabulary():
    with gzip.open(SOURCE) as src:
        mapping = vocabulary_from_metadata(json.loads(next(src))).export()
    del mapping["vocab_hash"]
    for field in ("tokens", "tower_troops"):
        mapping[field].append(UNKNOWN)
    return Vocabulary(mapping)


def prepare():
    ROOT.mkdir(parents=True, exist_ok=True)
    randomizer = random.Random(42)
    counts = defaultdict(Counter)
    with gzip.open(SOURCE) as src, gzip.open(ROOT / "pool.gz", "wb", compresslevel=2) as dst:
        header = json.loads(next(src))
        digest = hashlib.sha256()
        for line in src:
            row = json.loads(line)
            digest.update(json.dumps(row, sort_keys=True).encode() + b"\n")
            stamp = row["id"].split("_")[1]
            day = stamp[:8]
            if day not in DAYS and day != "20261216":
                continue
            mode = {"pathOfLegend": "ranked", "PvP": "ladder"}[row["type"]]
            counts[day][mode] += 1
            # Keep a uniform random pool of Ranked decks to bound RAM.
            if mode == "ladder" or randomizer.random() < 0.10:
                dst.write(line)
        assert digest.hexdigest() == header["deck_rows_sha256"]
        raw = SOURCE.parent / "observations" / Path(header["source_path"]).name
        wars = ROOT / "wars.jsonl.gz"
        if not wars.exists():
            with gzip.open(raw) as stream, gzip.open(wars, "wb", compresslevel=2) as cache:
                next(stream)
                for line in stream:
                    if b'"riverRacePvP"' in line:
                        cache.write(line)
        vocab = vocabulary()
        with gzip.open(wars) as stream:
            for line in stream:
                r = json.loads(line)
                day = r["id"].split("_")[1][:8]
                if day not in DAYS:
                    continue
                assert r["battle_type"] == "riverRacePvP" and not r["support_cards"]
                row = dict(id=r["id"], mode=r["game_mode"]["name"], type=r["battle_type"],
                           tower_troop=UNKNOWN, cards=[variant_token(c["name"], c["evolutionLevel"])
                                                      for c in r["cards"]])
                if is_valid_deck(row, vocab):
                    counts[day]["war"] += 1
                    dst.write(json.dumps(row).encode() + b"\n")
    print(dict(counts))
    (ROOT / "counts.json").write_text(json.dumps(counts, indent=2))


def freeze_screen():
    """Rebuild the fixed screen from the two original local API captures."""
    from itertools import islice
    with gzip.open(ROOT / "screen.gz", "xb") as out:
        for name, count in (("supplement", 2526), ("supplement_follow", 33032)):
            with gzip.open(ROOT / f"{name}.jsonl.gz") as src:
                for line in islice(src, count):
                    out.write(line)


QUOTAS = (1200, 1800, 3000, 5000, 10000, 19000)
TARGETS = ("ranked", "ladder")


def load(friendly=False):
    vocab = vocabulary()

    def rows():
        with gzip.open(ROOT / "pool.gz") as src:
            for line in src:
                row = json.loads(line)
                if row["type"] == "riverRacePvP":
                    row["type"] = "war" if row["mode"] == "CW_Battle_1v1" else "special"
                else:
                    row["type"] = {"pathOfLegend": "ranked", "PvP": "ladder"}[row["type"]]
                yield row
        if friendly:
            with gzip.open(ROOT / "screen.gz") as src:
                for line in src:
                    row = json.loads(line)
                    if row["id"].split("_")[1][:8] not in DAYS or not is_valid_deck(row, vocab):
                        continue
                    if row["type"] in ("friendly", "clanMate") and row["mode"] == "Friendly":
                        row["type"] = "friendly"
                        yield row
                    elif row["type"] == "tournament" and row["mode"] == "Tournament":
                        yield row

    corpus = Corpus(rows())
    assert not corpus.counts["invalid"] and not corpus.counts["missing_player_time"]
    dates = corpus.data["time"].astype("datetime64[ms]")
    modes = corpus.data["battle_type"]
    pools = {}
    for mode in corpus.types:
        selected = modes == corpus.types.index(mode)
        for day in DAYS:
            date = np.datetime64("2026-12-" + day[-2:])
            pools[mode, day] = np.flatnonzero(selected & (dates.astype("datetime64[D]") == date))
        if mode in TARGETS:
            for split, start, end, size in [
                ("val", "2026-12-16", "2026-12-16T08", 5000),
                ("test", "2026-12-16T08", "2026-12-17", 12000),
            ]:
                ix = np.flatnonzero(selected & (dates >= np.datetime64(start)) & (dates < np.datetime64(end)))
                pools[mode, split] = np.random.default_rng(42).choice(ix, size, replace=False)
    for day in DAYS:
        pools["allwar", day] = np.concatenate([pools["war", day], pools["special", day]])
    print(corpus.counts, {m: [len(pools[m, d]) for d in DAYS] for m in corpus.types}, flush=True)
    return corpus, pools


def holdout(corpus, pools, split):
    return DeckView(corpus, np.concatenate([pools[m, split] for m in TARGETS]))


def allocation(arm):
    counts = json.loads((ROOT / "counts.json").read_text())
    result = {}
    for day, n in zip(DAYS, QUOTAS):
        if arm in TARGETS:
            result[day] = {arm: n}
        elif arm.startswith("ranked-"):
            ranked = round(n * float(arm.split("-")[1]) / 100)
            result[day] = dict(ranked=ranked, ladder=n - ranked)
        elif arm in ("natural", "current"):
            c = counts[day]
            total = c["ranked"] + c["ladder"] + (c["war"] if arm == "natural" else 0)
            war = round(n * c["war"] / total) if arm == "natural" else 0
            ladder = round(n * c["ladder"] / total)
            result[day] = dict(ranked=n - ladder - war, ladder=ladder, allwar=war)
        else:
            mode, pct = ("war", "0") if arm in ("balanced", "masked") else arm.split("-")
            add = round(n * float(pct) / 100)
            ladder = (n - add) // 2
            result[day] = dict(ranked=n - add - ladder, ladder=ladder)
            if add:
                result[day][mode] = add
    return result


def sample(corpus, pools, arm, seed):
    # Keep common examples at the same positions, even as the mixture changes.
    batches = []
    for i, (day, sizes) in enumerate(allocation(arm).items()):
        pieces = []
        for mode, count in sizes.items():
            rng = np.random.default_rng([seed, i, *mode.encode()])
            pool = pools[mode, day]
            if count > len(pool):
                raise ValueError(f"{day} needs {count} {mode}, only {len(pool)} available")
            pieces.append(rng.permutation(pool)[:count])
        ranked, ladder, *extra = pieces if len(pieces) > 1 else [pieces[0], np.array([], dtype=int)]
        k = min(len(ranked), len(ladder))
        batches.append(np.concatenate([np.column_stack([ranked[:k], ladder[:k]]).ravel(),
                                       ranked[k:], ladder[k:], *extra]))
    indices = np.random.default_rng(seed).permutation(np.concatenate(batches))
    assert len(indices) == len(np.unique(indices)) == N
    if arm == "masked":
        corpus = copy(corpus)
        corpus.data = corpus.data.copy()
        # Match the positions of omitted towers to those in the 10% war arms.
        omit = np.concatenate([np.arange(n) >= n * 0.9 for n in QUOTAS])
        omitted = np.random.default_rng(seed).permutation(omit)
        corpus.data["tokens"][indices[omitted], 8] = corpus.names.index(UNKNOWN)
    return DeckView(corpus, indices)


def fit(arms, seeds):
    from clash_predictor.models.mlp import train_torch
    from clash_predictor.models.optimization import TrainingOptions
    corpus, pools = load(any(a.startswith(("friendly", "tournament")) for a in arms))
    val = holdout(corpus, pools, "val")
    test = holdout(corpus, pools, "test")
    assert corpus.data["time"][val.indices].max() < corpus.data["time"][test.indices].min()
    for seed in seeds:
        for arm in arms:
            path = ROOT / f"{arm}_{seed}.pt"
            if path.exists():
                continue
            train = sample(corpus, pools, arm, seed)
            assert corpus.data["time"][train.indices].max() < corpus.data["time"][val.indices].min()
            print("Fitting", arm, seed, flush=True)
            model = train_torch(train, validation_decks=val, vocabulary=vocabulary(), task="multilabel",
                                hidden=(512, 256), seed=seed, max_epochs=20, patience=20,
                                training=TrainingOptions(masks_per_deck=8), log=lambda line: None)
            meta = model.meta
            meta["mode_study"] = dict(arm=arm, allocation=allocation(arm))
            assert meta["optimizer_steps"] == 6400 and meta["n_train_scored_decks"] == N
            assert meta["n_validation_scored_decks"] == len(val)
            model.save(path)
            print(arm, seed, meta["best_epoch"], meta["best_val_loss"], meta["train_time_s"], flush=True)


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
            path = ROOT / f"{arm}_{seed}.pt"
            out = path.with_suffix(f".{split}.npz")
            if out.exists():
                continue
            model = TorchModel.load(path, device="cuda")
            assert model.vocabulary.tokens == vocab.tokens
            by_reveal = []
            report = {}
            for r, x, y in masks:
                metrics = RevealMetrics(r)
                recalls = []
                for start in range(0, len(x), 8192):
                    sl = slice(start, start + 8192)
                    recalls.append(metrics.add(model.score_contexts(x[sl]), y[sl], vocab, calibrate=True))
                by_reveal.append(np.concatenate(recalls).reshape(len(view), -1).mean(1))
                report[r] = metrics.report()
            recall = np.stack(by_reveal, axis=1)
            np.savez(out, recall=recall, owners=corpus.data["owner"][view.indices],
                     ids=corpus.data["identity"][view.indices])
            out.with_suffix(".json").write_text(json.dumps(report, indent=2))
            print(arm, seed, split, recall.mean(), recall.reshape(2, -1).mean(1), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "freeze", "fit", "val", "test"))
    parser.add_argument("arms", nargs="*")
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare()
    elif args.action == "freeze":
        freeze_screen()
    elif args.action == "fit":
        fit(args.arms, args.seeds)
    else:
        score(args.arms, args.seeds, args.action)

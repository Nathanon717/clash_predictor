"""Freeze a reproducible question, then score all contenders on the same contexts."""

import hashlib
import json
from pathlib import Path

import numpy as np

from clash_predictor.data.encoding import PackedDecks
from clash_predictor.data.splitting import Corpus, DeckView
from clash_predictor.data.task import EVAL_SEED, TASK_VERSION
from clash_predictor.experiments.comparison import comparison_seeds, paired, summarize
from clash_predictor.experiments.evaluation import DRAWS, EVALUATION_VERSION, REVEALS, Masks, RevealMetrics
from clash_predictor.experiments.references import References
from clash_predictor.prediction.inference import score_encoded_contexts
from clash_predictor.vocab import mapping_digest, vocabulary_from_metadata

BASELINES = ("popular", "tower", "retrieval", "retrieval_tower")


def _spec(partition, vocabulary, exhaustive):
    return {"evaluation_version": EVALUATION_VERSION, "task_version": TASK_VERSION,
            "partition": partition, **vocabulary.metadata(), "primary": "mean_recall",
            "masks": "exhaustive" if exhaustive else {"seed": EVAL_SEED, "draws": DRAWS}}


def freeze(path, partition, vocabulary, exhaustive):
    spec = _spec(partition, vocabulary, exhaustive)
    with Path(path).open("x", encoding="utf-8") as file:
        json.dump(spec, file, indent=2, allow_nan=False)
        file.write("\n")
    return mapping_digest(spec)


def replay(path, corpus):
    spec = json.loads(Path(path).read_text(encoding="utf-8"))
    try:
        vocabulary = vocabulary_from_metadata(spec)
        parts, actual = corpus.partition(**spec["partition"]["settings"])
        exhaustive = spec["masks"] == "exhaustive"
    except (KeyError, TypeError, AttributeError) as error:
        raise ValueError("invalid benchmark manifest") from error
    if spec != _spec(actual, vocabulary, exhaustive):
        raise ValueError("benchmark dataset, partition or evaluation protocol differs from manifest")
    return spec, parts, vocabulary, exhaustive


def _configuration(meta):
    keys = ("kind", "task", "evo_mode", "hidden", "embed_dim", "d_model", "nhead", "num_layers",
            "dim_ff", "dropout", "lr", "batch", "model_version", "mask_seed", "hidden_weights",
            "max_iter", "patience", "pretrain_epochs", "training_version", "training",
            "matmul_precision", "deterministic_mode", "validation_draws", "validation_seed")
    return {k: meta[k] for k in keys if k in meta}


def _load_models(paths, partition, train, vocabulary):
    models, configs, checkpoints = {}, {}, []
    for label, path in paths:
        if not label or label in BASELINES or label.startswith("hybrid/"):
            raise ValueError("choose a unique method name outside popular, tower, retrieval, retrieval_tower and hybrid/")
        from clash_predictor.models import load_model
        model = load_model(path)
        meta = model.meta
        mode = meta.get("evo_mode", "default")
        settings = partition["settings"]
        # 'both' is an input feature difference. Its exact labels and splits
        # are identical to 'default'. Collapsed targets are a separate question.
        expected = {**partition, "settings": {**settings, "evo_mode": mode}}
        if ((mode == "ignore") != (settings["evo_mode"] == "ignore")
                or meta.get("partition") != expected or meta.get("task_version") != TASK_VERSION
                or model.vocabulary.export() != vocabulary.export()
                or meta.get("n_train_scored_decks") != len(train.rows)
                or meta.get("train_target_ids") != train.target_ids):
            raise ValueError(f"{path} differs from benchmark partition, task, vocabulary or training support")
        config = _configuration(meta)
        if configs.setdefault(label, config) != config:
            raise ValueError(f"{label} mixes different training configurations")
        seed = meta.get("seed")
        if type(seed) is not int or (label, seed) in models:
            raise ValueError(f"missing or duplicate training seed for {label}")
        models[label, seed] = model
        digest = hashlib.sha256()
        with Path(path).open("rb") as file:
            for chunk in iter(lambda: file.read(1024 * 1024), b""):
                digest.update(chunk)
        checkpoints.append(dict(method=label, seed=seed, sha256=digest.hexdigest(),
                                path=str(path), configuration=config,
                                training={k: meta[k] for k in ("epochs", "examples_per_epoch",
                                          "optimizer_steps", "train_time_s", "stop_reason",
                                          "best_epoch", "best_val_loss", "n_params", "device",
                                          "best_score", "selected_val_loss", "peak_cuda_bytes",
                                          "n_trainable_params", "pretraining", "torch_version") if k in meta}))
    return models, checkpoints


def _indices(view, packed):
    return view.indices if packed.positions is None else view.indices[packed.positions]


def _populations(parts, fold, train, held):
    view = parts[fold]
    data = view.corpus.data
    fit = _indices(parts["train"], train)
    idx = _indices(view, held)
    owners = data["owner"][idx]
    known = owners != np.void(bytes(16))
    seen = np.isin(owners, data["owner"][fit])
    groups = {"player/seen": np.flatnonzero(known & seen), "player/new": np.flatnonzero(known & ~seen),
              "player/unknown": np.flatnonzero(~known)}
    for label, field, names in (("type", "battle_type", view.corpus.types),
                                ("arena", "arena", view.corpus.arenas)):
        codes = data[field][idx]
        order = codes.argsort()
        unique, counts = np.unique(codes, return_counts=True)
        for code, indices in zip(unique, np.split(order, counts.cumsum()[:-1])):
            groups[f"{label}/{names[code] or '(missing)'}"] = indices
    # Match the deck split's definition across towers and variants.
    def base_keys(packed):
        base = np.sort(packed.labels.base[packed.rows[:, :8]], axis=1)
        return base.view(np.dtype((np.void, base.dtype.itemsize * 8))).ravel()

    repeated = np.isin(base_keys(held), base_keys(train))
    groups.update({"base_deck/seen": np.flatnonzero(repeated), "base_deck/new": np.flatnonzero(~repeated)})
    # Unknown owners are separate observations. Do not treat them as one player.
    players, inverse = np.unique(owners[known], return_inverse=True)
    clusters = np.empty(len(idx), dtype=int)
    clusters[known] = inverse
    clusters[~known] = len(players) + np.arange((~known).sum())
    return {name: ids for name, ids in groups.items() if len(ids)}, clusters, int(known.sum())


class _Run:
    def __init__(self, n):
        self.metrics = {r: RevealMetrics(r) for r in REVEALS}
        self.recalls = np.empty((n, 7))
        self.routes = {r: np.zeros((2, 2)) for r in REVEALS}

    def add(self, r, rows, scores, y, vocab, matched, calibrate, support=None):
        recall = self.metrics[r].add(scores, y, vocab, calibrate=calibrate, support=support)
        self.recalls[rows, r - 1] = recall.reshape(rows.stop - rows.start, -1).mean(axis=1)
        for i, mask in enumerate((matched, ~matched)):
            self.routes[r][i] += (mask.sum(), recall[mask].sum())

    def report(self, groups):
        curve = {}
        for r, metric in self.metrics.items():
            row = metric.report(reliability=True)
            for name, (n, total) in zip(("match", "miss"), self.routes[r]):
                row[name] = {"contexts": int(n), "recall_at_hidden": float(total / n) if n else None}
            curve[str(r)] = row
        populations = {}
        for name, indices in groups.items():
            subset = self.recalls[indices]
            means = subset.mean(axis=0)
            populations[name] = {"decks": len(subset), "mean_recall": float(means.mean()),
                                 "recall_by_reveal": means.tolist()}
        return {"mean_recall": float(self.recalls.mean()), "by_reveal": curve,
                "populations": populations}


def _score(view, mode, vocabulary, train, models, runs, exhaustive):
    refs = References(train)
    masks = Masks(exhaustive=exhaustive)
    # Separate streams make actual mask fingerprints independent of batch boundaries.
    digests = {r: hashlib.sha256() for r in REVEALS}
    size = 4096 // 70 if exhaustive else 512
    offset = 0
    for start in range(0, len(view), size):
        batch = DeckView(view.corpus, view.indices[start:start + size])
        packed = PackedDecks(batch, mode, vocabulary, allow_empty=True)
        rows = slice(offset, offset + len(packed.rows))
        offset = rows.stop
        for r, x, y in masks.contexts(packed):
            digests[r].update(np.ascontiguousarray(np.column_stack((x, y)), dtype="<u4"))
            baselines, support = refs.score(x, with_support=True)
            retrieval = baselines["retrieval"]
            matched = support["retrieval"] > 0
            for name, scores in baselines.items():
                route = support[name] > 0 if name in support else matched
                runs[name, None].add(r, rows, scores, y, vocabulary, route, True, support.get(name))
            for (name, seed), model in models.items():
                scores = score_encoded_contexts(model, model.labels.add_extras(x))
                calibrate = r == 7 or model.meta["task"] == "multilabel"
                runs[name, seed].add(r, rows, scores, y, vocabulary, matched, calibrate)
                hybrid = np.where(matched[:, None], retrieval, scores)
                runs["hybrid/" + name, seed].add(r, rows, hybrid, y, vocabulary, matched, calibrate)
    return {str(r): digest.hexdigest() for r, digest in digests.items()}


def benchmark(corpus, manifest, *, fold="validation", paths=(), compare=None):
    if fold not in ("validation", "test"):
        raise ValueError("benchmark requires validation or test")
    spec, parts, vocab, exhaustive = replay(manifest, corpus)
    partition = spec["partition"]
    mode = "ignore" if partition["settings"]["evo_mode"] == "ignore" else "default"
    # Corpus collapses replay IDs before splitting. Verify disjoint source rows
    # without sorting or retaining another copy of the training observations.
    in_train = np.zeros(len(corpus.data), dtype=bool)
    in_train[parts["train"].indices] = True
    if in_train[parts[fold].indices].any():
        raise ValueError("retrieval training and held-out partitions share observations")
    train = PackedDecks(parts["train"], mode, vocab)
    held = PackedDecks(parts[fold], mode, vocab)
    models, checkpoints = _load_models(paths, partition, train, vocab)
    keys = [(name, None) for name in BASELINES if name != "retrieval_tower"]
    for name, seed in models:
        keys.extend([(name, seed), ("hybrid/" + name, seed)])
    keys.append(("retrieval_tower", None))  # Preserve older result positions.
    if compare:
        if len(compare) != 2 or len(set(compare)) != 2 or not set(compare) <= {name for name, _ in keys}:
            raise ValueError("--compare requires two distinct benchmark method names")
        seeds = [{seed for name, seed in keys if name == method} for method in compare]
        comparison_seeds(*seeds)
    groups, clusters, known = _populations(parts, fold, train, held)
    runs = {key: _Run(len(held.rows)) for key in keys}
    context_hashes = _score(parts[fold], mode, vocab, train, models, runs, exhaustive)

    outcomes = {}
    results = []
    for (name, seed), run in runs.items():
        outcomes.setdefault(name, {})[seed] = run.recalls.mean(axis=1)
        results.append(dict(method=name, seed=seed, **run.report(groups)))
    report = {
        "benchmark_sha256": mapping_digest(spec), "evaluation_version": EVALUATION_VERSION,
        "partition": fold, "primary": spec["primary"], "masks": spec["masks"],
        "checkpoint_files": checkpoints, "bin_count": 10, "contexts_sha256": context_hashes,
        "coverage": {"train": len(train.rows), "train_input": train.n_input,
                     "held_out": len(held.rows), "held_out_input": held.n_input,
                     "known_owner_rows": known, "unsupported_train": sorted(train.unsupported),
                     "unsupported_held_out": sorted(held.unsupported),
                     "unseen_target_slots": int((~np.isin(held.rows[:, :8], train.target_ids)).sum())},
        "summary": {name: summarize(group) for name, group in outcomes.items()},
        "results": results,
    }
    if compare:
        a, b = compare
        report["comparison"] = dict(candidate=a, reference=b, **paired(outcomes[a], outcomes[b], clusters))
    return report


def run(args):
    report = benchmark(Corpus.read(args.dataset), args.manifest, fold=args.partition,
                       paths=args.model, compare=args.compare)
    if args.out:
        with Path(args.out).open("x", encoding="utf-8") as file:
            json.dump(report, file, indent=2, allow_nan=False)
            file.write("\n")
        report.pop("results")
    print(json.dumps(report, indent=2, allow_nan=False))

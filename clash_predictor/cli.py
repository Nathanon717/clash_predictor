"""Command-line entry point for deck completion research."""

import argparse
import json
import sqlite3
import sys
from pathlib import Path

from clash_predictor.config import DATASET_DIR
from clash_predictor.data.task import TASKS, TASK_VERSION
from clash_predictor.vocab import PINNED_VOCAB, Vocabulary, vocab_hash, vocabulary_from_metadata
from clash_predictor.experiments import archive, management, registry, training
from clash_predictor.experiments.options import (
    add_common, add_partition, axes_for, base_params, configured_arguments,
)
from clash_predictor.experiments.training import do_run, model_path, read_results


def _load(dataset, vocabulary_option):
    from clash_predictor.data.splitting import Corpus
    decks = Corpus.read(dataset)
    print(f"Loaded {len(decks.data):,} decks from {dataset}")
    return decks, _vocabulary(decks.meta, vocabulary_option)


def _vocabulary(meta, vocabulary_option):
    if vocabulary_option == "auto":
        vocabulary_option = "dataset" if meta and "mapping" in meta else "pinned"
    if vocabulary_option == "dataset":
        if not meta or "mapping" not in meta:
            raise ValueError("dataset has no embedded vocabulary; supply --vocab PATH or pinned")
        vocabulary = vocabulary_from_metadata(meta)
    elif vocabulary_option == "pinned":
        vocabulary = PINNED_VOCAB
    else:
        vocabulary = Vocabulary.read(vocabulary_option)
    return vocabulary


# --------------------------------------------------------------------------- #
# subcommands
# --------------------------------------------------------------------------- #

def cmd_run(a):
    axes = axes_for(a)
    if any(len(values) != 1 for values in axes.values()):
        raise ValueError("use sweep for multiple parameter values")
    params = {**base_params(a), **{name: values[0] for name, values in axes.items()}}
    training.validate(params)
    decks, vocabulary = _load(a.dataset, a.vocab)
    do_run(decks, {**params, "vocabulary": vocabulary,
                   "state": a.state or a.resume, "resume": a.resume is not None})


def cmd_sweep(a):
    axes = axes_for(a)
    decks, vocabulary = _load(a.dataset, a.vocab)
    return management.sweep(decks, vocabulary, base_params(a), axes, a)


def _current_vocab_hashes():
    """The pinned legacy vocabulary and the current catalogue's; catalogue growth makes older runs stale."""
    from clash_predictor.data.catalogue import CATALOGUE_DIR, load_snapshot
    from clash_predictor.data.preparation import catalogue_mapping
    hashes = {vocab_hash}
    try:
        current = json.loads((CATALOGUE_DIR / "current.json").read_text(encoding="utf-8"))
        hashes.add(catalogue_mapping(load_snapshot(current["snapshot_id"]), "levels")["vocab_hash"])
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return hashes


def cmd_list(a):
    if a.limit < 1:
        raise ValueError("--limit must be positive")
    rows = read_results(a.status)
    if a.sweep:
        ids = {r["sweep"]["id"] for r in rows if r.get("sweep") and r["sweep"]["id"].startswith(a.sweep)}
        if len(ids) > 1:
            raise ValueError("ambiguous sweep ID")
        rows = [r for r in rows if (r.get("sweep") or {}).get("id") in ids]
    if a.seed is not None:
        rows = [r for r in rows if r.get("config", r.get("params", {})).get("seed") == a.seed]
    if a.comparable:
        protocol = registry.protocol(management.find(a.comparable))
        if not protocol:
            raise ValueError("reference run lacks verified evaluation provenance")
        rows = [r for r in rows if registry.protocol(r) == protocol]
    for f in ("dataset", "backend", "tag", "evaluated"):
        v = getattr(a, f)
        if v:
            rows = [r for r in rows if r.get(f) == v]
    if a.task:
        rows = [r for r in rows if r.get("task", "loo") == a.task]
    if not (a.stale_ok or a.sweep or a.comparable or a.status != "completed"):
        current = _current_vocab_hashes()
        rows = [r for r in rows if r.get("vocab_hash") in current]
    if a.summary:
        if a.status != "completed":
            raise ValueError("--summary requires completed runs")
        return management.summarize(rows, a.sort)
    if not rows and not a.json:
        print("No matching results.")
        return
    groups = {}
    pending = []
    for row in rows:
        if row["status"] != "completed":
            pending.append(row)
        else:
            groups.setdefault(registry.protocol(row), []).append(row)
    for protocol, group in groups.items():
        if protocol:
            group.sort(key=lambda r: _metric_sort_key(r, a.sort))
    if a.json:
        print(json.dumps(pending[:a.limit] + [r for g in groups.values() for r in g[:a.limit]]))
        return
    for row in pending[:a.limit]:
        print(row["id"], row["status"], row["dataset"], row.get("error", ""))
    for protocol, group in groups.items():
        if protocol:
            print(f"Protocol {protocol[:12]} (best {a.sort} first)")
        else:
            print("Unverified or unscored runs (journal order, excluded from rankings)")
        _table(group[:a.limit])


def cmd_eval(a):
    from clash_predictor.data.dataset import load_dataset, deck_split
    from clash_predictor.data.splitting import Corpus, VERSION
    from clash_predictor.experiments.evaluation import full_report
    from clash_predictor.models import load_model
    model = load_model(a.model, snapshot=a.vocab)
    evo = a.evo if a.evo != "auto" else model.meta.get("evo_mode", "default")
    saved = model.meta.get("partition")
    external = {}
    if a.reference and not a.external:
        raise ValueError("--reference requires --external")
    if a.external:
        if a.seed is not None or a.test_frac is not None or a.partition:
            raise ValueError("--external scores all rows and cannot take split overrides")
        from clash_predictor.data.splitting import DeckView
        import numpy as np
        corpus = Corpus.read(a.dataset)
        label = "external, overlap unverified"
        if saved or a.reference:
            reference = Corpus.read(a.reference or model.meta["dataset"])
            if saved and reference.sha256 != saved["rows_sha256"]:
                raise ValueError("use --reference to locate the original training dataset")
            if corpus.counts["missing_id"] or reference.counts["missing_id"]:
                raise ValueError("cannot verify external overlap without observation IDs")
            overlap = corpus.overlap(reference)
            if overlap["shared_ids"]:
                raise ValueError(f'external file shares {overlap["shared_ids"]} observation IDs with reference')
            external["shared_players"] = overlap["shared_players"]
            if not a.json:
                print(f"  shared players: {overlap['shared_players']}")
            label = "external, disjoint IDs" if saved else "external, disjoint from supplied reference"
        test = DeckView(corpus, np.arange(len(corpus.data)))
        external.update(counts=dict(corpus.counts), rows_sha256=corpus.sha256)
        if not a.json:
            print(f"  external counts: {dict(corpus.counts)}, rows_sha256={corpus.sha256}")
    elif saved:
        if a.seed is not None or a.test_frac is not None:
            raise ValueError("split overrides are only for legacy checkpoints")
        corpus = Corpus.read(a.dataset)
        if saved["version"] != VERSION or corpus.sha256 != saved["rows_sha256"]:
            raise ValueError("dataset or split version differs from checkpoint")
        parts, actual = corpus.partition(**saved["settings"])
        if (saved["source"] != actual["source"] or
                any(saved[key]["ordinal_sha256"] != actual[key]["ordinal_sha256"]
                    for key in ("train", "validation", "test"))):
            raise ValueError("partition or source metadata differs from checkpoint")
        label = a.partition or "test"
        test = parts[label]
    else:
        if a.partition:
            raise ValueError("legacy checkpoint has no recorded partitions")
        decks = load_dataset(a.dataset, strict=True)
        _, test = deck_split(decks, 0.2 if a.test_frac is None else a.test_frac,
                             42 if a.seed is None else a.seed)
        label = "legacy random subset, overlap unverified"
    rep = full_report(model, test, evo, robustness=True)
    if a.json:
        print(json.dumps(dict(model=a.model, dataset=a.dataset, partition=label, evo=evo,
                              task=model.meta.get("task", "loo"), vocab_hash=model.vocabulary.hash,
                              scoring_version=TASK_VERSION, metrics=rep, **external), allow_nan=False))
        return
    print(f"{a.model}  on {a.dataset}  ({len(test):,} decks, {label}, evo={evo})")
    print(f"  model vocabulary {model.vocabulary.hash}, task={model.meta.get('task', 'loo')}, "
          f"scoring version={TASK_VERSION}")
    for k, v in rep.items():
        if k == "by_reveal":
            continue
        value = f"{v:.4f}" if isinstance(v, float) else v
        print(f"  {k:12} {'n/a' if v is None else value}")
    columns = ("top1", "top3", "top5", "precision3", "precision5", "recall3", "recall5",
               "recall_at_hidden", "ece", "brier", "inclusion_brier", "predicted_count")
    print("revealed  contexts  " + " ".join(f"{key:>8}" for key in columns))
    for r, row in rep["by_reveal"].items():
        print(f"{r:>8}  {row['contexts']:>8}  " + " ".join(
            f"{_metric_text(row, key):>{max(len(key), 8)}}" for key in columns))


def _new_report(name: str) -> Path:
    """Fail before reading a large corpus. Writers still use exclusive creation."""
    path = Path(name)
    if path.exists() or path.is_symlink():
        raise ValueError(f"output already exists: {path}")
    if not path.parent.is_dir():
        raise ValueError(f"create the output directory first: {path.parent}")
    return path


def cmd_split(a):
    from clash_predictor.data.dataset import dataset_path
    from clash_predictor.data.splitting import Corpus, export_training

    if (a.vocab or a.exhaustive) and not a.benchmark_out:
        raise ValueError("--vocab and --exhaustive require --benchmark-out on split")
    manifest = _new_report(a.benchmark_out) if a.benchmark_out else None
    if a.train_out:
        output = dataset_path(a.train_out)
        if output.exists() or output.is_symlink():
            raise ValueError(f"output already exists: {output}")
        if manifest and manifest.resolve() == output.resolve():
            raise ValueError("--benchmark-out and --train-out require different paths")
    corpus = Corpus.read(a.dataset)
    parts, report = corpus.partition(strategy=a.split, split_seed=a.split_seed,
                                     val_frac=a.val_frac, test_frac=a.test_frac,
                                     battle_type=a.battle_type, val_from=a.val_from, test_from=a.test_from,
                                     sample=a.sample, evo_mode=a.evo,
                                     weighting="unique" if a.dedupe else a.weighting)
    overlap = corpus.overlap(Corpus.read(a.compare)) if a.compare else None
    vocab = None
    if a.benchmark_out:
        from clash_predictor.experiments.benchmark import freeze
        vocab = training.projected_vocabulary(corpus, _vocabulary(corpus.meta, a.vocab or "auto"))
    if a.train_out:
        export_training(a.dataset, parts["train"], report, a.train_out, vocabulary=vocab)
    if a.benchmark_out:
        report["benchmark_sha256"] = freeze(a.benchmark_out, report, vocab, a.exhaustive)
    if overlap:
        report["overlap"] = overlap
    print(json.dumps(report, indent=2))


def cmd_benchmark(a):
    if a.out:
        _new_report(a.out)
    from clash_predictor.experiments.benchmark import run
    run(a)


def cmd_datasets(a):
    for p in sorted(Path(DATASET_DIR).rglob("*.json.gz")):
        if "observations" in p.parts:
            continue
        print(f"  {str(p.relative_to(DATASET_DIR)):40} {p.stat().st_size / 1e6:8.1f} MB")


def cmd_models(a):
    tracked = {Path(r["model_file"]).resolve(): r for r in read_results()
               if r.get("model_file") and r.get("model_sha256")}
    failed = False
    paths = {p.resolve() for p in Path(training.MODEL_DIR).rglob("*.pt") if p.is_file()}
    for path in sorted(paths | tracked.keys()):
        row = tracked.get(path)
        info = [str(path)]
        if row:
            info.append(f"run={row['id']}")
            if not path.is_file():
                info.append("MISSING")
                failed = True
            elif a.verify:
                try:
                    registry.verify_artifact(row)
                    info.append("verified")
                except (ValueError, OSError) as error:
                    info.append(str(error))
                    failed = True
        else:
            info.append("untracked")
        meta = path.with_suffix(".meta.json")
        if meta.exists():
            try:
                m = json.loads(meta.read_text(encoding="utf-8"))
                if not isinstance(m, dict):
                    raise ValueError("expected metadata object")
                arch = (f"d={m.get('d_model')} heads={m.get('nhead')} layers={m.get('num_layers')}"
                        if m.get("kind") == "transformer" else f"hidden={m.get('hidden')}")
                info.append(f"{m.get('kind')} {arch} evo={m.get('evo_mode')} task={m.get('task', 'loo')}")
            except (OSError, ValueError) as error:
                info.append(f"invalid sidecar: {error}")
        print("  ".join(info))
    if a.verify and failed:
        return 1


# --------------------------------------------------------------------------- #

def _metric_sort_key(record, metric):
    value = record["metrics"].get(metric)
    return float("inf") if value is None else value if metric in ("ece", "brier") else -value


def _metric_text(metrics, name):
    value = metrics.get(name)
    return "n/a" if value is None else f"{value:.3f}"


def _table(records):
    hdr = ["id", "backend", "dataset", "architecture", "evo", "task", "ver", "fold", "scored/input",
           "top1", "top3", "top5", "ece", "brier", "mean_R", "when", "seed", "tag", "sweep"]
    w = [12, 11, 24, 14, 8, 10, 3, 10, 13, 7, 7, 7, 6, 7, 7, 16, 5, 10, 8]
    fmt = "  ".join(f"{{:<{x}}}" for x in w)
    print(fmt.format(*hdr))
    print("-" * (sum(w) + 2 * len(w)))
    for r in records:
        pr, m = r.get("params", {}), r["metrics"]
        if r.get("backend") == "transformer":
            arch = f"d{pr.get('embed')} h{pr.get('heads')} L{pr.get('layers')}"
        else:
            arch = str(pr.get("hidden", ""))
        print(fmt.format(
            r["id"][:12], r["backend"], r["dataset"][:24],
            arch[:14], str(pr.get("evo_mode", ""))[:8], r.get("task", "loo"),
            r.get("task_version", 1), r.get("evaluated", "legacy"),
            f"{m.get('n_scored_decks', '?')}/{m.get('n_input_decks', '?')}",
            _metric_text(m, "top1"), _metric_text(m, "top3"),
            _metric_text(m, "top5"), _metric_text(m, "ece"), _metric_text(m, "brier"), _metric_text(m, "mean_recall"), r.get("ts", "")[:16],
            str(pr.get("seed", "")), r.get("tag") or "", (r.get("sweep") or {}).get("id", "")[:12],
        ))


class CommandParser(argparse.ArgumentParser):
    """Require full option names even as subcommands gain new flags."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, allow_abbrev=False, **kwargs)


def build_parser() -> argparse.ArgumentParser:
    ap = CommandParser(description="Collect, train and evaluate Clash Royale deck predictors.",
                       epilog="Use COMMAND --help for options. Run python smoke.py for an offline check.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    from clash_predictor.prediction.retrieval import cmd_predict
    sp = sub.add_parser("predict", help="Retrieve matches or score a partial deck")
    sp.add_argument("--seen", nargs="+", required=True)
    sp.add_argument("--tower", help="Tower troop (omit for pooled retrieval without neural fallback)")
    sp.add_argument("--dataset", help="Optional deck file for exact retrieval")
    sp.add_argument("--model", default="historical", help="Fallback checkpoint, historical or none")
    sp.add_argument("--last-card-model", help="Override fallback at seven reveals (PATH, historical or none)")
    sp.add_argument("--json", action="store_true", help="Print structured prediction and score interpretation")
    sp.add_argument("--exact-tower", action="store_true", help="Require a matching tower in retrieval")
    sp.add_argument("--details", action="store_true", help="Print retrieval support and policy to stderr")
    sp.add_argument("--vocab", help="Matching vocabulary snapshot for a legacy checkpoint")
    sp.add_argument("--top", type=int, default=8)
    sp.set_defaults(func=cmd_predict)

    sp = sub.add_parser("run", help="Train one model and record its metrics")
    add_common(sp)
    sp.set_defaults(func=cmd_run)
    sp.add_argument("--evaluate", choices=("validation", "test"), default="validation")
    recovery = sp.add_mutually_exclusive_group()
    recovery.add_argument("--state", help="write atomic epoch state under models/ (new .train file)")
    recovery.add_argument("--resume", help="continue a .train file with the same run settings")
    sp = sub.add_parser("sweep", help="Compare a grid of configurations on validation")
    add_common(sp)
    sp.set_defaults(func=cmd_sweep, evaluate="validation")

    sp.add_argument("--dry-run", action="store_true", help="validate and print the grid without fitting")
    sp.add_argument("--max-runs", type=int, help="reject a larger Cartesian product")
    sp.add_argument("--resume-sweep", metavar="ID", help="retry unfinished cells of the identical grid")
    sp.add_argument("--fail-fast", action="store_true", help="stop on the first fitting error")

    sp = sub.add_parser("replay", help="refit a recorded configuration and check its metrics")
    sp.add_argument("id")
    sp.add_argument("--dataset", help="relocated copy of the same dataset")
    sp.add_argument("--save", help="new checkpoint name")
    sp.add_argument("--tag")
    sp.set_defaults(func=management.replay)

    sp = sub.add_parser("split", help="Audit research partitions without fitting a model")
    sp.add_argument("--dataset", required=True, help="gzip path or name under data/datasets/")
    sp.add_argument("--evo", choices=("default", "ignore", "both"), default="default")
    sp.add_argument("--compare", help="check for shared observation IDs and players with another gzip")
    sp.add_argument("--train-out", help="write the training rows for retrieval to a new gzip")
    sp.add_argument("--benchmark-out", help="freeze splits, vocabulary and masks in a new JSON manifest")
    sp.add_argument("--vocab", help="benchmark vocabulary (auto by default, pinned, dataset or a snapshot path)")
    sp.add_argument("--exhaustive", action="store_true", help="freeze all 254 masks per deck")
    add_partition(sp)
    sp.set_defaults(func=cmd_split)

    sp = sub.add_parser("benchmark", help="Compare baselines, checkpoints and hybrids on frozen masks")
    sp.add_argument("--dataset", required=True, help="gzip path or name under data/datasets/")
    sp.add_argument("--manifest", required=True, help="JSON from split --benchmark-out")
    sp.add_argument("--partition", choices=("validation", "test"), default="validation")
    sp.add_argument("--model", nargs=2, metavar=("NAME", "PATH"), action="append", default=[],
                    help="repeat a name for training seeds, also scores hybrid/NAME")
    sp.add_argument("--compare", nargs=2, metavar=("CANDIDATE", "REFERENCE"),
                    help="paired mean recall delta, e.g. hybrid/net net")
    sp.add_argument("--out", help="write full JSON to a new file and print only the summary")
    sp.set_defaults(func=cmd_benchmark)

    sp = sub.add_parser("fresh-test", help="Crawl fresh battles and compare predictors on the sightings")
    from clash_predictor.experiments.fresh_test import add_arguments as fresh_test_arguments
    fresh_test_arguments(sp)

    sp = sub.add_parser("history", help="index local historical evidence separately from research runs")
    sp.add_argument("--kind", choices=("notebook", "legacy", "csv", "web", "wandb", "notes"))
    sp.add_argument("--search", help="case-insensitive substring in indexed evidence")
    sp.add_argument("--json", action="store_true", help="emit one JSON object per item")
    sp.set_defaults(func=archive.history)

    sp = sub.add_parser("list", help="Filter and rank compatible runs")
    sp.add_argument("--dataset")
    sp.add_argument("--backend")
    sp.add_argument("--tag")
    sp.add_argument("--evaluated", choices=("validation", "test"))
    sp.add_argument("--task", choices=TASKS)
    sp.add_argument("--seed", type=int)
    sp.add_argument("--status", choices=("all", "started", "failed", "interrupted", "completed"),
                    default="completed")
    sp.add_argument("--sweep", metavar="ID")
    sp.add_argument("--comparable", metavar="RUN_ID")
    output = sp.add_mutually_exclusive_group()
    output.add_argument("--json", action="store_true")
    output.add_argument("--summary", action="store_true", help="group by configuration and training seeds")
    sp.add_argument("--sort", default="mean_recall", choices=["top1", "top3", "top5", "ece", "brier", "mean_recall"])
    sp.add_argument("--limit", type=int, default=30, help="rows per protocol (default 30)")
    sp.add_argument("--stale-ok", dest="stale_ok", action="store_true",
                    help="include runs whose vocab_hash is neither pinned nor the current catalogue's")
    sp.set_defaults(func=cmd_list, stale_ok=False)

    sp = sub.add_parser("show", help="Print a run record by ID or unique prefix")
    sp.add_argument("id")
    sp.set_defaults(func=management.show)
    sp.add_argument("--verify", action="store_true", help="check the saved checkpoint digest")

    sp = sub.add_parser("eval", help="Score a checkpoint on a saved partition or external data")
    sp.add_argument("--model", required=True)
    sp.add_argument("--vocab", help="Matching vocabulary snapshot for a legacy checkpoint")
    sp.add_argument("--dataset", required=True, help="gzip path or name under data/datasets/")
    sp.add_argument("--evo", default="auto", choices=("auto", "default", "ignore", "both"))
    sp.add_argument("--test-frac", type=float, help="legacy checkpoints only")
    sp.add_argument("--seed", type=int, help="legacy checkpoints only")
    sp.add_argument("--partition", choices=("validation", "test"),
                    help="saved checkpoints default to test, use validation during development")
    sp.add_argument("--reference", help="original corpus to check for overlapping IDs with --external")
    sp.add_argument("--external", action="store_true", help="score a separate file in full")
    sp.add_argument("--json", action="store_true", help="Print the full evaluation report as JSON")
    sp.set_defaults(func=cmd_eval)

    from clash_predictor.data import battle_export, collection, inspection, preparation
    sp = sub.add_parser("collect", help="Crawl battle logs and save observations and decks")
    collection.add_arguments(sp)
    sp.set_defaults(func=collection.run)
    sp = sub.add_parser("diagnose", help="Check collection credentials, catalogue and seeds")
    collection.add_seed_arguments(sp)
    sp.set_defaults(func=collection.diagnose)

    sp = sub.add_parser("prepare", help="Build a training dataset from saved observations")
    preparation.add_arguments(sp)
    sp.set_defaults(func=preparation.run)

    sp = sub.add_parser("export", help="Build a repeatable training dataset from the battle store")
    battle_export.add_arguments(sp)
    sp.set_defaults(func=battle_export.run)

    sp = sub.add_parser("inspect", help="Audit saved observations or training decks offline")
    inspection.add_arguments(sp)
    sp.set_defaults(func=inspection.run)

    sub.add_parser("datasets", help="List local training datasets").set_defaults(func=cmd_datasets)
    sp = sub.add_parser("models", help="List checkpoints and optionally verify their hashes")
    sp.add_argument("--verify", action="store_true", help="check tracked checkpoint digests")
    sp.set_defaults(func=cmd_models)

    return ap


def main(argv: list[str] | None = None) -> int | None:
    ap = build_parser()
    try:
        argv = configured_arguments(sys.argv[1:] if argv is None else argv)
    except (OSError, ValueError) as error:
        print(f"config failed: {error}", file=sys.stderr)
        return 1
    args = ap.parse_args(argv)
    try:
        return args.func(args)
    except KeyboardInterrupt:
        if args.cmd == "sweep":
            print("Interrupted. Retry with --resume-sweep ID", file=sys.stderr)
            return 130
        if args.cmd != "run":
            print(f"{args.cmd} interrupted.", file=sys.stderr)
            return 130
        path = args.state or args.resume
        if path and model_path(path).is_file():
            print(f"Interrupted. Resume the last complete epoch with --resume {path}", file=sys.stderr)
        else:
            print("Interrupted before saving training state.", file=sys.stderr)
        return 130
    except (OSError, EOFError, ValueError, sqlite3.Error) as error:
        print(f"{args.cmd} failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

# exp.py — autonomous experiment runner.
#
# Every training run appends one JSON record to experiments/results.jsonl so runs
# accumulate and stay comparable. Nothing here prompts for input.
#
#   python exp.py run   --dataset ranked_200k.json.gz --backend torch --embed 128 --hidden 512,256
#   python exp.py sweep --dataset ranked_200k.json.gz --evo default,ignore,both --hidden "512,128|1024,256"
#   python exp.py list  --sort top1
#   python exp.py show  <run_id>
#   python exp.py eval  --model models/best.pt --dataset ranked_200k.json.gz
#   python exp.py collect --target 200000 --out ranked_200k.json.gz   # -> collect.py
#   python exp.py datasets | models

import argparse
import itertools
import json
import sqlite3
import sys
from pathlib import Path

from clash_predictor.config import DATASET_DIR, MODEL_DIR
from clash_predictor.data.task import TASKS, TASK_VERSION
from clash_predictor.vocab import PINNED_VOCAB, Vocabulary, vocab_hash, vocabulary_from_metadata
from clash_predictor.experiments.training import do_run, model_path, read_results


def _parse_layers(value):
    if value == "linear":
        return ()
    return tuple(int(x) for x in value.split(","))


def _axes(a):
    if a.monitor == "mean_recall" and not a.robustness:
        raise ValueError("--monitor mean_recall requires full validation, omit --last-only")
    if a.task == "multilabel" and not a.robustness:
        raise ValueError("--last-only is limited to the loo task")
    if a.pretrain_epochs is not None and (a.task != "multilabel" or a.backend != "torch"):
        raise ValueError("--pretrain-epochs requires --backend torch --task multilabel")
    if a.save and Path(a.save).suffix.lower() != ".pt":
        raise ValueError("use a .pt file for --save")
    axes = {"evo_mode": a.evo.split(",")}
    if a.backend == "torch":
        if any(value is not None for value in (a.heads, a.layers, a.dim_ff)):
            raise ValueError("--heads, --layers and --dim-ff apply only to transformer")
        hidden = a.hidden if a.hidden is not None else "512,256"
        axes["hidden"] = [_parse_layers(x) for x in hidden.replace("|", ";").split(";")]
    else:
        if a.hidden is not None:
            raise ValueError("--hidden applies only to torch, use --dim-ff for transformer")
        axes["heads"] = list(map(int, (a.heads or "4").split(",")))
        axes["layers"] = list(map(int, (a.layers or "3").split(",")))
        axes["dim_ff"] = [None] if a.dim_ff is None else list(map(int, a.dim_ff.split(",")))
    for key, cast in (("lr", float), ("batch", int), ("embed", int), ("dropout", float), ("seed", int),
                      ("optimizer", str), ("weight_decay", float), ("schedule", str),
                      ("warmup_steps", int), ("masks_per_deck", int)):
        axes[key] = list(map(cast, getattr(a, key).split(",")))
    return axes


def base_params(a):
    return {
        "backend": a.backend, "dataset": a.dataset, "device": a.device,
        "task": a.task, "mask_seed": a.mask_seed, "pretrain_epochs": a.pretrain_epochs,
        "hidden_weights": None if a.hidden_weights is None else list(map(float, a.hidden_weights.split(","))),
        "max_iter": a.max_iter, "patience": a.patience,
        "val_batch": a.val_batch, "micro_batch": a.micro_batch, "clip_grad": a.clip_grad,
        "min_delta": a.min_delta, "monitor": a.monitor, "precision": a.precision,
        "deterministic": a.deterministic,
        "test_frac": a.test_frac, "val_frac": a.val_frac, "split": a.split,
        "battle_type": a.battle_type, "val_from": a.val_from, "test_from": a.test_from,
        "split_seed": a.split_seed, "weighting": a.weighting, "evaluate": a.evaluate,
        "sample": a.sample, "dedupe": a.dedupe, "robustness": a.robustness,
        "save": a.save, "tag": a.tag,
    }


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
    axes = _axes(a)
    if any(len(values) != 1 for values in axes.values()):
        raise ValueError("use sweep for multiple parameter values")
    params = {name: values[0] for name, values in axes.items()}
    decks, vocabulary = _load(a.dataset, a.vocab)
    do_run(decks, {**base_params(a), **params, "vocabulary": vocabulary,
                   "state": a.state or a.resume, "resume": a.resume is not None})


def cmd_sweep(a):
    axes = _axes(a)
    decks, vocabulary = _load(a.dataset, a.vocab)
    keys = list(axes)
    combos = list(itertools.product(*(axes[k] for k in keys)))
    saves = [None] * len(combos)
    if a.save:
        saves = [a.save.replace("{seed}", str(combo[keys.index("seed")])).replace("{index}", str(i))
                 for i, combo in enumerate(combos, 1)]
        targets = [model_path(name) for name in saves]
        if len(set(targets)) != len(targets):
            raise ValueError("use {seed} or {index} in --save for distinct sweep checkpoints")
        for target in targets:
            if target.exists() or target.with_suffix(".meta.json").exists():
                raise ValueError(f"sweep checkpoint already exists: {target}")
    print(f"Sweep: {len(combos)} run(s)\n")
    recs = []
    for i, combo in enumerate(combos, 1):
        p = base_params(a)
        p.update(dict(zip(keys, combo)))
        p["save"] = saves[i - 1]
        p["vocabulary"] = vocabulary
        label = ", ".join(f"{k}={p[k]}" for k in keys if len(axes[k]) > 1) or "default"
        print(f"[{i}/{len(combos)}] {label}")
        try:
            recs.append(do_run(decks, p, quiet=False))
        except Exception as e:
            print(f"  FAILED: {e}")
    if recs:
        metric = "mean_recall" if a.robustness or a.task == "multilabel" else "top1"
        # Collapsing variants changes both the target and the usable population.
        groups = {}
        for record in recs:
            base = record["evo_mode"] == "ignore" or record["mapping"].get("variant_policy") == "base"
            groups.setdefault("base" if base else "exact", []).append(record)
        for label, group in groups.items():
            print(f"\nRanked by {metric} ({label} targets):")
            _table(sorted(group, key=lambda r: _metric_sort_key(r, metric)))
    if len(recs) != len(combos):
        return 1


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
    rows = read_results()
    for f in ("dataset", "backend", "tag", "evaluated"):
        v = getattr(a, f)
        if v:
            rows = [r for r in rows if r.get(f) == v]
    if a.task:
        rows = [r for r in rows if r.get("task", "loo") == a.task]
    if a.stale_ok is False:
        current = _current_vocab_hashes()
        rows = [r for r in rows if r.get("vocab_hash") in current]
    if not rows:
        print("No matching results.")
        return
    protocols = set()
    for row in rows:
        partition = row.get("partition", {})
        fold = row.get("evaluated")
        protocols.add((partition.get("rows_sha256"), partition.get(fold, {}).get("ordinal_sha256"),
                       fold, row.get("mapping_sha256"), row.get("evo_mode") == "ignore",
                       row["metrics"].get("evaluation_version")))
    if len(protocols) > 1 or any(None in protocol for protocol in protocols):
        print("Warning: mixed or unverified evaluations. Use benchmark for a paired comparison.")
    rows.sort(key=lambda r: _metric_sort_key(r, a.sort))
    _table(rows[: a.limit])


def cmd_show(a):
    for r in read_results():
        if r["id"] == a.id:
            print(json.dumps(r, indent=2))
            return
    print(f"No run with id {a.id}")


def cmd_eval(a):
    from clash_predictor.data.dataset import load_dataset, deck_split
    from clash_predictor.data.splitting import Corpus, VERSION
    from clash_predictor.experiments.evaluation import full_report
    from clash_predictor.models import load_model
    model = load_model(a.model, snapshot=a.vocab)
    evo = a.evo if a.evo != "auto" else model.meta.get("evo_mode", "default")
    saved = model.meta.get("partition")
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
            print(f"  shared players: {overlap['shared_players']}")
            label = "external, disjoint IDs" if saved else "external, disjoint from supplied reference"
        test = DeckView(corpus, np.arange(len(corpus.data)))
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


def cmd_split(a):
    from clash_predictor.data.splitting import Corpus, export_training

    if (a.vocab or a.exhaustive) and not a.benchmark_out:
        raise ValueError("--vocab and --exhaustive require --benchmark-out on split")
    corpus = Corpus.read(a.dataset)
    parts, report = corpus.partition(strategy=a.split, split_seed=a.split_seed,
                                     val_frac=a.val_frac, test_frac=a.test_frac,
                                     battle_type=a.battle_type, val_from=a.val_from, test_from=a.test_from,
                                     sample=a.sample, evo_mode=a.evo,
                                     weighting="unique" if a.dedupe else a.weighting)
    overlap = corpus.overlap(Corpus.read(a.compare)) if a.compare else None
    if a.train_out:
        export_training(a.dataset, parts["train"], report, a.train_out)
    if a.benchmark_out:
        from clash_predictor.experiments.benchmark import freeze
        from clash_predictor.experiments.training import projected_vocabulary
        vocab = projected_vocabulary(corpus, _vocabulary(corpus.meta, a.vocab or "auto"))
        report["benchmark_sha256"] = freeze(a.benchmark_out, report, vocab, a.exhaustive)
    if overlap:
        report["overlap"] = overlap
    print(json.dumps(report, indent=2))


def cmd_benchmark(a):
    from clash_predictor.experiments.benchmark import run
    run(a)


def cmd_datasets(a):
    for p in sorted(Path(DATASET_DIR).rglob("*.json.gz")):
        if "observations" in p.parts:
            continue
        print(f"  {str(p.relative_to(DATASET_DIR)):40} {p.stat().st_size / 1e6:8.1f} MB")


def cmd_models(a):
    for p in sorted(Path(MODEL_DIR).glob("*")):
        if p.suffix.lower() == ".pt":
            meta = p.with_suffix(".meta.json")
            info = ""
            if meta.exists():
                m = json.loads(meta.read_text())
                arch = (f"d={m.get('d_model')} heads={m.get('nhead')} layers={m.get('num_layers')}"
                        if m.get("kind") == "transformer" else f"hidden={m.get('hidden')}")
                info = f"  {m.get('kind')}  {arch}  evo={m.get('evo_mode')}"
                info += f"  task={m.get('task', 'loo')}"
            print(f"  {p.name}{info}")


# --------------------------------------------------------------------------- #

def _metric_sort_key(record, metric):
    value = record["metrics"].get(metric)
    return float("inf") if value is None else value if metric == "ece" else -value


def _metric_text(metrics, name):
    value = metrics.get(name)
    return "n/a" if value is None else f"{value:.3f}"


def _table(records):
    hdr = ["id", "backend", "dataset", "architecture", "evo", "task", "ver", "scored",
           "top1", "top3", "top5", "ece", "mean_R", "when"]
    w = [9, 11, 24, 14, 8, 10, 3, 10, 7, 7, 7, 6, 7, 16]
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
            r["id"], r["backend"], r["dataset"][:24],
            arch[:14], str(pr.get("evo_mode", ""))[:8], r.get("task", "loo"),
            r.get("task_version", 1), r.get("evaluated", "legacy"),
            _metric_text(m, "top1"), _metric_text(m, "top3"),
            _metric_text(m, "top5"), _metric_text(m, "ece"), _metric_text(m, "mean_recall"), r.get("ts", "")[:16],
        ))


def _add_partition(sp):
    from clash_predictor.data.splitting import SPLITS, WEIGHTINGS

    sp.add_argument("--split", choices=SPLITS, default="auto",
                    help="auto uses battle time when available, random for entirely undated data")
    sp.add_argument("--battle-type", help="require the exact row type, e.g. pathOfLegend or PvP")
    sp.add_argument("--val-from", help="inclusive UTC validation start, paired with --test-from")
    sp.add_argument("--test-from", help="inclusive UTC test start, paired with --val-from")
    sp.add_argument("--split-seed", type=int, default=42, help="independent of model initialization")
    sp.add_argument("--test-frac", type=float, default=0.2)
    sp.add_argument("--val-frac", type=float, default=0.1)
    sp.add_argument("--sample", type=int, help="cap training rows after weighting")
    group = sp.add_mutually_exclusive_group()
    group.add_argument("--weighting", choices=WEIGHTINGS, default="frequency",
                       help="training only, one row per observation, build, owner/build or owner")
    group.add_argument("--dedupe", action="store_true", help="alias for --weighting unique")


def _add_common(sp):
    sp.add_argument("--dataset", required=True)
    sp.add_argument("--vocab", default="auto",
                    help="auto (the dataset's embedded vocabulary, else pinned), dataset, pinned, "
                         "or path to a vocabulary snapshot")
    sp.add_argument("--backend", choices=["torch", "transformer"], default="torch")
    sp.add_argument("--task", choices=TASKS, default="loo",
                    help="loo hides one card, multilabel predicts all missing cards (Torch backends)")
    sp.add_argument("--mask-seed", type=int, help="multilabel training masks and shuffle (default 0)")
    sp.add_argument("--hidden-weights", help="seven comma-separated training weights for 1..7 hidden cards")
    sp.add_argument("--hidden", help="MLP widths (default 512,256), or linear for no hidden layers")
    sp.add_argument("--pretrain-epochs", type=int,
                    help="fit LOO on the same split, then freeze its embeddings for the multilabel MLP")
    sp.add_argument("--device", choices=("cpu", "cuda"), help="training device (default CUDA if available)")
    sp.add_argument("--evo", default="default", help="default|ignore|both (sweep: comma list)")
    sp.add_argument("--lr", default="0.001", help="peak learning rate (default 0.001)")
    sp.add_argument("--optimizer", default="adam", help="adam or adamw (decoupled decay)")
    sp.add_argument("--weight-decay", default="0", help="matrix weights only, including embeddings")
    sp.add_argument("--schedule", default="constant", help="constant or cosine to 1%% of peak")
    sp.add_argument("--warmup-steps", default="0", help="linear warmup in optimizer updates per stage")
    sp.add_argument("--clip-grad", type=float, help="maximum global gradient norm per update")
    sp.add_argument("--batch", default="1024", help="examples per optimizer update")
    sp.add_argument("--micro-batch", type=int, help="split optimizer batches to limit activation memory")
    sp.add_argument("--val-batch", type=int, default=4096, help="maximum validation contexts per forward")
    sp.add_argument("--masks-per-deck", default="1", help="independent multilabel passes per epoch")
    sp.add_argument("--precision", choices=("fp32", "bf16"), default="fp32",
                    help="bf16 uses CUDA autocast for training only")
    sp.add_argument("--deterministic", action="store_true", help="require deterministic Torch algorithms")
    sp.add_argument("--embed", default="64", help="MLP embed dim / transformer d_model")
    sp.add_argument("--heads", help="transformer attention heads (default 4)")
    sp.add_argument("--layers", help="transformer encoder layers (default 3)")
    sp.add_argument("--dim-ff", help="transformer feedforward width (default 4 x embed)")
    sp.add_argument("--dropout", default="0.2", help="dropout probability (default 0.2)")
    sp.add_argument("--max-iter", dest="max_iter", type=int, default=60)
    sp.add_argument("--patience", type=int, default=6)
    sp.add_argument("--monitor", choices=("val_loss", "mean_recall"), default="val_loss",
                    help="select weights by validation loss or full sampled mean recall")
    sp.add_argument("--min-delta", type=float, default=1e-5, help="absolute patience threshold")
    _add_partition(sp)
    sp.add_argument("--seed", default="42")
    scoring = sp.add_mutually_exclusive_group()
    scoring.add_argument("--robustness", action="store_true", default=True,
                         help="score all partial reveal counts (default)")
    scoring.add_argument("--last-only", dest="robustness", action="store_false",
                         help="skip partial evaluation for a faster LOO run")
    sp.add_argument("--save", default=None, help="persist under models/ (sweep supports {seed} and {index})")
    sp.add_argument("--tag", default=None)


def main():
    ap = argparse.ArgumentParser(description="Autonomous experiment runner")
    sub = ap.add_subparsers(dest="cmd", required=True)

    from clash_predictor.prediction.retrieval import cmd_predict
    sp = sub.add_parser("predict", help="Retrieve matches or score a partial deck")
    sp.add_argument("--seen", nargs="+", required=True)
    sp.add_argument("--tower", required=True)
    sp.add_argument("--dataset", help="Optional deck file for exact retrieval")
    sp.add_argument("--model", default="historical", help="Fallback checkpoint or historical")
    sp.add_argument("--vocab", help="Matching vocabulary snapshot for a legacy checkpoint")
    sp.add_argument("--top", type=int, default=8)
    sp.set_defaults(func=cmd_predict)

    sp = sub.add_parser("run"); _add_common(sp); sp.set_defaults(func=cmd_run)
    sp.add_argument("--evaluate", choices=("validation", "test"), default="validation")
    recovery = sp.add_mutually_exclusive_group()
    recovery.add_argument("--state", help="write atomic epoch state under models/ (new .train file)")
    recovery.add_argument("--resume", help="continue a .train file with the same run settings")
    sp = sub.add_parser("sweep"); _add_common(sp); sp.set_defaults(func=cmd_sweep, evaluate="validation")

    sp = sub.add_parser("split", help="Audit research partitions without fitting a model")
    sp.add_argument("--dataset", required=True)
    sp.add_argument("--evo", choices=("default", "ignore", "both"), default="default")
    sp.add_argument("--compare", help="check for shared observation IDs and players with another gzip")
    sp.add_argument("--train-out", help="write the training rows for retrieval to a new gzip")
    sp.add_argument("--benchmark-out", help="freeze splits, vocabulary and masks in a new JSON manifest")
    sp.add_argument("--vocab", help="benchmark vocabulary (auto by default, pinned, dataset or a snapshot path)")
    sp.add_argument("--exhaustive", action="store_true", help="freeze all 254 masks per deck")
    _add_partition(sp)
    sp.set_defaults(func=cmd_split)

    sp = sub.add_parser("benchmark", help="Compare baselines, checkpoints and hybrids on frozen masks")
    sp.add_argument("--dataset", required=True)
    sp.add_argument("--manifest", required=True, help="JSON from split --benchmark-out")
    sp.add_argument("--partition", choices=("validation", "test"), default="validation")
    sp.add_argument("--model", nargs=2, metavar=("NAME", "PATH"), action="append", default=[],
                    help="repeat a name for training seeds, also scores hybrid/NAME")
    sp.add_argument("--compare", nargs=2, metavar=("CANDIDATE", "REFERENCE"),
                    help="paired mean recall delta, e.g. hybrid/net net")
    sp.add_argument("--out", help="write full JSON to a new file and print only the summary")
    sp.set_defaults(func=cmd_benchmark)

    sp = sub.add_parser("list")
    sp.add_argument("--dataset"); sp.add_argument("--backend"); sp.add_argument("--tag")
    sp.add_argument("--evaluated", choices=("validation", "test"))
    sp.add_argument("--task", choices=TASKS)
    sp.add_argument("--sort", default="mean_recall", choices=["top1", "top3", "top5", "ece", "mean_recall"])
    sp.add_argument("--limit", type=int, default=30)
    sp.add_argument("--stale-ok", dest="stale_ok", action="store_true",
                    help="include runs whose vocab_hash is neither pinned nor the current catalogue's")
    sp.set_defaults(func=cmd_list, stale_ok=False)

    sp = sub.add_parser("show"); sp.add_argument("id"); sp.set_defaults(func=cmd_show)

    sp = sub.add_parser("eval")
    sp.add_argument("--model", required=True)
    sp.add_argument("--vocab", help="Matching vocabulary snapshot for a legacy checkpoint")
    sp.add_argument("--dataset", required=True)
    sp.add_argument("--evo", default="auto", choices=("auto", "default", "ignore", "both"))
    sp.add_argument("--test-frac", type=float, help="legacy checkpoints only")
    sp.add_argument("--seed", type=int, help="legacy checkpoints only")
    sp.add_argument("--partition", choices=("validation", "test"))
    sp.add_argument("--reference", help="original corpus to check for overlapping IDs with --external")
    sp.add_argument("--external", action="store_true", help="score a separate file in full")
    sp.set_defaults(func=cmd_eval)

    from clash_predictor.data import collection, inspection, preparation
    sp = sub.add_parser("collect")
    collection.add_arguments(sp)
    sp.set_defaults(func=collection.run)
    sp = sub.add_parser("diagnose", help="Check collection credentials, catalogue and seeds")
    collection.add_seed_arguments(sp)
    sp.set_defaults(func=collection.diagnose)

    sp = sub.add_parser("prepare", help="Build a training dataset from saved observations")
    preparation.add_arguments(sp)
    sp.set_defaults(func=preparation.run)

    sp = sub.add_parser("inspect", help="Audit saved observations or training decks offline")
    inspection.add_arguments(sp)
    sp.set_defaults(func=inspection.run)

    sub.add_parser("datasets").set_defaults(func=cmd_datasets)
    sub.add_parser("models").set_defaults(func=cmd_models)

    args = ap.parse_args()
    try:
        return args.func(args)
    except KeyboardInterrupt:
        if args.cmd != "run":
            raise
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

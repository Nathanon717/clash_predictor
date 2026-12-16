import math
import time
import uuid
from dataclasses import fields
from pathlib import Path

from . import registry
from clash_predictor import config
from clash_predictor.config import MODEL_DIR, RESULTS_LOG
from clash_predictor.vocab import PINNED_VOCAB, Vocabulary, mapping_digest


def log_result(rec):
    registry.append(RESULTS_LOG, rec)


def read_results(status="completed"):
    return [row for path in result_logs() for row in registry.read(path, status)]


def result_logs():
    """Keep earlier runs visible without writing into the tracked journal."""
    if RESULTS_LOG == config.RESULTS_LOG:
        yield config.LEGACY_RESULTS_LOG
    yield RESULTS_LOG


def projected_vocabulary(corpus, vocabulary):
    """Source projection determines label meaning even with a custom column mapping."""
    mapping = corpus.meta.get("mapping", {})
    interpretation = {k: mapping[k] for k in ("variant_policy", "names") if k in mapping}
    return Vocabulary({**vocabulary.export(), **interpretation}) if interpretation else vocabulary


def model_path(name):
    root = Path(MODEL_DIR).resolve()
    path = Path(MODEL_DIR) / name
    if (not Path(name).is_absolute() and not path.resolve().is_relative_to(root)) or path.is_symlink():
        raise ValueError("model path must stay under models/")
    return path


def check_output(name):
    if name:
        target = model_path(name)
        if target.suffix.lower() != ".pt":
            raise ValueError("use a .pt file for --save")
        if target.exists() or target.with_suffix(".meta.json").exists():
            raise ValueError(f"checkpoint already exists: {target}")


def policy_for(p):
    from clash_predictor.models import TrainingOptions
    return TrainingOptions(**{f.name: p[f.name] for f in fields(TrainingOptions) if f.name in p})


def validate(p):
    import torch
    from clash_predictor.data.task import check_mode, task_settings
    from clash_predictor.models.base import positive_int, check_dropout

    check_mode(p["evo_mode"])
    if not all(math.isfinite(p[key]) for key in ("test_frac", "val_frac")):
        raise ValueError("split fractions must be finite")
    task_settings(p["task"], p["mask_seed"], p["hidden_weights"])
    for key in ("batch", "max_iter", "patience", "embed", "heads", "layers", "dim_ff", "pretrain_epochs"):
        if p.get(key) is not None:
            positive_int(key, p[key])
    for width in p.get("hidden", ()):
        positive_int("hidden", width)
    if "heads" in p and p["embed"] % p["heads"]:
        raise ValueError("embed must be divisible by heads")
    check_dropout(p["dropout"])
    if not math.isfinite(p["lr"]) or p["lr"] <= 0 or not 0 <= p["seed"] < 2**64:
        raise ValueError("expected finite positive lr and unsigned 64-bit seed")
    dev = torch.device(p["device"] or ("cuda" if torch.cuda.is_available() else "cpu"))
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable")
    policy_for(p).validate(p["batch"], p["task"], dev)


def configuration(p):
    return {k: v for k, v in p.items() if k not in ("vocabulary", "save", "tag", "state", "resume")}


def do_run(decks, p, quiet=False, *, environment=None, sweep=None, replay_of=None, cache=None):
    from clash_predictor.data.splitting import Corpus
    corpus = decks if isinstance(decks, Corpus) else Corpus(decks)
    vocabulary = projected_vocabulary(corpus, p.get("vocabulary", PINNED_VOCAB))
    config = configuration(p)
    record = dict(schema_version=2, id=uuid.uuid4().hex, ts=registry.now(), status="started",
                  backend=p["backend"], dataset=p["dataset"], task=p.get("task", "loo"),
                  evaluated=p.get("evaluate", "validation"), tag=p.get("tag"), sweep=sweep,
                  replay_of=replay_of, config=config, config_sha256=mapping_digest(config),
                  rows_sha256=corpus.sha256, environment=environment or registry.provenance(),
                  save=p.get("save"), state=p.get("state"), resumed=p.get("resume", False),
                  **vocabulary.metadata())
    log_result(record.copy())
    if not quiet:
        print(f"Run {record['id']}", flush=True)
    try:
        check_output(p.get("save"))
        if p.get("resume") and p.get("state"):
            record["resume_sha256"] = registry.checksum(model_path(p["state"]))
        result = _fit(corpus, p, vocabulary, record, quiet, cache)
        record.update(result, status="completed", finished=registry.now())
    except (Exception, KeyboardInterrupt) as error:
        record.update(status="interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                      finished=registry.now(), error=f"{type(error).__name__}: {error}")
        log_result(record)
        raise
    log_result(record)
    if not quiet:
        m = record["metrics"]
        scores = " ".join(f"{key}={m[key]:.3f}" if m[key] is not None else f"{key}=n/a"
                          for key in ("top1", "top3", "top5", "ece", "mean_recall") if key in m)
        print(f"  [{record['id']}] {scores}  ({m['n_scored_decks']}/{m['n_input_decks']} "
              f"{record['evaluated']} decks, {record['train_time_s']:.0f}s, {record['stop_reason']})")
    return record


def partition(corpus, p, cache):
    options = dict(
        strategy=p.get("split", "auto"), split_seed=p.get("split_seed", 42),
        test_frac=p["test_frac"], val_frac=p.get("val_frac", 0.1),
        battle_type=p.get("battle_type"), val_from=p.get("val_from"), test_from=p.get("test_from"),
        weighting="unique" if p.get("dedupe") else p.get("weighting", "frequency"),
        sample=p.get("sample"), evo_mode=p["evo_mode"],
    )
    if cache is None:
        return corpus.partition(**options)
    if cache.get("corpus") is not corpus or cache.get("options") != options:
        cache.update(corpus=corpus, options=options, result=corpus.partition(**options))
    return cache["result"]


def _fit(corpus, p, vocabulary, record, quiet, cache):
    import torch
    from clash_predictor.experiments.evaluation import full_report
    from clash_predictor.data.task import task_settings
    from clash_predictor import models

    options = dict(task=p.get("task", "loo"), mask_seed=p.get("mask_seed"),
                   hidden_weights=p.get("hidden_weights"))
    settings = task_settings(**options)
    multi = options["task"] == "multilabel"
    if p["backend"] not in ("torch", "transformer"):
        raise ValueError(f"unknown model backend: {p['backend']}")
    parts, manifest = partition(corpus, p, cache)
    record["partition"] = manifest
    evaluate = p.get("evaluate", "validation")
    if evaluate not in ("validation", "test"):
        raise ValueError("evaluate must be validation or test")
    train, validation, held = parts["train"], parts["validation"], parts[evaluate]
    if not quiet:
        print(f"  {manifest['settings']['strategy']} split: train={len(train):,} "
              f"validation={len(validation):,} test={len(parts['test']):,} scoring={evaluate}")
        print(f"  input counts: {manifest['counts']}  selected={manifest['selected']:,}")
        if corpus.meta.get("deduplicated") or corpus.meta.get("extension_warnings"):
            print("  Warning: inspect source deduplication and extension history before interpreting frequencies.")
        if corpus.meta.get("vocab_hash", vocabulary.hash) != vocabulary.hash:
            print("  Warning: training vocabulary differs from dataset. Check coverage or use --vocab dataset.")

    policy = policy_for(p)
    state = model_path(p["state"]) if p.get("state") else None
    dev = torch.device(p.get("device") or ("cuda" if torch.cuda.is_available() else "cpu"))
    if dev.type == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(dev)
    t0 = time.perf_counter()
    common = dict(validation_decks=validation, dropout=p["dropout"], evo_mode=p["evo_mode"],
                  lr=p["lr"], batch=p["batch"], max_epochs=p["max_iter"], patience=p["patience"],
                  seed=p["seed"], device=p.get("device"), dataset=p["dataset"], vocabulary=vocabulary,
                  training=policy, state_path=state, resume=p.get("resume", False),
                  **options, log=(lambda *_: None) if quiet else print)
    if p["backend"] == "torch":
        model = models.train_torch(train, embed_dim=p["embed"], hidden=p["hidden"],
                                   pretrain_epochs=p.get("pretrain_epochs"), **common)
        architecture = {"hidden": p["hidden"]}
        if "pretrain_epochs" in model.meta:
            architecture["pretrain_epochs"] = model.meta["pretrain_epochs"]
    else:
        model = models.train_transformer(train, d_model=p["embed"], nhead=p["heads"],
                                         num_layers=p["layers"], dim_ff=p.get("dim_ff"), **common)
        architecture = {"heads": p["heads"], "layers": p["layers"], "dim_ff": model.meta["dim_ff"]}
    train_time = time.perf_counter() - t0
    if dev.type == "cuda":
        model.meta["peak_cuda_bytes"] = torch.cuda.max_memory_allocated(dev)

    if not quiet:
        print(f"  usable train={model.meta['n_train_scored_decks']:,}/{len(train):,} "
              f"validation={model.meta['n_validation_scored_decks']:,}/{len(validation):,}")
        for split in ("train", "validation"):
            missing = model.meta[f"{split}_unsupported_tokens"]
            if missing:
                print(f"  unsupported {split} tokens: {', '.join(missing)}")
    work = {k: model.meta[k] for k in ("epochs", "examples_per_epoch", "optimizer_steps", "device",
                                      "best_epoch", "best_val_loss", "n_params", "model_version",
                                      "n_trainable_params", "torch_version", "training_version",
                                      "history", "training", "best_score", "selected_val_loss",
                                      "numpy_version", "threads", "matmul_precision", "deterministic_mode",
                                      "train_sha256", "validation_sha256", "gpu", "cuda_version",
                                      "validation_seed", "validation_draws", "peak_cuda_bytes") if k in model.meta}
    if "pretraining" in model.meta:
        work["pretraining"] = model.meta["pretraining"]
    model.meta["partition"] = manifest
    model.meta["experiment"] = {k: record[k] for k in ("id", "config_sha256", "environment")}
    metrics = full_report(model, held, p["evo_mode"], robustness=multi or p["robustness"])
    model_file = None
    if p.get("save"):
        path = model_path(p["save"])
        path.parent.mkdir(parents=True, exist_ok=True)
        from clash_predictor.models.checkpoint import save_checkpoint
        check_output(p["save"])
        save_checkpoint(model, path, replace=False)
        model_file = str(path)
        record["model_sha256"] = registry.checksum(path)

    return {
        "backend": p["backend"], **settings, **work,
        "train_unsupported_tokens": model.meta["train_unsupported_tokens"],
        "validation_unsupported_tokens": model.meta["validation_unsupported_tokens"],
        "train_target_ids": model.meta["train_target_ids"],
        "train_input_ids": model.meta["train_input_ids"],
        "dataset": p["dataset"],
        **model.vocabulary.metadata(),
        "evo_mode": model.meta["evo_mode"],
        "n_decks": len(corpus.data), "partition": manifest, "evaluated": evaluate,
        "n_train": len(train),
        "n_train_scored": model.meta["n_train_scored_decks"],
        "n_validation": len(validation),
        "n_validation_scored": model.meta["n_validation_scored_decks"],
        "n_test": len(parts["test"]),
        "params": {**architecture, **{k: p[k] for k in ("evo_mode", "lr", "batch", "embed", "dropout",
                                                        "max_iter", "patience", "seed", "sample", "dedupe")}},
        "metrics": metrics,
        "train_time_s": round(train_time, 3),
        "resumed": p.get("resume", False),
        "stop_reason": model.meta.get("stop_reason"),
        "model_file": model_file,
        "tag": p.get("tag"),
    }

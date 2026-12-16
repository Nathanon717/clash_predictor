import json
import time
import uuid
from datetime import datetime
from pathlib import Path

from clash_predictor.config import MODEL_DIR, RESULTS_LOG
from clash_predictor.vocab import PINNED_VOCAB, Vocabulary


def log_result(rec):
    Path(RESULTS_LOG).parent.mkdir(exist_ok=True)
    with open(RESULTS_LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")


def read_results():
    p = Path(RESULTS_LOG)
    if not p.exists():
        return []
    out = []
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out


def projected_vocabulary(corpus, vocabulary):
    """Source projection determines label meaning even with a custom column mapping."""
    mapping = corpus.meta.get("mapping", {})
    interpretation = {k: mapping[k] for k in ("variant_policy", "names") if k in mapping}
    return Vocabulary({**vocabulary.export(), **interpretation}) if interpretation else vocabulary


def model_path(name):
    return Path(MODEL_DIR) / name


def do_run(decks, p, quiet=False):
    from dataclasses import fields
    import torch
    from clash_predictor.data.splitting import Corpus
    from clash_predictor.experiments.evaluation import full_report
    from clash_predictor.data.task import task_settings
    from clash_predictor import models

    options = dict(task=p.get("task", "loo"), mask_seed=p.get("mask_seed"),
                   hidden_weights=p.get("hidden_weights"))
    settings = task_settings(**options)
    multi = options["task"] == "multilabel"
    if p["backend"] not in ("torch", "transformer"):
        raise ValueError(f"unknown model backend: {p['backend']}")
    corpus = decks if isinstance(decks, Corpus) else Corpus(decks)
    vocabulary = projected_vocabulary(corpus, p.get("vocabulary", PINNED_VOCAB))
    parts, manifest = corpus.partition(
        strategy=p.get("split", "auto"), split_seed=p.get("split_seed", 42),
        test_frac=p["test_frac"], val_frac=p.get("val_frac", 0.1),
        battle_type=p.get("battle_type"), val_from=p.get("val_from"), test_from=p.get("test_from"),
        weighting="unique" if p.get("dedupe") else p.get("weighting", "frequency"),
        sample=p.get("sample"), evo_mode=p["evo_mode"],
    )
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

    policy = models.TrainingOptions(**{f.name: p[f.name] for f in fields(models.TrainingOptions)
                                      if f.name in p})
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
    model_file = None
    if p.get("save"):
        model_file = str(model_path(p["save"]))
        Path(model_file).parent.mkdir(parents=True, exist_ok=True)
        model.save(model_file)
    metrics = full_report(model, held, p["evo_mode"], robustness=multi or p["robustness"])

    rec = {
        "id": uuid.uuid4().hex[:8],
        "ts": datetime.now().isoformat(timespec="seconds"),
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
    log_result(rec)
    if not quiet:
        m = rec["metrics"]
        scores = " ".join(f"{key}={m[key]:.3f}" if m[key] is not None else f"{key}=n/a"
                          for key in ("top1", "top3", "top5", "ece", "mean_recall") if key in m)
        print(f"  [{rec['id']}] {scores}  ({m['n_scored_decks']}/{len(held)} {evaluate} decks, "
              f"{train_time:.0f}s, {rec['stop_reason']})")
    return rec

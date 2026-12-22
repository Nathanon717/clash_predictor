"""Shared optimization, validation and recovery for both set encoders."""

import math
import time
from contextlib import nullcontext
from dataclasses import asdict, replace

import numpy as np
import torch
from torch.nn import functional as F

from clash_predictor.data.encoding import training_inputs
from clash_predictor.data.task import EVAL_DRAWS, EVAL_SEED, task_settings
from .base import MODEL_VERSION, _target_support, positive_int
from .batches import Validation, forward_batch, training_batches
from .fast_mlp import FastMLPTrainer, can_use_fast_mlp
from .optimization import TrainingOptions, seed_stage, training_runtime
from .recovery import Recovery


def fit_model(model_type, architecture, decks, validation, vocabulary, *, evo_mode, val_frac,
              task, mask_seed, hidden_weights, lr, batch, max_epochs, patience, seed,
              dataset, log, device, training, state_path, resume):
    for name, value in (("batch", batch), ("max_epochs", max_epochs), ("patience", patience)):
        positive_int(name, value)
    if type(seed) is not int or not 0 <= seed < 2**64:
        raise ValueError("seed must be an unsigned 64-bit integer")
    if type(lr) not in (int, float) or not math.isfinite(lr) or lr <= 0:
        raise ValueError("lr must be finite and positive")
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if dev.type == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("CUDA requested but unavailable")
        if dev.index is None:
            dev = torch.device("cuda", torch.cuda.current_device())
    elif dev.type != "cpu":
        raise ValueError("training requires CPU or CUDA")
    options = TrainingOptions() if training is None else training
    options.validate(batch, task, dev)
    meta = {"kind": model_type.kind, "model_version": MODEL_VERSION, **architecture,
            **vocabulary.metadata(), **task_settings(task, mask_seed, hidden_weights),
            "evo_mode": evo_mode, "dataset": str(dataset) if dataset is not None else None,
            "lr": lr, "batch": batch, "seed": seed, "max_iter": max_epochs, "patience": patience,
            "training_version": 1, "training": asdict(options), "torch_version": str(torch.__version__),
            "device": str(dev), "numpy_version": np.__version__, "threads": torch.get_num_threads(),
            "validation_seed": EVAL_SEED,
            "validation_draws": EVAL_DRAWS if options.monitor == "mean_recall" else int(task == "multilabel"),
            "matmul_precision": torch.get_float32_matmul_precision()}
    if dev.type == "cuda":
        meta.update(cuda_version=torch.version.cuda, gpu=torch.cuda.get_device_name(dev))
    with training_runtime(dev, options.deterministic):
        meta["deterministic_mode"] = torch.get_deterministic_debug_mode()
        seed_stage(seed, dev)
        net = model_type._build_from_meta(meta, vocabulary.size)
        train, val, counts = training_inputs(decks, validation, evo_mode, vocabulary, val_frac, seed,
                                            game_mode="game_mode" in architecture)
        meta.update(counts)
        recovery = Recovery(state_path, resume, meta, dev)
        common = dict(train=train, val=val, batch=batch, lr=lr, patience=patience, dev=dev,
                      log=log, recovery=recovery, tie_order=np.argsort(vocabulary.tokens))
        if "pretrain_epochs" in meta:
            if recovery.in_main:
                meta["pretraining"] = recovery.saved["pretraining"]
            else:
                source_seed = (seed + 1) % 2**64
                source_meta = {**meta, "task": "loo", "seed": source_seed}
                for key in ("pretrain_epochs", "mask_seed", "hidden_weights"):
                    source_meta.pop(key, None)
                log("Pretraining embeddings on last-card prediction")
                with training_runtime(dev, options.deterministic):
                    seed_stage(source_seed, dev)
                    source = model_type._build_from_meta(source_meta, vocabulary.size)
                    stage = _fit_torch(source, source_meta, max_epochs=meta["pretrain_epochs"],
                                       options=replace(options, masks_per_deck=1, monitor="val_loss"),
                                       stage="pretraining", **common)
                net.embed.load_state_dict(source.embed.state_dict())
                del source
                meta["pretraining"] = dict(stage, seed=source_seed, task="loo", monitor="val_loss")
            log("Training a fresh multilabel head with frozen embeddings")
        fit = _fit_torch(net, meta, max_epochs=max_epochs, options=options, stage="main", **common)
    meta.update(fit, n_params=sum(p.numel() for p in net.parameters()),
                n_trainable_params=sum(p.numel() for p in net.parameters() if p.requires_grad))
    return model_type(net, meta)


def _loss(logits, candidates, y):
    """Mean over contexts. BCE includes eligible negatives and all hidden positives."""
    if y.ndim == 1:
        return F.cross_entropy(logits.masked_fill(~candidates, -torch.inf), y)
    # Padded target IDs scatter into a disposable sentinel column.
    targets = torch.zeros((len(y), logits.shape[1] + 1), dtype=torch.bool, device=y.device)
    targets.scatter_(1, y, True)
    # BCE = softplus(-logit) for positives, softplus(logit) for negatives.
    # Mask before the nonlinear operation so excluded infinities cannot poison gradients.
    signed = torch.where(targets[:, :-1], -logits, logits)
    losses = F.softplus(signed.masked_fill(~candidates, -torch.inf))
    return (losses.sum(1) / candidates.sum(1)).mean()


_DEFAULT_LOSS = _loss


def _train_epoch(net, optimizer, batches, candidates, options, lr, step, steps, dev):
    net.train()
    params = [p for p in net.parameters() if p.requires_grad]
    loss_sum = torch.zeros((), dtype=torch.float64, device=dev)
    max_norm = torch.zeros((), device=dev)
    n = 0
    start = time.perf_counter()
    first_lr = options.learning_rate(lr, step + 1, steps)
    amp = torch.autocast(dev.type, dtype=torch.bfloat16) if options.precision in ("bf16", "fp8") else nullcontext()
    for x, y in batches:
        step += 1
        rate = options.learning_rate(lr, step, steps)
        for group in optimizer.param_groups:
            group["lr"] = rate
        optimizer.zero_grad(set_to_none=True)
        micro = options.micro_batch or len(y)
        chunks = [(x, y)] if micro >= len(y) else zip(x.split(micro), y.split(micro))
        for inputs, labels in chunks:
            with amp:
                out, allowed = forward_batch(net, inputs, candidates)
            loss = _loss(out.float(), allowed, labels)
            loss_sum += loss.detach().double() * len(labels)
            # Weight the short final slice by examples, including in a short last update.
            if len(labels) != len(y):
                loss = loss * (len(labels) / len(y))
            loss.backward()
            n += len(labels)
        if options.clip_grad is not None:
            norm = torch.nn.utils.clip_grad_norm_(params, options.clip_grad)
        elif hasattr(torch.nn.utils, "get_total_norm"):
            norm = torch.nn.utils.get_total_norm([p.grad for p in params])
        else:  # PyTorch 2.5
            norm = torch.stack([p.grad.norm() for p in params]).norm()
        max_norm = torch.maximum(max_norm, norm)
        optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    loss, norm = loss_sum.item() / n, max_norm.item()
    elapsed = time.perf_counter() - start
    return dict(train_loss=loss, max_grad_norm=norm, first_lr=first_lr, last_lr=rate,
                optimizer_steps=step, train_s=elapsed, examples_per_s=n / elapsed)


def _fit_torch(net, meta, *, train, val, batch, lr, patience, dev, log, recovery,
               tie_order, max_epochs, options, stage):
    multi = meta["task"] == "multilabel"
    per_pass = len(train.rows) * (1 if multi else 8)
    updates = options.masks_per_deck * math.ceil(per_pass / batch)
    steps = max_epochs * updates
    if options.warmup_steps > steps:
        raise ValueError(f"warmup_steps exceeds the {steps} planned updates for {stage}")
    log(f"{stage} on {dev}: {options.optimizer} {options.schedule} lr={lr:g}, "
        f"{options.precision}, batch={batch}, examples/epoch={per_pass * options.masks_per_deck:,}, "
        f"updates/epoch={updates:,}, maximum updates={steps:,}, selecting by {options.monitor}")
    rng = np.random.default_rng(meta["seed"])
    net.to(dev)
    optimizer = options.build_optimizer(net, lr)
    progress = recovery.restore(net, optimizer, rng, stage)
    candidates = train.labels.torch_candidates(dev)
    support = torch.as_tensor(_target_support(train.labels, train.target_ids), device=dev)
    tie_order = torch.as_tensor(tie_order, device=dev)
    validation = Validation(val, multi, options, dev)
    fast = (FastMLPTrainer(net, optimizer, train, meta, batch=batch, lr=lr,
                           max_epochs=max_epochs, options=options, dev=dev)
            if _loss is _DEFAULT_LOSS and can_use_fast_mlp(net, meta, options, dev) else None)
    if progress.history:
        log(f"Resuming {stage} after epoch {len(progress.history)}")
    while len(progress.history) < max_epochs and progress.stale < patience:
        epoch = len(progress.history) + 1
        if fast is not None:
            row = fast.train_epoch((epoch - 1) * updates)
        else:
            batches = training_batches(train, meta, batch, rng, epoch, options.masks_per_deck, dev)
            row = _train_epoch(net, optimizer, batches, candidates, options, lr,
                               (epoch - 1) * updates, steps, dev)
        if not all(math.isfinite(row[k]) for k in ("train_loss", "max_grad_norm")):
            raise ValueError(f"nonfinite training loss or gradient at epoch {epoch}")
        start = time.perf_counter()
        row.update(validation.measure(net, candidates, support, tie_order, _loss))
        row.update(epoch=epoch, validation_s=time.perf_counter() - start)
        progress.observe(net, row, options)
        if fast is not None and recovery.path is not None:
            fast.sync_to_base_for_recovery(row["last_lr"])
        recovery.save(net, optimizer, rng, progress, stage, meta.get("pretraining"))
        recall = f" mean_recall={row['mean_recall']:.5f}" if validation.rank else ""
        log(f"epoch {epoch:3d}  train_loss={row['train_loss']:.6f}  val_loss={row['val_loss']:.6f}"
            f"  val_precision1={row['val_precision1']:.4f}{recall}  lr={row['last_lr']:.3g}"
            f"  grad_max={row['max_grad_norm']:.3g}  {row['examples_per_s']:,.0f} examples/s"
            f"  best={progress.best_epoch}")

    net.cpu().load_state_dict(progress.best_state)
    history = progress.history
    selected = history[progress.best_epoch - 1]
    return {"examples_per_epoch": per_pass * options.masks_per_deck, "history": history,
            "optimizer_steps": history[-1]["optimizer_steps"], "epochs": len(history),
            "stop_reason": "early_stopping" if progress.stale >= patience else "max_epochs",
            "best_epoch": progress.best_epoch, "best_val_loss": min(row["val_loss"] for row in history),
            "selected_val_loss": selected["val_loss"], "best_score": selected[options.monitor],
            "device": str(dev), "train_time_s": round(sum(r["train_s"] + r["validation_s"]
                                                         for r in history), 3)}

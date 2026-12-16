"""Fit either set encoder with the same masks, loss and stopping rule."""

import math
import time

import numpy as np
import torch
from torch.nn import functional as F

from clash_predictor.data.encoding import training_inputs
from clash_predictor.data.task import EVAL_SEED, task_settings
from .base import MODEL_VERSION, _target_support, positive_int


def fit_model(model_type, architecture, decks, validation, vocabulary, *, evo_mode, val_frac,
              task, mask_seed, hidden_weights, lr, batch, max_epochs, patience, seed,
              dataset, log, device):
    for name, value in (("batch", batch), ("max_epochs", max_epochs), ("patience", patience)):
        positive_int(name, value)
    if type(seed) is not int or not 0 <= seed < 2**64:
        raise ValueError("seed must be an unsigned 64-bit integer")
    if type(lr) not in (int, float) or not math.isfinite(lr) or lr <= 0:
        raise ValueError("lr must be finite and positive")
    settings = task_settings(task, mask_seed, hidden_weights)
    meta = {"kind": model_type.kind, "model_version": MODEL_VERSION, **architecture,
            **vocabulary.metadata(), **settings, "evo_mode": evo_mode,
            "dataset": str(dataset) if dataset is not None else None,
            "lr": lr, "batch": batch, "seed": seed, "max_iter": max_epochs, "patience": patience}
    torch.manual_seed(seed)
    net = model_type._build_from_meta(meta, vocabulary.size)
    train, val, counts = training_inputs(decks, validation, evo_mode, vocabulary, val_frac, seed)
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable")
    meta["torch_version"] = str(torch.__version__)
    options = dict(lr=lr, batch=batch, patience=patience, log=log, dev=dev,
                   tie_order=np.argsort(vocabulary.tokens))
    if "pretrain_epochs" in meta:
        # Reproduce the historical frozen CE embedding approach without
        # importing a checkpoint whose training population might overlap.
        source_seed = (seed + 1) % 2**64
        cpu_rng = torch.random.get_rng_state()
        torch.manual_seed(source_seed)
        source_meta = {**meta, "task": "loo", "seed": source_seed}
        for key in ("pretrain_epochs", "mask_seed", "hidden_weights"):
            source_meta.pop(key, None)
        source = model_type._build_from_meta(source_meta, vocabulary.size)
        log("Pretraining embeddings on last-card prediction")
        source, stage = _fit_torch(source, train, val, seed=source_seed, settings=task_settings("loo"),
                                   max_epochs=meta["pretrain_epochs"], **options)
        net.embed.load_state_dict(source.embed.state_dict())
        del source
        meta["pretraining"] = dict(stage, seed=source_seed, task="loo")
        log("Training a fresh multilabel head with frozen embeddings")
        torch.manual_seed(seed)
        torch.random.set_rng_state(cpu_rng)
    net, fit = _fit_torch(net, train, val, max_epochs=max_epochs, seed=seed, settings=settings, **options)
    meta.update(counts, **fit, n_params=sum(p.numel() for p in net.parameters()),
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


def _fit_torch(net, train, val, *, lr, batch, max_epochs, patience, seed, log, settings, dev, tie_order):
    rng = np.random.default_rng(seed)
    net = net.to(dev)
    opt = torch.optim.Adam((p for p in net.parameters() if p.requires_grad), lr=lr)
    candidates = train.labels.torch_candidates(dev)
    support = torch.as_tensor(_target_support(train.labels, train.target_ids), device=dev)
    multi = settings["task"] == "multilabel"
    tie_order = torch.as_tensor(tie_order, device=dev)

    def training_batches(epoch):
        if not multi:
            return train.batches(batch, rng)
        # Separate from initialization, dropout and validation. Resample each epoch.
        masks, shuffle = np.random.SeedSequence([settings["mask_seed"], epoch]).spawn(2)
        return train.masked_batches(batch, np.random.default_rng(masks),
                                    hidden_weights=settings["hidden_weights"],
                                    shuffle=np.random.default_rng(shuffle))

    def validation_batches():
        if not multi:
            yield from val.batches(8192)
        else:
            # One fixed context per deck at each hidden count, independent of training weights.
            for h in range(1, 8):
                weights = [int(i == h) for i in range(1, 8)]
                yield from val.masked_batches(4096, np.random.default_rng([EVAL_SEED, h]),
                                              hidden_weights=weights)

    best_loss = patience_loss = float("inf")
    best_epoch = no_improve = 0
    best_state = None
    stop_reason = "max_epochs"
    t0 = time.perf_counter()
    for epoch in range(1, max_epochs + 1):
        net.train()
        train_finite = torch.ones((), dtype=torch.bool, device=dev)
        for array, labels in training_batches(epoch):
            x = torch.from_numpy(array).to(dev, non_blocking=True)
            y = torch.from_numpy(labels).to(dev, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            loss = _loss(net(x), candidates(x), y)
            train_finite.logical_and_(torch.isfinite(loss.detach()))
            loss.backward()
            opt.step()
        if not train_finite.item():
            raise ValueError(f"nonfinite training loss at epoch {epoch}")

        net.eval()
        # Accumulate on device. Read totals only at epoch boundaries.
        total = torch.zeros((), dtype=torch.float64, device=dev)
        correct = torch.zeros((), dtype=torch.long, device=dev)
        n = 0
        with torch.inference_mode():
            for array, labels in validation_batches():
                x = torch.from_numpy(array).to(dev, non_blocking=True)
                y = torch.from_numpy(labels).to(dev, non_blocking=True)
                out = net(x)
                allowed = candidates(x)
                total += _loss(out, allowed, y).double() * len(y)
                # Use prediction-time support and alphabetical ties for the diagnostic.
                logits = out.masked_fill(~(allowed & support), -torch.inf)
                scores = logits.sigmoid() if multi else logits.softmax(1)
                best, index = scores[:, tie_order].max(1)
                top = torch.where(best > 0, tie_order[index], -1)
                correct += (top[:, None] == y.reshape(len(y), -1)).any(1).sum()
                n += len(y)
        vl = total.item() / n
        if not math.isfinite(vl):
            raise ValueError(f"nonfinite validation loss at epoch {epoch}")
        log(f"epoch {epoch:3d}  val_loss={vl:.6f}  val_precision1={correct.item() / n:.4f}  "
            f"({time.perf_counter() - t0:.0f}s)")
        # The patience tolerance must never discard the actual lowest-loss weights.
        if vl < best_loss:
            best_loss, best_epoch = vl, epoch
            best_state = {k: v.detach().to("cpu", copy=True) for k, v in net.state_dict().items()}
        if vl < patience_loss - 1e-5:
            patience_loss, no_improve = vl, 0
        else:
            no_improve += 1
            if no_improve >= patience:
                stop_reason = "early_stopping"
                break

    net.cpu().load_state_dict(best_state)
    examples = len(train.rows) * (1 if multi else 8)
    return net, {"examples_per_epoch": examples,
                 "optimizer_steps": epoch * ((examples + batch - 1) // batch),
                 "epochs": epoch, "stop_reason": stop_reason, "best_epoch": best_epoch,
                 "best_val_loss": best_loss, "device": str(dev),
                 "train_time_s": round(time.perf_counter() - t0, 3)}

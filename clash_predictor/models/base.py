import json
import time
from pathlib import Path

import numpy as np

from clash_predictor.vocab import resolve_model_vocabulary
from clash_predictor.data.encoding import pad_contexts
from clash_predictor.data.task import EVAL_SEED, LabelSpace, model_mode, task_settings
from clash_predictor.prediction.inference import score_loo


def _torch():
    import torch
    return torch


def _target_support(labels, ids):
    # Old models did not record target coverage. Preserve their legal output space.
    if ids is None:
        return labels.eligible
    ids = np.asarray(ids)
    if (ids.ndim != 1 or not np.issubdtype(ids.dtype, np.integer)
            or np.any((ids < 0) | (ids >= labels.size)) or not labels.eligible[ids].all()
            or np.unique(labels.base[ids]).size < 8):
        raise ValueError("invalid training target IDs for checkpoint vocabulary")
    support = np.zeros(labels.size, dtype=bool)
    support[ids] = True
    return support


class _TorchBase:
    """Shared inference + persistence for the torch-family backends."""

    def __init__(self, net, meta):
        self.net = net
        self.vocabulary = resolve_model_vocabulary(meta)
        self.meta = meta
        self.net.eval()
        self.labels = LabelSpace(self.vocabulary, model_mode(meta))
        self.support = _target_support(self.labels, meta.get("train_target_ids"))
        self.task = task_settings(meta.get("task", "loo"), meta.get("mask_seed"),
                                  meta.get("hidden_weights"))["task"]

    def proba(self, decks, evo_mode=None):
        return score_loo(self, decks, evo_mode)

    def score_contexts(self, seqs):
        torch = _torch()
        size = self.vocabulary.size
        scores = np.empty((len(seqs), size), dtype=np.float32)
        dev = next(self.net.parameters()).device
        candidates = self.labels.torch_candidates(dev)
        support = torch.as_tensor(self.support, device=dev)
        with torch.inference_mode():
            for i in range(0, len(seqs), 4096):
                x = torch.from_numpy(pad_contexts(seqs[i:i + 4096], size)).to(dev)
                logits = self.net(x).masked_fill(~(candidates(x) & support), -torch.inf)
                p = logits.sigmoid() if self.task == "multilabel" else logits.softmax(1)
                scores[i:i + len(x)] = p.cpu().numpy()
        return scores

    def save(self, path):
        torch = _torch()
        path = Path(path)
        torch.save({"state_dict": self.net.state_dict(), "meta": self.meta}, path)
        path.with_suffix(".meta.json").write_text(json.dumps(self.meta, indent=2))
        return path

    @classmethod
    def load(cls, path, device=None, *, snapshot=None):
        torch = _torch()
        ckpt = torch.load(Path(path), map_location=device or "cpu", weights_only=False)
        if "meta" not in ckpt or "state_dict" not in ckpt:
            raise ValueError("checkpoint has no model metadata with a verifiable vocabulary")
        m = ckpt["meta"]
        vocab = resolve_model_vocabulary(m, snapshot)
        m = {**m, **vocab.metadata()}
        from .mlp import TorchModel
        from .transformer import TransformerModel
        target = {"torch": TorchModel, "transformer": TransformerModel}.get(m.get("kind"))
        if target is None:
            raise ValueError(f"unknown Torch checkpoint kind: {m.get('kind')}")
        net = target._build_from_meta(m, vocab.size)
        net.load_state_dict(ckpt["state_dict"])
        if device:
            net.to(device)
        return target(net, m)


# --- shared training loop -------------------------------------------------- #

def _loss(logits, candidates, y):
    """Mean over contexts. BCE includes eligible negatives and all hidden positives."""
    import torch
    from torch.nn import functional as F

    if y.ndim == 1:
        return F.cross_entropy(logits.masked_fill(~candidates, -torch.inf), y)
    # Padded target IDs scatter into a disposable sentinel column.
    targets = logits.new_zeros((len(y), logits.shape[1] + 1))
    targets.scatter_(1, y, 1)
    losses = F.binary_cross_entropy_with_logits(logits, targets[:, :-1], reduction="none")
    return ((losses * candidates).sum(1) / candidates.sum(1)).mean()


def _fit_torch(net, train, val, *, lr, batch, max_epochs, patience, seed, log, settings):
    import torch

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(seed)
    if batch < 1 or max_epochs < 1:
        raise ValueError("batch and max_epochs must be positive")

    net = net.to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    candidates = train.labels.torch_candidates(dev)
    support = torch.as_tensor(_target_support(train.labels, train.target_ids), device=dev)
    multi = settings["task"] == "multilabel"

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

    best_loss, best_state, no_improve = float("inf"), None, 0
    stop_reason = "max_epochs"
    t0 = time.time()
    epoch = 0
    for epoch in range(1, max_epochs + 1):
        net.train()
        for xb, yb in training_batches(epoch):
            xb, yb = torch.from_numpy(xb).to(dev), torch.from_numpy(yb).to(dev)
            opt.zero_grad()
            loss = _loss(net(xb), candidates(xb), yb)
            loss.backward()
            opt.step()
        net.eval()
        vl, correct, n = 0.0, 0, 0
        with torch.no_grad():
            for xb, yb in validation_batches():
                xb, yb = torch.from_numpy(xb).to(dev), torch.from_numpy(yb).to(dev)
                out = net(xb)
                allowed = candidates(xb)
                vl += _loss(out, allowed, yb).item() * len(yb)
                top = out.masked_fill(~(allowed & support), -torch.inf).argmax(1)
                correct += (top[:, None] == yb.reshape(len(yb), -1)).any(1).sum().item()
                n += len(yb)
        vl /= max(n, 1)
        log(f"epoch {epoch:3d}  val_loss={vl:.4f}  val_precision1={correct / max(n,1):.4f}  "
            f"({time.time() - t0:.0f}s)")
        if not np.isfinite(vl):
            raise ValueError("nonfinite validation loss")
        if vl < best_loss - 1e-5:
            best_loss, no_improve = vl, 0
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        else:
            no_improve += 1
            if no_improve >= patience:
                stop_reason = "early_stopping"
                break

    if best_state:
        net.load_state_dict(best_state)
    return net.cpu(), {"epochs": epoch, "stop_reason": stop_reason,
                       "device": str(dev), "train_time_s": round(time.time() - t0, 1)}

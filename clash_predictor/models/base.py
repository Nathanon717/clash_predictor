import json
import time
from pathlib import Path

import numpy as np

from clash_predictor.vocab import resolve_model_vocabulary
from clash_predictor.data.encoding import encode_sequences


def _torch():
    import torch
    return torch


class _TorchBase:
    """Shared inference + persistence for the torch-family backends."""

    def __init__(self, net, meta):
        self.net = net
        self.vocabulary = resolve_model_vocabulary(meta)
        self.meta = meta
        self.net.eval()

    def _batched_logits(self, seqs, batch=4096):
        torch = _torch()
        pad = self.vocabulary.size
        L = max(len(s) for s in seqs)
        dev = next(self.net.parameters()).device
        out = []
        with torch.no_grad():
            for i in range(0, len(seqs), batch):
                chunk = seqs[i:i + batch]
                arr = np.full((len(chunk), L), pad, dtype=np.int64)
                for r, s in enumerate(chunk):
                    arr[r, : len(s)] = s
                x = torch.from_numpy(arr).to(dev)
                out.append(self.net(x).cpu().numpy())
        return np.concatenate(out, axis=0)

    def proba(self, decks, evo_mode=None):
        evo_mode = self.meta.get("evo_mode", "default") if evo_mode is None else evo_mode
        samples = encode_sequences(decks, evo_mode, self.vocabulary)
        seqs = [s for s, _ in samples]
        y = np.array([t for _, t in samples], dtype=np.int64)
        return self.score_contexts(seqs), y

    def score_contexts(self, seqs):
        if not len(seqs):
            return np.empty((0, self.vocabulary.size), dtype=np.float32)
        logits = self._batched_logits(seqs)
        logits -= logits.max(axis=1, keepdims=True)
        e = np.exp(logits)
        return (e / e.sum(axis=1, keepdims=True)).astype(np.float32)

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

def _encode_matrix(samples, size):
    L = max(len(s) for s, _ in samples)
    X = np.full((len(samples), L), size, dtype=np.int64)
    y = np.empty(len(samples), dtype=np.int64)
    for r, (s, t) in enumerate(samples):
        X[r, : len(s)] = s
        y[r] = t
    return X, y


def _fit_torch(net, samples, *, size, lr, batch, max_epochs, patience, val_frac, seed, log):
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset

    torch.manual_seed(seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    X, y = _encode_matrix(samples, size)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(samples))
    n_val = int(len(samples) * val_frac)
    val_idx, tr_idx = perm[:n_val], perm[n_val:]

    Xt, yt = torch.from_numpy(X), torch.from_numpy(y)
    tr_dl = DataLoader(TensorDataset(Xt[tr_idx], yt[tr_idx]), batch_size=batch, shuffle=True)
    va_dl = DataLoader(TensorDataset(Xt[val_idx], yt[val_idx]), batch_size=8192)

    net = net.to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    crit = nn.CrossEntropyLoss()

    best_loss, best_state, no_improve = float("inf"), None, 0
    stop_reason = "max_epochs"
    t0 = time.time()
    epoch = 0
    for epoch in range(1, max_epochs + 1):
        net.train()
        for xb, yb in tr_dl:
            xb, yb = xb.to(dev), yb.to(dev)
            opt.zero_grad()
            loss = crit(net(xb), yb)
            loss.backward()
            opt.step()
        net.eval()
        vl, correct, n = 0.0, 0, 0
        with torch.no_grad():
            for xb, yb in va_dl:
                xb, yb = xb.to(dev), yb.to(dev)
                out = net(xb)
                vl += crit(out, yb).item() * len(yb)
                correct += (out.argmax(1) == yb).sum().item()
                n += len(yb)
        vl /= max(n, 1)
        log(f"epoch {epoch:3d}  val_loss={vl:.4f}  val_acc={correct / max(n,1):.4f}  "
            f"({time.time() - t0:.0f}s)")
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

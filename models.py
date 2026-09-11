# models.py — the two model backends behind one interface.
#
# Both wrappers expose:
#   .kind                       "sklearn" | "torch"
#   .proba(decks, evo_mode)  -> (probs [n_samples, vocab_size], y [n_samples])
#   .save(path) / classmethod .load(path)
#
# Checkpoints are self-describing: architecture + vocab_hash live in a sidecar
# (sklearn) or inside the checkpoint dict (torch), so loading never needs the
# caller to remember hyper-parameters.

import json
import time
from pathlib import Path

import numpy as np

from vocab import vocab_size, vocab_hash
from encode import encode_sparse, encode_sequences


# ---------------------------------------------------------------------------
# sklearn backend
# ---------------------------------------------------------------------------

class SklearnModel:
    kind = "sklearn"

    def __init__(self, clf, meta):
        self.clf = clf
        self.meta = meta

    def proba(self, decks, evo_mode="default"):
        X, y = encode_sparse(decks, evo_mode)
        if X.shape[1] != self.clf.n_features_in_:
            X = X[:, : self.clf.n_features_in_]
        p = self.clf.predict_proba(X)
        full = np.zeros((p.shape[0], vocab_size), dtype=np.float32)
        full[:, self.clf.classes_] = p
        return full, y

    def save(self, path):
        import joblib
        path = Path(path)
        joblib.dump(self.clf, path)
        path.with_suffix(".meta.json").write_text(json.dumps(self.meta, indent=2))
        return path

    @classmethod
    def load(cls, path):
        import joblib
        path = Path(path)
        clf = joblib.load(path)
        meta_p = path.with_suffix(".meta.json")
        meta = json.loads(meta_p.read_text()) if meta_p.exists() else {}
        return cls(clf, meta)


def train_sklearn(train_decks, *, hidden=(512, 128), evo_mode="default", alpha=1e-4,
                  lr=1e-3, batch=512, max_iter=120, patience=10, seed=42, dataset=None):
    from sklearn.neural_network import MLPClassifier

    X, y = encode_sparse(train_decks, evo_mode)
    if X.shape[0] == 0:
        raise ValueError("no usable samples (need 8-card decks with tower troops)")
    clf = MLPClassifier(
        hidden_layer_sizes=tuple(hidden), activation="relu", solver="adam",
        alpha=alpha, batch_size=batch, learning_rate_init=lr, max_iter=max_iter,
        early_stopping=True, n_iter_no_change=patience, random_state=seed, verbose=False,
    )
    t0 = time.time()
    clf.fit(X, y)
    meta = {
        "kind": "sklearn", "vocab_hash": vocab_hash, "dataset": dataset,
        "hidden": list(hidden), "evo_mode": evo_mode, "alpha": alpha, "lr": lr,
        "batch": batch, "seed": seed, "n_iter": int(clf.n_iter_),
        "n_train_decks": len(train_decks), "train_time_s": round(time.time() - t0, 1),
        "stop_reason": "converged" if clf.n_iter_ < max_iter else "max_iter",
    }
    return SklearnModel(clf, meta)


# ---------------------------------------------------------------------------
# torch backends (sum-pool MLP + transformer encoder)
# ---------------------------------------------------------------------------

def _torch():
    import torch
    return torch


def _build_net(embed_dim, hidden, dropout):
    import torch.nn as nn

    class _Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = nn.Embedding(vocab_size + 1, embed_dim, padding_idx=vocab_size)
            layers, d = [], embed_dim
            for h in hidden:
                layers += [nn.Linear(d, h), nn.ReLU(), nn.Dropout(dropout)]
                d = h
            layers.append(nn.Linear(d, vocab_size))
            self.mlp = nn.Sequential(*layers)

        def forward(self, x):                     # x: (B, L) padded with vocab_size
            mask = (x != vocab_size).unsqueeze(-1)
            emb = self.embed(x) * mask
            return self.mlp(emb.sum(1))

    return _Net()


def _build_transformer(d_model, nhead, num_layers, dim_ff, dropout):
    """Set encoder: a CLS token is prepended, its output feeds the vocab head.

    The context (7 cards + tower, or more in evo 'both' mode) is an unordered
    set, so there is no positional encoding — only a learned type embedding that
    marks the CLS slot apart from the token slots. Padding is masked out.
    """
    import torch
    import torch.nn as nn

    PAD = vocab_size
    CLS = vocab_size + 1

    class _TF(nn.Module):
        def __init__(self):
            super().__init__()
            self.pad_idx = PAD
            self.cls_idx = CLS
            self.embed = nn.Embedding(vocab_size + 2, d_model, padding_idx=PAD)
            self.type_embed = nn.Embedding(2, d_model)   # 0 = token slot, 1 = CLS
            enc = nn.TransformerEncoderLayer(
                d_model=d_model, nhead=nhead, dim_feedforward=dim_ff,
                dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
            )
            self.encoder = nn.TransformerEncoder(enc, num_layers=num_layers,
                                                 enable_nested_tensor=False)
            self.norm = nn.LayerNorm(d_model)
            self.head = nn.Linear(d_model, vocab_size)

        def forward(self, x):                     # x: (B, L) padded with PAD, no CLS
            B = x.shape[0]
            cls = x.new_full((B, 1), self.cls_idx)
            x = torch.cat([cls, x], dim=1)        # (B, L + 1)
            key_padding = x == self.pad_idx
            tpe = torch.zeros_like(x)
            tpe[:, 0] = 1
            h = self.embed(x) + self.type_embed(tpe)
            h = self.encoder(h, src_key_padding_mask=key_padding)
            return self.head(self.norm(h[:, 0]))

    return _TF()


class _TorchBase:
    """Shared inference + persistence for the torch-family backends."""

    def __init__(self, net, meta):
        self.net = net
        self.meta = meta
        self.net.eval()

    def _batched_logits(self, seqs, batch=4096):
        torch = _torch()
        pad = vocab_size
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

    def proba(self, decks, evo_mode="default"):
        samples = encode_sequences(decks, evo_mode)
        seqs = [s for s, _ in samples]
        y = np.array([t for _, t in samples])
        logits = self._batched_logits(seqs)
        logits -= logits.max(axis=1, keepdims=True)
        e = np.exp(logits)
        return (e / e.sum(axis=1, keepdims=True)).astype(np.float32), y

    def save(self, path):
        torch = _torch()
        path = Path(path)
        torch.save({"state_dict": self.net.state_dict(), "meta": self.meta}, path)
        path.with_suffix(".meta.json").write_text(json.dumps(self.meta, indent=2))
        return path

    @classmethod
    def load(cls, path, device=None):
        torch = _torch()
        ckpt = torch.load(Path(path), map_location=device or "cpu", weights_only=False)
        m = ckpt["meta"]
        if m.get("vocab_hash") != vocab_hash:
            raise ValueError(
                f"vocab mismatch: checkpoint {m.get('vocab_hash')} != current {vocab_hash}"
            )
        subs = {c.kind: c for c in _TorchBase.__subclasses__()}
        target = subs.get(m.get("kind"), cls if cls is not _TorchBase else TorchModel)
        net = target._build_from_meta(m)
        net.load_state_dict(ckpt["state_dict"])
        if device:
            net.to(device)
        return target(net, m)


class TorchModel(_TorchBase):
    kind = "torch"

    @staticmethod
    def _build_from_meta(m):
        return _build_net(m["embed_dim"], tuple(m["hidden"]), m["dropout"])


class TransformerModel(_TorchBase):
    kind = "transformer"

    @staticmethod
    def _build_from_meta(m):
        return _build_transformer(m["d_model"], m["nhead"], m["num_layers"],
                                  m["dim_ff"], m["dropout"])


# --- shared training loop -------------------------------------------------- #

def _encode_matrix(samples):
    L = max(len(s) for s, _ in samples)
    X = np.full((len(samples), L), vocab_size, dtype=np.int64)
    y = np.empty(len(samples), dtype=np.int64)
    for r, (s, t) in enumerate(samples):
        X[r, : len(s)] = s
        y[r] = t
    return X, y


def _fit_torch(net, samples, *, lr, batch, max_epochs, patience, val_frac, seed, log):
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset

    torch.manual_seed(seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    X, y = _encode_matrix(samples)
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


def train_torch(train_decks, *, embed_dim=64, hidden=(256, 128), dropout=0.2,
                evo_mode="default", lr=1e-3, batch=1024, max_epochs=50, patience=5,
                val_frac=0.1, seed=42, dataset=None, log=print):
    samples = encode_sequences(train_decks, evo_mode)
    if not samples:
        raise ValueError("no usable samples")
    net = _build_net(embed_dim, tuple(hidden), dropout)
    net, fit = _fit_torch(net, samples, lr=lr, batch=batch, max_epochs=max_epochs,
                          patience=patience, val_frac=val_frac, seed=seed, log=log)
    meta = {
        "kind": "torch", "vocab_hash": vocab_hash, "dataset": dataset,
        "embed_dim": embed_dim, "hidden": list(hidden), "dropout": dropout,
        "evo_mode": evo_mode, "lr": lr, "batch": batch, "seed": seed,
        "n_train_decks": len(train_decks), **fit,
    }
    return TorchModel(net, meta)


def train_transformer(train_decks, *, d_model=128, nhead=4, num_layers=3, dim_ff=None,
                      dropout=0.1, evo_mode="default", lr=3e-4, batch=1024,
                      max_epochs=50, patience=6, val_frac=0.1, seed=42,
                      dataset=None, log=print):
    samples = encode_sequences(train_decks, evo_mode)
    if not samples:
        raise ValueError("no usable samples")
    if d_model % nhead:
        raise ValueError(f"d_model {d_model} not divisible by nhead {nhead}")
    dim_ff = dim_ff or 4 * d_model
    net = _build_transformer(d_model, nhead, num_layers, dim_ff, dropout)
    net, fit = _fit_torch(net, samples, lr=lr, batch=batch, max_epochs=max_epochs,
                          patience=patience, val_frac=val_frac, seed=seed, log=log)
    meta = {
        "kind": "transformer", "vocab_hash": vocab_hash, "dataset": dataset,
        "d_model": d_model, "nhead": nhead, "num_layers": num_layers,
        "dim_ff": dim_ff, "dropout": dropout, "evo_mode": evo_mode,
        "lr": lr, "batch": batch, "seed": seed,
        "n_train_decks": len(train_decks), **fit,
    }
    return TransformerModel(net, meta)


# ---------------------------------------------------------------------------

def load_model(path):
    """Dispatch on extension."""
    path = Path(path)
    if path.suffix == ".pt":
        return TorchModel.load(path)
    return SklearnModel.load(path)

"""Experiment 03: Empirical Bayes / Dirichlet Hybrid Blending, Tower-Aware Retrieval,
Simplicial (m-1)-Overlap (with CE Substitute Disambiguation), and Embedding-Space kNN-LM.

Strictly follows the canonical shared benchmark protocol:
  - Dataset: 200k_evo.json.gz -> clean() -> random.Random(42).sample(50000)
  - Split:   deck_split(sample_50k, test_frac=0.2, seed=42) -> 40k train / 10k test
  - Val:     deck_split(train_decks, test_frac=0.1, seed=42) -> 36k tr_sub / 4k val
  - All hyperparameters tuned strictly on val_decks (with tr_sub retrieval pool).
  - Final evaluation strictly on test_decks (with 40k train_decks retrieval pool).
  - Bonus scaling check: grow retrieval datastore 40k -> 80k -> 120k -> 160k -> 190k
    strictly excluding test_decks, holding neural weights fixed.
"""

from __future__ import annotations

import json
import math
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import minimize_scalar
from torch.utils.data import DataLoader, TensorDataset

# Add literature worktree to sys.path
REPO_ROOT = Path(r"C:\stuff\dev\clash_predictor\.worktrees\literature")
sys.path.insert(0, str(REPO_ROOT))

from clash_predictor.data.dataset import clean, deck_split, load_dataset
from clash_predictor.data.encoding import encode_sequences
from clash_predictor.models.mlp import _build_net
from clash_predictor.vocab import (
    all_tower_troops,
    full_vocab,
    idx_to_token,
    playable_tokens,
    strip_evo,
    token_to_idx,
    vocab_size,
)

DATASET_PATH = r"C:\stuff\dev\clash_predictor\data\datasets\200k_evo.json.gz"
OUT_DIR = REPO_ROOT / "literature" / "experiments" / "exp03_hybrid_knn"
OUT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# --------------------------------------------------------------------------- #
# 1. Vocab & Canonical Legal Masking
# --------------------------------------------------------------------------- #

TOWER_IDXS = sorted(token_to_idx[t] for t in all_tower_troops)
PLAYABLE_IDXS = sorted(token_to_idx[c] for c in playable_tokens)
TOWER_MASK = np.zeros(vocab_size, dtype=bool)
TOWER_MASK[TOWER_IDXS] = True

# CONFLICT_MAT[i, j] = True iff playing card i forbids predicting token j
# (same card, base/Evo counterpart, or any tower troop)
CONFLICT_MAT = np.zeros((vocab_size, vocab_size), dtype=np.float32)
_BASE_GROUPS: dict[str, list[int]] = defaultdict(list)
for idx in PLAYABLE_IDXS:
    _BASE_GROUPS[strip_evo(idx_to_token[idx])].append(idx)
for grp in _BASE_GROUPS.values():
    for i in grp:
        for j in grp:
            CONFLICT_MAT[i, j] = 1.0
for idx in PLAYABLE_IDXS:
    CONFLICT_MAT[idx, TOWER_IDXS] = 1.0

# Exact Evo/base pair matrix (True iff i and j are distinct playing tokens with same base)
SAME_BASE_MAT = np.zeros((vocab_size, vocab_size), dtype=bool)
for grp in _BASE_GROUPS.values():
    for i in grp:
        for j in grp:
            SAME_BASE_MAT[i, j] = True

CONFLICT_MAT_T = torch.from_numpy(CONFLICT_MAT).to(DEVICE)
TOWER_MASK_T = torch.from_numpy(TOWER_MASK).to(DEVICE)


def build_legal_mask_from_Q(Q_bin: np.ndarray) -> np.ndarray:
    """Given binary seen playing-card matrix (N, V), return boolean legal mask (N, V)."""
    illegal = (Q_bin @ CONFLICT_MAT) > 0.5
    illegal[:, TOWER_IDXS] = True
    return ~illegal


def build_legal_mask_torch(Q_t: torch.Tensor) -> torch.Tensor:
    illegal = (Q_t @ CONFLICT_MAT_T) > 0.5
    illegal = illegal | TOWER_MASK_T[None, :]
    return ~illegal


def masked_softmax_np(logits: np.ndarray, legal: np.ndarray, T: float = 1.0) -> np.ndarray:
    z = logits.astype(np.float64) / float(T)
    z = np.where(legal, z, -1e9)
    z = z - z.max(axis=1, keepdims=True)
    e = np.where(legal, np.exp(z), 0.0)
    s = e.sum(axis=1, keepdims=True)
    return (e / np.maximum(s, 1e-15)).astype(np.float32)


def decks_to_loo_arrays(decks):
    """Build exact LOO query arrays (8*len(decks) rows) in canonical deck order."""
    n = len(decks) * 8
    seqs = np.full((n, 8), vocab_size, dtype=np.int64)  # 7 cards + 1 tower
    Q = np.zeros((n, vocab_size), dtype=np.float32)     # 7 seen cards only
    towers = np.empty(n, dtype=np.int64)
    y = np.empty(n, dtype=np.int64)
    r = 0
    for d in decks:
        c_idxs = [token_to_idx[c] for c in d["cards"]]
        t_idx = token_to_idx[d["tower_troop"]]
        for i in range(8):
            ctx = c_idxs[:i] + c_idxs[i + 1:]
            seqs[r, :7] = ctx
            seqs[r, 7] = t_idx
            Q[r, ctx] = 1.0
            towers[r] = t_idx
            y[r] = c_idxs[i]
            r += 1
    legal = build_legal_mask_from_Q(Q)
    return seqs, Q, towers, y, legal


def decks_to_multik_queries(decks, seed: int = 9999):
    """Canonical multi-card partial deck benchmark for k in {1..7} hidden cards.
    1 random permutation per deck per k using np.random.default_rng(seed).
    """
    rng = np.random.default_rng(seed)
    queries = {}
    for k in range(1, 8):
        m = 8 - k
        n = len(decks)
        seqs = np.full((n, m + 1), vocab_size, dtype=np.int64)
        Q = np.zeros((n, vocab_size), dtype=np.float32)
        towers = np.empty(n, dtype=np.int64)
        hidden = np.empty((n, k), dtype=np.int64)
        for r, d in enumerate(decks):
            c_idxs = [token_to_idx[c] for c in d["cards"]]
            t_idx = token_to_idx[d["tower_troop"]]
            perm = rng.permutation(8)
            rev = [c_idxs[i] for i in perm[:m]]
            hid = [c_idxs[i] for i in perm[m:]]
            seqs[r, :m] = rev
            seqs[r, m] = t_idx
            Q[r, rev] = 1.0
            towers[r] = t_idx
            hidden[r] = hid
        legal = build_legal_mask_from_Q(Q)
        queries[k] = {
            "k": k, "m": m, "seqs": seqs, "Q": Q,
            "towers": towers, "hidden": hidden, "legal": legal,
        }
    return queries


# --------------------------------------------------------------------------- #
# 2. Metrics (Canonical LOO + Stratified + Multi-k Recall@K)
# --------------------------------------------------------------------------- #

def compute_ece(probs: np.ndarray, y: np.ndarray, bins: int = 10, positive_only: bool = False) -> float:
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    correct = (pred == y).astype(np.float64)
    if positive_only:
        has_pred = conf > 0.0
        conf = np.where(has_pred, conf, 0.0)
        correct = np.where(has_pred, correct, 0.0)
    edges = np.linspace(0.0, 1.0, bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf >= lo) & (conf < hi if hi < 1.0 else conf <= hi)
        if m.sum():
            ece += float(m.mean()) * abs(float(correct[m].mean()) - float(conf[m].mean()))
    return float(ece)


def eval_loo_slice(
    probs: np.ndarray,
    y: np.ndarray,
    legal: np.ndarray,
    mask: np.ndarray | None = None,
    positive_only: bool = False,
) -> dict:
    if mask is not None:
        probs = probs[mask]
        y = y[mask]
        legal = legal[mask]
    n = len(y)
    if n == 0:
        return {"n": 0}
    # Ensure illegal tokens cannot rank
    p = np.where(legal, probs, -1.0)
    p_true = p[np.arange(n), y]
    idx_grid = np.arange(vocab_size)[None, :]
    # Exact rank matching retrieval.py tie-breaking: (-score, alphabetical token name == token_idx)
    better = (p > p_true[:, None]) | ((p == p_true[:, None]) & (idx_grid < y[:, None]))
    rank = better.sum(axis=1)
    if positive_only:
        valid = p_true > 0.0
        top1 = float((valid & (rank < 1)).mean())
        top3 = float((valid & (rank < 3)).mean())
        top5 = float((valid & (rank < 5)).mean())
    else:
        top1 = float((rank < 1).mean())
        top3 = float((rank < 3).mean())
        top5 = float((rank < 5).mean())

    p_true_raw = np.where(legal, probs, 0.0)[np.arange(n), y]
    zero_frac = float((p_true_raw <= 0.0).mean())
    nll_eps1e6 = float(-np.log(np.clip(p_true_raw, 1e-6, 1.0)).mean())
    nll_exact = None if zero_frac > 0.0 else float(-np.log(np.clip(p_true_raw, 1e-15, 1.0)).mean())
    ece = compute_ece(np.where(legal, probs, 0.0), y, bins=10, positive_only=positive_only)
    return {
        "n": int(n),
        "top1": top1,
        "top3": top3,
        "top5": top5,
        "nll": nll_exact if nll_exact is not None else nll_eps1e6,
        "nll_exact": nll_exact,
        "nll_eps1e6": nll_eps1e6,
        "zero_prob_frac": zero_frac,
        "ece": ece,
    }


def eval_loo_full(
    probs: np.ndarray,
    y: np.ndarray,
    legal: np.ndarray,
    exact_matches: np.ndarray,
    towers: np.ndarray,
    ov6_matches: np.ndarray | None = None,
    positive_only: bool = False,
) -> dict:
    princess_idx = token_to_idx["Tower Princess"]
    res = {
        "overall": eval_loo_slice(probs, y, legal, None, positive_only=positive_only),
        "matched": eval_loo_slice(probs, y, legal, exact_matches > 0, positive_only=positive_only),
        "unmatched": eval_loo_slice(probs, y, legal, exact_matches == 0, positive_only=positive_only),
        "non_princess": eval_loo_slice(probs, y, legal, towers != princess_idx, positive_only=positive_only),
        "buckets": {
            "n=0": eval_loo_slice(probs, y, legal, exact_matches == 0, positive_only=positive_only),
            "n=1": eval_loo_slice(probs, y, legal, exact_matches == 1, positive_only=positive_only),
            "n=2-5": eval_loo_slice(probs, y, legal, (exact_matches >= 2) & (exact_matches <= 5), positive_only=positive_only),
            "n=6-20": eval_loo_slice(probs, y, legal, (exact_matches >= 6) & (exact_matches <= 20), positive_only=positive_only),
            "n>20": eval_loo_slice(probs, y, legal, exact_matches > 20, positive_only=positive_only),
        },
    }
    if ov6_matches is not None:
        res["unmatched_with_ov6"] = eval_loo_slice(
            probs, y, legal, (exact_matches == 0) & (ov6_matches > 0), positive_only=positive_only
        )
        res["unmatched_no_ov6"] = eval_loo_slice(
            probs, y, legal, (exact_matches == 0) & (ov6_matches == 0), positive_only=positive_only
        )
    return res


def eval_recall_at_k(probs: np.ndarray, hidden: np.ndarray, legal: np.ndarray, k: int, positive_only: bool = False) -> float:
    n = len(hidden)
    p = np.where(legal, probs, -1.0)
    # Deterministic stable tie-break by (-p, token_idx) using argsort on -p
    order = np.argsort(-p, axis=1, kind="stable")[:, :k]
    hits = 0.0
    for i in range(n):
        preds = order[i]
        if positive_only:
            preds = [c for c in preds if p[i, c] > 0.0]
        hset = set(hidden[i].tolist())
        hits += sum(1 for c in preds if c in hset) / k
    return float(hits / n)


# --------------------------------------------------------------------------- #
# 3. Neural Models: LOO-CE TorchModel, Orderless Variable-k TorchModel, EASE^R
# --------------------------------------------------------------------------- #

def train_loo_torch(tr_decks, va_decks, *, embed_dim=64, hidden=(256, 128), dropout=0.2,
                    lr=1e-3, batch=1024, max_epochs=50, patience=5, seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    net = _build_net(embed_dim, hidden, dropout).to(DEVICE)

    X_tr, _, _, y_tr, _ = decks_to_loo_arrays(tr_decks)
    X_va, _, _, y_va, _ = decks_to_loo_arrays(va_decks)

    tr_dl = DataLoader(TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr)),
                       batch_size=batch, shuffle=True)
    va_dl = DataLoader(TensorDataset(torch.from_numpy(X_va), torch.from_numpy(y_va)),
                       batch_size=8192)

    opt = torch.optim.Adam(net.parameters(), lr=lr)
    crit = nn.CrossEntropyLoss()
    best_loss, best_state, no_imp = float("inf"), None, 0
    t0 = time.time()
    for epoch in range(1, max_epochs + 1):
        net.train()
        for xb, yb in tr_dl:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad()
            loss = crit(net(xb), yb)
            loss.backward()
            opt.step()
        net.eval()
        vl, n = 0.0, 0
        with torch.no_grad():
            for xb, yb in va_dl:
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                vl += crit(net(xb), yb).item() * len(yb)
                n += len(yb)
        vl /= n
        if vl < best_loss - 1e-5:
            best_loss, no_imp = vl, 0
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        else:
            no_imp += 1
            if no_imp >= patience:
                break
    net.load_state_dict(best_state)
    net.eval()
    return net, {"epochs": epoch, "best_val_loss": float(best_loss), "train_time_s": round(time.time() - t0, 2)}


def train_orderless_torch(tr_decks, va_decks, *, embed_dim=64, hidden=(256, 128), dropout=0.2,
                          lr=1e-3, batch=1024, max_epochs=50, patience=6, samples_per_deck=8, seed=42):
    """Orderless / Variable-k TorchModel trained with Pick-All-Labels (normalized
    multi-positive masked softmax cross-entropy) uniformly over k in {1..7}.
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = _build_net(embed_dim, hidden, dropout).to(DEVICE)
    opt = torch.optim.Adam(net.parameters(), lr=lr)

    # Pre-encode deck arrays for fast vectorized sampling
    tr_cards = np.array([[token_to_idx[c] for c in d["cards"]] for d in tr_decks], dtype=np.int64)
    tr_towers = np.array([token_to_idx[d["tower_troop"]] for d in tr_decks], dtype=np.int64)

    # Deterministic validation set across k=1..7
    va_queries = decks_to_multik_queries(va_decks, seed=1234)

    best_loss, best_state, no_imp = float("inf"), None, 0
    t0 = time.time()
    n_tr = len(tr_decks)

    for epoch in range(1, max_epochs + 1):
        net.train()
        # Generate samples_per_deck random variable-k masks per training deck
        N = n_tr * samples_per_deck
        deck_ids = np.repeat(np.arange(n_tr), samples_per_deck)
        ks = rng.integers(1, 8, size=N)  # k hidden in 1..7
        # Vectorized random permutation per row via argsort of random floats
        perms = np.argsort(rng.random((N, 8)), axis=1)
        cards_rep = tr_cards[deck_ids]
        perm_cards = np.take_along_axis(cards_rep, perms, axis=1)
        towers_rep = tr_towers[deck_ids]

        X = np.full((N, 8), vocab_size, dtype=np.int64)
        target_mask = np.zeros((N, vocab_size), dtype=np.float32)
        seen_bin = np.zeros((N, vocab_size), dtype=np.float32)

        for k in range(1, 8):
            m = 8 - k
            idx = np.where(ks == k)[0]
            if len(idx) == 0:
                continue
            rev = perm_cards[idx, :m]
            hid = perm_cards[idx, m:]
            X[idx, :m] = rev
            X[idx, m] = towers_rep[idx]
            rows_rev = np.repeat(idx, m)
            seen_bin[rows_rev, rev.reshape(-1)] = 1.0
            rows_hid = np.repeat(idx, k)
            target_mask[rows_hid, hid.reshape(-1)] = 1.0 / k

        # Shuffle rows
        shuf = rng.permutation(N)
        X_t = torch.from_numpy(X[shuf])
        seen_t = torch.from_numpy(seen_bin[shuf])
        tgt_t = torch.from_numpy(target_mask[shuf])

        for i in range(0, N, batch):
            xb = X_t[i:i + batch].to(DEVICE)
            sb = seen_t[i:i + batch].to(DEVICE)
            tb = tgt_t[i:i + batch].to(DEVICE)
            legal_b = build_legal_mask_torch(sb)
            logits = net(xb)
            logits = logits.masked_fill(~legal_b, -1e9)
            log_probs = F.log_softmax(logits, dim=1)
            loss = -(tb * log_probs).sum(dim=1).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()

        # Validation mean masked multi-positive NLL over k=1..7
        net.eval()
        val_losses = []
        with torch.no_grad():
            for k in range(1, 8):
                q = va_queries[k]
                logits = infer_logits(net, q["seqs"])
                logits_t = torch.from_numpy(logits).to(DEVICE)
                legal_t = torch.from_numpy(q["legal"]).to(DEVICE)
                logits_t = logits_t.masked_fill(~legal_t, -1e9)
                lp = F.log_softmax(logits_t, dim=1)
                hid_t = torch.from_numpy(q["hidden"]).to(DEVICE)
                gathered = lp.gather(1, hid_t)  # (N_val, k)
                val_losses.append(float((-gathered.mean()).item()))
        vl = float(np.mean(val_losses))
        if vl < best_loss - 1e-5:
            best_loss, no_imp = vl, 0
            best_state = {k_: v.detach().cpu().clone() for k_, v in net.state_dict().items()}
        else:
            no_imp += 1
            if no_imp >= patience:
                break

    net.load_state_dict(best_state)
    net.eval()
    return net, {"epochs": epoch, "best_val_loss": float(best_loss), "train_time_s": round(time.time() - t0, 2)}


@torch.no_grad()
def infer_logits(net: nn.Module, seqs: np.ndarray, batch: int = 8192) -> np.ndarray:
    net.eval()
    out = []
    for i in range(0, len(seqs), batch):
        xb = torch.from_numpy(seqs[i:i + batch]).to(DEVICE)
        out.append(net(xb).cpu().numpy())
    return np.concatenate(out, axis=0)


@torch.no_grad()
def extract_hidden_states(net: nn.Module, seqs: np.ndarray, repr_type: str = "penult", batch: int = 8192) -> np.ndarray:
    """Extract L2-normalized hidden representations ('emb_sum' 64-d or 'penult' 128-d)."""
    net.eval()
    out = []
    for i in range(0, len(seqs), batch):
        xb = torch.from_numpy(seqs[i:i + batch]).to(DEVICE)
        mask = (xb != vocab_size).unsqueeze(-1)
        emb = (net.embed(xb) * mask).sum(dim=1)
        if repr_type == "emb_sum":
            h = emb
        elif repr_type == "penult":
            h = net.mlp[:-1](emb)
        else:
            raise ValueError(repr_type)
        h = F.normalize(h, p=2, dim=1)
        out.append(h.cpu().numpy().astype(np.float32))
    return np.concatenate(out, axis=0)


def fit_temperature(logits: np.ndarray, y: np.ndarray, legal: np.ndarray) -> float:
    def obj(T: float) -> float:
        p = masked_softmax_np(logits, legal, T=T)
        p_true = p[np.arange(len(y)), y]
        return float(-np.log(np.clip(p_true, 1e-15, 1.0)).mean())
    res = minimize_scalar(obj, bounds=(0.15, 5.0), method="bounded")
    return float(res.x)


def fit_temperature_multik(logits: np.ndarray, hidden: np.ndarray, legal: np.ndarray) -> float:
    def obj(T: float) -> float:
        p = masked_softmax_np(logits, legal, T=T)
        p_h = np.take_along_axis(p, hidden, axis=1)
        return float(-np.log(np.clip(p_h, 1e-15, 1.0)).mean())
    res = minimize_scalar(obj, bounds=(0.15, 5.0), method="bounded")
    return float(res.x)


def fit_ease(decks, l2_reg: float = 200.0) -> np.ndarray:
    """Closed-form EASE^R (Steck, WWW 2019) over cards + tower troop."""
    X = np.zeros((len(decks), vocab_size), dtype=np.float32)
    for r, d in enumerate(decks):
        for c in d["cards"]:
            X[r, token_to_idx[c]] = 1.0
        X[r, token_to_idx[d["tower_troop"]]] = 1.0
    G = (X.T @ X).astype(np.float64)
    G[np.diag_indices_from(G)] += l2_reg
    P = np.linalg.inv(G)
    B = -P / np.diag(P)[None, :]
    np.fill_diagonal(B, 0.0)
    return B.astype(np.float32)


def ease_logits(B: np.ndarray, Q: np.ndarray, towers: np.ndarray) -> np.ndarray:
    X = Q.copy()
    X[np.arange(len(towers)), towers] = 1.0
    return (X @ B).astype(np.float32)


# --------------------------------------------------------------------------- #
# 4. Fast Inverted-Index & GPU Vectorized Retrieval Engine
# --------------------------------------------------------------------------- #

class CPUInvertedIndex:
    """Pure-CPU inverted index (hash-table for LOO + posting-list counts for general m)
    to verify production CPU latency without requiring GPU.
    """
    def __init__(self, decks):
        t0 = time.time()
        # Unique (cards, tower) deduplication
        u_counts = Counter(
            (tuple(sorted(token_to_idx[c] for c in d["cards"])), token_to_idx[d["tower_troop"]])
            for d in decks
        )
        self.unique_decks = list(u_counts.items())
        self.U = len(self.unique_decks)
        # Exact 7-card hash index (cards-only & tower-aware)
        self.loo_cards = defaultdict(Counter)
        self.loo_tower = defaultdict(Counter)
        # Card posting lists -> unique deck ids
        self.postings = [[] for _ in range(vocab_size)]
        self.weights = np.empty(self.U, dtype=np.int32)
        for uid, ((cards_t, tw), cnt) in enumerate(self.unique_decks):
            self.weights[uid] = cnt
            for c in cards_t:
                self.postings[c].append(uid)
            for i in range(8):
                ctx = cards_t[:i] + cards_t[i + 1:]
                tgt = cards_t[i]
                self.loo_cards[ctx][tgt] += cnt
                self.loo_tower[(ctx, tw)][tgt] += cnt
        self.postings = [np.array(p, dtype=np.int32) for p in self.postings]
        self.build_time_s = time.time() - t0

    def benchmark_loo_exact(self, seqs: np.ndarray) -> tuple[float, int]:
        t0 = time.time()
        hits = 0
        for r in range(len(seqs)):
            ctx = tuple(sorted(seqs[r, :7].tolist()))
            if ctx in self.loo_cards:
                hits += 1
        return time.time() - t0, hits


class FastGPURetriever:
    """Vectorized GPU deck retriever supporting:
      - Exact m-of-m matching (both cards-only and tower-stratified)
      - Simplicial (m-1)-of-m overlap (both naive and CE-substitute-aware + slot-disambiguated)
    Deduplicates datastore by unique (frozenset(cards), tower) with exact multiplicity weights.
    """
    def __init__(self, decks):
        t0 = time.time()
        u_counts = Counter(
            (frozenset(token_to_idx[c] for c in d["cards"]), token_to_idx[d["tower_troop"]])
            for d in decks
        )
        self.n_raw = len(decks)
        self.U = len(u_counts)
        D = np.zeros((self.U, vocab_size), dtype=np.float32)
        W = np.zeros(self.U, dtype=np.float32)
        T_d = np.zeros(self.U, dtype=np.int64)
        for i, ((cs, tw), cnt) in enumerate(u_counts.items()):
            D[i, list(cs)] = 1.0
            W[i] = float(cnt)
            T_d[i] = tw
        self.D_t = torch.from_numpy(D).to(DEVICE)
        self.W_t = torch.from_numpy(W).to(DEVICE)
        self.T_d_t = torch.from_numpy(T_d).to(DEVICE)
        self.build_time_s = time.time() - t0

    @torch.no_grad()
    def query_exact(self, Q: np.ndarray, towers: np.ndarray, legal: np.ndarray, m: int, batch: int = 2048):
        """Return exact match counts (same-tower & other-tower) and raw count vectors."""
        N = len(Q)
        n_tw = np.zeros(N, dtype=np.float32)
        n_oth = np.zeros(N, dtype=np.float32)
        cnt_tw = np.zeros((N, vocab_size), dtype=np.float32)
        cnt_oth = np.zeros((N, vocab_size), dtype=np.float32)

        for i in range(0, N, batch):
            j = min(i + batch, N)
            qb = torch.from_numpy(Q[i:j]).to(DEVICE)
            tb = torch.from_numpy(towers[i:j]).to(DEVICE)
            lb = torch.from_numpy(legal[i:j]).to(DEVICE).float()

            O = qb @ self.D_t.T  # (B, U)
            is_ex = (O >= m - 0.5)  # exact integer m
            same_tw = (tb[:, None] == self.T_d_t[None, :])

            w_tw = (is_ex & same_tw).float() * self.W_t[None, :]
            w_oth = (is_ex & (~same_tw)).float() * self.W_t[None, :]

            n_tw[i:j] = w_tw.sum(dim=1).cpu().numpy()
            n_oth[i:j] = w_oth.sum(dim=1).cpu().numpy()
            cnt_tw[i:j] = ((w_tw @ self.D_t) * lb).cpu().numpy()
            cnt_oth[i:j] = ((w_oth @ self.D_t) * lb).cpu().numpy()

        return {
            "n_tw": n_tw,
            "n_oth": n_oth,
            "n_all": n_tw + n_oth,
            "cnt_tw": cnt_tw,
            "cnt_oth": cnt_oth,
            "cnt_all": cnt_tw + cnt_oth,
        }

    @torch.no_grad()
    def query_simplicial(
        self,
        Q: np.ndarray,
        towers: np.ndarray,
        legal: np.ndarray,
        m: int,
        sim_mat: np.ndarray | None = None,
        beta: float = 0.0,
        gamma: float = 0.0,
        eta_tw: float = 1.0,
        evo_exact_sim: bool = True,
        batch: int = 1024,
        pair_chunk: int = 65536,
    ):
        """Compute (m-1)-card overlap weighted candidate counts (and total effective count).
        - beta = 0, gamma = 0, eta_tw = 1.0 -> Naive Simplicial (m-1)-overlap.
        - beta > 0, gamma > 0 -> CE-embedding Substitute-Aware + Slot-Disambiguated Simplicial!
        """
        N = len(Q)
        n2 = np.zeros(N, dtype=np.float32)
        cnt2 = np.zeros((N, vocab_size), dtype=np.float32)
        if m < 2:
            return {"n2": n2, "cnt2": cnt2}

        if sim_mat is not None:
            sm = sim_mat.copy().astype(np.float32)
            if evo_exact_sim:
                sm[SAME_BASE_MAT] = 1.0
            sim_t = torch.from_numpy(sm).to(DEVICE)
        else:
            sim_t = None

        use_sub = (sim_t is not None) and (beta != 0.0 or gamma != 0.0)

        for i in range(0, N, batch):
            j = min(i + batch, N)
            B = j - i
            qb = torch.from_numpy(Q[i:j]).to(DEVICE)
            tb = torch.from_numpy(towers[i:j]).to(DEVICE)
            lb = torch.from_numpy(legal[i:j]).to(DEVICE)

            O = qb @ self.D_t.T  # (B, U)
            is_ov = (O >= m - 1.5) & (O < m - 0.5)

            if not use_sub:
                same_tw = (tb[:, None] == self.T_d_t[None, :])
                tw_mult = torch.where(same_tw, 1.0, float(eta_tw))
                w_ov = is_ov.float() * self.W_t[None, :] * tw_mult
                n2[i:j] = w_ov.sum(dim=1).cpu().numpy()
                cnt2[i:j] = ((w_ov @ self.D_t) * lb.float()).cpu().numpy()
                continue

            q_idx, d_idx = torch.nonzero(is_ov, as_tuple=True)
            P = q_idx.numel()
            if P == 0:
                continue

            b_cnt = torch.zeros((B, vocab_size), dtype=torch.float32, device=DEVICE)
            b_n2 = torch.zeros(B, dtype=torch.float32, device=DEVICE)

            for s in range(0, P, pair_chunk):
                e = min(s + pair_chunk, P)
                qi = q_idx[s:e]
                di = d_idx[s:e]

                q_sel = qb[qi]       # (C, V)
                d_sel = self.D_t[di] # (C, V)
                l_sel = lb[qi]       # (C, V)

                # Unique mismatched query card c_miss in S_q \ C_d
                miss_mask = (q_sel > 0.5) & (d_sel < 0.5)
                c_miss = miss_mask.float().argmax(dim=1)  # (C,)

                # Remaining cards R = C_d \ S_q (size k+1)
                rem_mask = (d_sel > 0.5) & (q_sel < 0.5)
                rem_legal = rem_mask & l_sel

                sim_row = sim_t[c_miss]  # (C, V)
                sim_R = torch.where(rem_mask, sim_row, torch.tensor(-1e9, device=DEVICE))
                s_max = sim_R.max(dim=1).values  # (C,)

                # Slot disambiguation:
                # If a card in R is illegal (Evo/base variant of c_miss or seen card),
                # it is already excluded by rem_legal!
                has_illegal_in_R = (rem_mask & (~l_sel)).any(dim=1)  # (C,)
                if gamma != 0.0:
                    q_sub = torch.softmax(gamma * sim_R, dim=1)
                    # When an illegal Evo/base conflict is in R, remaining legal cards get equal weight
                    cand_w_soft = (1.0 - q_sub) * rem_legal.float()
                    cand_w_evofix = rem_legal.float()
                    cand_w = torch.where(has_illegal_in_R[:, None], cand_w_evofix, cand_w_soft)
                else:
                    cand_w = rem_legal.float()

                row_sum = cand_w.sum(dim=1, keepdim=True)
                valid_pair = (row_sum.squeeze(1) > 1e-12)
                cand_w = cand_w / row_sum.clamp(min=1e-12)

                same_tw_p = (tb[qi] == self.T_d_t[di])
                tw_mult_p = torch.where(same_tw_p, 1.0, float(eta_tw))
                pair_w = self.W_t[di] * torch.exp(beta * s_max) * tw_mult_p * valid_pair.float()

                b_cnt.index_add_(0, qi, cand_w * pair_w[:, None])
                b_n2.index_add_(0, qi, pair_w)

            n2[i:j] = b_n2.cpu().numpy()
            cnt2[i:j] = b_cnt.cpu().numpy()

        return {"n2": n2, "cnt2": cnt2}


# --------------------------------------------------------------------------- #
# 5. Embedding-Space kNN-LM Datastore (Khandelwal et al., ICLR 2020)
# --------------------------------------------------------------------------- #

class GPUDatastoreKNNLM:
    """GPU kNN-LM datastore indexing unique (7-card context, tower) hidden states
    with exact target-count distributions, plus optional full-deck index for k>1.
    """
    def __init__(self, decks, net: nn.Module, repr_type: str = "penult"):
        t0 = time.time()
        self.repr_type = repr_type
        # Group LOO contexts by unique (sorted 7 cards, tower)
        ctx_targets: dict[tuple[tuple[int, ...], int], Counter] = defaultdict(Counter)
        for d in decks:
            c_idxs = tuple(sorted(token_to_idx[c] for c in d["cards"]))
            t_idx = token_to_idx[d["tower_troop"]]
            for i in range(8):
                ctx = c_idxs[:i] + c_idxs[i + 1:]
                ctx_targets[(ctx, t_idx)][c_idxs[i]] += 1

        self.M = len(ctx_targets)
        seqs = np.full((self.M, 8), vocab_size, dtype=np.int64)
        # Store sparse target counts in compact padded arrays (max distinct targets per ctx)
        max_deg = max(len(cnt) for cnt in ctx_targets.values())
        tgt_ids = np.zeros((self.M, max_deg), dtype=np.int64)
        tgt_cnts = np.zeros((self.M, max_deg), dtype=np.float32)

        for row, ((ctx, tw), cnt) in enumerate(ctx_targets.items()):
            seqs[row, :7] = ctx
            seqs[row, 7] = tw
            for col, (c_id, c_n) in enumerate(cnt.items()):
                tgt_ids[row, col] = c_id
                tgt_cnts[row, col] = float(c_n)

        H = extract_hidden_states(net, seqs, repr_type=repr_type)
        self.H_t = torch.from_numpy(H).to(DEVICE, dtype=torch.float16)  # (M, D) fp16 for fast matmul
        self.tgt_ids_t = torch.from_numpy(tgt_ids).to(DEVICE)           # (M, max_deg)
        self.tgt_cnts_t = torch.from_numpy(tgt_cnts).to(DEVICE)         # (M, max_deg)
        self.max_deg = max_deg
        self.build_time_s = time.time() - t0

    @torch.no_grad()
    def query_topk(self, H_query: np.ndarray, K: int = 128, batch: int = 512):
        """Retrieve top-K cosine similarities and indices (reusable across T_knn/lambda sweeps!)."""
        N = len(H_query)
        top_sims = np.empty((N, K), dtype=np.float32)
        top_idx = np.empty((N, K), dtype=np.int64)
        for i in range(0, N, batch):
            j = min(i + batch, N)
            hq = torch.from_numpy(H_query[i:j]).to(DEVICE, dtype=torch.float16)
            sims = hq @ self.H_t.T  # (B, M)
            vals, idxs = torch.topk(sims, k=K, dim=1)
            top_sims[i:j] = vals.float().cpu().numpy()
            top_idx[i:j] = idxs.cpu().numpy()
        return top_sims, top_idx

    @torch.no_grad()
    def aggregate(
        self,
        top_sims: np.ndarray,
        top_idx: np.ndarray,
        legal: np.ndarray,
        K: int,
        T_knn: float,
        exclude_exact: bool = False,
        batch: int = 2048,
    ):
        """Compute both normalized p_knn and absolute kernel pseudo-count Z from cached top-K."""
        N = len(top_sims)
        p_knn = np.zeros((N, vocab_size), dtype=np.float32)
        Z_abs = np.zeros(N, dtype=np.float32)

        for i in range(0, N, batch):
            j = min(i + batch, N)
            B = j - i
            s = torch.from_numpy(top_sims[i:j, :K]).to(DEVICE)  # (B, K)
            idx = torch.from_numpy(top_idx[i:j, :K]).to(DEVICE) # (B, K)
            lb = torch.from_numpy(legal[i:j]).to(DEVICE).float()

            # Clamp cosine similarity to <= 1.0 (fp16 rounding can yield 1.0005)
            s = s.clamp(max=1.0)
            if exclude_exact:
                valid_k = (s < 0.9995).float()
            else:
                valid_k = torch.ones_like(s)

            # Absolute kernel weight: exp((sim - 1.0) / T_knn) in (0, 1]
            w_abs = torch.exp((s - 1.0) / T_knn) * valid_k  # (B, K)

            # Gather target ids and counts: (B, K, max_deg)
            t_ids = self.tgt_ids_t[idx]    # (B, K, max_deg)
            t_cnts = self.tgt_cnts_t[idx]  # (B, K, max_deg)
            w_tot = w_abs.unsqueeze(-1) * t_cnts  # (B, K, max_deg)

            # Scatter-add into (B, V)
            dist = torch.zeros((B, vocab_size), dtype=torch.float32, device=DEVICE)
            flat_ids = t_ids.reshape(B, -1)
            flat_w = w_tot.reshape(B, -1)
            dist.scatter_add_(1, flat_ids, flat_w)
            dist = dist * lb

            z = dist.sum(dim=1)
            Z_abs[i:j] = z.cpu().numpy()
            p_knn[i:j] = (dist / z.unsqueeze(1).clamp(min=1e-12)).cpu().numpy()

        return p_knn, Z_abs


class GPUFullDeckKNN:
    """Full-deck embedding kNN for general multi-card partial queries k in {1..7}:
    indexes normalized emb.sum of each unique 8-card deck (+ tower), retrieves top-K
    by cosine similarity with query's normalized emb.sum of m seen cards (+ tower).
    """
    def __init__(self, decks, net: nn.Module):
        u_counts = Counter(
            (tuple(sorted(token_to_idx[c] for c in d["cards"])), token_to_idx[d["tower_troop"]])
            for d in decks
        )
        self.U = len(u_counts)
        seqs = np.full((self.U, 9), vocab_size, dtype=np.int64)
        D = np.zeros((self.U, vocab_size), dtype=np.float32)
        W = np.zeros(self.U, dtype=np.float32)
        for i, ((cs, tw), cnt) in enumerate(u_counts.items()):
            seqs[i, :8] = cs
            seqs[i, 8] = tw
            D[i, list(cs)] = 1.0
            W[i] = float(cnt)
        H = extract_hidden_states(net, seqs, repr_type="emb_sum")
        self.H_t = torch.from_numpy(H).to(DEVICE, dtype=torch.float16)
        self.D_t = torch.from_numpy(D).to(DEVICE)
        self.W_t = torch.from_numpy(W).to(DEVICE)

    @torch.no_grad()
    def query(self, H_query: np.ndarray, legal: np.ndarray, K: int, T_knn: float, batch: int = 1024):
        N = len(H_query)
        p_knn = np.zeros((N, vocab_size), dtype=np.float32)
        Z_abs = np.zeros(N, dtype=np.float32)
        for i in range(0, N, batch):
            j = min(i + batch, N)
            hq = torch.from_numpy(H_query[i:j]).to(DEVICE, dtype=torch.float16)
            lb = torch.from_numpy(legal[i:j]).to(DEVICE).float()
            sims = (hq @ self.H_t.T).float().clamp(max=1.0)
            vals, idxs = torch.topk(sims, k=K, dim=1)  # (B, K)
            w_abs = torch.exp((vals - 1.0) / T_knn) * self.W_t[idxs]  # (B, K)
            # Weighted sum of deck indicator vectors: (B, K, 1) * (B, K, V) -> (B, V)
            D_sel = self.D_t[idxs]  # (B, K, V)
            dist = (w_abs.unsqueeze(-1) * D_sel).sum(dim=1) * lb
            z = dist.sum(dim=1)
            Z_abs[i:j] = z.cpu().numpy()
            p_knn[i:j] = (dist / z.unsqueeze(1).clamp(min=1e-12)).cpu().numpy()
        return p_knn, Z_abs


# --------------------------------------------------------------------------- #
# 6. Hybrid Blending Functions
# --------------------------------------------------------------------------- #

def normalize_counts(cnt: np.ndarray) -> np.ndarray:
    s = cnt.sum(axis=1, keepdims=True)
    return np.where(s > 0, cnt / np.maximum(s, 1e-12), 0.0).astype(np.float32)


def blend_hard_fallback(p_ret: np.ndarray, n_matches: np.ndarray, p_neural: np.ndarray, tie_break: bool = False) -> np.ndarray:
    has_m = (n_matches > 0)[:, None]
    if not tie_break:
        return np.where(has_m, p_ret, p_neural)
    # Epsilon neural tie-break only affects ranks beyond positive retrieval cards
    return np.where(has_m, p_ret + 1e-7 * p_neural, p_neural)


def blend_eb(p_ret: np.ndarray, n_matches: np.ndarray, p_neural: np.ndarray, alpha: float) -> np.ndarray:
    n = n_matches[:, None]
    return ((n * p_ret + alpha * p_neural) / (n + alpha)).astype(np.float32)


def blend_tower_eb(
    p_tw: np.ndarray, n_tw: np.ndarray,
    p_oth: np.ndarray, n_oth: np.ndarray,
    p_neural: np.ndarray,
    alpha: float, eta: float,
) -> np.ndarray:
    nt = n_tw[:, None]
    no = (eta * n_oth)[:, None]
    return ((nt * p_tw + no * p_oth + alpha * p_neural) / (nt + no + alpha)).astype(np.float32)


def blend_simplicial(
    p_tw: np.ndarray, n_tw: np.ndarray,
    p_oth: np.ndarray, n_oth: np.ndarray,
    p_t2: np.ndarray, n_t2: np.ndarray,
    p_neural: np.ndarray,
    alpha: float, eta: float,
    M2: float, alpha2: float,
    mode: str = "bounded",
) -> np.ndarray:
    nt = n_tw[:, None]
    no = (eta * n_oth)[:, None]
    if mode == "bounded":
        # Bounded effective sample size: w2(N2) = M2 * N2 / (N2 + alpha2)
        w2 = (M2 * n_t2 / (n_t2 + alpha2 + 1e-12))[:, None]
    else:
        # Linear: w2(N2) = M2 * N2
        w2 = (M2 * n_t2)[:, None]
    num = nt * p_tw + no * p_oth + w2 * p_t2 + alpha * p_neural
    den = nt + no + w2 + alpha
    return (num / den).astype(np.float32)


def blend_knn_fixed(p_knn: np.ndarray, p_neural: np.ndarray, lam: float) -> np.ndarray:
    return ((1.0 - lam) * p_neural + lam * p_knn).astype(np.float32)


def blend_knn_adaptive(p_knn: np.ndarray, Z_abs: np.ndarray, p_neural: np.ndarray, alpha_knn: float, M_knn: float | None = None) -> np.ndarray:
    if M_knn is None:
        w = Z_abs[:, None]
    else:
        w = (M_knn * Z_abs / (Z_abs + alpha_knn + 1e-12))[:, None]
        return ((w * p_knn + alpha_knn * p_neural) / (w + alpha_knn)).astype(np.float32)
    return ((w * p_knn + alpha_knn * p_neural) / (w + alpha_knn)).astype(np.float32)


def blend_tier1_plus_knn(
    p_tw: np.ndarray, n_tw: np.ndarray,
    p_oth: np.ndarray, n_oth: np.ndarray,
    p_knn: np.ndarray, Z_abs: np.ndarray,
    p_neural: np.ndarray,
    alpha: float, eta: float,
    M_knn: float, alpha_knn: float,
) -> np.ndarray:
    nt = n_tw[:, None]
    no = (eta * n_oth)[:, None]
    wk = (M_knn * Z_abs / (Z_abs + alpha_knn + 1e-12))[:, None]
    return ((nt * p_tw + no * p_oth + wk * p_knn + alpha * p_neural) / (nt + no + wk + alpha)).astype(np.float32)


def blend_all_three(
    p_tw: np.ndarray, n_tw: np.ndarray,
    p_oth: np.ndarray, n_oth: np.ndarray,
    p_t2: np.ndarray, n_t2: np.ndarray,
    p_knn: np.ndarray, Z_abs: np.ndarray,
    p_neural: np.ndarray,
    alpha: float, eta: float,
    M2: float, alpha2: float,
    M_knn: float, alpha_knn: float,
) -> np.ndarray:
    nt = n_tw[:, None]
    no = (eta * n_oth)[:, None]
    w2 = (M2 * n_t2 / (n_t2 + alpha2 + 1e-12))[:, None]
    wk = (M_knn * Z_abs / (Z_abs + alpha_knn + 1e-12))[:, None]
    return ((nt * p_tw + no * p_oth + w2 * p_t2 + wk * p_knn + alpha * p_neural) / (nt + no + w2 + wk + alpha)).astype(np.float32)


# --------------------------------------------------------------------------- #
# 7. Main Experiment Pipeline
# --------------------------------------------------------------------------- #

def main():
    t_start = time.time()
    print(f"=== Exp 03: Hybrid Empirical Bayes, Simplicial & kNN-LM on {DEVICE} ===")

    # ---- Canonical Data Split ----
    all_decks = clean(load_dataset(DATASET_PATH))
    rng = random.Random(42)
    sample_50k = rng.sample(all_decks, 50000)
    train_decks, test_decks = deck_split(sample_50k, test_frac=0.2, seed=42)
    tr_sub, val_decks = deck_split(train_decks, test_frac=0.1, seed=42)
    print(f"Data: total={len(all_decks)} | train={len(train_decks)} (tr_sub={len(tr_sub)}, val={len(val_decks)}) | test={len(test_decks)}")

    results: dict = {
        "protocol": {
            "dataset": "200k_evo.json.gz",
            "total_clean_decks": len(all_decks),
            "n_train": len(train_decks),
            "n_tr_sub": len(tr_sub),
            "n_val": len(val_decks),
            "n_test": len(test_decks),
            "vocab_size": vocab_size,
            "device": str(DEVICE),
        }
    }

    # Prebuild LOO arrays
    val_seqs, val_Q, val_tw, val_y, val_legal = decks_to_loo_arrays(val_decks)
    test_seqs, test_Q, test_tw, test_y, test_legal = decks_to_loo_arrays(test_decks)

    # Prebuild canonical multi-k queries (deterministic rng=9999 on test)
    val_multik = decks_to_multik_queries(val_decks, seed=8888)
    test_multik = decks_to_multik_queries(test_decks, seed=9999)

    # ---- Step 1: Train Base Neural Models + Temperature Scaling ----
    print("\n[1] Training LOO-CE TorchModel (embed=64, hidden=(256,128), dropout=0.2)...")
    net_loo, loo_fit = train_loo_torch(tr_sub, val_decks)
    print(f"    LOO-CE trained: {loo_fit}")

    val_logits = infer_logits(net_loo, val_seqs)
    test_logits = infer_logits(net_loo, test_seqs)

    T_loo = fit_temperature(val_logits, val_y, val_legal)
    p_val_uncal = masked_softmax_np(val_logits, val_legal, T=1.0)
    p_val_cal = masked_softmax_np(val_logits, val_legal, T=T_loo)
    p_test_uncal = masked_softmax_np(test_logits, test_legal, T=1.0)
    p_test_cal = masked_softmax_np(test_logits, test_legal, T=T_loo)

    val_uncal_m = eval_loo_slice(p_val_uncal, val_y, val_legal)
    val_cal_m = eval_loo_slice(p_val_cal, val_y, val_legal)
    print(f"    Temp scaling T={T_loo:.4f} | Val NLL: {val_uncal_m['nll']:.4f} -> {val_cal_m['nll']:.4f} | Val ECE: {val_uncal_m['ece']:.4f} -> {val_cal_m['ece']:.4f}")

    # Extract CE input embedding cosine similarity matrix
    with torch.no_grad():
        emb_w = F.normalize(net_loo.embed.weight[:vocab_size].detach(), p=2, dim=1).cpu().numpy()
    SIM_CE = (emb_w @ emb_w.T).astype(np.float32)

    # Sanity check CE substitute neighbors
    sub_examples = {}
    for card in ["Knight", "Valkyrie", "Zap", "Fireball", "Hog Rider", "Evo Knight"]:
        if card in token_to_idx:
            ci = token_to_idx[card]
            sims = SIM_CE[ci].copy()
            sims[TOWER_IDXS] = -2.0
            sims[ci] = -2.0
            top5_i = np.argsort(-sims)[:5]
            sub_examples[card] = [(idx_to_token[int(j)], round(float(sims[j]), 3)) for j in top5_i]
    print(f"    CE embedding top substitutes (Knight): {sub_examples.get('Knight')}")
    print(f"    CE embedding top substitutes (Zap):    {sub_examples.get('Zap')}")

    # Optional variable-k models for k=1..7 comparison
    print("\n[1b] Training Orderless Variable-k TorchModel & EASE^R for k=1..7 comparison...")
    net_ord, ord_fit = train_orderless_torch(tr_sub, val_decks)
    print(f"    Orderless Variable-k trained: {ord_fit}")
    val_ord_logits_loo = infer_logits(net_ord, val_seqs)
    T_ord_loo = fit_temperature(val_ord_logits_loo, val_y, val_legal)
    T_ord_by_k = {}
    for k in range(1, 8):
        q = val_multik[k]
        lg = infer_logits(net_ord, q["seqs"])
        T_ord_by_k[k] = fit_temperature_multik(lg, q["hidden"], q["legal"])

    # Tune EASE^R lambda on val_decks (LOO NLL / Top-1)
    best_ease_lam, best_ease_top1 = 200.0, -1.0
    for lam in [20.0, 50.0, 100.0, 200.0, 500.0, 1000.0]:
        B_tmp = fit_ease(tr_sub, l2_reg=lam)
        lg = ease_logits(B_tmp, val_Q, val_tw)
        m_tmp = eval_loo_slice(masked_softmax_np(lg, val_legal, T=0.1), val_y, val_legal)
        if m_tmp["top1"] > best_ease_top1:
            best_ease_top1 = m_tmp["top1"]
            best_ease_lam = lam
    B_ease_val = fit_ease(tr_sub, l2_reg=best_ease_lam)
    T_ease_val = fit_temperature(ease_logits(B_ease_val, val_Q, val_tw), val_y, val_legal)
    B_ease_test = fit_ease(train_decks, l2_reg=best_ease_lam)
    print(f"    EASE^R best_lambda={best_ease_lam}, T={T_ease_val:.4f}, val_top1={best_ease_top1:.4f}")

    results["base_models"] = {
        "loo_ce": {**loo_fit, "temperature": T_loo, "val_uncal": val_uncal_m, "val_cal": val_cal_m},
        "orderless_vark": {**ord_fit, "T_loo": T_ord_loo, "T_by_k": T_ord_by_k},
        "ease_r": {"best_lambda": best_ease_lam, "temperature": T_ease_val},
        "ce_substitute_examples": sub_examples,
    }

    # ---- Step 2: Fast Retrieval Engine (CPU timing + GPU vectorized) ----
    print("\n[2] Building Fast Inverted-Index & GPU Retrieval Engines...")
    cpu_idx_test = CPUInvertedIndex(train_decks)
    cpu_q_time, cpu_hits = cpu_idx_test.benchmark_loo_exact(test_seqs)
    print(f"    CPU InvertedIndex (40k decks -> {cpu_idx_test.U} unique): build={cpu_idx_test.build_time_s:.3f}s, "
          f"80k exact LOO queries={cpu_q_time:.3f}s (hits={cpu_hits}/80000 = {cpu_hits/80000:.2%})")

    ret_val = FastGPURetriever(tr_sub)
    ret_test = FastGPURetriever(train_decks)

    t0 = time.time()
    val_ex = ret_val.query_exact(val_Q, val_tw, val_legal, m=7)
    t_gpu_ex_val = time.time() - t0
    t0 = time.time()
    test_ex = ret_test.query_exact(test_Q, test_tw, test_legal, m=7)
    t_gpu_ex_test = time.time() - t0
    print(f"    GPU Retriever (40k decks -> {ret_test.U} unique): build={ret_test.build_time_s:.3f}s, "
          f"80k exact LOO queries={t_gpu_ex_test:.3f}s")

    results["retrieval_timing"] = {
        "cpu_unique_decks": cpu_idx_test.U,
        "cpu_build_s": round(cpu_idx_test.build_time_s, 4),
        "cpu_80k_exact_loo_s": round(cpu_q_time, 4),
        "gpu_build_s": round(ret_test.build_time_s, 4),
        "gpu_80k_exact_loo_s": round(t_gpu_ex_test, 4),
        "test_exact_coverage_cards": float((test_ex["n_all"] > 0).mean()),
        "test_exact_coverage_tower": float((test_ex["n_tw"] > 0).mean()),
    }

    p_val_ret_all = normalize_counts(val_ex["cnt_all"])
    p_val_ret_tw = normalize_counts(val_ex["cnt_tw"])
    p_val_ret_oth = normalize_counts(val_ex["cnt_oth"])

    p_test_ret_all = normalize_counts(test_ex["cnt_all"])
    p_test_ret_tw = normalize_counts(test_ex["cnt_tw"])
    p_test_ret_oth = normalize_counts(test_ex["cnt_oth"])

    # ---- Step 3: Tune Hyperparameters Strictly on val_decks ----
    print("\n[3] Tuning Hybrid Hyperparameters on val_decks (32,000 LOO rows, 36k datastore)...")

    # (4a) Empirical Bayes alpha sweep (cards-only)
    eb_sweep = []
    best_eb = {"nll": 1e9, "alpha": 3.0}
    for alpha in [0.1, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 8.0, 12.0, 20.0, 40.0]:
        p = blend_eb(p_val_ret_all, val_ex["n_all"], p_val_cal, alpha)
        m = eval_loo_slice(p, val_y, val_legal)
        eb_sweep.append({"alpha": alpha, "top1": m["top1"], "top3": m["top3"], "top5": m["top5"], "nll": m["nll"], "ece": m["ece"]})
        if m["nll"] < best_eb["nll"]:
            best_eb = {"alpha": alpha, **m}
    print(f"    (4a) Cards-Only EB best on val: alpha={best_eb['alpha']} | Top1={best_eb['top1']:.4f} Top5={best_eb['top5']:.4f} NLL={best_eb['nll']:.4f} ECE={best_eb['ece']:.4f}")

    # (4b) Tower-Troop-Aware EB sweep (alpha, eta)
    best_tw_eb = {"nll": 1e9, "alpha": best_eb["alpha"], "eta": 1.0}
    tw_sweep = []
    for eta in [0.0, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0]:
        for alpha in [0.5, 1.0, 2.0, 3.0, 5.0, 8.0]:
            p = blend_tower_eb(p_val_ret_tw, val_ex["n_tw"], p_val_ret_oth, val_ex["n_oth"], p_val_cal, alpha, eta)
            m = eval_loo_slice(p, val_y, val_legal)
            tw_sweep.append({"eta": eta, "alpha": alpha, "top1": m["top1"], "top5": m["top5"], "nll": m["nll"], "ece": m["ece"]})
            if m["nll"] < best_tw_eb["nll"]:
                best_tw_eb = {"eta": eta, "alpha": alpha, **m}
    print(f"    (4b) Tower-Aware EB best on val: alpha={best_tw_eb['alpha']}, eta={best_tw_eb['eta']} | Top1={best_tw_eb['top1']:.4f} Top5={best_tw_eb['top5']:.4f} NLL={best_tw_eb['nll']:.4f}")

    # (5a) Naive Simplicial (6-of-7) tuning on val
    t0 = time.time()
    val_ov6_naive = ret_val.query_simplicial(val_Q, val_tw, val_legal, m=7, beta=0.0, gamma=0.0, eta_tw=best_tw_eb["eta"])
    p_val_ov6_naive = normalize_counts(val_ov6_naive["cnt2"])
    best_simp_naive = {"nll": 1e9}
    for mode in ["bounded", "linear"]:
        m2_grid = [0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0] if mode == "bounded" else [0.01, 0.02, 0.05, 0.1, 0.2]
        a2_grid = [1.0, 3.0, 5.0, 10.0, 20.0] if mode == "bounded" else [1.0]
        for M2 in m2_grid:
            for a2 in a2_grid:
                p = blend_simplicial(
                    p_val_ret_tw, val_ex["n_tw"], p_val_ret_oth, val_ex["n_oth"],
                    p_val_ov6_naive, val_ov6_naive["n2"], p_val_cal,
                    best_tw_eb["alpha"], best_tw_eb["eta"], M2, a2, mode=mode,
                )
                m = eval_loo_slice(p, val_y, val_legal)
                if m["nll"] < best_simp_naive["nll"]:
                    best_simp_naive = {"mode": mode, "M2": M2, "alpha2": a2, **m}
    print(f"    (5a) Naive Simplicial best on val: mode={best_simp_naive['mode']} M2={best_simp_naive['M2']} a2={best_simp_naive['alpha2']} | "
          f"Top1={best_simp_naive['top1']:.4f} NLL={best_simp_naive['nll']:.4f} ({time.time()-t0:.1f}s)")

    # (5b) Substitute-Aware + Slot-Disambiguated Simplicial tuning on val
    t0 = time.time()
    best_simp_sub = {"nll": 1e9}
    for beta in [0.0, 2.0, 4.0, 6.0]:
        for gamma in [0.0, 4.0, 8.0, 16.0]:
            if beta == 0.0 and gamma == 0.0:
                continue
            ov_s = ret_val.query_simplicial(
                val_Q, val_tw, val_legal, m=7, sim_mat=SIM_CE,
                beta=beta, gamma=gamma, eta_tw=best_tw_eb["eta"], evo_exact_sim=True,
            )
            p_ov_s = normalize_counts(ov_s["cnt2"])
            for M2 in [0.5, 1.0, 2.0, 3.0, 5.0, 8.0]:
                for a2 in [1.0, 3.0, 8.0, 20.0]:
                    p = blend_simplicial(
                        p_val_ret_tw, val_ex["n_tw"], p_val_ret_oth, val_ex["n_oth"],
                        p_ov_s, ov_s["n2"], p_val_cal,
                        best_tw_eb["alpha"], best_tw_eb["eta"], M2, a2, mode="bounded",
                    )
                    m = eval_loo_slice(p, val_y, val_legal)
                    if m["nll"] < best_simp_sub["nll"]:
                        best_simp_sub = {"beta": beta, "gamma": gamma, "M2": M2, "alpha2": a2, **m}
    print(f"    (5b) Substitute-Aware Simplicial best on val: beta={best_simp_sub['beta']} gamma={best_simp_sub['gamma']} "
          f"M2={best_simp_sub['M2']} a2={best_simp_sub['alpha2']} | Top1={best_simp_sub['top1']:.4f} Top5={best_simp_sub['top5']:.4f} "
          f"NLL={best_simp_sub['nll']:.4f} ({time.time()-t0:.1f}s)")

    # (6) Embedding-Space kNN-LM tuning on val (test BOTH 'penult' 128-d AND 'emb_sum' 64-d)
    knn_repr_results = {}
    best_knn_fixed = {"nll": 1e9}
    best_knn_adap = {"nll": 1e9}
    best_knn_tier1 = {"nll": 1e9}

    for repr_type in ["penult", "emb_sum"]:
        t0 = time.time()
        ds_val = GPUDatastoreKNNLM(tr_sub, net_loo, repr_type=repr_type)
        H_val = extract_hidden_states(net_loo, val_seqs, repr_type=repr_type)
        top_sims_v, top_idx_v = ds_val.query_topk(H_val, K=128)
        print(f"    (6) Built kNN-LM val datastore ({repr_type}, M={ds_val.M} unique ctxs) in {ds_val.build_time_s:.2f}s, query in {time.time()-t0:.2f}s")

        repr_best_fixed = {"nll": 1e9}
        repr_best_adap = {"nll": 1e9}
        repr_best_tier1 = {"nll": 1e9}

        for K in [32, 64, 128]:
            for T_knn in [0.02, 0.05, 0.1, 0.2]:
                p_knn_v, Z_v = ds_val.aggregate(top_sims_v, top_idx_v, val_legal, K=K, T_knn=T_knn, exclude_exact=False)
                # (6a) Fixed lambda (Khandelwal et al. 2020)
                for lam in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]:
                    p = blend_knn_fixed(p_knn_v, p_val_cal, lam)
                    m = eval_loo_slice(p, val_y, val_legal)
                    if m["nll"] < repr_best_fixed["nll"]:
                        repr_best_fixed = {"repr": repr_type, "K": K, "T_knn": T_knn, "lam": lam, **m}
                # (6b) Kernel-Adaptive EB kNN-LM: (Z * p_knn + alpha * p_neural) / (Z + alpha)
                for alpha_k in [0.5, 1.0, 2.0, 3.0, 5.0, 8.0]:
                    p = blend_knn_adaptive(p_knn_v, Z_v, p_val_cal, alpha_k)
                    m = eval_loo_slice(p, val_y, val_legal)
                    if m["nll"] < repr_best_adap["nll"]:
                        repr_best_adap = {"repr": repr_type, "K": K, "T_knn": T_knn, "alpha_knn": alpha_k, **m}

                # (6c) Tier-1 Exact Tower-EB + Non-Exact kNN-LM + Neural
                p_knn_noex, Z_noex = ds_val.aggregate(top_sims_v, top_idx_v, val_legal, K=K, T_knn=T_knn, exclude_exact=True)
                for M_k in [0.5, 1.0, 2.0, 3.0, 5.0]:
                    for a_k in [0.25, 0.5, 1.0, 2.0, 5.0]:
                        p = blend_tier1_plus_knn(
                            p_val_ret_tw, val_ex["n_tw"], p_val_ret_oth, val_ex["n_oth"],
                            p_knn_noex, Z_noex, p_val_cal,
                            best_tw_eb["alpha"], best_tw_eb["eta"], M_k, a_k,
                        )
                        m = eval_loo_slice(p, val_y, val_legal)
                        if m["nll"] < repr_best_tier1["nll"]:
                            repr_best_tier1 = {"repr": repr_type, "K": K, "T_knn": T_knn, "M_knn": M_k, "alpha_knn": a_k, **m}

        knn_repr_results[repr_type] = {
            "fixed": repr_best_fixed,
            "adaptive": repr_best_adap,
            "tier1_plus_knn": repr_best_tier1,
        }
        print(f"      [{repr_type}] Fixed-lam: Top1={repr_best_fixed['top1']:.4f} NLL={repr_best_fixed['nll']:.4f} (K={repr_best_fixed['K']}, T={repr_best_fixed['T_knn']}, lam={repr_best_fixed['lam']})")
        print(f"      [{repr_type}] Adap-kNN:  Top1={repr_best_adap['top1']:.4f} NLL={repr_best_adap['nll']:.4f} (K={repr_best_adap['K']}, T={repr_best_adap['T_knn']}, a={repr_best_adap['alpha_knn']})")
        print(f"      [{repr_type}] T1+kNN:    Top1={repr_best_tier1['top1']:.4f} NLL={repr_best_tier1['nll']:.4f} (K={repr_best_tier1['K']}, T={repr_best_tier1['T_knn']}, M={repr_best_tier1['M_knn']}, a={repr_best_tier1['alpha_knn']})")

        if repr_best_fixed["nll"] < best_knn_fixed["nll"]:
            best_knn_fixed = repr_best_fixed
        if repr_best_adap["nll"] < best_knn_adap["nll"]:
            best_knn_adap = repr_best_adap
        if repr_best_tier1["nll"] < best_knn_tier1["nll"]:
            best_knn_tier1 = repr_best_tier1
        del ds_val

    # Also tune combined All-3 (Tier-1 Exact + Substitute Simplicial + Non-Exact kNN-LM + Neural) on val
    ov_val_best = ret_val.query_simplicial(
        val_Q, val_tw, val_legal, m=7, sim_mat=SIM_CE,
        beta=best_simp_sub["beta"], gamma=best_simp_sub["gamma"],
        eta_tw=best_tw_eb["eta"], evo_exact_sim=True,
    )
    p_ov_val_best = normalize_counts(ov_val_best["cnt2"])
    ds_val_best = GPUDatastoreKNNLM(tr_sub, net_loo, repr_type=best_knn_tier1["repr"])
    H_val_best = extract_hidden_states(net_loo, val_seqs, repr_type=best_knn_tier1["repr"])
    ts_vb, ti_vb = ds_val_best.query_topk(H_val_best, K=best_knn_tier1["K"])
    p_knn_vb, Z_vb = ds_val_best.aggregate(ts_vb, ti_vb, val_legal, K=best_knn_tier1["K"], T_knn=best_knn_tier1["T_knn"], exclude_exact=True)
    best_all3 = {"nll": 1e9}
    for M2 in [0.5, 1.0, 2.0, 3.0, 5.0]:
        for M_k in [0.25, 0.5, 1.0, 2.0]:
            p = blend_all_three(
                p_val_ret_tw, val_ex["n_tw"], p_val_ret_oth, val_ex["n_oth"],
                p_ov_val_best, ov_val_best["n2"],
                p_knn_vb, Z_vb, p_val_cal,
                best_tw_eb["alpha"], best_tw_eb["eta"],
                M2, best_simp_sub["alpha2"], M_k, best_knn_tier1["alpha_knn"],
            )
            m = eval_loo_slice(p, val_y, val_legal)
            if m["nll"] < best_all3["nll"]:
                best_all3 = {"M2": M2, "M_knn": M_k, **m}
    print(f"    (6+) All-3 Combined (T1+SubSimp+kNN+Neural) on val: M2={best_all3['M2']} M_knn={best_all3['M_knn']} | "
          f"Top1={best_all3['top1']:.4f} Top5={best_all3['top5']:.4f} NLL={best_all3['nll']:.4f}")
    del ds_val_best

    results["val_tuning"] = {
        "eb_alpha_sweep": eb_sweep,
        "best_eb_cards": best_eb,
        "best_eb_tower": best_tw_eb,
        "best_simplicial_naive": best_simp_naive,
        "best_simplicial_sub": best_simp_sub,
        "knn_by_repr": knn_repr_results,
        "best_knn_fixed": best_knn_fixed,
        "best_knn_adaptive": best_knn_adap,
        "best_knn_tier1": best_knn_tier1,
        "best_all3": best_all3,
    }

    # ---- Step 4: Final LOO Evaluation on test_decks (80,000 rows, 40k datastore) ----
    print("\n[4] Evaluating ALL Architectures on test_decks (80,000 LOO rows, 40k train datastore)...")

    # Precompute test Simplicial (naive & substitute-aware)
    t0 = time.time()
    test_ov6_naive = ret_test.query_simplicial(test_Q, test_tw, test_legal, m=7, beta=0.0, gamma=0.0, eta_tw=best_tw_eb["eta"])
    p_test_ov6_naive = normalize_counts(test_ov6_naive["cnt2"])
    t_ov6_naive = time.time() - t0

    t0 = time.time()
    test_ov6_sub = ret_test.query_simplicial(
        test_Q, test_tw, test_legal, m=7, sim_mat=SIM_CE,
        beta=best_simp_sub["beta"], gamma=best_simp_sub["gamma"],
        eta_tw=best_tw_eb["eta"], evo_exact_sim=True,
    )
    p_test_ov6_sub = normalize_counts(test_ov6_sub["cnt2"])
    t_ov6_sub = time.time() - t0
    print(f"    Simplicial 6/7 query (80k): naive={t_ov6_naive:.2f}s, sub-aware={t_ov6_sub:.2f}s | "
          f"ov6 coverage={(test_ov6_naive['n2']>0).mean():.2%}, exact|ov6={((test_ex['n_all']>0)|(test_ov6_naive['n2']>0)).mean():.2%}")

    results["retrieval_timing"]["gpu_80k_ov6_naive_s"] = round(t_ov6_naive, 4)
    results["retrieval_timing"]["gpu_80k_ov6_sub_s"] = round(t_ov6_sub, 4)
    results["retrieval_timing"]["test_ov6_coverage"] = float((test_ov6_naive["n2"] > 0).mean())
    results["retrieval_timing"]["test_exact_or_ov6_coverage"] = float(((test_ex["n_all"] > 0) | (test_ov6_naive["n2"] > 0)).mean())

    # Precompute test kNN-LM for the winning representations
    needed_reprs = {best_knn_fixed["repr"], best_knn_adap["repr"], best_knn_tier1["repr"]}
    knn_test_cache = {}
    for rtype in needed_reprs:
        t0 = time.time()
        ds_te = GPUDatastoreKNNLM(train_decks, net_loo, repr_type=rtype)
        H_te = extract_hidden_states(net_loo, test_seqs, repr_type=rtype)
        ts_te, ti_te = ds_te.query_topk(H_te, K=128)
        knn_test_cache[rtype] = (ds_te, ts_te, ti_te)
        print(f"    kNN-LM test datastore ({rtype}, M={ds_te.M} unique ctxs): build={ds_te.build_time_s:.2f}s, 80k top-128 query={time.time()-t0-ds_te.build_time_s:.2f}s")

    # Assemble all LOO probability matrices on test_decks
    ds_f, ts_f, ti_f = knn_test_cache[best_knn_fixed["repr"]]
    p_knn_te_fixed, _ = ds_f.aggregate(ts_f, ti_f, test_legal, K=best_knn_fixed["K"], T_knn=best_knn_fixed["T_knn"], exclude_exact=False)

    ds_a, ts_a, ti_a = knn_test_cache[best_knn_adap["repr"]]
    p_knn_te_adap, Z_te_adap = ds_a.aggregate(ts_a, ti_a, test_legal, K=best_knn_adap["K"], T_knn=best_knn_adap["T_knn"], exclude_exact=False)

    ds_t1, ts_t1, ti_t1 = knn_test_cache[best_knn_tier1["repr"]]
    p_knn_te_noex, Z_te_noex = ds_t1.aggregate(ts_t1, ti_t1, test_legal, K=best_knn_tier1["K"], T_knn=best_knn_tier1["T_knn"], exclude_exact=True)

    loo_methods = [
        ("1a_neural_uncal", p_test_uncal, False),
        ("1b_neural_cal", p_test_cal, False),
        ("2_exact_ret_only", p_test_ret_all, True),
        ("3a_hard_fallback", blend_hard_fallback(p_test_ret_all, test_ex["n_all"], p_test_cal, tie_break=False), True),
        ("3b_hard_fallback_tiebreak", blend_hard_fallback(p_test_ret_all, test_ex["n_all"], p_test_cal, tie_break=True), False),
        ("4a_eb_cards", blend_eb(p_test_ret_all, test_ex["n_all"], p_test_cal, best_eb["alpha"]), False),
        ("4b_eb_tower", blend_tower_eb(p_test_ret_tw, test_ex["n_tw"], p_test_ret_oth, test_ex["n_oth"], p_test_cal, best_tw_eb["alpha"], best_tw_eb["eta"]), False),
        ("5a_simplicial_naive", blend_simplicial(
            p_test_ret_tw, test_ex["n_tw"], p_test_ret_oth, test_ex["n_oth"],
            p_test_ov6_naive, test_ov6_naive["n2"], p_test_cal,
            best_tw_eb["alpha"], best_tw_eb["eta"], best_simp_naive["M2"], best_simp_naive["alpha2"], mode=best_simp_naive["mode"]
        ), False),
        ("5b_simplicial_sub", blend_simplicial(
            p_test_ret_tw, test_ex["n_tw"], p_test_ret_oth, test_ex["n_oth"],
            p_test_ov6_sub, test_ov6_sub["n2"], p_test_cal,
            best_tw_eb["alpha"], best_tw_eb["eta"], best_simp_sub["M2"], best_simp_sub["alpha2"], mode="bounded"
        ), False),
        ("6a_knn_lm_fixed", blend_knn_fixed(p_knn_te_fixed, p_test_cal, best_knn_fixed["lam"]), False),
        ("6b_knn_lm_adaptive", blend_knn_adaptive(p_knn_te_adap, Z_te_adap, p_test_cal, best_knn_adap["alpha_knn"]), False),
        ("6c_tier1_plus_knn", blend_tier1_plus_knn(
            p_test_ret_tw, test_ex["n_tw"], p_test_ret_oth, test_ex["n_oth"],
            p_knn_te_noex, Z_te_noex, p_test_cal,
            best_tw_eb["alpha"], best_tw_eb["eta"], best_knn_tier1["M_knn"], best_knn_tier1["alpha_knn"]
        ), False),
        ("6d_all3_t1_subsimp_knn", blend_all_three(
            p_test_ret_tw, test_ex["n_tw"], p_test_ret_oth, test_ex["n_oth"],
            p_test_ov6_sub, test_ov6_sub["n2"], p_knn_te_noex, Z_te_noex, p_test_cal,
            best_tw_eb["alpha"], best_tw_eb["eta"],
            best_all3["M2"], best_simp_sub["alpha2"], best_all3["M_knn"], best_knn_tier1["alpha_knn"]
        ), False),
    ]

    # Also add Orderless Variable-k & EASE^R standalone on LOO for context
    p_test_ord_loo = masked_softmax_np(infer_logits(net_ord, test_seqs), test_legal, T=T_ord_loo)
    p_test_ease_loo = masked_softmax_np(ease_logits(B_ease_test, test_Q, test_tw), test_legal, T=T_ease_val)
    loo_methods.append(("ref_orderless_vark_only", p_test_ord_loo, False))
    loo_methods.append(("ref_ease_r_only", p_test_ease_loo, False))

    loo_results = {}
    print("\n    --- TEST LOO (80,000 rows) SUMMARY ---")
    print(f"    {'Method':28s} | {'Top1':>6s} {'Top3':>6s} {'Top5':>6s} {'NLL':>6s} {'ECE':>6s} | {'MatT1':>6s} {'MatT5':>6s} | {'UnmT1':>6s} {'UnmT5':>6s}")
    print("    " + "-" * 105)
    for name, probs, pos_only in loo_methods:
        res = eval_loo_full(probs, test_y, test_legal, test_ex["n_all"], test_tw, test_ov6_naive["n2"], positive_only=pos_only)
        loo_results[name] = res
        o, ma, un = res["overall"], res["matched"], res["unmatched"]
        nll_str = f"{o['nll']:6.4f}" if o["nll_exact"] is not None else f"*{o['nll_eps1e6']:5.2f}"
        print(f"    {name:28s} | {o['top1']*100:5.2f}% {o['top3']*100:5.2f}% {o['top5']*100:5.2f}% {nll_str} {o['ece']:6.4f} | "
              f"{ma['top1']*100:5.2f}% {ma['top5']*100:5.2f}% | {un['top1']*100:5.2f}% {un['top5']*100:5.2f}%")

    results["test_loo"] = loo_results

    # Free LOO kNN caches before multi-k
    knn_test_cache.clear()
    torch.cuda.empty_cache()

    # ---- Step 5: Multi-Card Partial Deck Evaluation (k = 1..7 hidden, rng=9999) ----
    print("\n[5] Evaluating Multi-Card Partial Deck (k=1..7 hidden, 10k test decks each)...")

    # Fit per-k full-deck kNN hyperparameters on val_multik (k=1..7)
    fd_knn_val = GPUFullDeckKNN(tr_sub, net_loo)
    best_fd_knn = {"mean_recall": -1.0, "K": 64, "T_knn": 0.1, "alpha_knn": 3.0}
    # Quick val sweep on k in {1, 3, 5}
    for K_fd in [64, 128]:
        for T_fd in [0.05, 0.1, 0.2]:
            for M_fd in [1.0, 3.0]:
                recs = []
                for k in [1, 3, 5]:
                    q = val_multik[k]
                    p_n = masked_softmax_np(infer_logits(net_loo, q["seqs"]), q["legal"], T=T_loo)
                    Hq = extract_hidden_states(net_loo, q["seqs"], repr_type="emb_sum")
                    pk, zk = fd_knn_val.query(Hq, q["legal"], K=K_fd, T_knn=T_fd)
                    p = blend_knn_adaptive(pk, zk, p_n, alpha_knn=3.0, M_knn=M_fd)
                    recs.append(eval_recall_at_k(p, q["hidden"], q["legal"], k))
                mr = float(np.mean(recs))
                if mr > best_fd_knn["mean_recall"]:
                    best_fd_knn = {"mean_recall": mr, "K": K_fd, "T_knn": T_fd, "M_knn": M_fd, "alpha_knn": 3.0}
    del fd_knn_val
    fd_knn_test = GPUFullDeckKNN(train_decks, net_loo)
    fd_knn_ord_test = GPUFullDeckKNN(train_decks, net_ord)

    multik_methods = [
        "1_neural_loo_ce",
        "2_exact_ret_only",
        "3_hard_fallback",
        "4a_eb_cards",
        "4b_eb_tower",
        "5a_simplicial_naive",
        "5b_simplicial_sub",
        "6a_knn_fulldeck",
        "6b_tier1_plus_knn",
        "6c_all3_combined",
        "ref_ease_r_only",
        "ref_orderless_vark_only",
        "ref_orderless_plus_eb_tower",
        "ref_orderless_plus_subsimp",
    ]
    multik_results = {m_name: {} for m_name in multik_methods}
    multik_coverage = {}

    for k in range(1, 8):
        m = 8 - k
        q = test_multik[k]
        p_n_loo = masked_softmax_np(infer_logits(net_loo, q["seqs"]), q["legal"], T=T_loo)
        p_n_ord = masked_softmax_np(infer_logits(net_ord, q["seqs"]), q["legal"], T=T_ord_by_k[k])
        p_ease = masked_softmax_np(ease_logits(B_ease_test, q["Q"], q["towers"]), q["legal"], T=T_ease_val)

        ex_k = ret_test.query_exact(q["Q"], q["towers"], q["legal"], m=m)
        p_r_all = normalize_counts(ex_k["cnt_all"])
        p_r_tw = normalize_counts(ex_k["cnt_tw"])
        p_r_oth = normalize_counts(ex_k["cnt_oth"])

        ov_naive_k = ret_test.query_simplicial(q["Q"], q["towers"], q["legal"], m=m, beta=0.0, gamma=0.0, eta_tw=best_tw_eb["eta"])
        p_ov_naive_k = normalize_counts(ov_naive_k["cnt2"])

        ov_sub_k = ret_test.query_simplicial(
            q["Q"], q["towers"], q["legal"], m=m, sim_mat=SIM_CE,
            beta=best_simp_sub["beta"], gamma=best_simp_sub["gamma"],
            eta_tw=best_tw_eb["eta"], evo_exact_sim=True,
        )
        p_ov_sub_k = normalize_counts(ov_sub_k["cnt2"])

        Hq_k = extract_hidden_states(net_loo, q["seqs"], repr_type="emb_sum")
        p_knn_k, Z_knn_k = fd_knn_test.query(Hq_k, q["legal"], K=best_fd_knn["K"], T_knn=best_fd_knn["T_knn"])

        multik_coverage[f"k={k}"] = {
            "m_revealed": m,
            "exact_coverage": float((ex_k["n_all"] > 0).mean()),
            "exact_tower_coverage": float((ex_k["n_tw"] > 0).mean()),
            "median_exact_matches": float(np.median(ex_k["n_all"])),
            "simplicial_coverage": float((ov_naive_k["n2"] > 0).mean()),
        }

        preds_k = {
            "1_neural_loo_ce": (p_n_loo, False),
            "2_exact_ret_only": (p_r_all, True),
            "3_hard_fallback": (blend_hard_fallback(p_r_all, ex_k["n_all"], p_n_loo, tie_break=False), True),
            "4a_eb_cards": (blend_eb(p_r_all, ex_k["n_all"], p_n_loo, best_eb["alpha"]), False),
            "4b_eb_tower": (blend_tower_eb(p_r_tw, ex_k["n_tw"], p_r_oth, ex_k["n_oth"], p_n_loo, best_tw_eb["alpha"], best_tw_eb["eta"]), False),
            "5a_simplicial_naive": (blend_simplicial(
                p_r_tw, ex_k["n_tw"], p_r_oth, ex_k["n_oth"],
                p_ov_naive_k, ov_naive_k["n2"], p_n_loo,
                best_tw_eb["alpha"], best_tw_eb["eta"], best_simp_naive["M2"], best_simp_naive["alpha2"], mode=best_simp_naive["mode"]
            ), False),
            "5b_simplicial_sub": (blend_simplicial(
                p_r_tw, ex_k["n_tw"], p_r_oth, ex_k["n_oth"],
                p_ov_sub_k, ov_sub_k["n2"], p_n_loo,
                best_tw_eb["alpha"], best_tw_eb["eta"], best_simp_sub["M2"], best_simp_sub["alpha2"], mode="bounded"
            ), False),
            "6a_knn_fulldeck": (blend_knn_adaptive(p_knn_k, Z_knn_k, p_n_loo, best_fd_knn["alpha_knn"], M_knn=best_fd_knn["M_knn"]), False),
            "6b_tier1_plus_knn": (blend_tier1_plus_knn(
                p_r_tw, ex_k["n_tw"], p_r_oth, ex_k["n_oth"],
                p_knn_k, Z_knn_k, p_n_loo,
                best_tw_eb["alpha"], best_tw_eb["eta"], best_fd_knn["M_knn"], best_fd_knn["alpha_knn"]
            ), False),
            "6c_all3_combined": (blend_all_three(
                p_r_tw, ex_k["n_tw"], p_r_oth, ex_k["n_oth"],
                p_ov_sub_k, ov_sub_k["n2"], p_knn_k, Z_knn_k, p_n_loo,
                best_tw_eb["alpha"], best_tw_eb["eta"],
                best_all3["M2"], best_simp_sub["alpha2"], best_fd_knn["M_knn"], best_fd_knn["alpha_knn"]
            ), False),
            "ref_ease_r_only": (p_ease, False),
            "ref_orderless_vark_only": (p_n_ord, False),
            "ref_orderless_plus_eb_tower": (blend_tower_eb(p_r_tw, ex_k["n_tw"], p_r_oth, ex_k["n_oth"], p_n_ord, best_tw_eb["alpha"], best_tw_eb["eta"]), False),
            "ref_orderless_plus_subsimp": (blend_simplicial(
                p_r_tw, ex_k["n_tw"], p_r_oth, ex_k["n_oth"],
                p_ov_sub_k, ov_sub_k["n2"], p_n_ord,
                best_tw_eb["alpha"], best_tw_eb["eta"], best_simp_sub["M2"], best_simp_sub["alpha2"], mode="bounded"
            ), False),
        }

        for m_name, (probs, pos_only) in preds_k.items():
            multik_results[m_name][f"k={k}"] = eval_recall_at_k(probs, q["hidden"], q["legal"], k, positive_only=pos_only)

    print("\n    --- TEST MULTI-K RECALL@K (k=1..7 hidden) ---")
    header = f"    {'Method':28s} | " + " ".join(f"k={k:>1d}  " for k in range(1, 8)) + "|  Mean"
    print(header)
    print("    " + "-" * len(header))
    for m_name in multik_methods:
        vals = [multik_results[m_name][f"k={k}"] for k in range(1, 8)]
        mean_v = float(np.mean(vals))
        multik_results[m_name]["mean_recall"] = mean_v
        row_s = " ".join(f"{v*100:5.2f}" for v in vals)
        print(f"    {m_name:28s} | {row_s} | {mean_v*100:5.2f}%")

    results["test_multik"] = multik_results
    results["test_multik_coverage"] = multik_coverage
    results["val_tuning"]["best_fulldeck_knn"] = best_fd_knn

    del fd_knn_test, fd_knn_ord_test
    torch.cuda.empty_cache()

    # ---- Step 6: Bonus Scaling Check (40k -> 80k -> 120k -> 160k -> 190k datastore, ZERO neural retraining) ----
    print("\n[6] Bonus Scaling Check: Growing Retrieval Datastore 40k -> 190k (strictly excluding test_decks, fixed 36k neural net)...")
    test_ids = {d["id"] for d in test_decks}
    train_ids = {d["id"] for d in train_decks}
    extra_pool = [d for d in all_decks if d["id"] not in test_ids and d["id"] not in train_ids]
    rng_sc = random.Random(42)
    rng_sc.shuffle(extra_pool)

    # Assert ZERO test deck leakage
    assert len(test_ids & {d["id"] for d in extra_pool}) == 0
    assert len(test_ids & train_ids) == 0

    scaling_sizes = [40000, 80000, 120000, 160000, len(train_decks) + len(extra_pool)]
    scaling_results = {}

    for sz in scaling_sizes:
        t0 = time.time()
        pool = train_decks + extra_pool[:sz - len(train_decks)]
        assert len(pool) == sz
        ret_sc = FastGPURetriever(pool)
        ex_sc = ret_sc.query_exact(test_Q, test_tw, test_legal, m=7)
        ov_sc = ret_sc.query_simplicial(
            test_Q, test_tw, test_legal, m=7, sim_mat=SIM_CE,
            beta=best_simp_sub["beta"], gamma=best_simp_sub["gamma"],
            eta_tw=best_tw_eb["eta"], evo_exact_sim=True,
        )
        p_tw_sc = normalize_counts(ex_sc["cnt_tw"])
        p_oth_sc = normalize_counts(ex_sc["cnt_oth"])
        p_all_sc = normalize_counts(ex_sc["cnt_all"])
        p_ov_sc = normalize_counts(ov_sc["cnt2"])

        # Evaluate Hard Fallback, EB-Tower, Sub-Simplicial, and kNN-LM at this scale!
        m_hard = eval_loo_slice(blend_hard_fallback(p_all_sc, ex_sc["n_all"], p_test_cal, False), test_y, test_legal, positive_only=True)
        m_eb_cards = eval_loo_slice(blend_eb(p_all_sc, ex_sc["n_all"], p_test_cal, best_eb["alpha"]), test_y, test_legal)
        m_eb_tw = eval_loo_slice(blend_tower_eb(p_tw_sc, ex_sc["n_tw"], p_oth_sc, ex_sc["n_oth"], p_test_cal, best_tw_eb["alpha"], best_tw_eb["eta"]), test_y, test_legal)
        m_simp = eval_loo_slice(blend_simplicial(
            p_tw_sc, ex_sc["n_tw"], p_oth_sc, ex_sc["n_oth"],
            p_ov_sc, ov_sc["n2"], p_test_cal,
            best_tw_eb["alpha"], best_tw_eb["eta"], best_simp_sub["M2"], best_simp_sub["alpha2"], mode="bounded"
        ), test_y, test_legal)

        # Also check kNN-LM + All-3 at 40k and 160k (and 190k!)
        ds_sc = GPUDatastoreKNNLM(pool, net_loo, repr_type=best_knn_tier1["repr"])
        H_te_sc = extract_hidden_states(net_loo, test_seqs, repr_type=best_knn_tier1["repr"])
        ts_sc, ti_sc = ds_sc.query_topk(H_te_sc, K=best_knn_tier1["K"])
        p_knn_sc_noex, Z_knn_sc_noex = ds_sc.aggregate(ts_sc, ti_sc, test_legal, K=best_knn_tier1["K"], T_knn=best_knn_tier1["T_knn"], exclude_exact=True)
        m_t1_knn = eval_loo_slice(blend_tier1_plus_knn(
            p_tw_sc, ex_sc["n_tw"], p_oth_sc, ex_sc["n_oth"],
            p_knn_sc_noex, Z_knn_sc_noex, p_test_cal,
            best_tw_eb["alpha"], best_tw_eb["eta"], best_knn_tier1["M_knn"], best_knn_tier1["alpha_knn"]
        ), test_y, test_legal)
        m_all3_sc = eval_loo_slice(blend_all_three(
            p_tw_sc, ex_sc["n_tw"], p_oth_sc, ex_sc["n_oth"],
            p_ov_sc, ov_sc["n2"], p_knn_sc_noex, Z_knn_sc_noex, p_test_cal,
            best_tw_eb["alpha"], best_tw_eb["eta"],
            best_all3["M2"], best_simp_sub["alpha2"], best_all3["M_knn"], best_knn_tier1["alpha_knn"]
        ), test_y, test_legal)
        del ds_sc, ret_sc
        torch.cuda.empty_cache()

        ex_cov = float((ex_sc["n_all"] > 0).mean())
        ov_cov = float((ov_sc["n2"] > 0).mean())
        any_cov = float(((ex_sc["n_all"] > 0) | (ov_sc["n2"] > 0)).mean())

        scaling_results[str(sz)] = {
            "n_decks": sz,
            "exact_coverage": ex_cov,
            "ov6_coverage": ov_cov,
            "exact_or_ov6_coverage": any_cov,
            "hard_fallback": m_hard,
            "eb_cards": m_eb_cards,
            "eb_tower": m_eb_tw,
            "simplicial_sub": m_simp,
            "tier1_plus_knn": m_t1_knn,
            "all3_combined": m_all3_sc,
            "elapsed_s": round(time.time() - t0, 2),
        }
        print(f"    N={sz:6d} | ExCov={ex_cov*100:5.2f}% Ex|Ov6={any_cov*100:5.2f}% | "
              f"Hard={m_hard['top1']*100:5.2f}%/{m_hard['top5']*100:5.2f}% | "
              f"EB-Tw={m_eb_tw['top1']*100:5.2f}%/{m_eb_tw['top5']*100:5.2f}% (NLL {m_eb_tw['nll']:.4f}) | "
              f"SubSimp={m_simp['top1']*100:5.2f}%/{m_simp['top5']*100:5.2f}% (NLL {m_simp['nll']:.4f}) | "
              f"All3={m_all3_sc['top1']*100:5.2f}%/{m_all3_sc['top5']*100:5.2f}% (NLL {m_all3_sc['nll']:.4f}) [{time.time()-t0:.1f}s]")

    results["scaling_check"] = scaling_results
    results["total_runtime_s"] = round(time.time() - t_start, 2)

    out_json = OUT_DIR / "results.json"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved all results to {out_json} (total runtime: {results['total_runtime_s']}s)")


if __name__ == "__main__":
    main()

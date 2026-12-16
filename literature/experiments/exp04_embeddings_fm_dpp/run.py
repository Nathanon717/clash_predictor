"""
Experiment 04: Compositional Evo/Attribute Embeddings, Factorization Machine (k=2)
Pairwise Pooling, Separate Tower Conditioning, Embedding Objective Probe
(LOO-CE vs SGNS/Item2Vec vs Mult-VAE), and Substitute-Repulsion / Low-Rank DPP
Reranking for Multi-Card Completion.

Canonical Shared Benchmark Protocol:
  - Dataset: 200k_evo.json.gz -> clean -> random.Random(42).sample(decks, 50000)
  - Split:   deck_split(sample_50k, test_frac=0.2, seed=42) -> 40k train / 10k test
  - Val:     deck_split(train_decks, test_frac=0.1, seed=42) -> 36k tr / 4k va
  - Eval:    Always mask seen cards, base/Evo conflicts, and tower troop tokens.
             1) LOO (k=1, 80k rows): Top-1/3/5, NLL, ECE (10-bin),
                Matched vs Unmatched/Singleton, Evo-target vs Base-target.
             2) Multi-card (k=1..7, rng=np.random.default_rng(9999), 1 perm/deck/k):
                Recall@K for k=1..7 and Mean Recall@K.
"""

import json
import math
import os
import random
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

# Import clash_predictor from the literature worktree
WORKTREE_ROOT = Path(r"C:\stuff\dev\clash_predictor\.worktrees\literature")
sys.path.insert(0, str(WORKTREE_ROOT))

from clash_predictor.data.dataset import load_dataset, clean, deck_split
from clash_predictor.vocab import (
    full_vocab,
    all_playing_cards,
    evolvable_cards,
    all_tower_troops,
    token_to_idx,
    idx_to_token,
    vocab_size,
    vocab_hash,
    strip_evo,
)

DATASET_PATH = r"C:\stuff\dev\clash_predictor\data\datasets\200k_evo.json.gz"
SNAPSHOT_PATH = (
    r"C:\stuff\dev\clash_predictor\data\raw\catalogue\snapshots"
    r"\9785a397157ce52e040c7996c7d610fce20ac0bc727170ba5b832559ccdc1abc.json"
)
OUT_DIR = WORKTREE_ROOT / "literature" / "experiments" / "exp04_embeddings_fm_dpp"
OUT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# --------------------------------------------------------------------------- #
# Vocabulary metadata, conflict masks, and static card attributes
# --------------------------------------------------------------------------- #

TOWER_INDICES = sorted(token_to_idx[t] for t in all_tower_troops)
TOWER_SET = set(TOWER_INDICES)
PLAYING_INDICES = [i for i in range(vocab_size) if i not in TOWER_SET]

# Base <-> Evo mappings
EVO_PAIRS = []  # list of (base_idx, evo_idx, base_name)
IS_EVO_TOKEN = np.zeros(vocab_size, dtype=bool)
BASE_OF_TOKEN = np.arange(vocab_size, dtype=np.int64)
EVO_SLOT_OF_TOKEN = np.full(vocab_size, -1, dtype=np.int64)  # 0..len(EVO_PAIRS)-1 or -1

for idx, tok in enumerate(full_vocab):
    if tok.startswith("Evo "):
        base_name = strip_evo(tok)
        b_idx = token_to_idx[base_name]
        slot = len(EVO_PAIRS)
        EVO_PAIRS.append((b_idx, idx, base_name))
        IS_EVO_TOKEN[idx] = True
        BASE_OF_TOKEN[idx] = b_idx
        EVO_SLOT_OF_TOKEN[idx] = slot

N_EVO_SLOTS = len(EVO_PAIRS)

# Conflict mask matrix: CONFLICT_MASK[i, j] = True iff having token i forbids token j
CONFLICT_MASK = np.zeros((vocab_size, vocab_size), dtype=bool)
for i in range(vocab_size):
    CONFLICT_MASK[i, i] = True
for b_idx, e_idx, _ in EVO_PAIRS:
    CONFLICT_MASK[b_idx, e_idx] = True
    CONFLICT_MASK[e_idx, b_idx] = True

# Precompute tower mask vector
TOWER_MASK_VEC = np.zeros(vocab_size, dtype=bool)
TOWER_MASK_VEC[TOWER_INDICES] = True


def build_card_attribute_matrix():
    """
    Build static attribute matrix (vocab_size, F) from Clash Royale catalogue snapshot:
      - elixir_norm (1): (cost - 3.5) / 2.0 (0 for variable/tower)
      - elixir_onehot (10): 1..9 + variable(Mirror)
      - rarity_onehot (5): common, rare, epic, legendary, champion
      - type_onehot (4): troop (26), building (27), spell (28), tower (159)
      - is_evo (1): 1.0 for Evo tokens, 0.0 otherwise
    Total: 21 features.
    """
    snap = json.loads(Path(SNAPSHOT_PATH).read_text(encoding="utf-8"))
    by_name = {}
    for entry in snap["entries"]["cards"].values():
        by_name[entry["name"]] = entry
    for entry in snap["entries"]["towers"].values():
        by_name[entry["name"]] = entry

    rarities = ["common", "rare", "epic", "legendary", "champion"]
    rar_to_i = {r: i for i, r in enumerate(rarities)}

    feats = np.zeros((vocab_size, 21), dtype=np.float32)
    for idx, tok in enumerate(full_vocab):
        is_evo = tok.startswith("Evo ")
        base = strip_evo(tok)
        info = by_name[base]
        cid = str(info["id"])

        # Elixir
        if "elixirCost" in info:
            cost = int(info["elixirCost"])
            feats[idx, 0] = (cost - 3.5) / 2.0
            if 1 <= cost <= 9:
                feats[idx, 1 + (cost - 1)] = 1.0
        else:
            if not cid.startswith("159"):
                feats[idx, 10] = 1.0  # variable (Mirror)

        # Rarity
        r = info.get("rarity")
        if r in rar_to_i:
            feats[idx, 11 + rar_to_i[r]] = 1.0

        # Type from card ID prefix
        if cid.startswith("26"):
            feats[idx, 16] = 1.0  # troop
        elif cid.startswith("27"):
            feats[idx, 17] = 1.0  # building
        elif cid.startswith("28"):
            feats[idx, 18] = 1.0  # spell
        elif cid.startswith("159"):
            feats[idx, 19] = 1.0  # tower

        # Is evo
        feats[idx, 20] = 1.0 if is_evo else 0.0

    return feats


CARD_ATTRS = build_card_attribute_matrix()


# --------------------------------------------------------------------------- #
# Data preparation (canonical split + pre-encoded tensors)
# --------------------------------------------------------------------------- #

def load_canonical_split():
    decks = clean(load_dataset(DATASET_PATH))
    rng = random.Random(42)
    sample_50k = rng.sample(decks, 50000)
    train_decks, test_decks = deck_split(sample_50k, test_frac=0.2, seed=42)
    tr_decks, va_decks = deck_split(train_decks, test_frac=0.1, seed=42)
    return train_decks, tr_decks, va_decks, test_decks


def decks_to_arrays(decks):
    """Return cards (N, 8) int64 and towers (N,) int64."""
    n = len(decks)
    cards = np.empty((n, 8), dtype=np.int64)
    towers = np.empty(n, dtype=np.int64)
    for i, d in enumerate(decks):
        cards[i] = [token_to_idx[c] for c in d["cards"]]
        towers[i] = token_to_idx[d["tower_troop"]]
    return cards, towers


def make_loo_arrays(cards, towers):
    """
    Expand (N, 8) decks into (8*N, 7) seen_cards, (8*N,) tower_ids, (8*N,) targets.
    """
    n = len(cards)
    seen = np.empty((n * 8, 7), dtype=np.int64)
    twr = np.repeat(towers, 8)
    tgt = np.empty(n * 8, dtype=np.int64)
    for i in range(8):
        cols = [j for j in range(8) if j != i]
        seen[i::8] = cards[:, cols]
        tgt[i::8] = cards[:, i]
    return seen, twr, tgt


def build_matched_flags(train_decks, test_cards):
    """
    Return boolean array (8*len(test_cards),) indicating whether each test LOO
    7-card context exists as a 7-subset of any deck in train_decks (40k).
    """
    ctx7 = set()
    for d in train_decks:
        c = [token_to_idx[x] for x in d["cards"]]
        for i in range(8):
            ctx7.add(frozenset(c[:i] + c[i + 1 :]))
    flags = np.zeros(len(test_cards) * 8, dtype=bool)
    for r, row in enumerate(test_cards):
        lst = row.tolist()
        for i in range(8):
            if frozenset(lst[:i] + lst[i + 1 :]) in ctx7:
                flags[r * 8 + i] = True
    return flags


def build_multicard_eval_cases(cards, towers, seed=9999):
    """
    Canonical multi-card evaluation cases:
    rng = np.random.default_rng(9999), 1 random permutation per deck per k in 1..7.
    Returns dict k -> (revealed_cards (N, 8-k), towers (N,), hidden_cards (N, k)).
    """
    rng = np.random.default_rng(seed)
    n = len(cards)
    cases = {}
    for k in range(1, 8):
        rev = np.empty((n, 8 - k), dtype=np.int64)
        hid = np.empty((n, k), dtype=np.int64)
        for i in range(n):
            perm = rng.permutation(8)
            hid[i] = cards[i, perm[:k]]
            rev[i] = cards[i, perm[k:]]
        cases[k] = (rev, towers, hid)
    return cases


def compute_invalid_mask(seen_cards):
    """
    seen_cards: (N, L) int64 of playing card token indices (may contain padding = vocab_size).
    Returns bool mask (N, vocab_size) where True = invalid candidate.
    Masks: seen cards, their base/Evo conflicts, and all tower troops.
    """
    n = seen_cards.shape[0]
    mask = np.broadcast_to(TOWER_MASK_VEC, (n, vocab_size)).copy()
    for col in range(seen_cards.shape[1]):
        idx = seen_cards[:, col]
        valid = idx < vocab_size
        if valid.all():
            mask |= CONFLICT_MASK[idx]
        else:
            mask[valid] |= CONFLICT_MASK[idx[valid]]
    return mask


# --------------------------------------------------------------------------- #
# Canonical Evaluation Functions
# --------------------------------------------------------------------------- #

def masked_softmax_from_logits(logits, invalid_mask):
    """logits: (N, V) float32, invalid_mask: (N, V) bool -> probs (N, V) float32."""
    x = logits.astype(np.float64).copy()
    x[invalid_mask] = -1e18
    x -= x.max(axis=1, keepdims=True)
    e = np.exp(x)
    e[invalid_mask] = 0.0
    s = e.sum(axis=1, keepdims=True)
    probs = np.divide(e, s, out=np.zeros_like(e), where=s > 0)
    return probs.astype(np.float32)


def compute_ece(probs, y, bins=10):
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    correct = (pred == y).astype(np.float64)
    edges = np.linspace(0.0, 1.0, bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf >= lo) & (conf < hi if hi < 1.0 else conf <= hi)
        if m.any():
            ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(ece)


def eval_loo_from_logits(logits, seen_cards, targets, matched_flags):
    """Compute all canonical LOO (k=1) metrics from raw logits (80000, V)."""
    invalid = compute_invalid_mask(seen_cards)
    probs = masked_softmax_from_logits(logits, invalid)

    # Verify no target is masked
    assert not invalid[np.arange(len(targets)), targets].any(), "Target was masked!"

    # Ranks / Top-K
    top5 = np.argpartition(-probs, 5, axis=1)[:, :5]
    # Sort the top 5 accurately
    top5_scores = np.take_along_axis(probs, top5, axis=1)
    order = np.argsort(-top5_scores, axis=1)
    top5_sorted = np.take_along_axis(top5, order, axis=1)

    pred1 = top5_sorted[:, 0]
    hit1 = pred1 == targets
    hit3 = (top5_sorted[:, :3] == targets[:, None]).any(axis=1)
    hit5 = (top5_sorted == targets[:, None]).any(axis=1)

    p_true = np.clip(probs[np.arange(len(targets)), targets], 1e-12, 1.0)
    nll_vec = -np.log(p_true)

    ece = compute_ece(probs, targets, bins=10)

    # Stratification: Matched vs Unmatched
    m_mask = matched_flags
    u_mask = ~matched_flags

    # Stratification: Evo vs Base target
    evo_mask = IS_EVO_TOKEN[targets]
    base_mask = ~evo_mask

    # Diagnostic: Base <-> Evo confusion (predicted same base card with wrong evo state!)
    same_base_wrong_evo = (BASE_OF_TOKEN[pred1] == BASE_OF_TOKEN[targets]) & (pred1 != targets)
    evo_to_base_err = float(same_base_wrong_evo[evo_mask].mean())
    # For base targets that HAVE an evo variant:
    has_evo_base_indices = {b for b, _, _ in EVO_PAIRS}
    evolvable_base_mask = np.array([t in has_evo_base_indices for t in targets], dtype=bool)
    base_to_evo_err = float(same_base_wrong_evo[evolvable_base_mask].mean())

    return {
        "top1": float(hit1.mean()),
        "top3": float(hit3.mean()),
        "top5": float(hit5.mean()),
        "nll": float(nll_vec.mean()),
        "ece": float(ece),
        "matched_top1": float(hit1[m_mask].mean()),
        "matched_top5": float(hit5[m_mask].mean()),
        "matched_nll": float(nll_vec[m_mask].mean()),
        "unmatched_top1": float(hit1[u_mask].mean()),
        "unmatched_top5": float(hit5[u_mask].mean()),
        "unmatched_nll": float(nll_vec[u_mask].mean()),
        "evo_top1": float(hit1[evo_mask].mean()),
        "evo_top5": float(hit5[evo_mask].mean()),
        "evo_nll": float(nll_vec[evo_mask].mean()),
        "base_top1": float(hit1[base_mask].mean()),
        "base_top5": float(hit5[base_mask].mean()),
        "base_nll": float(nll_vec[base_mask].mean()),
        "evo_to_base_confusion": evo_to_base_err,
        "base_to_evo_confusion": base_to_evo_err,
    }


def eval_recall_at_k_from_scores(score_fn, eval_cases):
    """
    score_fn(rev_cards, towers) -> scores (N, V) float32 (higher is better).
    Masks invalid candidates, takes top-k, computes Recall@K for k=1..7 and Mean.
    """
    recalls = {}
    for k in range(1, 8):
        rev, twr, hid = eval_cases[k]
        scores = score_fn(rev, twr).astype(np.float32).copy()
        invalid = compute_invalid_mask(rev)
        scores[invalid] = -1e9
        topk = np.argpartition(-scores, k, axis=1)[:, :k]
        # Compute fraction of hidden cards in topk
        hits = (topk[:, :, None] == hid[:, None, :]).any(axis=1).sum(axis=1)
        recalls[f"k{k}"] = float((hits / k).mean())
    recalls["mean"] = float(np.mean([recalls[f"k{k}"] for k in range(1, 8)]))
    return recalls


# --------------------------------------------------------------------------- #
# Embedding Geometry Diagnostics
# --------------------------------------------------------------------------- #

def analyze_embeddings(W, active_evo_pairs):
    """
    W: (vocab_size, d) numpy array.
    Computes mean cosine similarity across all active (X, Evo X) pairs,
    plus classic Exp #6 pairs.
    """
    norms = np.linalg.norm(W, axis=1, keepdims=True)
    Wn = np.divide(W, norms, out=np.zeros_like(W), where=norms > 1e-12)

    def cos_pair(a, b):
        return float(np.dot(Wn[token_to_idx[a]], Wn[token_to_idx[b]]))

    evo_sims = {}
    for b_idx, e_idx, name in active_evo_pairs:
        evo_sims[name] = float(np.dot(Wn[b_idx], Wn[e_idx]))

    classic_pairs = {
        "Fireball / Rocket": cos_pair("Fireball", "Rocket"),
        "Zap / The Log": cos_pair("Zap", "The Log"),
        "Knight / Valkyrie": cos_pair("Knight", "Valkyrie"),
        "Hog Rider / Battle Ram": cos_pair("Hog Rider", "Battle Ram"),
        "Zap / Fireball": cos_pair("Zap", "Fireball"),
        "Hog Rider / Mega Knight": cos_pair("Hog Rider", "Mega Knight"),
        "Knight / Evo Knight": cos_pair("Knight", "Evo Knight"),
        "Valkyrie / Evo Valkyrie": cos_pair("Valkyrie", "Evo Valkyrie"),
        "Skeletons / Evo Skeletons": cos_pair("Skeletons", "Evo Skeletons"),
        "Cannon / Evo Cannon": cos_pair("Cannon", "Evo Cannon"),
        "Mega Knight / Evo Mega Knight": cos_pair("Mega Knight", "Evo Mega Knight"),
    }

    vals = list(evo_sims.values())
    return {
        "mean_evo_base_cos": float(np.mean(vals)),
        "median_evo_base_cos": float(np.median(vals)),
        "min_evo_base_cos": float(np.min(vals)),
        "max_evo_base_cos": float(np.max(vals)),
        "std_evo_base_cos": float(np.std(vals)),
        "n_active_evo_pairs": len(vals),
        "classic_pairs": classic_pairs,
    }


# --------------------------------------------------------------------------- #
# Models for Tasks 1, 2, 3
# --------------------------------------------------------------------------- #

class CompositionalEmbeddingTable(nn.Module):
    """
    Parameterizes:
      e(base X) = e_base(X) [+ attr_proj(attr_X)]
      e(Evo X)  = e_base(X) + e_evo_global + delta_X [+ attr_proj(attr_EvoX)]
      e(tower)  = e_base(tower) [+ attr_proj(attr_tower)]
    Returns full differentiable table of shape (vocab_size, embed_dim).
    """

    def __init__(self, embed_dim, use_attrs=False, init_std=1.0):
        super().__init__()
        self.embed_dim = embed_dim
        self.use_attrs = use_attrs

        self.base_weight = nn.Parameter(torch.randn(vocab_size, embed_dim) * init_std)
        self.evo_global = nn.Parameter(torch.zeros(embed_dim))
        self.evo_delta = nn.Parameter(torch.zeros(N_EVO_SLOTS, embed_dim))

        # Buffers for vectorized construction
        self.register_buffer("base_of_token", torch.from_numpy(BASE_OF_TOKEN))
        self.register_buffer("is_evo_mask", torch.from_numpy(IS_EVO_TOKEN))
        evo_indices = [e_idx for _, e_idx, _ in EVO_PAIRS]
        self.register_buffer("evo_token_indices", torch.tensor(evo_indices, dtype=torch.long))

        if use_attrs:
            self.register_buffer("card_attrs", torch.from_numpy(CARD_ATTRS))
            self.attr_proj = nn.Linear(CARD_ATTRS.shape[1], embed_dim, bias=False)
            nn.init.normal_(self.attr_proj.weight, std=0.05)

    def full_table(self):
        # Gather base embeddings for every token (Evo X inherits base_weight[X])
        table = self.base_weight[self.base_of_token]  # (V, d)
        # Add global evo shift + per-card delta to Evo rows
        evo_shift = self.evo_global.unsqueeze(0) + self.evo_delta  # (N_evo, d)
        # Functional scatter-add so gradients flow cleanly
        delta_full = torch.zeros_like(table)
        delta_full[self.evo_token_indices] = evo_shift
        table = table + delta_full
        if self.use_attrs:
            table = table + self.attr_proj(self.card_attrs)
        return table

    def delta_l2_loss(self):
        return (self.evo_delta ** 2).sum(dim=1).mean()


class FlexibleCardNet(nn.Module):
    """
    Unified network covering:
      - Baseline TorchModel (compositional_in=False, compositional_out=False,
        use_fm=False, sep_tower=False)
      - Compositional Evo (Input / Input+Output / +Attrs)
      - Separate Tower Conditioning (sep_tower=True)
      - Factorization Machine k=2 Pairwise Pooling (use_fm=True, sep_tower=True)
      - Combined (Comp-Evo + FM + SepTower [+ Attrs])
    """

    def __init__(
        self,
        embed_dim=64,
        hidden=(256, 128),
        dropout=0.2,
        compositional_in=False,
        compositional_out=False,
        use_attrs=False,
        use_fm=False,
        sep_tower=False,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.compositional_in = compositional_in
        self.compositional_out = compositional_out
        self.use_attrs = use_attrs
        self.use_fm = use_fm
        self.sep_tower = sep_tower

        if compositional_in:
            self.in_table = CompositionalEmbeddingTable(embed_dim, use_attrs=use_attrs)
        else:
            self.embed = nn.Embedding(vocab_size + 1, embed_dim, padding_idx=vocab_size)
            if use_attrs:
                self.register_buffer("card_attrs", torch.from_numpy(CARD_ATTRS))
                self.attr_proj = nn.Linear(CARD_ATTRS.shape[1], embed_dim, bias=False)
                nn.init.normal_(self.attr_proj.weight, std=0.05)

        if sep_tower:
            # Separate tower embedding lookup (4 tower troops)
            self.tower_embed = nn.Embedding(len(TOWER_INDICES), embed_dim)
            # Map global vocab token idx -> 0..3
            t_map = np.zeros(vocab_size, dtype=np.int64)
            for local_i, global_i in enumerate(TOWER_INDICES):
                t_map[global_i] = local_i
            self.register_buffer("tower_local_map", torch.from_numpy(t_map))

        in_dim = embed_dim
        if use_fm:
            in_dim += embed_dim
        if sep_tower:
            in_dim += embed_dim

        layers = []
        d = in_dim
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ReLU(), nn.Dropout(dropout)]
            d = h
        self.trunk = nn.Sequential(*layers)

        if compositional_out:
            # Separate (untied!) compositional output projection matrix
            self.out_table = CompositionalEmbeddingTable(
                d, use_attrs=use_attrs, init_std=1.0 / math.sqrt(d)
            )
            self.out_bias = nn.Parameter(torch.zeros(vocab_size))
        else:
            self.head = nn.Linear(d, vocab_size)

    def get_input_table(self):
        if self.compositional_in:
            return self.in_table.full_table()
        w = self.embed.weight[:vocab_size]
        if self.use_attrs:
            w = w + self.attr_proj(self.card_attrs)
        return w

    def delta_l2_loss(self):
        loss = torch.tensor(0.0, device=DEVICE)
        if self.compositional_in:
            loss = loss + self.in_table.delta_l2_loss()
        if self.compositional_out:
            loss = loss + self.out_table.delta_l2_loss()
        return loss

    def forward(self, seen_cards, tower_ids):
        """
        seen_cards: (B, L) int64 (playing card indices, padded with vocab_size)
        tower_ids:  (B,) int64 (global vocab index of tower troop)
        """
        table = self.get_input_table()  # (V, d)
        pad_row = torch.zeros(1, self.embed_dim, device=table.device, dtype=table.dtype)
        table_pad = torch.cat([table, pad_row], dim=0)  # (V+1, d)

        mask = (seen_cards != vocab_size).unsqueeze(-1).to(table.dtype)
        card_emb = table_pad[seen_cards] * mask  # (B, L, d)

        if self.sep_tower:
            sum_pool = card_emb.sum(dim=1)  # playing cards ONLY
            t_local = self.tower_local_map[tower_ids]
            t_emb = self.tower_embed(t_local)
            parts = [sum_pool]
            if self.use_fm:
                fm_pool = 0.5 * (sum_pool.pow(2) - card_emb.pow(2).sum(dim=1))
                parts.append(fm_pool)
            parts.append(t_emb)
            feat = torch.cat(parts, dim=1)
        else:
            # Original TorchModel: sum playing cards + tower token together
            t_emb = table[tower_ids]
            sum_pool = card_emb.sum(dim=1) + t_emb
            if self.use_fm:
                fm_pool = 0.5 * (sum_pool.pow(2) - (card_emb.pow(2).sum(dim=1) + t_emb.pow(2)))
                feat = torch.cat([sum_pool, fm_pool], dim=1)
            else:
                feat = sum_pool

        h = self.trunk(feat)
        if self.compositional_out:
            w_out = self.out_table.full_table()  # (V, d_last)
            return F.linear(h, w_out, self.out_bias)
        return self.head(h)


def train_loo_model(
    net,
    tr_seen,
    tr_twr,
    tr_tgt,
    va_seen,
    va_twr,
    va_tgt,
    *,
    lr=1e-3,
    batch=1024,
    max_epochs=150,
    patience=12,
    delta_l2=0.0,
    seed=42,
    name="model",
):
    set_seed(seed)
    net = net.to(DEVICE)

    # Keep datasets GPU-resident (~16MB) to avoid CPU DataLoader per-item overhead
    tr_x = torch.from_numpy(tr_seen).to(DEVICE)
    tr_t = torch.from_numpy(tr_twr).to(DEVICE)
    tr_y = torch.from_numpy(tr_tgt).to(DEVICE)
    va_x = torch.from_numpy(va_seen).to(DEVICE)
    va_t = torch.from_numpy(va_twr).to(DEVICE)
    va_y = torch.from_numpy(va_tgt).to(DEVICE)
    n_tr = len(tr_y)
    n_va = len(va_y)

    opt = torch.optim.Adam(net.parameters(), lr=lr)
    crit = nn.CrossEntropyLoss()

    best_vl = float("inf")
    best_state = None
    no_imp = 0
    t0 = time.time()

    for ep in range(1, max_epochs + 1):
        net.train()
        perm = torch.randperm(n_tr, device=DEVICE)
        for start in range(0, n_tr, batch):
            idx = perm[start : start + batch]
            opt.zero_grad(set_to_none=True)
            logits = net(tr_x[idx], tr_t[idx])
            loss = crit(logits, tr_y[idx])
            if delta_l2 > 0.0:
                loss = loss + delta_l2 * net.delta_l2_loss()
            loss.backward()
            opt.step()

        net.eval()
        vl = 0.0
        with torch.no_grad():
            for start in range(0, n_va, 8192):
                end = min(start + 8192, n_va)
                out = net(va_x[start:end], va_t[start:end])
                vl += crit(out, va_y[start:end]).item() * (end - start)
        vl /= n_va

        if vl < best_vl - 1e-5:
            best_vl = vl
            no_imp = 0
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        else:
            no_imp += 1
            if no_imp >= patience:
                break

    net.load_state_dict(best_state)
    net.eval()
    elapsed = time.time() - t0
    print(f"  [{name}] epochs={ep:3d} best_val_ce={best_vl:.4f} time={elapsed:.1f}s")
    return net, {"epochs": ep, "best_val_ce": float(best_vl), "train_time_s": round(elapsed, 1)}


@torch.no_grad()
def predict_logits_net(net, seen_cards, tower_ids, batch=4096):
    net.eval()
    out = []
    n = len(seen_cards)
    for i in range(0, n, batch):
        xb = torch.from_numpy(seen_cards[i : i + batch]).to(DEVICE)
        tb = torch.from_numpy(tower_ids[i : i + batch]).to(DEVICE)
        out.append(net(xb, tb).cpu().numpy())
    return np.concatenate(out, axis=0)


# --------------------------------------------------------------------------- #
# Task 4a: Item2Vec / SGNS
# --------------------------------------------------------------------------- #

class SGNSModel(nn.Module):
    def __init__(self, embed_dim=64):
        super().__init__()
        self.w_in = nn.Embedding(vocab_size, embed_dim)
        self.w_out = nn.Embedding(vocab_size, embed_dim)
        nn.init.uniform_(self.w_in.weight, -0.5 / embed_dim, 0.5 / embed_dim)
        nn.init.zeros_(self.w_out.weight)

    def forward(self, center, pos_ctx, neg_ctx):
        # center: (B,), pos_ctx: (B,), neg_ctx: (B, K)
        u = self.w_in(center)           # (B, d)
        v_pos = self.w_out(pos_ctx)     # (B, d)
        v_neg = self.w_out(neg_ctx)     # (B, K, d)
        pos_score = (u * v_pos).sum(dim=1)                  # (B,)
        neg_score = torch.bmm(v_neg, u.unsqueeze(-1)).squeeze(-1)  # (B, K)
        loss = -F.logsigmoid(pos_score).mean() - F.logsigmoid(-neg_score).sum(dim=1).mean()
        return loss


def train_sgns(tr_cards, tr_towers, *, embed_dim=64, n_neg=5, epochs=30, batch=8192, lr=5e-3, seed=42):
    """
    Item2Vec / SGNS over all ordered pairs (i, j), i != j, within each deck
    (8 playing cards + 1 tower troop = 9 tokens -> 72 pairs per deck).
    """
    set_seed(seed)
    t0 = time.time()

    # Build (N, 9) deck bag array
    bags = np.concatenate([tr_cards, tr_towers[:, None]], axis=1)  # (N, 9)
    # Build all ordered pairs (i != j)
    centers, contexts = [], []
    for i in range(9):
        for j in range(9):
            if i != j:
                centers.append(bags[:, i])
                contexts.append(bags[:, j])
    centers = np.concatenate(centers)
    contexts = np.concatenate(contexts)

    # Unigram^0.75 negative sampling distribution
    counts = np.bincount(bags.ravel(), minlength=vocab_size).astype(np.float64)
    neg_dist = np.power(counts, 0.75)
    neg_dist /= neg_dist.sum()
    neg_probs = torch.from_numpy(neg_dist.astype(np.float32)).to(DEVICE)

    model = SGNSModel(embed_dim=embed_dim).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    c_t = torch.from_numpy(centers).to(DEVICE)
    x_t = torch.from_numpy(contexts).to(DEVICE)
    n_pairs = len(c_t)

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_pairs, device=DEVICE)
        tot_loss, nb = 0.0, 0
        for start in range(0, n_pairs, batch):
            idx = perm[start : start + batch]
            cb = c_t[idx]
            xb = x_t[idx]
            neg = torch.multinomial(neg_probs, len(cb) * n_neg, replacement=True).view(len(cb), n_neg)
            opt.zero_grad(set_to_none=True)
            loss = model(cb, xb, neg)
            loss.backward()
            opt.step()
            tot_loss += loss.item()
            nb += 1

    elapsed = time.time() - t0
    print(f"  [SGNS/Item2Vec] epochs={epochs} final_loss={tot_loss/nb:.4f} time={elapsed:.1f}s")
    model.eval()
    return model, {"epochs": epochs, "final_loss": float(tot_loss / nb), "train_time_s": round(elapsed, 1)}


# --------------------------------------------------------------------------- #
# Task 4b: Mult-VAE (Liang et al., WWW 2018)
# --------------------------------------------------------------------------- #

class MultVAE(nn.Module):
    """
    Liang et al. (WWW 2018) Variational Autoencoder for Collaborative Filtering
    with Multinomial Likelihood, L2-normalized input, input dropout masking,
    and KL annealing.
    Architecture: V -> hidden (256, Tanh) -> 2*latent (64) -> hidden (256, Tanh) -> V
    """

    def __init__(self, latent_dim=64, hidden_dim=256, drop_p=0.5):
        super().__init__()
        self.latent_dim = latent_dim
        self.drop_p = drop_p
        self.enc_fc1 = nn.Linear(vocab_size, hidden_dim)
        self.enc_mu = nn.Linear(hidden_dim, latent_dim)
        self.enc_logvar = nn.Linear(hidden_dim, latent_dim)
        self.dec_fc1 = nn.Linear(latent_dim, hidden_dim)
        self.dec_out = nn.Linear(hidden_dim, vocab_size)

    def encode(self, x_in):
        h = torch.tanh(self.enc_fc1(x_in))
        return self.enc_mu(h), self.enc_logvar(h)

    def decode(self, z):
        h = torch.tanh(self.dec_fc1(z))
        return self.dec_out(h)

    def forward(self, x_cards, x_tower, apply_dropout=True):
        """
        x_cards: (B, V) multi-hot of playing cards
        x_tower: (B, V) one-hot of tower troop (always kept visible)
        """
        if apply_dropout and self.training:
            # Drop playing cards independently with p=drop_p (keep tower visible)
            keep = (torch.rand_like(x_cards) >= self.drop_p).to(x_cards.dtype)
            x_c = x_cards * keep
        else:
            x_c = x_cards
        x_c = F.normalize(x_c, p=2, dim=1, eps=1e-8)
        x_in = x_c + x_tower  # tower troop preserved at unit norm
        mu, logvar = self.encode(x_in)
        if self.training:
            std = torch.exp(0.5 * logvar)
            z = mu + torch.randn_like(std) * std
        else:
            z = mu
        logits = self.decode(z)
        return logits, mu, logvar

    @torch.no_grad()
    def token_embeddings(self):
        """Extract 64-d encoder mu(e_v) for each single token v in 0..V-1."""
        eye = torch.eye(vocab_size, device=next(self.parameters()).device)
        mu, _ = self.encode(eye)
        return mu.cpu().numpy()


def decks_to_multihot(cards, towers):
    n = len(cards)
    xc = np.zeros((n, vocab_size), dtype=np.float32)
    xt = np.zeros((n, vocab_size), dtype=np.float32)
    rows = np.arange(n)[:, None]
    xc[rows, cards] = 1.0
    xt[np.arange(n), towers] = 1.0
    return xc, xt


def train_mult_vae(
    tr_cards,
    tr_towers,
    va_cards,
    va_towers,
    *,
    latent_dim=64,
    hidden_dim=256,
    drop_p=0.5,
    anneal_cap=0.2,
    anneal_epochs=40,
    max_epochs=150,
    patience=15,
    batch=512,
    lr=1e-3,
    seed=42,
):
    set_seed(seed)
    t0 = time.time()

    tr_xc, tr_xt = decks_to_multihot(tr_cards, tr_towers)
    # For validation early stopping, evaluate masked LOO NLL on va_decks (exact alignment)
    va_seen, va_twr, va_tgt = make_loo_arrays(va_cards, va_towers)
    va_invalid = compute_invalid_mask(va_seen)

    tr_xc_t = torch.from_numpy(tr_xc).to(DEVICE)
    tr_xt_t = torch.from_numpy(tr_xt).to(DEVICE)
    n_tr = len(tr_xc_t)

    model = MultVAE(latent_dim=latent_dim, hidden_dim=hidden_dim, drop_p=drop_p).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)

    # Mask tower logits out of the multinomial softmax so Mult-VAE reconstructs playing cards
    playing_mask = torch.from_numpy(~TOWER_MASK_VEC).to(DEVICE)

    best_vl = float("inf")
    best_state = None
    no_imp = 0

    for ep in range(1, max_epochs + 1):
        model.train()
        beta = min(anneal_cap, anneal_cap * (ep / max(1, anneal_epochs)))
        perm = torch.randperm(n_tr, device=DEVICE)
        for start in range(0, n_tr, batch):
            idx = perm[start : start + batch]
            xc, xt = tr_xc_t[idx], tr_xt_t[idx]
            opt.zero_grad(set_to_none=True)
            logits, mu, logvar = model(xc, xt, apply_dropout=True)
            # Restrict multinomial softmax to playing cards
            logits_play = logits.masked_fill(~playing_mask.unsqueeze(0), -1e9)
            log_probs = F.log_softmax(logits_play, dim=1)
            # Multinomial log-likelihood over all 8 playing cards in the deck
            recon = -(xc * log_probs).sum(dim=1).mean()
            kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1).mean()
            loss = recon + beta * kl
            loss.backward()
            opt.step()

        # Validation: masked LOO NLL on va_decks
        val_logits = predict_logits_multvae(model, va_seen, va_twr)
        val_probs = masked_softmax_from_logits(val_logits, va_invalid)
        p_true = np.clip(val_probs[np.arange(len(va_tgt)), va_tgt], 1e-12, 1.0)
        vl = float(-np.log(p_true).mean())

        if vl < best_vl - 1e-5:
            best_vl = vl
            no_imp = 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            no_imp += 1
            if no_imp >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    elapsed = time.time() - t0
    print(f"  [Mult-VAE] epochs={ep:3d} best_val_loo_nll={best_vl:.4f} time={elapsed:.1f}s")
    return model, {"epochs": ep, "best_val_loo_nll": float(best_vl), "train_time_s": round(elapsed, 1)}


@torch.no_grad()
def predict_logits_multvae(model, seen_cards, tower_ids, batch=4096):
    model.eval()
    n = len(seen_cards)
    out = []
    for i in range(0, n, batch):
        sc = seen_cards[i : i + batch]
        tw = tower_ids[i : i + batch]
        b = len(sc)
        xc = np.zeros((b, vocab_size), dtype=np.float32)
        xt = np.zeros((b, vocab_size), dtype=np.float32)
        for col in range(sc.shape[1]):
            idx = sc[:, col]
            valid = idx < vocab_size
            xc[np.where(valid)[0], idx[valid]] = 1.0
        xt[np.arange(b), tw] = 1.0
        logits, _, _ = model(
            torch.from_numpy(xc).to(DEVICE),
            torch.from_numpy(xt).to(DEVICE),
            apply_dropout=False,
        )
        out.append(logits.cpu().numpy())
    return np.concatenate(out, axis=0)


# --------------------------------------------------------------------------- #
# Task 4c: Frozen-Embedding Linear Probe (matching docs/research.md Exp #20)
# --------------------------------------------------------------------------- #

K_WEIGHTS_V1 = np.array([4, 3, 2, 1, 1, 1, 1], dtype=np.float64)
K_WEIGHTS_V1 /= K_WEIGHTS_V1.sum()


def train_linear_probe(
    embed_matrix,
    tr_cards,
    tr_towers,
    va_eval_cases,
    *,
    mode="embed_sum",  # "embed_sum", "multihot", or "multvae_latent"
    vae_model=None,
    max_epochs=60,
    patience=8,
    batch=1024,
    lr=5e-3,
    seed=42,
    name="probe",
):
    """
    Matches docs/research.md Exp #20:
      - Frozen representation -> single Linear(d, vocab_size)
      - Dynamic masking per epoch with k_weights v1 [4,3,2,1,1,1,1]
      - BCEWithLogitsLoss masked to hidden playing cards only (excludes seen + conflicts + towers)
      - Early stop on validation Mean Recall@K (or val BCE loss)
    """
    set_seed(seed)
    t0 = time.time()
    n_tr = len(tr_cards)

    if mode == "embed_sum":
        W_frozen = torch.from_numpy(embed_matrix.astype(np.float32)).to(DEVICE)  # (V, d)
        in_dim = W_frozen.shape[1]
    elif mode == "multihot":
        W_frozen = None
        in_dim = vocab_size
    elif mode == "multvae_latent":
        assert vae_model is not None
        vae_model.eval()
        in_dim = vae_model.latent_dim
    else:
        raise ValueError(mode)

    head = nn.Linear(in_dim, vocab_size).to(DEVICE)
    opt = torch.optim.Adam(head.parameters(), lr=lr)

    # Pre-build conflict mask on GPU for fast per-batch loss masking
    conflict_t = torch.from_numpy(CONFLICT_MASK).to(DEVICE)  # (V, V) bool
    tower_mask_t = torch.from_numpy(TOWER_MASK_VEC).to(DEVICE)  # (V,) bool

    # Vectorized feature extractor for batches of (rev_multihot, tower_ids)
    def extract_feat(rev_mh, tw_ids):
        if mode == "embed_sum":
            full_mh = rev_mh.clone()
            full_mh.scatter_(1, tw_ids.unsqueeze(1), 1.0)
            return full_mh @ W_frozen
        elif mode == "multihot":
            full_mh = rev_mh.clone()
            full_mh.scatter_(1, tw_ids.unsqueeze(1), 1.0)
            return full_mh
        else:
            xt = torch.zeros_like(rev_mh)
            xt.scatter_(1, tw_ids.unsqueeze(1), 1.0)
            with torch.no_grad():
                x_in = F.normalize(rev_mh, p=2, dim=1, eps=1e-8) + xt
                mu, _ = vae_model.encode(x_in)
            return mu

    def score_fn(rev_cards, towers):
        head.eval()
        out = []
        with torch.no_grad():
            for i in range(0, len(rev_cards), 4096):
                rc = rev_cards[i : i + 4096]
                tw = towers[i : i + 4096]
                b = len(rc)
                mh = np.zeros((b, vocab_size), dtype=np.float32)
                for col in range(rc.shape[1]):
                    mh[np.arange(b), rc[:, col]] = 1.0
                feat = extract_feat(torch.from_numpy(mh).to(DEVICE), torch.from_numpy(tw).to(DEVICE))
                out.append(head(feat).cpu().numpy())
        return np.concatenate(out, axis=0)

    rng = np.random.default_rng(seed)
    tr_cards_t = torch.from_numpy(tr_cards)
    tr_towers_t = torch.from_numpy(tr_towers)

    best_val = -1.0
    best_state = None
    no_imp = 0

    for ep in range(1, max_epochs + 1):
        head.train()
        perm_decks = rng.permutation(n_tr)
        # Dynamic masking: sample k per deck according to K_WEIGHTS_V1
        ks = rng.choice(np.arange(1, 8), size=n_tr, p=K_WEIGHTS_V1)
        # Vectorized random permutation per deck via argsort of random floats
        rand_order = np.argsort(rng.random((n_tr, 8)), axis=1)

        for start in range(0, n_tr, batch):
            idx = perm_decks[start : start + batch]
            b = len(idx)
            c_batch = tr_cards[idx]            # (b, 8)
            t_batch = tr_towers[idx]           # (b,)
            k_batch = ks[start : start + batch]
            ord_batch = rand_order[start : start + batch]

            # Positions < k are hidden, >= k are revealed
            pos = np.arange(8)[None, :]
            is_hidden = pos < k_batch[:, None]  # (b, 8)
            shuffled_cards = np.take_along_axis(c_batch, ord_batch, axis=1)

            rev_mh = np.zeros((b, vocab_size), dtype=np.float32)
            hid_mh = np.zeros((b, vocab_size), dtype=np.float32)
            row_idx = np.broadcast_to(np.arange(b)[:, None], (b, 8))
            rev_mh[row_idx[~is_hidden], shuffled_cards[~is_hidden]] = 1.0
            hid_mh[row_idx[is_hidden], shuffled_cards[is_hidden]] = 1.0

            rev_mh_t = torch.from_numpy(rev_mh).to(DEVICE)
            hid_mh_t = torch.from_numpy(hid_mh).to(DEVICE)
            tw_t = torch.from_numpy(t_batch).to(DEVICE)

            # Loss mask: valid candidate cards (exclude revealed cards, their conflicts, and towers)
            invalid = (rev_mh_t @ conflict_t.float()) > 0.5
            invalid = invalid | tower_mask_t.unsqueeze(0)
            valid_mask = (~invalid).float()

            opt.zero_grad()
            feat = extract_feat(rev_mh_t, tw_t)
            logits = head(feat)
            bce = F.binary_cross_entropy_with_logits(logits, hid_mh_t, reduction="none")
            loss = (bce * valid_mask).sum() / valid_mask.sum().clamp(min=1.0)
            loss.backward()
            opt.step()

        # Evaluate Mean Recall@K on va_eval_cases every 2 epochs (or last)
        if ep % 2 == 0 or ep == 1:
            va_rec = eval_recall_at_k_from_scores(score_fn, va_eval_cases)["mean"]
            if va_rec > best_val + 1e-5:
                best_val = va_rec
                no_imp = 0
                best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
            else:
                no_imp += 1
                if no_imp >= patience:
                    break

    head.load_state_dict(best_state)
    head.eval()
    elapsed = time.time() - t0
    print(f"  [Probe: {name:24s}] epochs={ep:2d} best_va_mean_rk={best_val:.4f} time={elapsed:.1f}s")
    return score_fn, {"epochs": ep, "best_va_mean_rk": float(best_val), "train_time_s": round(elapsed, 1)}


# --------------------------------------------------------------------------- #
# Task 5: Substitute-Repulsion / Low-Rank DPP Reranker for k in {2,3,4,5}
# --------------------------------------------------------------------------- #

def compute_sub_similarity(W_in):
    """Normalized cosine similarity matrix S_sub (V, V) and unit vectors phi (V, d)."""
    norms = np.linalg.norm(W_in, axis=1, keepdims=True)
    phi = np.divide(W_in, norms, out=np.zeros_like(W_in), where=norms > 1e-12).astype(np.float32)
    S_sub = (phi @ phi.T).astype(np.float32)
    np.fill_diagonal(S_sub, 1.0)
    return S_sub, phi


def rerank_and_eval_k(
    raw_logits,
    rev_cards,
    hid_cards,
    S_sub,
    phi,
    *,
    method="vanilla",  # "vanilla", "hard_evo", "mmr_logp", "mmr_prob", "dpp"
    param=0.0,
    shortlist=30,
    sim_thresh=0.45,
):
    """
    Fast vectorized/shortlist greedy decoding for k cards on (N, V) logits.
    Returns dict with:
      - recall: Recall@K
      - evo_dup_rate: fraction of decks whose top-k predictions contain both X and Evo X
      - sub_dup_rate: fraction of decks whose top-k predictions contain >=1 pair with S_sub > sim_thresh
      - sub_dup_mistake_rate: fraction of decks with >=1 predicted substitute pair (S_sub > sim_thresh)
                              where at least one of the two cards is NOT in hidden_cards
      - mean_max_sim: mean max pairwise S_sub among the k predicted cards
    """
    n, k = hid_cards.shape
    invalid = compute_invalid_mask(rev_cards)
    probs = masked_softmax_from_logits(raw_logits, invalid)
    logp = np.log(np.clip(probs, 1e-12, 1.0))
    logp[invalid] = -1e9
    probs[invalid] = -1e9

    # Restrict greedy reranking to top-`shortlist` candidates per deck for speed
    cand_idx = np.argpartition(-probs, shortlist, axis=1)[:, :shortlist]  # (N, M)
    cand_probs = np.take_along_axis(probs, cand_idx, axis=1)
    order = np.argsort(-cand_probs, axis=1)
    cand_idx = np.take_along_axis(cand_idx, order, axis=1)               # sorted (N, M)
    cand_probs = np.take_along_axis(probs, cand_idx, axis=1)
    cand_logp = np.take_along_axis(logp, cand_idx, axis=1)

    selected = np.empty((n, k), dtype=np.int64)

    if method == "vanilla":
        selected = cand_idx[:, :k]
    elif method == "hard_evo":
        # Greedy top-k enforcing base/Evo mutual exclusion
        for i in range(n):
            picked = []
            used_bases = set()
            for c in cand_idx[i]:
                b = int(BASE_OF_TOKEN[c])
                if b in used_bases:
                    continue
                picked.append(int(c))
                used_bases.add(b)
                if len(picked) == k:
                    break
            selected[i] = picked
    elif method in ("mmr_logp", "mmr_prob"):
        base_scores = cand_logp if method == "mmr_logp" else cand_probs
        beta = float(param)
        S_pos = np.maximum(0.0, S_sub)
        for i in range(n):
            cands = cand_idx[i]
            sc = base_scores[i]
            picked = []
            used_bases = set()
            max_sim = np.zeros(shortlist, dtype=np.float32)
            # First card is always top-1
            c0 = int(cands[0])
            picked.append(c0)
            used_bases.add(int(BASE_OF_TOKEN[c0]))
            max_sim = np.maximum(max_sim, S_pos[cands, c0])
            for _ in range(1, k):
                adj = sc - beta * max_sim
                best_j = -1
                best_val = -1e18
                for j in range(shortlist):
                    cj = int(cands[j])
                    if int(BASE_OF_TOKEN[cj]) in used_bases:
                        continue
                    if adj[j] > best_val:
                        best_val = adj[j]
                        best_j = j
                c_pick = int(cands[best_j])
                picked.append(c_pick)
                used_bases.add(int(BASE_OF_TOKEN[c_pick]))
                max_sim = np.maximum(max_sim, S_pos[cands, c_pick])
            selected[i] = picked
    elif method == "dpp":
        # Greedy Low-Rank DPP MAP inference via incremental Gram-Schmidt:
        # maximize log p(c) + 0.5 * gamma * log(max(eps, 1 - ||P_sel phi_c||^2))
        gamma = float(param)
        eps = 1e-4
        for i in range(n):
            cands = cand_idx[i]
            lp = cand_logp[i]
            V_c = phi[cands]  # (M, d), unit norm rows
            picked = []
            used_bases = set()
            # Track squared residual norm d2[j] = 1 - ||P_sel phi_j||^2
            d2 = np.ones(shortlist, dtype=np.float32)
            # First pick is argmax log p(c)
            c0 = int(cands[0])
            picked.append(c0)
            used_bases.add(int(BASE_OF_TOKEN[c0]))
            ortho = [V_c[0].copy()]
            proj = V_c @ ortho[0]
            d2 = np.maximum(eps, d2 - proj * proj)
            for _ in range(1, k):
                adj = lp + 0.5 * gamma * np.log(d2)
                best_j = -1
                best_val = -1e18
                for j in range(shortlist):
                    cj = int(cands[j])
                    if int(BASE_OF_TOKEN[cj]) in used_bases:
                        continue
                    if adj[j] > best_val:
                        best_val = adj[j]
                        best_j = j
                c_pick = int(cands[best_j])
                picked.append(c_pick)
                used_bases.add(int(BASE_OF_TOKEN[c_pick]))
                # Orthogonalize V_c[best_j] against existing basis
                v = V_c[best_j].copy()
                for q in ortho:
                    v -= np.dot(v, q) * q
                nv = np.linalg.norm(v)
                if nv > 1e-6:
                    q_new = v / nv
                    ortho.append(q_new)
                    proj = V_c @ q_new
                    d2 = np.maximum(eps, d2 - proj * proj)
            selected[i] = picked
    else:
        raise ValueError(method)

    # Metrics
    hits = (selected[:, :, None] == hid_cards[:, None, :]).any(axis=1).sum(axis=1)
    recall = float((hits / k).mean())

    evo_dups = 0
    sub_dups = 0
    sub_dup_mistakes = 0
    max_sims = np.empty(n, dtype=np.float32)
    for i in range(n):
        sel = selected[i]
        hid_set = set(hid_cards[i].tolist())
        # Base/Evo duplicate check
        if len({int(BASE_OF_TOKEN[c]) for c in sel}) < k:
            evo_dups += 1
        # Pairwise S_sub check
        ms = -1.0
        has_sub = False
        has_sub_mistake = False
        for a in range(k):
            for b in range(a + 1, k):
                ca, cb = int(sel[a]), int(sel[b])
                s = float(S_sub[ca, cb])
                if s > ms:
                    ms = s
                if s > sim_thresh:
                    has_sub = True
                    if (ca not in hid_set) or (cb not in hid_set):
                        has_sub_mistake = True
        max_sims[i] = ms
        if has_sub:
            sub_dups += 1
        if has_sub_mistake:
            sub_dup_mistakes += 1

    return {
        "recall": recall,
        "evo_dup_rate": float(evo_dups / n),
        "sub_dup_rate": float(sub_dups / n),
        "sub_dup_mistake_rate": float(sub_dup_mistakes / n),
        "mean_max_sim": float(max_sims.mean()),
    }


def ground_truth_sub_stats(hid_cards, S_sub, sim_thresh=0.45):
    """Compute baseline pairwise S_sub stats on actual ground-truth hidden sets."""
    n, k = hid_cards.shape
    sub_dups = 0
    max_sims = np.empty(n, dtype=np.float32)
    for i in range(n):
        row = hid_cards[i]
        ms = -1.0
        has_sub = False
        for a in range(k):
            for b in range(a + 1, k):
                s = float(S_sub[int(row[a]), int(row[b])])
                if s > ms:
                    ms = s
                if s > sim_thresh:
                    has_sub = True
        max_sims[i] = ms
        if has_sub:
            sub_dups += 1
    return {
        "gt_sub_dup_rate": float(sub_dups / n),
        "gt_mean_max_sim": float(max_sims.mean()),
    }


# --------------------------------------------------------------------------- #
# Main Experiment Orchestration
# --------------------------------------------------------------------------- #

def main():
    t_start = time.time()
    print(f"Device: {DEVICE} | Vocab: {vocab_size} ({vocab_hash})")
    print("Loading canonical 50k split from 200k_evo.json.gz ...")
    train_decks, tr_decks, va_decks, test_decks = load_canonical_split()
    print(
        f"Split: train={len(train_decks)} (tr={len(tr_decks)}, va={len(va_decks)}), "
        f"test={len(test_decks)}"
    )

    tr_cards, tr_towers = decks_to_arrays(tr_decks)
    va_cards, va_towers = decks_to_arrays(va_decks)
    te_cards, te_towers = decks_to_arrays(test_decks)

    tr_seen, tr_twr, tr_tgt = make_loo_arrays(tr_cards, tr_towers)
    va_seen, va_twr, va_tgt = make_loo_arrays(va_cards, va_towers)
    te_seen, te_twr, te_tgt = make_loo_arrays(te_cards, te_towers)

    matched_flags = build_matched_flags(train_decks, te_cards)
    print(
        f"Test LOO rows: {len(te_tgt)} | Matched: {matched_flags.mean():.2%} | "
        f"Evo targets: {IS_EVO_TOKEN[te_tgt].mean():.2%}"
    )

    # Identify active Evo pairs present in train_decks
    tr_counts = Counter(c for d in train_decks for c in d["cards"])
    active_evo_pairs = [
        (b, e, name) for (b, e, name) in EVO_PAIRS if tr_counts[f"Evo {name}"] > 0 and tr_counts[name] > 0
    ]
    print(f"Active (Base, Evo) pairs in train_decks: {len(active_evo_pairs)} / {len(EVO_PAIRS)}")

    va_eval_cases = build_multicard_eval_cases(va_cards, va_towers, seed=9999)
    te_eval_cases = build_multicard_eval_cases(te_cards, te_towers, seed=9999)

    results = {
        "meta": {
            "dataset": DATASET_PATH,
            "vocab_size": vocab_size,
            "vocab_hash": vocab_hash,
            "n_train": len(train_decks),
            "n_tr": len(tr_decks),
            "n_va": len(va_decks),
            "n_test": len(test_decks),
            "test_matched_frac": float(matched_flags.mean()),
            "test_evo_target_frac": float(IS_EVO_TOKEN[te_tgt].mean()),
            "n_active_evo_pairs": len(active_evo_pairs),
            "device": str(DEVICE),
        },
        "models": {},
        "embeddings": {},
        "linear_probes": {},
        "reranking": {},
    }

    def run_and_record(model_name, net, delta_l2=0.0):
        net, fit_info = train_loo_model(
            net,
            tr_seen,
            tr_twr,
            tr_tgt,
            va_seen,
            va_twr,
            va_tgt,
            lr=1e-3,
            batch=1024,
            max_epochs=150,
            patience=12,
            delta_l2=delta_l2,
            seed=42,
            name=model_name,
        )
        te_logits = predict_logits_net(net, te_seen, te_twr)
        loo = eval_loo_from_logits(te_logits, te_seen, te_tgt, matched_flags)
        rec = eval_recall_at_k_from_scores(
            lambda rev, twr: predict_logits_net(net, rev, twr), te_eval_cases
        )
        W_in = net.get_input_table().detach().cpu().numpy()
        emb_stats = analyze_embeddings(W_in, active_evo_pairs)
        if net.compositional_in:
            emb_stats["evo_global_norm"] = float(net.in_table.evo_global.detach().norm().cpu())
            emb_stats["evo_delta_mean_norm"] = float(net.in_table.evo_delta.detach().norm(dim=1).mean().cpu())
            emb_stats["base_weight_mean_norm"] = float(net.in_table.base_weight.detach().norm(dim=1).mean().cpu())
        results["models"][model_name] = {
            "fit": fit_info,
            "loo": loo,
            "recall_at_k": rec,
        }
        results["embeddings"][model_name] = emb_stats
        print(
            f"    -> Top1={loo['top1']:.4f} Top3={loo['top3']:.4f} Top5={loo['top5']:.4f} "
            f"NLL={loo['nll']:.4f} ECE={loo['ece']:.4f} | "
            f"Match={loo['matched_top1']:.4f} Unmatch={loo['unmatched_top1']:.4f} | "
            f"EvoT1={loo['evo_top1']:.4f} BaseT1={loo['base_top1']:.4f} | "
            f"MeanR@K={rec['mean']:.4f} (k1={rec['k1']:.4f},k4={rec['k4']:.4f},k7={rec['k7']:.4f}) | "
            f"EvoBaseCos={emb_stats['mean_evo_base_cos']:.4f}"
        )
        return net, W_in

    # ======================================================================= #
    # TASK 1: Baseline TorchModel
    # ======================================================================= #
    print("\n=== TASK 1: Baseline TorchModel (LOO-CE) ===")
    net_base, W_base = run_and_record(
        "baseline_torch",
        FlexibleCardNet(
            embed_dim=64,
            hidden=(256, 128),
            dropout=0.2,
            compositional_in=False,
            compositional_out=False,
            use_attrs=False,
            use_fm=False,
            sep_tower=False,
        ),
    )

    # ======================================================================= #
    # TASK 2: Compositional Evo Embeddings (+ Optional Catalogue Attributes)
    # ======================================================================= #
    print("\n=== TASK 2: Compositional Evo Embeddings ===")
    net_comp_002, W_comp_002 = run_and_record(
        "comp_evo_in_l2_0.002",
        FlexibleCardNet(
            embed_dim=64,
            hidden=(256, 128),
            dropout=0.2,
            compositional_in=True,
            compositional_out=False,
            use_attrs=False,
            use_fm=False,
            sep_tower=False,
        ),
        delta_l2=0.002,
    )

    net_comp_01, W_comp_01 = run_and_record(
        "comp_evo_in_l2_0.01",
        FlexibleCardNet(
            embed_dim=64,
            hidden=(256, 128),
            dropout=0.2,
            compositional_in=True,
            compositional_out=False,
            use_attrs=False,
            use_fm=False,
            sep_tower=False,
        ),
        delta_l2=0.01,
    )

    net_comp_05, W_comp_05 = run_and_record(
        "comp_evo_in_l2_0.05",
        FlexibleCardNet(
            embed_dim=64,
            hidden=(256, 128),
            dropout=0.2,
            compositional_in=True,
            compositional_out=False,
            use_attrs=False,
            use_fm=False,
            sep_tower=False,
        ),
        delta_l2=0.05,
    )

    net_comp_inout, W_comp_inout = run_and_record(
        "comp_evo_inout_l2_0.01",
        FlexibleCardNet(
            embed_dim=64,
            hidden=(256, 128),
            dropout=0.2,
            compositional_in=True,
            compositional_out=True,
            use_attrs=False,
            use_fm=False,
            sep_tower=False,
        ),
        delta_l2=0.01,
    )

    net_comp_attrs, W_comp_attrs = run_and_record(
        "comp_evo_attrs_l2_0.01",
        FlexibleCardNet(
            embed_dim=64,
            hidden=(256, 128),
            dropout=0.2,
            compositional_in=True,
            compositional_out=False,
            use_attrs=True,
            use_fm=False,
            sep_tower=False,
        ),
        delta_l2=0.01,
    )

    # Pick best delta_l2 from Task 2 on val_ce for Combined model
    cand_comp = [
        (0.002, results["models"]["comp_evo_in_l2_0.002"]["fit"]["best_val_ce"], W_comp_002),
        (0.01, results["models"]["comp_evo_in_l2_0.01"]["fit"]["best_val_ce"], W_comp_01),
        (0.05, results["models"]["comp_evo_in_l2_0.05"]["fit"]["best_val_ce"], W_comp_05),
    ]
    best_delta_l2, _, W_comp_in = min(cand_comp, key=lambda x: x[1])
    print(f"  Best Comp-Evo delta_l2 on val_ce: {best_delta_l2}")

    # ======================================================================= #
    # TASK 3: Pairwise FM (k=2 Janossy) Pooling + Separate Tower Conditioning
    # ======================================================================= #
    print("\n=== TASK 3: FM Pairwise Pooling + Separate Tower Conditioning ===")
    net_septower, W_septower = run_and_record(
        "sep_tower_only",
        FlexibleCardNet(
            embed_dim=64,
            hidden=(256, 128),
            dropout=0.2,
            compositional_in=False,
            compositional_out=False,
            use_attrs=False,
            use_fm=False,
            sep_tower=True,
        ),
    )

    net_fm_tower, W_fm_tower = run_and_record(
        "fm_sep_tower",
        FlexibleCardNet(
            embed_dim=64,
            hidden=(256, 128),
            dropout=0.2,
            compositional_in=False,
            compositional_out=False,
            use_attrs=False,
            use_fm=True,
            sep_tower=True,
        ),
    )

    net_combined, W_combined = run_and_record(
        "combined_comp_fm_tower",
        FlexibleCardNet(
            embed_dim=64,
            hidden=(256, 128),
            dropout=0.2,
            compositional_in=True,
            compositional_out=False,
            use_attrs=False,
            use_fm=True,
            sep_tower=True,
        ),
        delta_l2=best_delta_l2,
    )

    net_combined_attrs, W_combined_attrs = run_and_record(
        "combined_comp_fm_tower_attrs",
        FlexibleCardNet(
            embed_dim=64,
            hidden=(256, 128),
            dropout=0.2,
            compositional_in=True,
            compositional_out=False,
            use_attrs=True,
            use_fm=True,
            sep_tower=True,
        ),
        delta_l2=best_delta_l2,
    )

    # ======================================================================= #
    # TASK 4: Embedding Objective Probe (SGNS/Item2Vec vs Mult-VAE vs LOO-CE)
    # ======================================================================= #
    print("\n=== TASK 4a: SGNS / Item2Vec ===")
    sgns_model, sgns_fit = train_sgns(tr_cards, tr_towers, embed_dim=64, n_neg=5, epochs=30, seed=42)
    W_sgns_in = sgns_model.w_in.weight.detach().cpu().numpy()
    W_sgns_out = sgns_model.w_out.weight.detach().cpu().numpy()
    W_sgns_avg = 0.5 * (W_sgns_in + W_sgns_out)
    results["embeddings"]["sgns_w_in"] = analyze_embeddings(W_sgns_in, active_evo_pairs)
    results["embeddings"]["sgns_w_out"] = analyze_embeddings(W_sgns_out, active_evo_pairs)
    print(
        f"    SGNS W_in: EvoBaseCos={results['embeddings']['sgns_w_in']['mean_evo_base_cos']:.4f} | "
        f"Fireball/Rocket={results['embeddings']['sgns_w_in']['classic_pairs']['Fireball / Rocket']:.3f} | "
        f"Zap/Log={results['embeddings']['sgns_w_in']['classic_pairs']['Zap / The Log']:.3f}"
    )

    # Direct zero-shot SGNS scoring (sum_{s in S} w_in(s) . w_out(c))
    def sgns_direct_scores(rev, twr):
        n = len(rev)
        mh = np.zeros((n, vocab_size), dtype=np.float32)
        for col in range(rev.shape[1]):
            mh[np.arange(n), rev[:, col]] = 1.0
        mh[np.arange(n), twr] = 1.0
        return (mh @ W_sgns_in) @ W_sgns_out.T

    sgns_loo = eval_loo_from_logits(sgns_direct_scores(te_seen, te_twr), te_seen, te_tgt, matched_flags)
    sgns_rec = eval_recall_at_k_from_scores(sgns_direct_scores, te_eval_cases)
    results["models"]["sgns_direct"] = {"fit": sgns_fit, "loo": sgns_loo, "recall_at_k": sgns_rec}
    print(
        f"    SGNS direct: Top1={sgns_loo['top1']:.4f} Top5={sgns_loo['top5']:.4f} "
        f"NLL={sgns_loo['nll']:.4f} | MeanR@K={sgns_rec['mean']:.4f}"
    )

    print("\n=== TASK 4b: Mult-VAE (Liang et al., WWW 2018) ===")
    multvae, vae_fit = train_mult_vae(
        tr_cards,
        tr_towers,
        va_cards,
        va_towers,
        latent_dim=64,
        hidden_dim=256,
        drop_p=0.5,
        anneal_cap=0.2,
        anneal_epochs=40,
        max_epochs=150,
        patience=15,
        batch=512,
        lr=1e-3,
        seed=42,
    )
    vae_loo_logits = predict_logits_multvae(multvae, te_seen, te_twr)
    vae_loo = eval_loo_from_logits(vae_loo_logits, te_seen, te_tgt, matched_flags)
    vae_rec = eval_recall_at_k_from_scores(
        lambda rev, twr: predict_logits_multvae(multvae, rev, twr), te_eval_cases
    )
    W_vae_enc = multvae.token_embeddings()
    results["models"]["mult_vae"] = {"fit": vae_fit, "loo": vae_loo, "recall_at_k": vae_rec}
    results["embeddings"]["mult_vae_enc"] = analyze_embeddings(W_vae_enc, active_evo_pairs)
    print(
        f"    Mult-VAE direct: Top1={vae_loo['top1']:.4f} Top3={vae_loo['top3']:.4f} "
        f"Top5={vae_loo['top5']:.4f} NLL={vae_loo['nll']:.4f} ECE={vae_loo['ece']:.4f} | "
        f"Match={vae_loo['matched_top1']:.4f} Unmatch={vae_loo['unmatched_top1']:.4f} | "
        f"MeanR@K={vae_rec['mean']:.4f} (k1={vae_rec['k1']:.4f}, k4={vae_rec['k4']:.4f}, k7={vae_rec['k7']:.4f})"
    )

    print("\n=== TASK 4c: Frozen-Embedding Linear Probe (Exp #20 Protocol) ===")
    rng_init = np.random.default_rng(42)
    W_rand = rng_init.normal(0.0, 0.1, size=(vocab_size, 64)).astype(np.float32)

    probe_configs = [
        ("random_64d", W_rand, "embed_sum", None),
        ("multi_hot_180d", None, "multihot", None),
        ("loo_ce_baseline", W_base, "embed_sum", None),
        ("loo_ce_comp_evo_in", W_comp_in, "embed_sum", None),
        ("loo_ce_combined_fm", W_combined, "embed_sum", None),
        ("sgns_w_in", W_sgns_in, "embed_sum", None),
        ("sgns_w_in_plus_out", W_sgns_avg, "embed_sum", None),
        ("mult_vae_enc_tokens", W_vae_enc, "embed_sum", None),
        ("mult_vae_enc_latent", None, "multvae_latent", multvae),
    ]

    probe_score_fns = {}
    for pname, W_mat, pmode, vmod in probe_configs:
        sfn, pfit = train_linear_probe(
            W_mat,
            tr_cards,
            tr_towers,
            va_eval_cases,
            mode=pmode,
            vae_model=vmod,
            max_epochs=60,
            patience=8,
            batch=1024,
            lr=5e-3,
            seed=42,
            name=pname,
        )
        te_rec = eval_recall_at_k_from_scores(sfn, te_eval_cases)
        results["linear_probes"][pname] = {"fit": pfit, "recall_at_k": te_rec}
        probe_score_fns[pname] = sfn
        print(
            f"    -> Test R@K: k1={te_rec['k1']:.4f} k2={te_rec['k2']:.4f} k3={te_rec['k3']:.4f} "
            f"k4={te_rec['k4']:.4f} k5={te_rec['k5']:.4f} k6={te_rec['k6']:.4f} k7={te_rec['k7']:.4f} "
            f"| Mean={te_rec['mean']:.4f}"
        )

    # ======================================================================= #
    # TASK 5: Substitute-Repulsion / Low-Rank DPP Check for k in {2, 3, 4, 5}
    # ======================================================================= #
    print("\n=== TASK 5: Substitute-Repulsion (MMR) & Low-Rank DPP for k in {2,3,4,5} ===")
    S_sub, phi_sub = compute_sub_similarity(W_base)

    # Ground-truth pairwise substitute stats on hidden sets
    gt_stats = {}
    for k in (2, 3, 4, 5):
        _, _, hid = te_eval_cases[k]
        gt_stats[f"k{k}"] = ground_truth_sub_stats(hid, S_sub, sim_thresh=0.45)
    results["reranking"]["ground_truth_sub_stats"] = gt_stats
    print("  Ground-truth hidden set S_sub>0.45 rates:", {k: round(v["gt_sub_dup_rate"], 4) for k, v in gt_stats.items()})

    # Print top substitute pairs in S_sub (excluding same base/Evo)
    top_sub_pairs = []
    for i in PLAYING_INDICES:
        for j in PLAYING_INDICES:
            if j <= i:
                continue
            if BASE_OF_TOKEN[i] == BASE_OF_TOKEN[j]:
                continue
            if IS_EVO_TOKEN[i] or IS_EVO_TOKEN[j]:
                continue
            top_sub_pairs.append((float(S_sub[i, j]), idx_to_token[i], idx_to_token[j]))
    top_sub_pairs.sort(reverse=True)
    results["reranking"]["top_base_substitute_pairs"] = [
        {"card_a": a, "card_b": b, "cos": round(s, 4)} for s, a, b in top_sub_pairs[:15]
    ]
    print("  Top 8 base substitute pairs in Baseline W_in:")
    for s, a, b in top_sub_pairs[:8]:
        print(f"    {a:20s} ~ {b:20s}: {s:.3f}")

    # Candidate base scorers to rerank
    scorers = {
        "mult_vae": lambda rev, twr: predict_logits_multvae(multvae, rev, twr),
        "baseline_torch": lambda rev, twr: predict_logits_net(net_base, rev, twr),
        "combined_fm": lambda rev, twr: predict_logits_net(net_combined, rev, twr),
        "bce_probe_ce": probe_score_fns["loo_ce_baseline"],
    }

    mmr_logp_grid = [0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]
    mmr_prob_grid = [0.02, 0.05, 0.10, 0.15, 0.25, 0.40]
    dpp_grid = [0.1, 0.25, 0.5, 1.0, 2.0, 3.0, 5.0]

    for sname, sfn in scorers.items():
        print(f"\n  --- Reranking on top of: {sname} ---")
        # Precompute val & test logits for k in 2..5
        va_logits_k = {k: sfn(va_eval_cases[k][0], va_eval_cases[k][1]) for k in (2, 3, 4, 5)}
        te_logits_k = {k: sfn(te_eval_cases[k][0], te_eval_cases[k][1]) for k in (2, 3, 4, 5)}

        scorer_res = {}

        # 1. Vanilla & Hard Base/Evo Exclusion
        for method in ("vanilla", "hard_evo"):
            res_k = {}
            for k in (2, 3, 4, 5):
                rev, _, hid = te_eval_cases[k]
                res_k[f"k{k}"] = rerank_and_eval_k(
                    te_logits_k[k], rev, hid, S_sub, phi_sub, method=method
                )
            res_k["mean_recall_2_5"] = float(np.mean([res_k[f"k{k}"]["recall"] for k in (2, 3, 4, 5)]))
            res_k["mean_sub_dup_mistake"] = float(
                np.mean([res_k[f"k{k}"]["sub_dup_mistake_rate"] for k in (2, 3, 4, 5)])
            )
            res_k["mean_evo_dup"] = float(
                np.mean([res_k[f"k{k}"]["evo_dup_rate"] for k in (2, 3, 4, 5)])
            )
            scorer_res[method] = res_k
            print(
                f"    {method:14s}: MeanR@2-5={res_k['mean_recall_2_5']:.4f} "
                f"(k2={res_k['k2']['recall']:.4f} k3={res_k['k3']['recall']:.4f} "
                f"k4={res_k['k4']['recall']:.4f} k5={res_k['k5']['recall']:.4f}) | "
                f"EvoDup={res_k['mean_evo_dup']:.4f} SubDupErr={res_k['mean_sub_dup_mistake']:.4f}"
            )

        # 2. Tune MMR (logp), MMR (prob), and Low-Rank DPP on validation decks
        for method, grid in [
            ("mmr_logp", mmr_logp_grid),
            ("mmr_prob", mmr_prob_grid),
            ("dpp", dpp_grid),
        ]:
            best_p = grid[0]
            best_va_r = -1.0
            sweep_va = {}
            for p in grid:
                va_rs = []
                for k in (2, 3, 4, 5):
                    rev, _, hid = va_eval_cases[k]
                    va_rs.append(
                        rerank_and_eval_k(
                            va_logits_k[k], rev, hid, S_sub, phi_sub, method=method, param=p
                        )["recall"]
                    )
                mr = float(np.mean(va_rs))
                sweep_va[str(p)] = mr
                if mr > best_va_r:
                    best_va_r = mr
                    best_p = p

            # Evaluate best_p on test, AND also evaluate a stronger diversity setting to inspect tradeoff
            res_k = {"best_param": best_p, "val_sweep": sweep_va}
            for k in (2, 3, 4, 5):
                rev, _, hid = te_eval_cases[k]
                res_k[f"k{k}"] = rerank_and_eval_k(
                    te_logits_k[k], rev, hid, S_sub, phi_sub, method=method, param=best_p
                )
            res_k["mean_recall_2_5"] = float(np.mean([res_k[f"k{k}"]["recall"] for k in (2, 3, 4, 5)]))
            res_k["mean_sub_dup_mistake"] = float(
                np.mean([res_k[f"k{k}"]["sub_dup_mistake_rate"] for k in (2, 3, 4, 5)])
            )
            res_k["mean_evo_dup"] = float(
                np.mean([res_k[f"k{k}"]["evo_dup_rate"] for k in (2, 3, 4, 5)])
            )
            scorer_res[method] = res_k
            print(
                f"    {method:14s} (p={best_p:<4}): MeanR@2-5={res_k['mean_recall_2_5']:.4f} "
                f"(k2={res_k['k2']['recall']:.4f} k3={res_k['k3']['recall']:.4f} "
                f"k4={res_k['k4']['recall']:.4f} k5={res_k['k5']['recall']:.4f}) | "
                f"EvoDup={res_k['mean_evo_dup']:.4f} SubDupErr={res_k['mean_sub_dup_mistake']:.4f}"
            )

        # Also record full test tradeoff curve for mmr_logp on mult_vae and baseline_torch
        if sname in ("mult_vae", "baseline_torch"):
            curve = {}
            for p in [0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0]:
                m_str = "hard_evo" if p == 0.0 else "mmr_logp"
                ks_out = {}
                for k in (2, 3, 4, 5):
                    rev, _, hid = te_eval_cases[k]
                    ks_out[f"k{k}"] = rerank_and_eval_k(
                        te_logits_k[k], rev, hid, S_sub, phi_sub, method=m_str, param=p
                    )
                curve[str(p)] = {
                    "mean_recall_2_5": float(np.mean([ks_out[f"k{k}"]["recall"] for k in (2, 3, 4, 5)])),
                    "mean_sub_dup_mistake": float(
                        np.mean([ks_out[f"k{k}"]["sub_dup_mistake_rate"] for k in (2, 3, 4, 5)])
                    ),
                    "mean_max_sim": float(np.mean([ks_out[f"k{k}"]["mean_max_sim"] for k in (2, 3, 4, 5)])),
                }
            scorer_res["mmr_logp_test_curve"] = curve

        results["reranking"][sname] = scorer_res

    # Save results.json
    out_json = OUT_DIR / "results.json"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    total_s = time.time() - t_start
    print(f"\nDone! Saved {out_json} in {total_s:.1f}s.")


if __name__ == "__main__":
    main()

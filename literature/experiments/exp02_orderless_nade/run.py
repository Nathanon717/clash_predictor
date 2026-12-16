"""
Exp 02: Unified Orderless NADE / Masked-Logit Softmax (PAL-N) + Iterative Unmasking
        and SUBS Logit Masking & Asymmetric Loss (ASL) vs. Vanilla BCE.

Follows the canonical shared benchmark protocol on 200k_evo.json.gz (50k sample,
40k train [36k tr / 4k val], 10k test, seed=42, multi-card mask seed=9999).
"""

import argparse
import json
import math
import random
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Ensure worktree root is importable
WORKTREE_ROOT = Path(r"C:\stuff\dev\clash_predictor\.worktrees\literature")
if str(WORKTREE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKTREE_ROOT))

from clash_predictor.data.dataset import clean, deck_split, load_dataset
from clash_predictor.vocab import (
    all_playing_cards,
    all_tower_troops,
    evolvable_cards,
    full_vocab,
    idx_to_token,
    strip_evo,
    token_to_idx,
    vocab_hash,
    vocab_size,
)

DATASET_PATH = r"C:\stuff\dev\clash_predictor\data\datasets\200k_evo.json.gz"
OUT_DIR = Path(__file__).resolve().parent
CKPT_DIR = OUT_DIR / "checkpoints"
CKPT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
EMBED_DIM = 64
HIDDEN = (256, 128)
DROPOUT = 0.2
LR = 1e-3
BATCH_SIZE = 1024
MAX_EPOCHS = 300
PATIENCE = 15
MASKS_PER_DECK = 8  # matches LOO's 8 samples/deck/epoch -> identical gradient budget

# Mutually-exclusive Clash Royale functional substitute groups (by base card name)
STRICT_ROLE_GROUPS = {
    "small_spell": {"The Log", "Barbarian Barrel", "Zap", "Giant Snowball"},
    "big_spell": {"Fireball", "Poison", "Rocket", "Lightning", "Earthquake"},
    "building": {
        "Cannon", "Tesla", "Inferno Tower", "Bomb Tower",
        "Tombstone", "Goblin Cage", "Goblin Hut", "Barbarian Hut",
    },
    "spirit": {"Ice Spirit", "Electro Spirit", "Fire Spirit", "Heal Spirit"},
}


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_vocab_masks(device):
    """Precompute SUBS conflict lookup tables on device.

    conflict_mask: (vocab_size + 1, vocab_size) bool
        For each playable token i, marks i AND its base/Evo counterpart as True.
        Tower tokens and padding token (vocab_size) have all-False rows.
    tower_mask: (vocab_size,) bool
        Marks the 4 tower troop tokens as True (always invalid candidates).
    """
    conflict = torch.zeros((vocab_size + 1, vocab_size), dtype=torch.bool)
    tower = torch.zeros((vocab_size,), dtype=torch.bool)
    for t in all_tower_troops:
        tower[token_to_idx[t]] = True

    for tok, idx in token_to_idx.items():
        if tok in all_tower_troops:
            continue
        base = strip_evo(tok)
        conflict[idx, token_to_idx[base]] = True
        evo_name = f"Evo {base}"
        if evo_name in token_to_idx:
            conflict[idx, token_to_idx[evo_name]] = True

    return conflict.to(device), tower.to(device)


def get_invalid_mask(x, conflict_mask, tower_mask):
    """x: (B, L) int64 padded with vocab_size -> (B, vocab_size) bool invalid candidates."""
    return conflict_mask[x].any(dim=1) | tower_mask.unsqueeze(0)


def decks_to_arrays(decks):
    cards = np.empty((len(decks), 8), dtype=np.int64)
    towers = np.empty((len(decks),), dtype=np.int64)
    for i, d in enumerate(decks):
        cards[i] = [token_to_idx[c] for c in d["cards"]]
        towers[i] = token_to_idx[d["tower_troop"]]
    return cards, towers


def build_loo_tensors(cards_np, towers_np):
    """Build exact LOO dataset: (N*8, 8) context [7 cards + tower], (N*8,) target."""
    n = len(cards_np)
    X = np.empty((n * 8, 8), dtype=np.int64)
    y = np.empty((n * 8,), dtype=np.int64)
    row = 0
    for i in range(n):
        c = cards_np[i]
        t = towers_np[i]
        for j in range(8):
            k = 0
            for idx in range(8):
                if idx != j:
                    X[row, k] = c[idx]
                    k += 1
            X[row, 7] = t
            y[row] = c[j]
            row += 1
    return torch.from_numpy(X), torch.from_numpy(y)


def build_fixed_multicard_val(cards_np, towers_np, seed=1234):
    """Deterministic validation set covering k=1..7 (1 mask per deck per k)."""
    rng = np.random.default_rng(seed)
    n = len(cards_np)
    total = n * 7
    X = np.full((total, 8), vocab_size, dtype=np.int64)
    Y = np.zeros((total, vocab_size), dtype=np.float32)
    K = np.empty((total,), dtype=np.int64)
    row = 0
    for k in range(1, 8):
        n_rev = 8 - k
        for i in range(n):
            perm = rng.permutation(8)
            c = cards_np[i]
            X[row, :n_rev] = c[perm[:n_rev]]
            X[row, n_rev] = towers_np[i]
            Y[row, c[perm[n_rev:]]] = 1.0
            K[row] = k
            row += 1
    return torch.from_numpy(X), torch.from_numpy(Y), torch.from_numpy(K)


def sample_dynamic_masks_gpu(cards_t, towers_t, masks_per_deck, device):
    """Vectorized GPU sampling of dynamic random masks k ~ Uniform{1..7}.

    cards_t: (N, 8) int64 on device
    towers_t: (N,) int64 on device
    Returns:
        X: (N*M, 8) int64 (revealed cards + tower, padded with vocab_size)
        Y: (N*M, vocab_size) float32 multi-hot hidden targets
        K: (N*M,) int64 hidden counts in 1..7
    """
    if masks_per_deck > 1:
        c = cards_t.repeat(masks_per_deck, 1)
        t = towers_t.repeat(masks_per_deck)
    else:
        c = cards_t
        t = towers_t

    B = c.shape[0]
    # Random permutation of 8 slots per row
    perm = torch.rand((B, 8), device=device).argsort(dim=1)
    c_shuf = torch.gather(c, 1, perm)  # (B, 8)

    # Sample k ~ Uniform{1..7}, n_rev = 8 - k in {1..7}
    K = torch.randint(1, 8, (B,), device=device)
    n_rev = 8 - K  # (B,)

    pos = torch.arange(8, device=device).unsqueeze(0)  # (1, 8)
    rev_mask = pos < n_rev.unsqueeze(1)  # (B, 8)
    hid_mask = ~rev_mask  # (B, 8)

    # Build X: revealed cards in slots 0..n_rev-1, tower at slot n_rev, pad elsewhere
    X = torch.full((B, 8), vocab_size, dtype=torch.long, device=device)
    X = torch.where(rev_mask, c_shuf, X)
    X.scatter_(1, n_rev.unsqueeze(1), t.unsqueeze(1))

    # Build Y: multi-hot of hidden cards
    Y = torch.zeros((B, vocab_size), dtype=torch.float32, device=device)
    Y.scatter_(1, c_shuf, hid_mask.float())

    return X, Y, K


class DeepSetsNet(nn.Module):
    """Lightweight Deep Sets backbone matching clash_predictor.models.mlp.TorchModel."""

    def __init__(
        self,
        vocab_sz=vocab_size,
        embed_dim=EMBED_DIM,
        hidden=HIDDEN,
        dropout=DROPOUT,
        use_card_emb=False,
        card_emb_dim=16,
    ):
        super().__init__()
        self.vocab_sz = vocab_sz
        self.use_card_emb = use_card_emb
        self.embed = nn.Embedding(vocab_sz + 1, embed_dim, padding_idx=vocab_sz)
        in_dim = embed_dim
        if use_card_emb:
            self.card_embed = nn.Embedding(8, card_emb_dim)
            in_dim += card_emb_dim
        layers = []
        d = in_dim
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ReLU(), nn.Dropout(dropout)]
            d = h
        layers.append(nn.Linear(d, vocab_sz))
        self.mlp = nn.Sequential(*layers)

    def forward(self, x, k=None):
        mask = (x != self.vocab_sz).unsqueeze(-1)
        emb = self.embed(x) * mask
        pooled = emb.sum(dim=1)
        if self.use_card_emb:
            assert k is not None, "Cardinality k required when use_card_emb=True"
            pooled = torch.cat([pooled, self.card_embed(k)], dim=-1)
        return self.mlp(pooled)


def asl_loss_on_valid(logits, y_hidden, invalid_mask, gamma_neg=4.0, gamma_pos=0.0, clip=0.05):
    """Asymmetric Loss (Ridnik et al., ICCV 2021) evaluated only on valid candidate tokens."""
    xs_pos = torch.sigmoid(logits)
    xs_neg = 1.0 - xs_pos
    if clip > 0.0:
        xs_neg = (xs_neg + clip).clamp(max=1.0)

    eps = 1e-8
    los_pos = y_hidden * torch.log(xs_pos.clamp(min=eps))
    los_neg = (1.0 - y_hidden) * torch.log(xs_neg.clamp(min=eps))
    loss_elem = -(los_pos + los_neg)

    if gamma_neg > 0.0 or gamma_pos > 0.0:
        with torch.no_grad():
            pt = xs_pos * y_hidden + xs_neg * (1.0 - y_hidden)
            gamma = gamma_pos * y_hidden + gamma_neg * (1.0 - y_hidden)
            one_sided_w = torch.pow((1.0 - pt).clamp(min=0.0), gamma)
        loss_elem = loss_elem * one_sided_w

    valid = (~invalid_mask).float()
    return ((loss_elem * valid).sum(dim=-1) / valid.sum(dim=-1).clamp(min=1.0)).mean()


def pal_n_loss(logits, y_hidden, k, invalid_mask):
    """Unified Orderless NADE / PAL-N loss with SUBS -inf logit masking."""
    masked_logits = logits.masked_fill(invalid_mask, float("-inf"))
    log_probs = F.log_softmax(masked_logits, dim=-1)
    safe_log_probs = torch.where(invalid_mask, torch.zeros_like(log_probs), log_probs)
    target = y_hidden / k.unsqueeze(-1).float()
    return -(target * safe_log_probs).sum(dim=-1).mean()


def bce_loss_on_valid(logits, y_hidden, invalid_mask):
    loss_elem = F.binary_cross_entropy_with_logits(logits, y_hidden, reduction="none")
    valid = (~invalid_mask).float()
    return ((loss_elem * valid).sum(dim=-1) / valid.sum(dim=-1).clamp(min=1.0)).mean()


def train_loo_model(
    name,
    X_tr,
    y_tr,
    X_val,
    y_val,
    conflict_mask,
    tower_mask,
    device,
    use_subs_mask=False,
):
    print(f"\n=== Training {name} (subs_mask={use_subs_mask}) ===", flush=True)
    set_seed(SEED)
    net = DeepSetsNet().to(device)
    opt = torch.optim.Adam(net.parameters(), lr=LR)

    X_tr_d = X_tr.to(device)
    y_tr_d = y_tr.to(device)
    X_val_d = X_val.to(device)
    y_val_d = y_val.to(device)
    n_tr = len(X_tr_d)
    n_val = len(X_val_d)

    best_val = float("inf")
    best_state = None
    best_epoch = 0
    no_improve = 0
    stop_reason = "max_epochs"
    t0 = time.time()

    for epoch in range(1, MAX_EPOCHS + 1):
        net.train()
        perm = torch.randperm(n_tr, device=device)
        tr_loss_sum = 0.0
        for i in range(0, n_tr, BATCH_SIZE):
            idx = perm[i : i + BATCH_SIZE]
            xb, yb = X_tr_d[idx], y_tr_d[idx]
            opt.zero_grad(set_to_none=True)
            logits = net(xb)
            if use_subs_mask:
                inv = get_invalid_mask(xb, conflict_mask, tower_mask)
                logits = logits.masked_fill(inv, float("-inf"))
            loss = F.cross_entropy(logits, yb)
            loss.backward()
            opt.step()
            tr_loss_sum += loss.item() * len(yb)

        net.eval()
        val_loss_sum = 0.0
        val_correct = 0
        with torch.no_grad():
            for i in range(0, n_val, 4096):
                xb, yb = X_val_d[i : i + 4096], y_val_d[i : i + 4096]
                logits = net(xb)
                inv = get_invalid_mask(xb, conflict_mask, tower_mask)
                if use_subs_mask:
                    loss = F.cross_entropy(logits.masked_fill(inv, float("-inf")), yb)
                else:
                    loss = F.cross_entropy(logits, yb)
                val_loss_sum += loss.item() * len(yb)
                val_correct += (logits.masked_fill(inv, float("-inf")).argmax(1) == yb).sum().item()

        tr_loss = tr_loss_sum / n_tr
        val_loss = val_loss_sum / n_val
        val_acc = val_correct / n_val
        if epoch == 1 or epoch % 10 == 0 or val_loss < best_val - 1e-5:
            mark = "*" if val_loss < best_val - 1e-5 else ""
            if epoch == 1 or epoch % 10 == 0:
                print(
                    f"  ep {epoch:3d}  tr={tr_loss:.4f}  val={val_loss:.4f}  "
                    f"val_top1={val_acc:.4f}  ({time.time()-t0:.1f}s) {mark}",
                    flush=True,
                )

        if val_loss < best_val - 1e-5:
            best_val = val_loss
            best_epoch = epoch
            no_improve = 0
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        else:
            no_improve += 1
            if no_improve >= PATIENCE:
                stop_reason = "early_stopping"
                break

    elapsed = round(time.time() - t0, 2)
    net.load_state_dict(best_state)
    net.eval()
    ckpt_path = CKPT_DIR / f"{name}.pt"
    torch.save({"state_dict": best_state, "name": name, "vocab_hash": vocab_hash}, ckpt_path)
    print(
        f"  -> Done {name}: best_ep={best_epoch}/{epoch} ({stop_reason}), "
        f"best_val={best_val:.4f}, time={elapsed}s",
        flush=True,
    )
    meta = {
        "epochs_run": epoch,
        "best_epoch": best_epoch,
        "stop_reason": stop_reason,
        "best_val_loss": round(best_val, 5),
        "train_time_s": elapsed,
        "n_params": sum(p.numel() for p in net.parameters()),
    }
    return net, meta


def train_multicard_model(
    name,
    tr_cards_np,
    tr_towers_np,
    X_val,
    Y_val,
    K_val,
    conflict_mask,
    tower_mask,
    device,
    loss_type="bce",
    use_card_emb=False,
    asl_kwargs=None,
):
    print(
        f"\n=== Training {name} (loss={loss_type}, card_emb={use_card_emb}, asl={asl_kwargs}) ===",
        flush=True,
    )
    set_seed(SEED)
    net = DeepSetsNet(use_card_emb=use_card_emb).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=LR)

    tr_cards_d = torch.from_numpy(tr_cards_np).to(device)
    tr_towers_d = torch.from_numpy(tr_towers_np).to(device)
    X_val_d = X_val.to(device)
    Y_val_d = Y_val.to(device)
    K_val_d = K_val.to(device)
    n_val = len(X_val_d)
    asl_kwargs = asl_kwargs or {}

    def compute_loss(logits, yb, kb, inv):
        if loss_type == "bce":
            return bce_loss_on_valid(logits, yb, inv)
        elif loss_type == "asl":
            return asl_loss_on_valid(logits, yb, inv, **asl_kwargs)
        elif loss_type == "pal_n":
            return pal_n_loss(logits, yb, kb, inv)
        raise ValueError(f"Unknown loss_type: {loss_type}")

    best_val = float("inf")
    best_state = None
    best_epoch = 0
    no_improve = 0
    stop_reason = "max_epochs"
    t0 = time.time()

    for epoch in range(1, MAX_EPOCHS + 1):
        net.train()
        X_ep, Y_ep, K_ep = sample_dynamic_masks_gpu(
            tr_cards_d, tr_towers_d, MASKS_PER_DECK, device
        )
        n_ep = len(X_ep)
        perm = torch.randperm(n_ep, device=device)
        tr_loss_sum = 0.0
        for i in range(0, n_ep, BATCH_SIZE):
            idx = perm[i : i + BATCH_SIZE]
            xb, yb, kb = X_ep[idx], Y_ep[idx], K_ep[idx]
            inv = get_invalid_mask(xb, conflict_mask, tower_mask)
            opt.zero_grad(set_to_none=True)
            logits = net(xb, kb if use_card_emb else None)
            loss = compute_loss(logits, yb, kb, inv)
            loss.backward()
            opt.step()
            tr_loss_sum += loss.item() * len(xb)

        net.eval()
        val_loss_sum = 0.0
        with torch.no_grad():
            for i in range(0, n_val, 4096):
                xb = X_val_d[i : i + 4096]
                yb = Y_val_d[i : i + 4096]
                kb = K_val_d[i : i + 4096]
                inv = get_invalid_mask(xb, conflict_mask, tower_mask)
                logits = net(xb, kb if use_card_emb else None)
                loss = compute_loss(logits, yb, kb, inv)
                val_loss_sum += loss.item() * len(xb)

        tr_loss = tr_loss_sum / n_ep
        val_loss = val_loss_sum / n_val
        if epoch == 1 or epoch % 10 == 0:
            mark = "*" if val_loss < best_val - 1e-5 else ""
            print(
                f"  ep {epoch:3d}  tr={tr_loss:.5f}  val={val_loss:.5f}  "
                f"({time.time()-t0:.1f}s) {mark}",
                flush=True,
            )

        if val_loss < best_val - 1e-5:
            best_val = val_loss
            best_epoch = epoch
            no_improve = 0
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        else:
            no_improve += 1
            if no_improve >= PATIENCE:
                stop_reason = "early_stopping"
                break

    elapsed = round(time.time() - t0, 2)
    net.load_state_dict(best_state)
    net.eval()
    ckpt_path = CKPT_DIR / f"{name}.pt"
    torch.save(
        {
            "state_dict": best_state,
            "name": name,
            "loss_type": loss_type,
            "use_card_emb": use_card_emb,
            "vocab_hash": vocab_hash,
        },
        ckpt_path,
    )
    print(
        f"  -> Done {name}: best_ep={best_epoch}/{epoch} ({stop_reason}), "
        f"best_val={best_val:.5f}, time={elapsed}s",
        flush=True,
    )
    meta = {
        "epochs_run": epoch,
        "best_epoch": best_epoch,
        "stop_reason": stop_reason,
        "best_val_loss": round(best_val, 6),
        "train_time_s": elapsed,
        "n_params": sum(p.numel() for p in net.parameters()),
    }
    return net, meta


def compute_ece_1d(probs_flat, labels_flat, n_bins=10):
    probs_flat = np.asarray(probs_flat, dtype=np.float64)
    labels_flat = np.asarray(labels_flat, dtype=np.float64)
    bins = np.clip((probs_flat * n_bins).astype(np.int64), 0, n_bins - 1)
    counts = np.bincount(bins, minlength=n_bins)
    prob_sums = np.bincount(bins, weights=probs_flat, minlength=n_bins)
    label_sums = np.bincount(bins, weights=labels_flat, minlength=n_bins)
    total = counts.sum()
    ece = 0.0
    for b in range(n_bins):
        if counts[b] > 0:
            ece += (counts[b] / total) * abs(
                label_sums[b] / counts[b] - prob_sums[b] / counts[b]
            )
    return float(ece)


@torch.no_grad()
def predict_logits(net, X_tensor, k_val, device, batch_size=4096):
    net.eval()
    outs = []
    n = len(X_tensor)
    for i in range(0, n, batch_size):
        xb = X_tensor[i : i + batch_size].to(device)
        if net.use_card_emb:
            kb = torch.full((len(xb),), k_val, dtype=torch.long, device=device)
            logits = net(xb, kb)
        else:
            logits = net(xb)
        outs.append(logits.cpu())
    return torch.cat(outs, dim=0)


def evaluate_loo(
    net,
    family,
    X_loo,
    y_loo,
    matched_mask_np,
    freq_bucket_np,
    conflict_mask,
    tower_mask,
    device,
):
    """Canonical LOO evaluation on all 80,000 test rows (always masking invalid candidates)."""
    logits = predict_logits(net, X_loo, k_val=1, device=device)
    inv_cpu = get_invalid_mask(
        X_loo.to(device), conflict_mask, tower_mask
    ).cpu()

    y_np = y_loo.numpy()
    n = len(y_np)

    if family == "softmax":
        masked_logits = logits.masked_fill(inv_cpu, float("-inf"))
        probs = F.softmax(masked_logits, dim=-1).numpy()
        raw_conf_top1 = probs.max(axis=1)
        p_cat = probs
    else:  # sigmoid (BCE / ASL)
        raw_sig = torch.sigmoid(logits).masked_fill(inv_cpu, 0.0).numpy()
        row_sum = np.maximum(raw_sig.sum(axis=1, keepdims=True), 1e-12)
        p_cat = raw_sig / row_sum
        raw_conf_top1 = raw_sig.max(axis=1)

    # Top-1, Top-3, Top-5 using p_cat (identical ordering to raw_sig)
    top5_idx = np.argpartition(-p_cat, 5, axis=1)[:, :5]
    # Sort the top 5 descending for exact top1/top3/top5
    rows = np.arange(n)[:, None]
    top5_scores = p_cat[rows, top5_idx]
    order = np.argsort(-top5_scores, axis=1)
    top5_sorted = top5_idx[rows, order]

    pred1 = top5_sorted[:, 0]
    hit1 = (pred1 == y_np).astype(np.float64)
    hit3 = (top5_sorted[:, :3] == y_np[:, None]).any(axis=1).astype(np.float64)
    hit5 = (top5_sorted == y_np[:, None]).any(axis=1).astype(np.float64)

    p_true = np.clip(p_cat[np.arange(n), y_np], 1e-12, 1.0)
    nll_vec = -np.log(p_true)

    ece_cat = compute_ece_1d(p_cat.max(axis=1), hit1, n_bins=10)
    ece_raw = compute_ece_1d(raw_conf_top1, hit1, n_bins=10)

    def subset_stats(mask):
        return {
            "n": int(mask.sum()),
            "top1": round(float(hit1[mask].mean()), 5),
            "top3": round(float(hit3[mask].mean()), 5),
            "top5": round(float(hit5[mask].mean()), 5),
            "nll": round(float(nll_vec[mask].mean()), 5),
        }

    by_freq = {}
    for b_id, b_name in [(0, "rare_lt5pct"), (1, "medium_5_15pct"), (2, "common_gt15pct")]:
        m = freq_bucket_np == b_id
        by_freq[b_name] = subset_stats(m)

    res = {
        "n_samples": n,
        "top1": round(float(hit1.mean()), 5),
        "top3": round(float(hit3.mean()), 5),
        "top5": round(float(hit5.mean()), 5),
        "nll": round(float(nll_vec.mean()), 5),
        "ece": round(ece_cat, 5),
        "ece_raw_conf": round(ece_raw, 5),
        "mean_p_true_cat": round(float(p_true.mean()), 5),
        "matched": subset_stats(matched_mask_np),
        "unmatched": subset_stats(~matched_mask_np),
        "by_card_freq": by_freq,
    }
    if family == "sigmoid":
        res["mean_sig_sum_k1"] = round(float(raw_sig.sum(axis=1).mean()), 4)
        res["mean_sig_true_k1"] = round(float(raw_sig[np.arange(n), y_np].mean()), 5)
    return res


def build_canonical_multicard_test(test_cards_np, test_towers_np):
    """Exact canonical multi-card test masks using rng = np.random.default_rng(9999)."""
    rng = np.random.default_rng(9999)
    n = len(test_cards_np)
    data = {}
    for k in range(1, 8):
        n_rev = 8 - k
        X_k = np.full((n, 8), vocab_size, dtype=np.int64)
        hid_k = np.empty((n, k), dtype=np.int64)
        for i in range(n):
            perm = rng.permutation(8)
            c = test_cards_np[i]
            X_k[i, :n_rev] = c[perm[:n_rev]]
            X_k[i, n_rev] = test_towers_np[i]
            hid_k[i] = c[perm[n_rev:]]
        data[k] = (torch.from_numpy(X_k), hid_k)
    return data


def evaluate_multicard(net, family, mc_test_data, conflict_mask, tower_mask, device):
    """Canonical multi-card partial deck eval across k=1..7."""
    per_k = {}
    recalls = []
    eces = []

    for k in range(1, 8):
        X_k, hid_k = mc_test_data[k]
        n = len(X_k)
        logits = predict_logits(net, X_k, k_val=k, device=device)
        inv_cpu = get_invalid_mask(X_k.to(device), conflict_mask, tower_mask).cpu()
        inv_np = inv_cpu.numpy()

        if family == "softmax":
            masked_logits = logits.masked_fill(inv_cpu, float("-inf"))
            probs = F.softmax(masked_logits, dim=-1).numpy()
            # Marginal probability estimate for PAL-N/Orderless NADE: min(1, k * q(v|S))
            marg_probs = np.minimum(1.0, k * probs)
            score_mat = probs
        else:
            raw_sig = torch.sigmoid(logits).masked_fill(inv_cpu, 0.0).numpy()
            marg_probs = raw_sig
            score_mat = raw_sig

        # Top-k recall and Prec@1
        topk_idx = np.argpartition(-score_mat, k, axis=1)[:, :k]
        top1_idx = score_mat.argmax(axis=1)

        hits = np.zeros(n, dtype=np.float64)
        p1_hits = np.zeros(n, dtype=np.float64)
        for i in range(n):
            hset = set(hid_k[i].tolist())
            hits[i] = sum(1 for c in topk_idx[i].tolist() if c in hset) / k
            p1_hits[i] = 1.0 if top1_idx[i] in hset else 0.0

        # Multi-label ECE on valid candidate tokens
        Y_true = np.zeros((n, vocab_size), dtype=np.float32)
        rows = np.repeat(np.arange(n), k)
        Y_true[rows, hid_k.reshape(-1)] = 1.0
        valid_np = ~inv_np
        ml_ece = compute_ece_1d(marg_probs[valid_np], Y_true[valid_np], n_bins=10)

        rec = float(hits.mean())
        recalls.append(rec)
        eces.append(ml_ece)
        per_k[str(k)] = {
            "recall_at_k": round(rec, 5),
            "prec_at_1": round(float(p1_hits.mean()), 5),
            "ml_ece": round(ml_ece, 5),
            "mean_marg_sum": round(float(marg_probs[valid_np].sum() / n), 4),
        }

    return {
        "per_k": per_k,
        "mean_recall_at_k": round(float(np.mean(recalls)), 5),
        "mean_ml_ece": round(float(np.mean(eces)), 5),
    }


# --------------------------------------------------------------------------- #
# Task 6: Iterative Unmasking / Joint Decoding Study
# --------------------------------------------------------------------------- #

def build_cooccurrence_stats(train_cards_np):
    """Compute pairwise PMI and empirical anti-synergy pairs from train_decks (40k)."""
    n_decks = len(train_cards_np)
    card_counts = np.zeros(vocab_size, dtype=np.int64)
    pair_counts = np.zeros((vocab_size, vocab_size), dtype=np.int64)
    train_deck_sets = set()

    for i in range(n_decks):
        c = train_cards_np[i]
        train_deck_sets.add(frozenset(c.tolist()))
        card_counts[c] += 1
        for a in range(8):
            ca = c[a]
            for b in range(a + 1, 8):
                cb = c[b]
                pair_counts[ca, cb] += 1
                pair_counts[cb, ca] += 1

    # Smoothed PMI matrix (Laplace smoothing alpha=0.5)
    p_single = (card_counts + 0.5) / (n_decks + 1.0)
    p_pair = (pair_counts + 0.5) / (n_decks + 1.0)
    pmi = np.log(p_pair / np.outer(p_single, p_single))

    # Empirical anti-synergy / substitute pairs:
    # both cards appear in >= 100 train decks AND observed co-occurrence < 0.1 * independent expectation
    anti_synergy = np.zeros((vocab_size, vocab_size), dtype=bool)
    min_freq = 100
    for a in range(vocab_size):
        if card_counts[a] < min_freq:
            continue
        for b in range(a + 1, vocab_size):
            if card_counts[b] < min_freq:
                continue
            expected = (card_counts[a] * card_counts[b]) / n_decks
            if expected >= 1.0 and pair_counts[a, b] < 0.1 * expected:
                anti_synergy[a, b] = True
                anti_synergy[b, a] = True

    # Also build token->base_idx and token->role_group_id lookups
    base_id_of = {}
    base_list = sorted(all_playing_cards)
    base_to_id = {b: i for i, b in enumerate(base_list)}
    tok_to_base_id = np.full(vocab_size, -1, dtype=np.int64)
    tok_to_role_id = np.full(vocab_size, -1, dtype=np.int64)
    role_names = sorted(STRICT_ROLE_GROUPS.keys())
    for tok, idx in token_to_idx.items():
        if tok in all_tower_troops:
            continue
        b = strip_evo(tok)
        tok_to_base_id[idx] = base_to_id[b]
        for r_id, r_name in enumerate(role_names):
            if b in STRICT_ROLE_GROUPS[r_name]:
                tok_to_role_id[idx] = r_id
                break

    return {
        "card_counts": card_counts,
        "pair_counts": pair_counts,
        "pmi": pmi,
        "anti_synergy": anti_synergy,
        "n_anti_synergy_pairs": int(anti_synergy.sum() // 2),
        "train_deck_sets": train_deck_sets,
        "tok_to_base_id": tok_to_base_id,
        "tok_to_role_id": tok_to_role_id,
        "role_names": role_names,
    }


def evaluate_predicted_sets(pred_sets_np, rev_cards_list, hid_cards_np, stats):
    """Evaluate marginal Recall@K + joint set quality metrics for a (N, k) array of predicted sets."""
    n, k = pred_sets_np.shape
    pmi = stats["pmi"]
    anti = stats["anti_synergy"]
    train_sets = stats["train_deck_sets"]
    tok_to_base = stats["tok_to_base_id"]
    tok_to_role = stats["tok_to_role_id"]

    recalls = np.zeros(n, dtype=np.float64)
    exact_match = np.zeros(n, dtype=np.float64)
    evo_conflict = np.zeros(n, dtype=np.float64)
    full_role_coll = np.zeros(n, dtype=np.float64)
    new_role_coll = np.zeros(n, dtype=np.float64)
    pred_internal_role_coll = np.zeros(n, dtype=np.float64)
    pred_internal_anti = np.zeros(n, dtype=np.float64)
    new_anti = np.zeros(n, dtype=np.float64)
    internal_pmi_list = []
    cross_pmi_list = []
    in_train_deck = np.zeros(n, dtype=np.float64)

    for i in range(n):
        pred = pred_sets_np[i].tolist()
        hid = hid_cards_np[i].tolist()
        rev = rev_cards_list[i]

        pred_set = set(pred)
        hid_set = set(hid)
        recalls[i] = len(pred_set & hid_set) / k
        exact_match[i] = 1.0 if pred_set == hid_set else 0.0

        # Base/Evo self-conflict inside predicted k-card set
        pred_bases = [tok_to_base[c] for c in pred]
        evo_conflict[i] = 1.0 if len(set(pred_bases)) < k else 0.0

        # Role collisions (strict 4 groups: small_spell, big_spell, building, spirit)
        rev_roles = [tok_to_role[c] for c in rev if tok_to_role[c] >= 0]
        pred_roles = [tok_to_role[c] for c in pred if tok_to_role[c] >= 0]
        all_roles = rev_roles + pred_roles

        rev_role_counts = Counter(rev_roles)
        pred_role_counts = Counter(pred_roles)
        all_role_counts = Counter(all_roles)

        if any(cnt >= 2 for cnt in all_role_counts.values()):
            full_role_coll[i] = 1.0
        if any(cnt >= 2 for cnt in pred_role_counts.values()):
            pred_internal_role_coll[i] = 1.0
        # New role collision introduced by prediction (either 2+ inside pred, or pred hits a role already in rev)
        if any(cnt >= 2 for cnt in pred_role_counts.values()) or any(
            rev_role_counts[r] >= 1 for r in pred_role_counts
        ):
            new_role_coll[i] = 1.0

        # Empirical anti-synergy & PMI
        has_int_anti = False
        int_pmis = []
        for a in range(k):
            ca = pred[a]
            for b in range(a + 1, k):
                cb = pred[b]
                if anti[ca, cb]:
                    has_int_anti = True
                int_pmis.append(pmi[ca, cb])
        if has_int_anti:
            pred_internal_anti[i] = 1.0
        internal_pmi_list.append(float(np.mean(int_pmis)))

        has_cross_anti = False
        crs_pmis = []
        for ca in pred:
            for cr in rev:
                if anti[ca, cr]:
                    has_cross_anti = True
                crs_pmis.append(pmi[ca, cr])
        if has_int_anti or has_cross_anti:
            new_anti[i] = 1.0
        cross_pmi_list.append(float(np.mean(crs_pmis)))

        if frozenset(rev + pred) in train_sets:
            in_train_deck[i] = 1.0

    return {
        "recall_at_k": round(float(recalls.mean()), 5),
        "exact_set_match": round(float(exact_match.mean()), 5),
        "evo_conflict_rate": round(float(evo_conflict.mean()), 5),
        "full_role_collision_rate": round(float(full_role_coll.mean()), 5),
        "new_role_collision_rate": round(float(new_role_coll.mean()), 5),
        "pred_internal_role_collision_rate": round(float(pred_internal_role_coll.mean()), 5),
        "pred_internal_anti_synergy_rate": round(float(pred_internal_anti.mean()), 5),
        "new_anti_synergy_rate": round(float(new_anti.mean()), 5),
        "pred_internal_pmi": round(float(np.mean(internal_pmi_list)), 4),
        "pred_cross_pmi": round(float(np.mean(cross_pmi_list)), 4),
        "in_train_deck_rate": round(float(in_train_deck.mean()), 5),
    }


@torch.no_grad()
def decode_single_shot(net, X_k, k, conflict_mask, tower_mask, device):
    logits = predict_logits(net, X_k, k_val=k, device=device)
    inv = get_invalid_mask(X_k.to(device), conflict_mask, tower_mask).cpu()
    probs = F.softmax(logits.masked_fill(inv, float("-inf")), dim=-1).numpy()

    n = len(X_k)
    order = np.argsort(-probs, axis=1)
    raw_topk = order[:, :k]

    # Conflict-free single-shot top-k (skip base/Evo duplicates greedily)
    conflict_np = conflict_mask.cpu().numpy()
    noconf_topk = np.empty((n, k), dtype=np.int64)
    for i in range(n):
        picked = []
        blocked = np.zeros(vocab_size, dtype=bool)
        for c in order[i]:
            if not blocked[c]:
                picked.append(int(c))
                blocked |= conflict_np[c]
                if len(picked) == k:
                    break
        noconf_topk[i] = picked
    return raw_topk, noconf_topk, probs


@torch.no_grad()
def decode_greedy_unmask(net, X_k, k, conflict_mask, tower_mask, device, batch_size=4096):
    """k-step greedy confidence unmasking: pick argmax card, append to context, repeat."""
    net.eval()
    n = len(X_k)
    n_rev = 8 - k
    # X_k has revealed cards in 0..n_rev-1, tower at n_rev, pad at n_rev+1..7
    # Wait: total deck has 8 cards + 1 tower = 9 tokens when fully unmasked!
    # At step t (0..k-1), context has n_rev + t cards + 1 tower <= 8 tokens (since t <= k-1 -> n_rev + k - 1 + 1 = 8!).
    ctx = X_k.clone().to(device)  # (N, 8)
    preds = torch.empty((n, k), dtype=torch.long, device=device)

    for step in range(k):
        k_rem = k - step
        picked = torch.empty((n,), dtype=torch.long, device=device)
        for i in range(0, n, batch_size):
            xb = ctx[i : i + batch_size]
            inv = get_invalid_mask(xb, conflict_mask, tower_mask)
            if net.use_card_emb:
                kb = torch.full((len(xb),), k_rem, dtype=torch.long, device=device)
                logits = net(xb, kb)
            else:
                logits = net(xb)
            picked[i : i + batch_size] = logits.masked_fill(inv, float("-inf")).argmax(dim=-1)
        preds[:, step] = picked
        if step < k - 1:
            # Insert newly unmasked card into slot n_rev + 1 + step (tower is at n_rev)
            ctx[:, n_rev + 1 + step] = picked

    return preds.cpu().numpy()


@torch.no_grad()
def decode_beam_search(
    net, X_k, k, single_probs, conflict_mask, tower_mask, device, beam_size=8, batch_size=4096
):
    """Set-deduplicated Beam Search (B=beam_size) keeping max-path logp per unique unordered set.

    Returns:
        beam_top1: (N, k) top-1 completed set
        beam_marg_topk: (N, k) top-k cards from beam-weighted marginals
    """
    net.eval()
    n = len(X_k)
    n_rev = 8 - k
    X_np = X_k.numpy()

    # Step 0: top-B cards per deck from single-shot probs
    log_p0 = np.log(np.clip(single_probs, 1e-12, 1.0))
    topB_0 = np.argpartition(-log_p0, beam_size, axis=1)[:, :beam_size]
    rows = np.arange(n)[:, None]
    ord0 = np.argsort(-log_p0[rows, topB_0], axis=1)
    topB_0 = topB_0[rows, ord0]  # (N, B)

    # beams[i] = list of (tuple_sorted_cards, logp)
    beam_cards = np.empty((n, beam_size, 1), dtype=np.int64)
    beam_cards[:, :, 0] = topB_0
    beam_logp = log_p0[rows, topB_0]  # (N, B)

    for step in range(1, k):
        k_rem = k - step
        # Build contexts of shape (N * B, 8)
        ctx = np.repeat(X_np[:, None, :], beam_size, axis=1)  # (N, B, 8)
        ctx[:, :, n_rev + 1 : n_rev + 1 + step] = beam_cards
        ctx_flat = torch.from_numpy(ctx.reshape(n * beam_size, 8))

        # Batched forward pass
        logp_chunks = []
        for i in range(0, len(ctx_flat), batch_size):
            xb = ctx_flat[i : i + batch_size].to(device)
            inv = get_invalid_mask(xb, conflict_mask, tower_mask)
            if net.use_card_emb:
                kb = torch.full((len(xb),), k_rem, dtype=torch.long, device=device)
                logits = net(xb, kb)
            else:
                logits = net(xb)
            lp = F.log_softmax(logits.masked_fill(inv, float("-inf")), dim=-1)
            # Keep only top-B expansions per beam to transfer compactly to CPU
            vals, idxs = torch.topk(lp, beam_size, dim=-1)
            logp_chunks.append((vals.cpu().numpy(), idxs.cpu().numpy()))

        exp_vals = np.concatenate([c[0] for c in logp_chunks], axis=0).reshape(n, beam_size, beam_size)
        exp_idxs = np.concatenate([c[1] for c in logp_chunks], axis=0).reshape(n, beam_size, beam_size)

        new_cards = np.empty((n, beam_size, step + 1), dtype=np.int64)
        new_logp = np.full((n, beam_size), -1e9, dtype=np.float64)

        for i in range(n):
            best_by_set = {}
            for b in range(beam_size):
                base_lp = beam_logp[i, b]
                base_seq = beam_cards[i, b].tolist()
                for e in range(beam_size):
                    c_new = int(exp_idxs[i, b, e])
                    cand_lp = base_lp + float(exp_vals[i, b, e])
                    key = tuple(sorted(base_seq + [c_new]))
                    prev = best_by_set.get(key)
                    if prev is None or cand_lp > prev:
                        best_by_set[key] = cand_lp
            top_items = sorted(best_by_set.items(), key=lambda kv: -kv[1])[:beam_size]
            for b, (seq, lp) in enumerate(top_items):
                new_cards[i, b] = seq
                new_logp[i, b] = lp

        beam_cards = new_cards
        beam_logp = new_logp

    beam_top1 = beam_cards[:, 0, :]

    # Beam-weighted marginalization
    beam_marg_topk = np.empty((n, k), dtype=np.int64)
    for i in range(n):
        lps = beam_logp[i]
        lps = lps - lps.max()
        w = np.exp(lps)
        w = w / w.sum()
        scores = single_probs[i] * 1e-4  # deterministic tie-breaker
        for b in range(beam_size):
            for c in beam_cards[i, b]:
                scores[c] += w[b]
        beam_marg_topk[i] = np.argpartition(-scores, k)[:k]

    return beam_top1, beam_marg_topk


@torch.no_grad()
def decode_mc_rollouts(
    net,
    X_k,
    k,
    single_probs,
    conflict_mask,
    tower_mask,
    device,
    n_samples=16,
    seed=2026,
    batch_size=4096,
):
    """Vectorized GPU Monte Carlo ancestral rollout marginalization (M=n_samples)."""
    net.eval()
    g = torch.Generator(device=device)
    g.manual_seed(seed + k)

    n = len(X_k)
    n_rev = 8 - k
    ctx = X_k.to(device).unsqueeze(1).repeat(1, n_samples, 1).reshape(n * n_samples, 8)
    samples = torch.empty((n * n_samples, k), dtype=torch.long, device=device)

    for step in range(k):
        k_rem = k - step
        picked = torch.empty((n * n_samples,), dtype=torch.long, device=device)
        for i in range(0, n * n_samples, batch_size):
            xb = ctx[i : i + batch_size]
            inv = get_invalid_mask(xb, conflict_mask, tower_mask)
            if net.use_card_emb:
                kb = torch.full((len(xb),), k_rem, dtype=torch.long, device=device)
                logits = net(xb, kb)
            else:
                logits = net(xb)
            probs = F.softmax(logits.masked_fill(inv, float("-inf")), dim=-1)
            picked[i : i + batch_size] = torch.multinomial(probs, 1, generator=g).squeeze(1)
        samples[:, step] = picked
        if step < k - 1:
            ctx[:, n_rev + 1 + step] = picked

    samples_np = samples.cpu().numpy().reshape(n, n_samples, k)

    # Marginalize empirical card frequencies across M rollouts
    mc_marg_topk = np.empty((n, k), dtype=np.int64)
    for i in range(n):
        scores = single_probs[i] * 1e-4
        counts = np.bincount(samples_np[i].reshape(-1), minlength=vocab_size)
        scores = scores + counts / float(n_samples)
        mc_marg_topk[i] = np.argpartition(-scores, k)[:k]

    return mc_marg_topk, samples_np


def run_iterative_decoding_study(
    net, model_name, mc_test_data, stats, conflict_mask, tower_mask, device, n_subset=2000
):
    print(f"\n=== Task 6: Iterative Unmasking & Joint Decoding Study ({model_name}) ===", flush=True)
    study = {
        "model": model_name,
        "n_subset": n_subset,
        "full_10k_single_vs_greedy": {},
        "subset_2k_all_decoders": {},
        "qualitative_examples": [],
    }

    for k in [2, 3, 4, 5]:
        t0 = time.time()
        X_full, hid_full = mc_test_data[k]
        n_rev = 8 - k
        rev_full = [X_full[i, :n_rev].tolist() for i in range(len(X_full))]

        # 1. Full 10,000-deck comparison: Single-Shot vs Single-Shot(no-conflict) vs Greedy Unmask
        ss_full, ss_nc_full, probs_full = decode_single_shot(
            net, X_full, k, conflict_mask, tower_mask, device
        )
        gr_full = decode_greedy_unmask(net, X_full, k, conflict_mask, tower_mask, device)

        study["full_10k_single_vs_greedy"][str(k)] = {
            "ground_truth": evaluate_predicted_sets(hid_full, rev_full, hid_full, stats),
            "single_shot": evaluate_predicted_sets(ss_full, rev_full, hid_full, stats),
            "single_shot_noconflict": evaluate_predicted_sets(ss_nc_full, rev_full, hid_full, stats),
            "greedy_unmask": evaluate_predicted_sets(gr_full, rev_full, hid_full, stats),
        }

        # 2. 2,000-deck subset: ALL 6 decoders + individual MC sample avg + Ground Truth
        X_sub = X_full[:n_subset]
        hid_sub = hid_full[:n_subset]
        rev_sub = rev_full[:n_subset]
        probs_sub = probs_full[:n_subset]

        beam_top1, beam_marg = decode_beam_search(
            net, X_sub, k, probs_sub, conflict_mask, tower_mask, device, beam_size=8
        )
        mc16_marg, mc16_samples = decode_mc_rollouts(
            net, X_sub, k, probs_sub, conflict_mask, tower_mask, device, n_samples=16, seed=2026
        )
        mc64_marg, _ = decode_mc_rollouts(
            net, X_sub, k, probs_sub, conflict_mask, tower_mask, device, n_samples=64, seed=3026
        )

        # Evaluate individual MC rollout quality (first 4 samples averaged for speed & precision)
        mc_indiv_metrics = [
            evaluate_predicted_sets(mc16_samples[:, s, :], rev_sub, hid_sub, stats)
            for s in range(4)
        ]
        mc_indiv_avg = {
            key: round(float(np.mean([m[key] for m in mc_indiv_metrics])), 5)
            for key in mc_indiv_metrics[0]
        }

        res_k = {
            "ground_truth": evaluate_predicted_sets(hid_sub, rev_sub, hid_sub, stats),
            "single_shot": evaluate_predicted_sets(ss_full[:n_subset], rev_sub, hid_sub, stats),
            "single_shot_noconflict": evaluate_predicted_sets(
                ss_nc_full[:n_subset], rev_sub, hid_sub, stats
            ),
            "greedy_unmask": evaluate_predicted_sets(gr_full[:n_subset], rev_sub, hid_sub, stats),
            "beam8_top1": evaluate_predicted_sets(beam_top1, rev_sub, hid_sub, stats),
            "beam8_marg": evaluate_predicted_sets(beam_marg, rev_sub, hid_sub, stats),
            "mc16_marg": evaluate_predicted_sets(mc16_marg, rev_sub, hid_sub, stats),
            "mc64_marg": evaluate_predicted_sets(mc64_marg, rev_sub, hid_sub, stats),
            "mc16_single_sample_avg": mc_indiv_avg,
        }
        study["subset_2k_all_decoders"][str(k)] = res_k

        # Capture a few crisp qualitative examples at k=3 where single_shot commits a conflict/error and greedy/beam fixes it
        if k == 3:
            ex_list = []
            for i in range(n_subset):
                ss_set = set(ss_full[i].tolist())
                gr_set = set(gr_full[i].tolist())
                b1_set = set(beam_top1[i].tolist())
                h_set = set(hid_sub[i].tolist())
                ss_bases = {strip_evo(idx_to_token[c]) for c in ss_set}
                # Look for either Evo conflict or role/recall jump
                if (len(ss_bases) < 3 or len(b1_set & h_set) > len(ss_set & h_set) + 1) and len(ex_list) < 6:
                    ex_list.append({
                        "deck_idx": i,
                        "revealed": [idx_to_token[c] for c in rev_sub[i]],
                        "tower": idx_to_token[int(X_sub[i, n_rev])],
                        "true_hidden": [idx_to_token[c] for c in hid_sub[i]],
                        "single_shot": [idx_to_token[c] for c in ss_full[i]],
                        "greedy_unmask": [idx_to_token[c] for c in gr_full[i]],
                        "beam8_top1": [idx_to_token[c] for c in beam_top1[i]],
                        "ss_hits": len(ss_set & h_set),
                        "greedy_hits": len(gr_set & h_set),
                        "beam8_hits": len(b1_set & h_set),
                    })
            study["qualitative_examples"] = ex_list

        print(
            f"  k={k} ({time.time()-t0:.1f}s) | 2k Recall@K: "
            f"SS={res_k['single_shot']['recall_at_k']:.4f}, "
            f"Greedy={res_k['greedy_unmask']['recall_at_k']:.4f}, "
            f"Beam8-Top1={res_k['beam8_top1']['recall_at_k']:.4f}, "
            f"Beam8-Marg={res_k['beam8_marg']['recall_at_k']:.4f}, "
            f"MC16-Marg={res_k['mc16_marg']['recall_at_k']:.4f}, "
            f"MC64-Marg={res_k['mc64_marg']['recall_at_k']:.4f} | "
            f"ExactSet: SS={res_k['single_shot']['exact_set_match']:.4f}, "
            f"Gr={res_k['greedy_unmask']['exact_set_match']:.4f}, "
            f"B8={res_k['beam8_top1']['exact_set_match']:.4f} | "
            f"NewRoleColl: GT={res_k['ground_truth']['new_role_collision_rate']:.4f}, "
            f"SS={res_k['single_shot']['new_role_collision_rate']:.4f}, "
            f"Gr={res_k['greedy_unmask']['new_role_collision_rate']:.4f}, "
            f"B8={res_k['beam8_top1']['new_role_collision_rate']:.4f}",
            flush=True,
        )

    return study


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--reuse-converged",
        action="store_true",
        help="Reuse already early-stopped models from existing results.json/checkpoints.",
    )
    args = parser.parse_args()

    t_start = time.time()
    out_json = OUT_DIR / "results.json"
    prev_models = {}
    if args.reuse_converged and out_json.exists():
        prev_data = json.loads(out_json.read_text(encoding="utf-8"))
        prev_models = prev_data.get("models", {})
        print(f"Loaded {len(prev_models)} previous model entries for --reuse-converged.", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'})")
    print(f"Vocab size: {vocab_size} (hash {vocab_hash})", flush=True)

    # 1. Canonical Shared Benchmark Protocol
    decks = clean(load_dataset(DATASET_PATH))
    rng = random.Random(42)
    sample_50k = rng.sample(decks, 50000)
    train_decks, test_decks = deck_split(sample_50k, test_frac=0.2, seed=42)
    tr_decks, val_decks = deck_split(train_decks, test_frac=0.1, seed=42)
    print(
        f"Loaded {len(decks)} clean decks -> 50k sample -> "
        f"train={len(train_decks)} (tr={len(tr_decks)}, val={len(val_decks)}), test={len(test_decks)}",
        flush=True,
    )

    # Precompute integer arrays
    train_cards_np, train_towers_np = decks_to_arrays(train_decks)
    tr_cards_np, tr_towers_np = decks_to_arrays(tr_decks)
    val_cards_np, val_towers_np = decks_to_arrays(val_decks)
    test_cards_np, test_towers_np = decks_to_arrays(test_decks)

    conflict_mask, tower_mask = build_vocab_masks(device)

    # LOO matched vs unmatched index (cards-only 7-card subset in full 40k train_decks)
    train_7sets = set()
    for i in range(len(train_cards_np)):
        c = train_cards_np[i].tolist()
        for j in range(8):
            train_7sets.add(frozenset(c[:j] + c[j + 1 :]))

    X_test_loo, y_test_loo = build_loo_tensors(test_cards_np, test_towers_np)
    matched_mask_np = np.zeros(len(y_test_loo), dtype=bool)
    row = 0
    for i in range(len(test_cards_np)):
        c = test_cards_np[i].tolist()
        for j in range(8):
            matched_mask_np[row] = frozenset(c[:j] + c[j + 1 :]) in train_7sets
            row += 1
    print(
        f"Test LOO matched: {matched_mask_np.sum()}/{len(matched_mask_np)} "
        f"({matched_mask_np.mean():.4f})",
        flush=True,
    )

    # Card frequency buckets from train_decks (for base-rate bias diagnostic)
    cooc_stats = build_cooccurrence_stats(train_cards_np)
    card_freq = cooc_stats["card_counts"] / float(len(train_cards_np))
    y_freq = card_freq[y_test_loo.numpy()]
    freq_bucket_np = np.where(y_freq < 0.05, 0, np.where(y_freq <= 0.15, 1, 2))
    print(
        f"Empirical anti-synergy pairs (freq>=100, obs<0.1*exp): {cooc_stats['n_anti_synergy_pairs']}",
        flush=True,
    )

    # Prepare training / validation tensors
    X_tr_loo, y_tr_loo = build_loo_tensors(tr_cards_np, tr_towers_np)
    X_val_loo, y_val_loo = build_loo_tensors(val_cards_np, val_towers_np)
    X_val_mc, Y_val_mc, K_val_mc = build_fixed_multicard_val(val_cards_np, val_towers_np, seed=1234)
    mc_test_data = build_canonical_multicard_test(test_cards_np, test_towers_np)

    # Sanity check: zero hidden targets ever masked by SUBS conflict mask
    inv_check = get_invalid_mask(X_val_mc[:2000].to(device), conflict_mask, tower_mask).cpu()
    assert (inv_check & (Y_val_mc[:2000] > 0.5)).sum().item() == 0, "Conflict mask hit a true target!"

    results = {
        "config": {
            "dataset": DATASET_PATH,
            "vocab_size": vocab_size,
            "vocab_hash": vocab_hash,
            "n_sample": 50000,
            "n_train_total": len(train_decks),
            "n_tr": len(tr_decks),
            "n_val": len(val_decks),
            "n_test": len(test_decks),
            "loo_matched_count": int(matched_mask_np.sum()),
            "loo_matched_frac": round(float(matched_mask_np.mean()), 5),
            "embed_dim": EMBED_DIM,
            "hidden": list(HIDDEN),
            "dropout": DROPOUT,
            "lr": LR,
            "batch_size": BATCH_SIZE,
            "max_epochs": MAX_EPOCHS,
            "patience": PATIENCE,
            "masks_per_deck_per_epoch": MASKS_PER_DECK,
            "seed": SEED,
            "device": str(device),
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "n_anti_synergy_pairs": cooc_stats["n_anti_synergy_pairs"],
        },
        "models": {},
    }

    trained_models = {}

    def eval_and_record(name, net, family, train_meta):
        loo_m = evaluate_loo(
            net, family, X_test_loo, y_test_loo,
            matched_mask_np, freq_bucket_np, conflict_mask, tower_mask, device,
        )
        mc_m = evaluate_multicard(net, family, mc_test_data, conflict_mask, tower_mask, device)
        results["models"][name] = {
            "family": family,
            "train": train_meta,
            "loo": loo_m,
            "multicard": mc_m,
        }
        trained_models[name] = net
        print(
            f"  [EVAL {name}] LOO: Top1={loo_m['top1']:.4f} Top3={loo_m['top3']:.4f} "
            f"Top5={loo_m['top5']:.4f} NLL={loo_m['nll']:.4f} ECE={loo_m['ece']:.4f} "
            f"(Matched={loo_m['matched']['top1']:.4f}, Unmatched={loo_m['unmatched']['top1']:.4f}) | "
            f"MC Mean R@K={mc_m['mean_recall_at_k']:.4f} (k1={mc_m['per_k']['1']['recall_at_k']:.4f}, "
            f"k4={mc_m['per_k']['4']['recall_at_k']:.4f}, k7={mc_m['per_k']['7']['recall_at_k']:.4f}) "
            f"ML-ECE={mc_m['mean_ml_ece']:.4f}",
            flush=True,
        )

    def try_reuse(name, use_card_emb=False):
        entry = prev_models.get(name)
        ckpt_path = CKPT_DIR / f"{name}.pt"
        if entry and entry.get("train", {}).get("stop_reason") == "early_stopping" and ckpt_path.exists():
            ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
            net = DeepSetsNet(use_card_emb=use_card_emb).to(device)
            net.load_state_dict(ckpt["state_dict"])
            net.eval()
            results["models"][name] = entry
            trained_models[name] = net
            print(f"\n=== Reused converged {name} (best_ep={entry['train']['best_epoch']}) ===", flush=True)
            return True
        return False

    # 1. Baseline A: Standard LOO-CE (k=1, no training logit masking)
    if not try_reuse("A_loo_ce"):
        net_a, meta_a = train_loo_model(
            "A_loo_ce", X_tr_loo, y_tr_loo, X_val_loo, y_val_loo,
            conflict_mask, tower_mask, device, use_subs_mask=False,
        )
        eval_and_record("A_loo_ce", net_a, "softmax", meta_a)

    # 2. Variant B: LOO-CE + SUBS Logit Masking (k=1)
    if not try_reuse("B_loo_ce_subs"):
        net_b, meta_b = train_loo_model(
            "B_loo_ce_subs", X_tr_loo, y_tr_loo, X_val_loo, y_val_loo,
            conflict_mask, tower_mask, device, use_subs_mask=True,
        )
        eval_and_record("B_loo_ce_subs", net_b, "softmax", meta_b)

    # 3. Baseline C: Multi-label Vanilla BCE (k=1..7)
    if not try_reuse("C_ml_bce"):
        net_c, meta_c = train_multicard_model(
            "C_ml_bce", tr_cards_np, tr_towers_np, X_val_mc, Y_val_mc, K_val_mc,
            conflict_mask, tower_mask, device, loss_type="bce", use_card_emb=False,
        )
        eval_and_record("C_ml_bce", net_c, "sigmoid", meta_c)

    # 4a. Variant D1: Multi-label ASL (gamma_neg=4, gamma_pos=0, clip=0.05)
    if not try_reuse("D1_ml_asl_g4_c05"):
        net_d1, meta_d1 = train_multicard_model(
            "D1_ml_asl_g4_c05", tr_cards_np, tr_towers_np, X_val_mc, Y_val_mc, K_val_mc,
            conflict_mask, tower_mask, device, loss_type="asl", use_card_emb=False,
            asl_kwargs={"gamma_neg": 4.0, "gamma_pos": 0.0, "clip": 0.05},
        )
        eval_and_record("D1_ml_asl_g4_c05", net_d1, "sigmoid", meta_d1)

    # 4b. Variant D2: Multi-label ASL milder (gamma_neg=2, gamma_pos=0, clip=0.02)
    if not try_reuse("D2_ml_asl_g2_c02"):
        net_d2, meta_d2 = train_multicard_model(
            "D2_ml_asl_g2_c02", tr_cards_np, tr_towers_np, X_val_mc, Y_val_mc, K_val_mc,
            conflict_mask, tower_mask, device, loss_type="asl", use_card_emb=False,
            asl_kwargs={"gamma_neg": 2.0, "gamma_pos": 0.0, "clip": 0.02},
        )
        eval_and_record("D2_ml_asl_g2_c02", net_d2, "sigmoid", meta_d2)

    # 5a. Variant E: Unified Orderless NADE / PAL-N (without cardinality embedding)
    if not try_reuse("E_orderless_nade"):
        net_e, meta_e = train_multicard_model(
            "E_orderless_nade", tr_cards_np, tr_towers_np, X_val_mc, Y_val_mc, K_val_mc,
            conflict_mask, tower_mask, device, loss_type="pal_n", use_card_emb=False,
        )
        eval_and_record("E_orderless_nade", net_e, "softmax", meta_e)

    # 5b. Variant E+k: Unified Orderless NADE / PAL-N + learned cardinality embedding for k
    if not try_reuse("E_orderless_nade_kemb", use_card_emb=True):
        net_ek, meta_ek = train_multicard_model(
            "E_orderless_nade_kemb", tr_cards_np, tr_towers_np, X_val_mc, Y_val_mc, K_val_mc,
            conflict_mask, tower_mask, device, loss_type="pal_n", use_card_emb=True,
        )
        eval_and_record("E_orderless_nade_kemb", net_ek, "softmax", meta_ek)

    # 6. Iterative Unmasking / Joint Decoding Study on the better Variant E model
    e_score = results["models"]["E_orderless_nade"]["multicard"]["mean_recall_at_k"]
    ek_score = results["models"]["E_orderless_nade_kemb"]["multicard"]["mean_recall_at_k"]
    best_e_name = "E_orderless_nade_kemb" if ek_score >= e_score else "E_orderless_nade"
    other_e_name = "E_orderless_nade" if best_e_name == "E_orderless_nade_kemb" else "E_orderless_nade_kemb"
    print(f"\nSelected {best_e_name} (Mean R@K={max(e_score, ek_score):.4f}) for full Task 6 study.", flush=True)

    results["decoding_study"] = run_iterative_decoding_study(
        trained_models[best_e_name], best_e_name, mc_test_data, cooc_stats,
        conflict_mask, tower_mask, device, n_subset=2000,
    )

    # Also record a quick greedy vs single-shot check on the other E variant for completeness
    other_quick = {}
    for k in [2, 3, 4, 5]:
        X_full, hid_full = mc_test_data[k]
        n_rev = 8 - k
        rev_full = [X_full[i, :n_rev].tolist() for i in range(len(X_full))]
        ss_o, _, _ = decode_single_shot(trained_models[other_e_name], X_full, k, conflict_mask, tower_mask, device)
        gr_o = decode_greedy_unmask(trained_models[other_e_name], X_full, k, conflict_mask, tower_mask, device)
        other_quick[str(k)] = {
            "single_shot": evaluate_predicted_sets(ss_o, rev_full, hid_full, cooc_stats),
            "greedy_unmask": evaluate_predicted_sets(gr_o, rev_full, hid_full, cooc_stats),
        }
    results["decoding_study_other_e"] = {"model": other_e_name, "full_10k": other_quick}

    results["total_wall_time_s"] = round(time.time() - t_start, 2)
    out_json = OUT_DIR / "results.json"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved all results to {out_json} (total time: {results['total_wall_time_s']}s)", flush=True)


if __name__ == "__main__":
    main()

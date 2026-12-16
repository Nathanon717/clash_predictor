"""
Experiment 01: EASE^R Closed-Form Baseline & Empirical Bayes Ceiling / Dataset Diagnostics
===========================================================================================
Investigates Actionable Items #1 (EASE^R, Steck WWW 2019) and #6 (Empirical Bayes Ceiling
& Dataset Diagnostics) from the clash_predictor literature knowledge base.

Follows the canonical shared benchmark protocol:
  - Dataset: 200k_evo.json.gz (199,951 clean decks)
  - 50k canonical split: random.Random(42).sample(decks, 50000) -> deck_split(test_frac=0.2, seed=42)
    (40,000 train / 10,000 test)
  - Full 200k split: deck_split(decks, test_frac=0.2, seed=42)
    (159,961 train / 39,990 test)
  - Strict candidate masking: revealed cards, base/Evo conflict tokens, and tower troop tokens
  - LOO (k=1, all 8*N_test rows): Top-1, Top-3, Top-5, NLL, ECE (10-bin),
    plus stratified Matched vs Unmatched by 7-card cards-only exact match in train_decks
  - Multi-card Recall@K (k=1..7) with deterministic np.random.default_rng(9999)
"""

import json
import math
import random
import sys
import time
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.sparse import csr_matrix

# Ensure worktree clash_predictor is importable
WORKTREE_ROOT = Path(r"C:\stuff\dev\clash_predictor\.worktrees\literature")
sys.path.insert(0, str(WORKTREE_ROOT))

from clash_predictor.data.dataset import clean, deck_split, dedupe, load_dataset
from clash_predictor.vocab import (
    all_playing_cards,
    all_tower_troops,
    evolvable_cards,
    full_vocab,
    idx_to_token,
    playable_tokens,
    strip_evo,
    token_to_idx,
    vocab_hash,
    vocab_size,
)

DATASET_PATH = Path(r"C:\stuff\dev\clash_predictor\data\datasets\200k_evo.json.gz")
OUT_DIR = WORKTREE_ROOT / "literature" / "experiments" / "exp01_easer_and_ceiling"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------------------- #
# Vocabulary & Candidate Masking Helpers
# --------------------------------------------------------------------------- #

TOWER_INDICES = np.array(
    sorted(token_to_idx[t] for t in all_tower_troops), dtype=np.int64
)
PLAYABLE_INDICES = np.array(
    sorted(token_to_idx[c] for c in playable_tokens), dtype=np.int64
)
TOWER_TO_LOCAL = {int(idx): i for i, idx in enumerate(TOWER_INDICES)}

# For each playing-card token index, list all token indices sharing its base card
# (i.e., itself + Evo/base conflict token if one exists).
_BASE_TO_INDICES = defaultdict(list)
for _i, _tok in enumerate(full_vocab):
    if _tok in playable_tokens:
        _BASE_TO_INDICES[strip_evo(_tok)].append(_i)

CONFLICT_MASK = np.zeros((vocab_size, vocab_size), dtype=bool)
for _i, _tok in enumerate(full_vocab):
    if _tok in playable_tokens:
        for _j in _BASE_TO_INDICES[strip_evo(_tok)]:
            CONFLICT_MASK[_i, _j] = True
# Tower troops are always masked out from candidate predictions
BASE_INVALID_MASK = np.zeros(vocab_size, dtype=bool)
BASE_INVALID_MASK[TOWER_INDICES] = True


def decks_to_arrays(decks):
    """Convert deck dicts to sorted card index matrix (N, 8) and tower index vector (N,).

    Note: Preserves original card order in `cards_raw` for exact LOO / permutation indexing,
    and provides `cards_sorted` for fast subset key packing.
    """
    n = len(decks)
    cards_raw = np.empty((n, 8), dtype=np.int64)
    towers = np.empty(n, dtype=np.int64)
    for r, d in enumerate(decks):
        cards_raw[r] = [token_to_idx[c] for c in d["cards"]]
        towers[r] = token_to_idx[d["tower_troop"]]
    cards_sorted = np.sort(cards_raw, axis=1)
    return cards_raw, cards_sorted, towers


def pack_sorted_u64(arr):
    """Pack sorted uint8-range card indices of shape (..., m), m <= 8, into uint64."""
    arr_u64 = arr.astype(np.uint64)
    m = arr_u64.shape[-1]
    out = np.zeros(arr_u64.shape[:-1], dtype=np.uint64)
    for j in range(m):
        out |= arr_u64[..., j] << np.uint64(8 * j)
    return out


def pack_prefix7_keys(cards_sorted, towers=None):
    """Return (N, 8) uint64 keys for the 8 leave-one-out 7-card prefixes.

    Column i drops cards_sorted[:, i]. If towers is given, encodes local tower id (0..3)
    in bits 56..57.
    """
    n = cards_sorted.shape[0]
    keys = np.empty((n, 8), dtype=np.uint64)
    for i in range(8):
        cols = [j for j in range(8) if j != i]
        keys[:, i] = pack_sorted_u64(cards_sorted[:, cols])
    if towers is not None:
        t_local = np.array([TOWER_TO_LOCAL[int(t)] for t in towers], dtype=np.uint64)
        keys |= t_local[:, None] << np.uint64(56)
    return keys


def pack_prefix7_for_raw_order(cards_raw, towers=None):
    """Return (N, 8) uint64 keys matching the raw card order (row r, col i drops cards_raw[r, i])."""
    n = cards_raw.shape[0]
    keys = np.empty((n, 8), dtype=np.uint64)
    for i in range(8):
        cols = [j for j in range(8) if j != i]
        sub = np.sort(cards_raw[:, cols], axis=1)
        keys[:, i] = pack_sorted_u64(sub)
    if towers is not None:
        t_local = np.array([TOWER_TO_LOCAL[int(t)] for t in towers], dtype=np.uint64)
        keys |= t_local[:, None] << np.uint64(56)
    return keys


def pack_subsets6_keys(cards_sorted, towers=None):
    """Return (N, 28) uint64 keys for all 6-card subsets of each 8-card deck."""
    n = cards_sorted.shape[0]
    combos = list(combinations(range(8), 6))
    keys = np.empty((n, len(combos)), dtype=np.uint64)
    for idx, cols in enumerate(combos):
        keys[:, idx] = pack_sorted_u64(cards_sorted[:, list(cols)])
    if towers is not None:
        t_local = np.array([TOWER_TO_LOCAL[int(t)] for t in towers], dtype=np.uint64)
        keys |= t_local[:, None] << np.uint64(56)
    return keys


def pack_prefix7_sub6_keys(cards_raw, towers=None):
    """For each LOO 7-card context (N, 8), return its 7 6-card subkeys: shape (N, 8, 7)."""
    n = cards_raw.shape[0]
    sub_combos = list(combinations(range(7), 6))
    out = np.empty((n, 8, 7), dtype=np.uint64)
    t_shift = None
    if towers is not None:
        t_local = np.array([TOWER_TO_LOCAL[int(t)] for t in towers], dtype=np.uint64)
        t_shift = t_local << np.uint64(56)
    for i in range(8):
        cols = [j for j in range(8) if j != i]
        sub7 = np.sort(cards_raw[:, cols], axis=1)
        for s_idx, scols in enumerate(sub_combos):
            k6 = pack_sorted_u64(sub7[:, list(scols)])
            if t_shift is not None:
                k6 |= t_shift
            out[:, i, s_idx] = k6
    return out


def unpack_prefix7_key(key):
    """Unpack a cards-only uint64 7-card prefix key back into card names."""
    k = int(key)
    cards = []
    for j in range(7):
        idx = (k >> (8 * j)) & 0xFF
        cards.append(idx_to_token[idx])
    return cards


def isin_sorted(query, sorted_ref):
    """Fast membership test against a sorted 1-D uint64 array."""
    if len(sorted_ref) == 0:
        return np.zeros(query.shape, dtype=bool)
    flat = query.ravel()
    pos = np.searchsorted(sorted_ref, flat)
    pos_clipped = np.minimum(pos, len(sorted_ref) - 1)
    res = (pos < len(sorted_ref)) & (sorted_ref[pos_clipped] == flat)
    return res.reshape(query.shape)


def count_in_sorted(query, sorted_ref):
    """Fast exact occurrence count of each element of `query` in sorted 1-D array `sorted_ref`."""
    flat = query.ravel()
    lo = np.searchsorted(sorted_ref, flat, side="left")
    hi = np.searchsorted(sorted_ref, flat, side="right")
    return (hi - lo).reshape(query.shape)


# --------------------------------------------------------------------------- #
# Part 1: Empirical Bayes Ceiling & Dataset Diagnostics
# --------------------------------------------------------------------------- #

def deck_uniqueness_stats(cards_sorted, towers):
    """Compute uniqueness, singleton rate, and concentration stats (cards-only & cards+tower)."""
    n = len(cards_sorted)
    key8 = pack_sorted_u64(cards_sorted)

    def _summarize(counts):
        u = len(counts)
        c_sorted = np.sort(counts)[::-1]
        singletons = int(np.sum(c_sorted == 1))
        return {
            "n_decks": int(n),
            "n_unique": int(u),
            "uniqueness_ratio": float(u / n),
            "n_singletons": singletons,
            "singleton_rate_instances": float(singletons / n),
            "singleton_rate_unique": float(singletons / u),
            "top10_share": float(c_sorted[:10].sum() / n),
            "top100_share": float(c_sorted[:100].sum() / n),
            "top1000_share": float(c_sorted[:1000].sum() / n),
            "decks_ge_2": int(np.sum(c_sorted >= 2)),
            "decks_ge_5": int(np.sum(c_sorted >= 5)),
            "decks_ge_10": int(np.sum(c_sorted >= 10)),
            "decks_ge_50": int(np.sum(c_sorted >= 50)),
            "decks_ge_100": int(np.sum(c_sorted >= 100)),
            "max_deck_freq": int(c_sorted[0]),
            "max_deck_share": float(c_sorted[0] / n),
        }

    # Cards-only
    uniq_k8, counts_cards = np.unique(key8, return_counts=True)
    res_cards = _summarize(counts_cards)
    top_idx = int(np.argmax(counts_cards))
    top_row = int(np.where(key8 == uniq_k8[top_idx])[0][0])
    res_cards["most_common_deck"] = [idx_to_token[int(c)] for c in cards_sorted[top_row]]

    # Cards + tower
    dt = np.dtype([("k", np.uint64), ("t", np.uint8)])
    pairs = np.empty(n, dtype=dt)
    pairs["k"] = key8
    pairs["t"] = np.array([TOWER_TO_LOCAL[int(t)] for t in towers], dtype=np.uint8)
    uniq_p, counts_ct = np.unique(pairs, return_counts=True)
    res_ct = _summarize(counts_ct)
    top_ct_idx = int(np.argmax(counts_ct))
    top_ct_row = int(np.where(pairs == uniq_p[top_ct_idx])[0][0])
    res_ct["most_common_deck"] = {
        "cards": [idx_to_token[int(c)] for c in cards_sorted[top_ct_row]],
        "tower_troop": idx_to_token[int(towers[top_ct_row])],
    }

    return {"cards_only": res_cards, "cards_plus_tower": res_ct}


def prefix_coverage_diagnostics(train_cards_sorted, train_towers, test_cards_raw, test_cards_sorted, test_towers):
    """Exact 8/8 deck overlap, 7/7 prefix match coverage, and 6/7 simplicial neighbor coverage."""
    out = {}

    # Exact 8/8 test deck overlap in train
    tr_k8 = np.sort(pack_sorted_u64(train_cards_sorted))
    te_k8 = pack_sorted_u64(test_cards_sorted)
    out["exact_8of8_deck_overlap_cards_only"] = float(isin_sorted(te_k8, tr_k8).mean())

    dt = np.dtype([("k", np.uint64), ("t", np.uint8)])
    tr_ct8 = np.empty(len(train_cards_sorted), dtype=dt)
    tr_ct8["k"] = pack_sorted_u64(train_cards_sorted)
    tr_ct8["t"] = [TOWER_TO_LOCAL[int(t)] for t in train_towers]
    tr_ct8.sort()
    te_ct8 = np.empty(len(test_cards_sorted), dtype=dt)
    te_ct8["k"] = te_k8
    te_ct8["t"] = [TOWER_TO_LOCAL[int(t)] for t in test_towers]
    # Use searchsorted on structured array
    pos = np.searchsorted(tr_ct8, te_ct8)
    pos_c = np.minimum(pos, len(tr_ct8) - 1)
    out["exact_8of8_deck_overlap_cards_plus_tower"] = float(
        ((pos < len(tr_ct8)) & (tr_ct8[pos_c] == te_ct8)).mean()
    )

    for mode, use_tower in [("cards_only", False), ("cards_plus_tower", True)]:
        tr_t = train_towers if use_tower else None
        te_t = test_towers if use_tower else None

        # 7-of-7 train index (sorted with duplicates so we get exact match counts)
        tr_k7 = pack_prefix7_keys(train_cards_sorted, tr_t).ravel()
        tr_k7.sort()

        te_k7 = pack_prefix7_for_raw_order(test_cards_raw, te_t)  # (N_test, 8)
        counts7 = count_in_sorted(te_k7, tr_k7)  # (N_test, 8)
        matched7 = counts7 >= 1

        # 6-of-7 simplicial neighbor train index
        tr_k6_uniq = np.unique(pack_subsets6_keys(train_cards_sorted, tr_t).ravel())
        te_sub6 = pack_prefix7_sub6_keys(test_cards_raw, te_t)  # (N_test, 8, 7)
        has6_any = isin_sorted(te_sub6, tr_k6_uniq).any(axis=2)  # (N_test, 8)

        # Note: every 7/7 match automatically implies a 6/7 match!
        assert np.all(has6_any[matched7]), "Every 7/7 match must also be a 6/7 match!"
        only6 = has6_any & (~matched7)
        neither = ~has6_any

        unmatched7 = ~matched7
        rescue_rate = float(only6.sum() / unmatched7.sum()) if unmatched7.sum() > 0 else 0.0

        # Also check 5-of-7 coverage for unmatched contexts (fast: check all C(7,5)=21 5-subsets
        # ONLY for contexts unmatched at 6/7, against train's C(8,5)=56 5-subsets)
        tr_combos5 = list(combinations(range(8), 5))
        tr_k5_list = [pack_sorted_u64(train_cards_sorted[:, list(c)]) for c in tr_combos5]
        tr_k5 = np.concatenate(tr_k5_list)
        if use_tower:
            t_loc = np.array([TOWER_TO_LOCAL[int(t)] for t in train_towers], dtype=np.uint64)
            tr_k5 |= np.tile(t_loc, len(tr_combos5)) << np.uint64(56)
        tr_k5_uniq = np.unique(tr_k5)

        has5_any = has6_any.copy()
        n_rem_idx = np.argwhere(neither)
        if len(n_rem_idx) > 0:
            combos5_of_7 = list(combinations(range(7), 5))
            rem_cards7 = np.empty((len(n_rem_idx), 7), dtype=np.int64)
            rem_t = np.empty(len(n_rem_idx), dtype=np.uint64)
            for idx_r, (d_i, drop_i) in enumerate(n_rem_idx):
                cols = [j for j in range(8) if j != drop_i]
                rem_cards7[idx_r] = np.sort(test_cards_raw[d_i, cols])
                if use_tower:
                    rem_t[idx_r] = np.uint64(TOWER_TO_LOCAL[int(test_towers[d_i])]) << np.uint64(56)
            found5 = np.zeros(len(n_rem_idx), dtype=bool)
            for sc5 in combos5_of_7:
                k5 = pack_sorted_u64(rem_cards7[:, list(sc5)])
                if use_tower:
                    k5 |= rem_t
                found5 |= isin_sorted(k5, tr_k5_uniq)
            has5_any[n_rem_idx[:, 0], n_rem_idx[:, 1]] = found5

        c_flat = counts7.ravel()
        out[mode] = {
            "n_test_loo_rows": int(c_flat.size),
            "exact_7of7_coverage": float(matched7.mean()),
            "at_least_6of7_coverage": float(has6_any.mean()),
            "only_6of7_coverage": float(only6.mean()),
            "unmatched_7of7_rescued_by_6of7_rate": rescue_rate,
            "at_least_5of7_coverage": float(has5_any.mean()),
            "unmatched_even_at_6of7_rate": float(neither.mean()),
            "unmatched_even_at_5of7_rate": float((~has5_any).mean()),
            "match7_count_ge_2": float((c_flat >= 2).mean()),
            "match7_count_ge_5": float((c_flat >= 5).mean()),
            "match7_count_ge_10": float((c_flat >= 10).mean()),
            "match7_count_ge_20": float((c_flat >= 20).mean()),
            "match7_count_ge_50": float((c_flat >= 50).mean()),
            "match7_count_ge_100": float((c_flat >= 100).mean()),
            "match7_count_distribution": {
                "0": float((c_flat == 0).mean()),
                "1": float((c_flat == 1).mean()),
                "2_to_4": float(((c_flat >= 2) & (c_flat <= 4)).mean()),
                "5_to_9": float(((c_flat >= 5) & (c_flat <= 9)).mean()),
                "10_to_19": float(((c_flat >= 10) & (c_flat <= 19)).mean()),
                "20_to_49": float(((c_flat >= 20) & (c_flat <= 49)).mean()),
                "50_plus": float((c_flat >= 50).mean()),
            },
        }
    return out


def compute_empirical_bayes_ceiling(cards_sorted, towers, use_tower=False, thresholds=(2, 5, 10, 20, 50, 100)):
    """Compute empirical conditional entropy H(c8|S) and Bayes-optimal Top-1/3/5 ceilings.

    Vectorized over all 8*N leave-one-out pairs (S, c8).
    """
    n_decks = cards_sorted.shape[0]
    total_rows = n_decks * 8
    t_arg = towers if use_tower else None
    keys7 = pack_prefix7_keys(cards_sorted, t_arg).ravel()  # (8*N,)
    targets = cards_sorted.ravel().astype(np.int64)         # target for col i is cards_sorted[:, i]

    # Sort by (keys7, targets)
    order = np.lexsort((targets, keys7))
    k_s = keys7[order]
    t_s = targets[order]

    # Find distinct (key7, target) pairs and their counts
    pair_change = np.empty(total_rows, dtype=bool)
    pair_change[0] = True
    pair_change[1:] = (k_s[1:] != k_s[:-1]) | (t_s[1:] != t_s[:-1])
    pair_starts = np.flatnonzero(pair_change)
    pair_counts = np.diff(np.append(pair_starts, total_rows))
    pair_keys = k_s[pair_starts]
    pair_targets = t_s[pair_starts]

    # Group pair_counts by distinct key7
    key_change = np.empty(len(pair_keys), dtype=bool)
    key_change[0] = True
    key_change[1:] = pair_keys[1:] != pair_keys[:-1]
    key_starts = np.flatnonzero(key_change)
    key_ends = np.append(key_starts[1:], len(pair_keys))
    n_shells = len(key_starts)

    # Per-shell total occurrences n(S) and distinct 8th cards K(S)
    shell_n = np.add.reduceat(pair_counts, key_starts)
    shell_k = key_ends - key_starts
    shell_keys = pair_keys[key_starts]

    # Compute per-shell entropy H, Miller-Madow H, and top-1/top-3/top-5 mass
    # Repeat shell_n to align with each (key, target) pair
    pair_shell_n = np.repeat(shell_n, shell_k)
    p = pair_counts / pair_shell_n
    neg_p_log_p = -p * np.log(p)
    shell_H = np.add.reduceat(neg_p_log_p, key_starts)
    shell_H_mm = shell_H + (shell_k - 1.0) / (2.0 * shell_n)

    # Top-1 is fast via reduceat(maximum)
    shell_top1 = np.maximum.reduceat(p, key_starts)

    # Top-3 and Top-5: fast loop only over shells with K > 1 (or K >= 2)
    shell_top3 = np.ones(n_shells, dtype=np.float64)
    shell_top5 = np.ones(n_shells, dtype=np.float64)
    multi_k3 = np.flatnonzero(shell_k > 3)
    for s in multi_k3:
        ps = np.sort(p[key_starts[s]:key_ends[s]])
        shell_top3[s] = ps[-3:].sum()
        if shell_k[s] > 5:
            shell_top5[s] = ps[-5:].sum()

    results = {
        "total_loo_rows": int(total_rows),
        "total_distinct_shells": int(n_shells),
        "singleton_shells_frac_rows": float(shell_n[shell_n == 1].sum() / total_rows),
        "singleton_shells_frac_distinct": float((shell_n == 1).mean()),
        "by_threshold": {},
    }

    for thr in thresholds:
        mask = shell_n >= thr
        if not np.any(mask):
            continue
        w = shell_n[mask].astype(np.float64)
        w_sum = w.sum()
        h_w = float(np.sum(w * shell_H[mask]) / w_sum)
        h_mm_w = float(np.sum(w * shell_H_mm[mask]) / w_sum)
        t1_w = float(np.sum(w * shell_top1[mask]) / w_sum)
        t3_w = float(np.sum(w * shell_top3[mask]) / w_sum)
        t5_w = float(np.sum(w * shell_top5[mask]) / w_sum)
        k_w = float(np.sum(w * shell_k[mask]) / w_sum)

        results["by_threshold"][f"ge_{thr}"] = {
            "min_count": int(thr),
            "n_distinct_shells": int(mask.sum()),
            "n_instances": int(w_sum),
            "instance_coverage": float(w_sum / total_rows),
            "weighted": {
                "H_nats": h_w,
                "H_bits": float(h_w / math.log(2)),
                "H_miller_madow_nats": h_mm_w,
                "H_miller_madow_bits": float(h_mm_w / math.log(2)),
                "perplexity": float(math.exp(h_w)),
                "perplexity_mm": float(math.exp(h_mm_w)),
                "bayes_top1": t1_w,
                "bayes_top3": t3_w,
                "bayes_top5": t5_w,
                "mean_distinct_c8": k_w,
            },
            "unweighted_macro": {
                "H_nats": float(shell_H[mask].mean()),
                "H_bits": float(shell_H[mask].mean() / math.log(2)),
                "H_miller_madow_nats": float(shell_H_mm[mask].mean()),
                "bayes_top1": float(shell_top1[mask].mean()),
                "bayes_top3": float(shell_top3[mask].mean()),
                "bayes_top5": float(shell_top5[mask].mean()),
                "mean_distinct_c8": float(shell_k[mask].mean()),
            },
        }

    # Return auxiliary arrays for detailed inspection (only used on full 200k)
    aux = {
        "shell_keys": shell_keys,
        "shell_n": shell_n,
        "shell_k": shell_k,
        "shell_H": shell_H,
        "shell_top1": shell_top1,
        "shell_top3": shell_top3,
        "shell_top5": shell_top5,
        "key_starts": key_starts,
        "key_ends": key_ends,
        "pair_targets": pair_targets,
        "pair_counts": pair_counts,
    }
    return results, aux


def tower_conditioning_matched_support(cards_sorted, towers, thresholds=(5, 10, 20, 50)):
    """Apples-to-apples comparison of H(c8|S) vs H(c8|S, tower) on identical support S.

    Also computes I(c8; tower | S) = H(c8 | S) - H(c8 | S, tower) and identifies concrete
    shells where tower troop flips the optimal 8th card.
    """
    n_decks = cards_sorted.shape[0]
    keys7 = pack_prefix7_keys(cards_sorted, towers=None).ravel()
    t_local = np.repeat(np.array([TOWER_TO_LOCAL[int(t)] for t in towers], dtype=np.int64), 8)
    targets = cards_sorted.ravel().astype(np.int64)

    # Sort by keys7
    order = np.argsort(keys7, kind="mergesort")
    k_s = keys7[order]
    t_s = t_local[order]
    y_s = targets[order]

    change = np.empty(len(k_s), dtype=bool)
    change[0] = True
    change[1:] = k_s[1:] != k_s[:-1]
    starts = np.flatnonzero(change)
    ends = np.append(starts[1:], len(k_s))
    counts = ends - starts

    out = {}
    tower_flip_examples = []

    for thr in thresholds:
        sel = np.flatnonzero(counts >= thr)
        total_w = 0
        sum_h_no_t = 0.0
        sum_h_with_t = 0.0
        sum_t1_no_t = 0.0
        sum_t1_with_t = 0.0
        sum_t3_no_t = 0.0
        sum_t3_with_t = 0.0
        multi_tower_shells = 0
        multi_tower_instances = 0
        multi_tower_mi_sum = 0.0
        multi_tower_t1_gain_sum = 0.0

        for s_idx in sel:
            lo, hi = starts[s_idx], ends[s_idx]
            n = hi - lo
            ys = y_s[lo:hi]
            ts = t_s[lo:hi]

            # Marginal over tower: P(c8 | S)
            _, c_y = np.unique(ys, return_counts=True)
            p_y = c_y / n
            h_no = float(-np.sum(p_y * np.log(p_y)))
            p_y_sorted = np.sort(p_y)[::-1]
            t1_no = float(p_y_sorted[0])
            t3_no = float(p_y_sorted[:3].sum())

            # Conditional on tower: E_tau [ H(c8 | S, tau) ]
            uniq_t = np.unique(ts)
            if len(uniq_t) == 1:
                h_wt = h_no
                t1_wt = t1_no
                t3_wt = t3_no
            else:
                multi_tower_shells += 1
                multi_tower_instances += n
                h_wt = 0.0
                t1_wt = 0.0
                t3_wt = 0.0
                per_tower_top = {}
                for tv in uniq_t:
                    sub_y = ys[ts == tv]
                    nt = len(sub_y)
                    u_yt, c_yt = np.unique(sub_y, return_counts=True)
                    p_yt = c_yt / nt
                    h_wt += (nt / n) * float(-np.sum(p_yt * np.log(p_yt)))
                    ord_yt = np.argsort(c_yt)[::-1]
                    t1_wt += (nt / n) * float(p_yt[ord_yt[0]])
                    t3_wt += (nt / n) * float(p_yt[ord_yt[:3]].sum())
                    per_tower_top[int(tv)] = (
                        nt,
                        idx_to_token[int(u_yt[ord_yt[0]])],
                        float(p_yt[ord_yt[0]]),
                    )
                multi_tower_mi_sum += n * (h_no - h_wt)
                multi_tower_t1_gain_sum += n * (t1_wt - t1_no)

                # Collect interesting tower-flip examples at thr == 50
                if thr == 50 and n >= 100:
                    # Check if two towers with >= 15 instances each disagree on top card
                    big_towers = {tv: info for tv, info in per_tower_top.items() if info[0] >= 15}
                    if len(big_towers) >= 2:
                        top_cards = {info[1] for info in big_towers.values()}
                        if len(top_cards) >= 2:
                            tower_flip_examples.append({
                                "shell_cards": unpack_prefix7_key(k_s[lo]),
                                "total_count": int(n),
                                "mi_nats": float(h_no - h_wt),
                                "top1_gain": float(t1_wt - t1_no),
                                "by_tower": {
                                    idx_to_token[int(TOWER_INDICES[tv])]: {
                                        "count": info[0],
                                        "top_card": info[1],
                                        "top_prob": info[2],
                                    }
                                    for tv, info in sorted(big_towers.items(), key=lambda kv: -kv[1][0])
                                },
                            })

            total_w += n
            sum_h_no_t += n * h_no
            sum_h_with_t += n * h_wt
            sum_t1_no_t += n * t1_no
            sum_t1_with_t += n * t1_wt
            sum_t3_no_t += n * t3_no
            sum_t3_with_t += n * t3_wt

        out[f"ge_{thr}"] = {
            "n_shells": int(len(sel)),
            "n_instances": int(total_w),
            "H_no_tower_nats": float(sum_h_no_t / total_w),
            "H_with_tower_nats": float(sum_h_with_t / total_w),
            "MI_c8_tower_given_S_nats": float((sum_h_no_t - sum_h_with_t) / total_w),
            "MI_c8_tower_given_S_bits": float((sum_h_no_t - sum_h_with_t) / total_w / math.log(2)),
            "bayes_top1_no_tower": float(sum_t1_no_t / total_w),
            "bayes_top1_with_tower": float(sum_t1_with_t / total_w),
            "bayes_top1_gain": float((sum_t1_with_t - sum_t1_no_t) / total_w),
            "bayes_top3_no_tower": float(sum_t3_no_t / total_w),
            "bayes_top3_with_tower": float(sum_t3_with_t / total_w),
            "multi_tower_shells_frac": float(multi_tower_shells / max(len(sel), 1)),
            "multi_tower_instances_frac": float(multi_tower_instances / max(total_w, 1)),
            "multi_tower_subset_MI_nats": float(
                multi_tower_mi_sum / max(multi_tower_instances, 1)
            ),
            "multi_tower_subset_top1_gain": float(
                multi_tower_t1_gain_sum / max(multi_tower_instances, 1)
            ),
        }

    tower_flip_examples.sort(key=lambda x: (-x["top1_gain"], -x["total_count"]))
    return out, tower_flip_examples[:8]


def heldout_empirical_oracle(train_cards_sorted, train_towers, test_cards_raw, test_towers, use_tower=False):
    """Unbiased held-out empirical Bayes oracle: rank by train empirical P(c8|S), evaluate on test.

    Stratified by train match count n_train(S) to bracket the true Bayes ceiling against
    the optimistic in-sample plug-in bound.
    """
    tr_t = train_towers if use_tower else None
    te_t = test_towers if use_tower else None

    tr_keys = pack_prefix7_keys(train_cards_sorted, tr_t).ravel()
    tr_targets = train_cards_sorted.ravel().astype(np.int64)

    # Build lookup: key7 -> Counter(target)
    # Use sorted numpy arrays for speed
    order = np.lexsort((tr_targets, tr_keys))
    k_s = tr_keys[order]
    t_s = tr_targets[order]

    pair_change = np.empty(len(k_s), dtype=bool)
    pair_change[0] = True
    pair_change[1:] = (k_s[1:] != k_s[:-1]) | (t_s[1:] != t_s[:-1])
    p_starts = np.flatnonzero(pair_change)
    p_counts = np.diff(np.append(p_starts, len(k_s)))
    p_keys = k_s[p_starts]
    p_targets = t_s[p_starts]

    key_change = np.empty(len(p_keys), dtype=bool)
    key_change[0] = True
    key_change[1:] = p_keys[1:] != p_keys[:-1]
    k_starts = np.flatnonzero(key_change)
    k_ends = np.append(k_starts[1:], len(p_keys))
    uniq_tr_keys = p_keys[k_starts]
    shell_n = np.add.reduceat(p_counts, k_starts)

    # Test LOO rows
    te_keys = pack_prefix7_for_raw_order(test_cards_raw, te_t).ravel()
    te_targets = test_cards_raw.ravel().astype(np.int64)

    pos = np.searchsorted(uniq_tr_keys, te_keys)
    pos_c = np.minimum(pos, len(uniq_tr_keys) - 1)
    matched = (pos < len(uniq_tr_keys)) & (uniq_tr_keys[pos_c] == te_keys)

    n_test = len(te_keys)
    n_train_arr = np.zeros(n_test, dtype=np.int64)
    hit1 = np.zeros(n_test, dtype=bool)
    hit3 = np.zeros(n_test, dtype=bool)
    hit5 = np.zeros(n_test, dtype=bool)

    matched_idxs = np.flatnonzero(matched)
    # Cache top-5 targets per matched unique train shell
    top5_cache = {}
    for idx in matched_idxs:
        sh = int(pos[idx])
        n_train_arr[idx] = int(shell_n[sh])
        top5 = top5_cache.get(sh)
        if top5 is None:
            lo, hi = k_starts[sh], k_ends[sh]
            c_sub = p_counts[lo:hi]
            t_sub = p_targets[lo:hi]
            ord_sub = np.argsort(-c_sub, kind="mergesort")
            top5 = t_sub[ord_sub[:5]]
            top5_cache[sh] = top5
        y = te_targets[idx]
        if y == top5[0]:
            hit1[idx] = True
            hit3[idx] = True
            hit5[idx] = True
        elif y in top5[:3]:
            hit3[idx] = True
            hit5[idx] = True
        elif y in top5:
            hit5[idx] = True

    def _slice_stats(mask):
        cnt = int(mask.sum())
        if cnt == 0:
            return {"n_rows": 0}
        return {
            "n_rows": cnt,
            "frac_of_test": float(cnt / n_test),
            "top1": float(hit1[mask].mean()),
            "top3": float(hit3[mask].mean()),
            "top5": float(hit5[mask].mean()),
        }

    return {
        "cumulative": {
            f"ge_{thr}": _slice_stats(n_train_arr >= thr)
            for thr in (1, 2, 5, 10, 20, 50, 100)
        },
        "buckets": {
            "eq_1": _slice_stats(n_train_arr == 1),
            "2_to_4": _slice_stats((n_train_arr >= 2) & (n_train_arr <= 4)),
            "5_to_9": _slice_stats((n_train_arr >= 5) & (n_train_arr <= 9)),
            "10_to_19": _slice_stats((n_train_arr >= 10) & (n_train_arr <= 19)),
            "20_to_49": _slice_stats((n_train_arr >= 20) & (n_train_arr <= 49)),
            "ge_50": _slice_stats(n_train_arr >= 50),
        },
    }


def extract_example_shells(aux, min_count_ambig=100, min_count_locked=500, top_n=12):
    """Extract concrete high-frequency ambiguous (flex-slot) shells and locked meta shells."""
    shell_n = aux["shell_n"]
    shell_H = aux["shell_H"]
    shell_keys = aux["shell_keys"]
    shell_k = aux["shell_k"]
    shell_top1 = aux["shell_top1"]
    shell_top3 = aux["shell_top3"]
    shell_top5 = aux["shell_top5"]
    key_starts = aux["key_starts"]
    key_ends = aux["key_ends"]
    pair_targets = aux["pair_targets"]
    pair_counts = aux["pair_counts"]

    def _format_shell(s):
        lo, hi = key_starts[s], key_ends[s]
        c_sub = pair_counts[lo:hi]
        t_sub = pair_targets[lo:hi]
        ord_sub = np.argsort(-c_sub)
        n = int(shell_n[s])
        dist = [
            {
                "card": idx_to_token[int(t_sub[j])],
                "count": int(c_sub[j]),
                "prob": float(c_sub[j] / n),
            }
            for j in ord_sub[:8]
        ]
        return {
            "shell_cards": unpack_prefix7_key(shell_keys[s]),
            "count": n,
            "distinct_c8": int(shell_k[s]),
            "H_nats": float(shell_H[s]),
            "H_bits": float(shell_H[s] / math.log(2)),
            "perplexity": float(math.exp(shell_H[s])),
            "bayes_top1": float(shell_top1[s]),
            "bayes_top3": float(shell_top3[s]),
            "bayes_top5": float(shell_top5[s]),
            "top_flex_cards": dist,
        }

    # Ambiguous shells: n >= min_count_ambig, sorted by highest entropy
    cand_ambig = np.flatnonzero(shell_n >= min_count_ambig)
    ord_ambig = cand_ambig[np.argsort(-shell_H[cand_ambig])]
    # Deduplicate shells that share >= 6 cards so we show diverse archetypes
    ambig_examples = []
    seen_card_sets = []
    for s in ord_ambig:
        cset = set(unpack_prefix7_key(shell_keys[s]))
        if any(len(cset & prev) >= 6 for prev in seen_card_sets):
            continue
        seen_card_sets.append(cset)
        ambig_examples.append(_format_shell(int(s)))
        if len(ambig_examples) >= top_n:
            break

    # Also top-5 raw highest-entropy (without archetype dedup) with n >= 200
    cand_200 = np.flatnonzero(shell_n >= 200)
    ord_200 = cand_200[np.argsort(-shell_H[cand_200])]
    ambig_high_freq = [_format_shell(int(s)) for s in ord_200[:6]]

    # Locked shells: n >= min_count_locked, sorted by lowest entropy (highest top-1)
    cand_locked = np.flatnonzero(shell_n >= min_count_locked)
    ord_locked = cand_locked[np.argsort(shell_H[cand_locked])]
    locked_examples = []
    seen_locked = []
    for s in ord_locked:
        cset = set(unpack_prefix7_key(shell_keys[s]))
        if any(len(cset & prev) >= 6 for prev in seen_locked):
            continue
        seen_locked.append(cset)
        locked_examples.append(_format_shell(int(s)))
        if len(locked_examples) >= 5:
            break

    return {
        "ambiguous_diverse_ge100": ambig_examples,
        "ambiguous_top_ge200": ambig_high_freq,
        "locked_diverse_ge500": locked_examples,
    }


# --------------------------------------------------------------------------- #
# Part 2: EASE^R & Linear Baselines + Canonical Evaluation
# --------------------------------------------------------------------------- #

def build_deck_matrix(cards_raw, towers, include_tower=True, include_bias=False, drop_reference_tower=False):
    """Build binary deck matrix X of shape (N, V) or (N, V+1) as float64 CSR.

    When drop_reference_tower=True (requires include_tower=True), omits the reference
    tower troop ('Tower Princess', 91.5% of decks) so the remaining 3 rare tower columns
    do NOT sum to 1 — breaking the exact fixed-cardinality collinearity
    sum(cards) == 8 * sum(towers).
    """
    n = cards_raw.shape[0]
    n_cols = vocab_size + (1 if include_bias else 0)
    if include_tower:
        cols = np.concatenate([cards_raw, towers[:, None]], axis=1)
    else:
        cols = cards_raw
    if include_bias:
        bias_col = np.full((n, 1), vocab_size, dtype=np.int64)
        cols = np.concatenate([cols, bias_col], axis=1)
    k_per_row = cols.shape[1]
    rows = np.repeat(np.arange(n, dtype=np.int64), k_per_row)
    flat_cols = cols.ravel()
    if include_tower and drop_reference_tower:
        ref_idx = token_to_idx["Tower Princess"]
        keep = flat_cols != ref_idx
        rows = rows[keep]
        flat_cols = flat_cols[keep]
    data = np.ones(rows.size, dtype=np.float64)
    return csr_matrix((data, (rows, flat_cols)), shape=(n, n_cols), dtype=np.float64)


def fit_easer_from_gram(G, lam):
    """Exact Steck (WWW 2019) EASE^R closed-form solution from Gram matrix G = X^T X.

    P = (G + lam * I)^-1
    B = I - P @ diag(1 / diag(P)), with diag(B) = 0 exactly.
    Returns B (shape D x D, float64) and inversion time in seconds.
    """
    t0 = time.perf_counter()
    D = G.shape[0]
    A = G.copy()
    A[np.diag_indices(D)] += float(lam)
    P = np.linalg.inv(A)
    dP = np.diag(P)
    B = -P / dP[None, :]
    np.fill_diagonal(B, 0.0)
    t_inv = time.perf_counter() - t0
    return B, t_inv


def fit_cooccurrence_from_gram(G):
    """Naive raw co-occurrence matrix C = X^T X with diag(C) = 0."""
    C = G.copy()
    np.fill_diagonal(C, 0.0)
    return C


def mask_scores_inplace(scores, revealed_cards_2d):
    """Mask out revealed cards, their base/Evo conflicts, and all tower troop tokens (-inf).

    scores: (M, V) float array
    revealed_cards_2d: (M, m) int array of revealed playing card indices
    """
    # Mask tower troops
    scores[:, TOWER_INDICES] = -np.inf
    # Mask revealed cards + base/Evo conflict tokens
    # CONFLICT_MASK[revealed_cards_2d] has shape (M, m, V) -> any(axis=1) is (M, V)
    invalid = CONFLICT_MASK[revealed_cards_2d].any(axis=1)
    scores[invalid] = -np.inf
    return scores


def score_loo_linear(W, cards_raw, towers, include_tower=True, include_bias=False):
    """Compute exact masked LOO scores (N*8, V) for a linear weight matrix W (D, V_or_D).

    Uses linear subtraction trick: (x_deck - e_c) @ W = x_deck @ W - W[c].
    """
    n = cards_raw.shape[0]
    W_v = W[:, :vocab_size]  # target scores are always over vocab_size tokens

    # Full deck score: sum of W rows for all 8 cards (+ tower + bias)
    full_scores = W_v[cards_raw].sum(axis=1)  # (N, V)
    if include_tower:
        full_scores += W_v[towers]
    if include_bias:
        full_scores += W_v[vocab_size]

    # LOO scores: (N, 8, V)
    loo_scores = full_scores[:, None, :] - W_v[cards_raw]  # (N, 8, V)
    loo_scores = loo_scores.reshape(n * 8, vocab_size)

    # Build revealed_cards array (N*8, 7) for exact masking
    rev7 = np.empty((n, 8, 7), dtype=np.int64)
    for i in range(8):
        cols = [j for j in range(8) if j != i]
        rev7[:, i, :] = cards_raw[:, cols]
    rev7 = rev7.reshape(n * 8, 7)

    mask_scores_inplace(loo_scores, rev7)
    targets = cards_raw.ravel()

    # Safety assertion: true target is NEVER masked
    assert np.all(np.isfinite(loo_scores[np.arange(n * 8), targets])), "True target was masked!"
    return loo_scores, targets


def _ece_10bin(probs, y, bins=10):
    """Exact 10-bin ECE matching clash_predictor/experiments/evaluation.py."""
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    correct = (pred == y).astype(np.float64)
    edges = np.linspace(0.0, 1.0, bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf >= lo) & (conf < hi if hi < 1.0 else conf <= hi)
        if m.sum():
            ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(ece)


def _nll_from_logits(masked_logits, y, temp):
    """Compute exact mean NLL (in nats) for softmax(masked_logits / temp) without allocating full prob matrix twice."""
    z = masked_logits / temp
    z_max = np.max(z, axis=1, keepdims=True)
    z_shift = z - z_max
    # exp(-inf) == 0.0
    log_sum_exp = np.log(np.sum(np.exp(z_shift), axis=1))
    target_z = z_shift[np.arange(len(y)), y]
    return float(np.mean(log_sum_exp - target_z))


def fit_temperature(val_masked_logits, val_y):
    """Fit post-hoc scalar temperature T > 0 minimizing validation NLL via Brent's method."""
    # Scale logits internally by robust std of finite entries so log-T search bounds are universal
    finite_vals = val_masked_logits[np.isfinite(val_masked_logits)]
    scale = float(np.std(finite_vals))
    if scale < 1e-12:
        return 1.0
    scaled_logits = val_masked_logits / scale

    def obj(log_t_rel):
        t_rel = math.exp(log_t_rel)
        return _nll_from_logits(scaled_logits, val_y, t_rel)

    res = minimize_scalar(obj, bounds=(-8.0, 8.0), method="bounded", options={"xatol": 1e-4})
    best_T = float(scale * math.exp(res.x))
    return best_T


def eval_loo_metrics(masked_logits, y, temp, matched_mask=None, chunk_size=40000):
    """Evaluate LOO Top-1/3/5, calibrated & uncalibrated NLL & ECE, plus Matched/Unmatched split."""
    n = len(y)
    hit1 = np.empty(n, dtype=bool)
    hit3 = np.empty(n, dtype=bool)
    hit5 = np.empty(n, dtype=bool)
    nll_cal = np.empty(n, dtype=np.float64)
    nll_raw = np.empty(n, dtype=np.float64)
    conf_cal = np.empty(n, dtype=np.float64)
    pred_cal = np.empty(n, dtype=np.int64)
    conf_raw = np.empty(n, dtype=np.float64)
    pred_raw = np.empty(n, dtype=np.int64)

    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        chunk = masked_logits[start:end]
        yc = y[start:end]
        m = end - start
        ar = np.arange(m)

        # Top-5 via argpartition + sort of top 5
        top5_idx = np.argpartition(-chunk, 5, axis=1)[:, :5]
        top5_vals = chunk[ar[:, None], top5_idx]
        ord5 = np.argsort(-top5_vals, axis=1)
        top5 = top5_idx[ar[:, None], ord5]

        hit1[start:end] = top5[:, 0] == yc
        hit3[start:end] = np.any(top5[:, :3] == yc[:, None], axis=1)
        hit5[start:end] = np.any(top5 == yc[:, None], axis=1)

        # Calibrated softmax
        zc = chunk / temp
        zc_max = np.max(zc, axis=1, keepdims=True)
        ec = np.exp(zc - zc_max)
        sum_ec = np.sum(ec, axis=1, keepdims=True)
        pc = ec / sum_ec
        nll_cal[start:end] = -np.log(np.maximum(pc[ar, yc], 1e-15))
        pred_cal[start:end] = pc.argmax(axis=1)
        conf_cal[start:end] = pc.max(axis=1)

        # Uncalibrated (T=1) softmax — guard against extreme logits (e.g., raw co-occurrence)
        zr = chunk
        zr_max = np.max(zr, axis=1, keepdims=True)
        er = np.exp(np.clip(zr - zr_max, -700.0, 0.0))
        sum_er = np.sum(er, axis=1, keepdims=True)
        pr = er / sum_er
        nll_raw[start:end] = -np.log(np.maximum(pr[ar, yc], 1e-15))
        pred_raw[start:end] = pr.argmax(axis=1)
        conf_raw[start:end] = pr.max(axis=1)

    def _ece_from_conf(conf, pred, yt, bins=10):
        correct = (pred == yt).astype(np.float64)
        edges = np.linspace(0.0, 1.0, bins + 1)
        ece = 0.0
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = (conf >= lo) & (conf < hi if hi < 1.0 else conf <= hi)
            if m.sum():
                ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
        return float(ece)

    def _summarize(mask=None):
        if mask is None:
            sl = slice(None)
            cnt = n
        else:
            sl = mask
            cnt = int(mask.sum())
        return {
            "n_rows": cnt,
            "top1": float(hit1[sl].mean()),
            "top3": float(hit3[sl].mean()),
            "top5": float(hit5[sl].mean()),
            "nll_calibrated": float(nll_cal[sl].mean()),
            "ece_calibrated": _ece_from_conf(conf_cal[sl], pred_cal[sl], y[sl]),
            "nll_uncalibrated_T1": float(nll_raw[sl].mean()),
            "ece_uncalibrated_T1": _ece_from_conf(conf_raw[sl], pred_raw[sl], y[sl]),
        }

    res = {
        "temperature": float(temp),
        "overall": _summarize(None),
    }
    if matched_mask is not None:
        res["match_coverage"] = float(matched_mask.mean())
        res["matched"] = _summarize(matched_mask)
        res["unmatched"] = _summarize(~matched_mask)
    return res


def generate_recall_at_k_splits(cards_raw, seed=9999):
    """Canonical deterministic partial-deck evaluation splits for k=1..7.

    Matches exact specification:
      rng = np.random.default_rng(9999)
      for k in 1..7:
        for deck in test_decks:
          perm = rng.permutation(8)
          revealed = cards[perm[:8-k]]
          hidden = cards[perm[8-k:]]
    """
    rng = np.random.default_rng(seed)
    n = cards_raw.shape[0]
    splits = {}
    for k in range(1, 8):
        n_rev = 8 - k
        rev = np.empty((n, n_rev), dtype=np.int64)
        hid = np.empty((n, k), dtype=np.int64)
        for i in range(n):
            perm = rng.permutation(8)
            rev[i] = cards_raw[i, perm[:n_rev]]
            hid[i] = cards_raw[i, perm[n_rev:]]
        splits[k] = (rev, hid)
    return splits


def eval_recall_at_k_linear(W, towers, splits, include_tower=True, include_bias=False):
    """Evaluate Recall@K for k=1..7 on canonical splits for a linear weight matrix W."""
    W_v = W[:, :vocab_size]
    out = {}
    recalls = []
    for k in range(1, 8):
        rev, hid = splits[k]
        n = rev.shape[0]
        scores = W_v[rev].sum(axis=1)  # (N, V)
        if include_tower:
            scores += W_v[towers]
        if include_bias:
            scores += W_v[vocab_size]
        mask_scores_inplace(scores, rev)

        # Top-k valid predictions
        if k == 1:
            topk = np.argmax(scores, axis=1)[:, None]
        else:
            topk = np.argpartition(-scores, k, axis=1)[:, :k]

        # Fraction of k hidden cards appearing in top-k predictions
        # Broadcast compare: (N, k, 1) == (N, 1, k) -> any over pred axis -> mean over hidden axis
        hits = np.any(hid[:, :, None] == topk[:, None, :], axis=2)  # (N, k)
        r_k = float(hits.mean())
        out[f"recall@{k}"] = r_k
        recalls.append(r_k)
    out["mean_recall"] = float(np.mean(recalls))
    return out


def eval_popularity_baseline(train_cards_raw, test_cards_raw, splits, matched_mask):
    """Marginal card popularity baseline (predict most frequent valid playing card)."""
    counts = np.bincount(train_cards_raw.ravel(), minlength=vocab_size).astype(np.float64)
    probs_global = counts / counts.sum()
    # Use log probabilities as logits so softmax(logits) restores exact empirical priors
    log_p = np.log(np.maximum(probs_global, 1e-12))

    # LOO evaluation
    n = test_cards_raw.shape[0]
    scores_loo = np.broadcast_to(log_p, (n * 8, vocab_size)).copy()
    rev7 = np.empty((n, 8, 7), dtype=np.int64)
    for i in range(8):
        cols = [j for j in range(8) if j != i]
        rev7[:, i, :] = test_cards_raw[:, cols]
    mask_scores_inplace(scores_loo, rev7.reshape(n * 8, 7))
    loo_res = eval_loo_metrics(scores_loo, test_cards_raw.ravel(), temp=1.0, matched_mask=matched_mask)

    # Recall@K
    rk_out = {}
    recalls = []
    for k in range(1, 8):
        rev, hid = splits[k]
        sc = np.broadcast_to(log_p, (len(rev), vocab_size)).copy()
        mask_scores_inplace(sc, rev)
        topk = np.argmax(sc, axis=1)[:, None] if k == 1 else np.argpartition(-sc, k, axis=1)[:, :k]
        r_k = float(np.any(hid[:, :, None] == topk[:, None, :], axis=2).mean())
        rk_out[f"recall@{k}"] = r_k
        recalls.append(r_k)
    rk_out["mean_recall"] = float(np.mean(recalls))
    return {"loo": loo_res, "recall_at_k": rk_out}


def inspect_easer_weights(B, card_names):
    """Inspect top positive (complements/synergies) and top negative (substitutes) weights in B."""
    out = {}
    B_play = B[:vocab_size, :vocab_size]
    for name in card_names:
        if name not in token_to_idx:
            continue
        i = token_to_idx[name]
        # B[i, j]: contribution of seeing card i to predicting card j
        row = B_play[i].copy()
        row[TOWER_INDICES] = np.nan
        # Mask itself and base/Evo conflict
        for j in _BASE_TO_INDICES[strip_evo(name)]:
            row[j] = np.nan
        valid_idx = np.flatnonzero(~np.isnan(row))
        vals = row[valid_idx]
        ord_pos = valid_idx[np.argsort(-vals)[:6]]
        ord_neg = valid_idx[np.argsort(vals)[:6]]
        out[name] = {
            "top_complements": [
                {"card": idx_to_token[int(j)], "weight": float(row[j])} for j in ord_pos
            ],
            "top_substitutes": [
                {"card": idx_to_token[int(j)], "weight": float(row[j])} for j in ord_neg
            ],
        }
    return out


def run_easer_suite(
    split_name,
    train_decks,
    test_decks,
    lambdas,
    include_dedup_variants=True,
    include_bias_ablation=False,
):
    """Run full EASE^R sweep, calibration, timing, and baselines on a train/test split."""
    print(f"\n=== Running EASE^R & Linear Baselines on {split_name} "
          f"(train={len(train_decks):,}, test={len(test_decks):,}) ===")

    # Deck-level 90/10 validation slice inside train_decks (no leakage)
    tr_sub_decks, val_decks = deck_split(train_decks, test_frac=0.1, seed=42)
    print(f"  Val split: tr_sub={len(tr_sub_decks):,}, val={len(val_decks):,}")

    # Pre-encode arrays
    tr_full_raw, tr_full_sorted, tr_full_towers = decks_to_arrays(train_decks)
    tr_sub_raw, tr_sub_sorted, tr_sub_towers = decks_to_arrays(tr_sub_decks)
    val_raw, val_sorted, val_towers = decks_to_arrays(val_decks)
    te_raw, te_sorted, te_towers = decks_to_arrays(test_decks)

    # Canonical matched/unmatched mask on test LOO rows (cards-only 7-card exact match in train_decks)
    tr_k7_uniq = np.unique(pack_prefix7_keys(tr_full_sorted, towers=None).ravel())
    te_k7 = pack_prefix7_for_raw_order(te_raw, towers=None).ravel()
    test_matched_mask = isin_sorted(te_k7, tr_k7_uniq)
    print(f"  Test LOO cards-only 7/7 match coverage: {test_matched_mask.mean():.4%}")

    # Deterministic Recall@K splits
    val_splits = generate_recall_at_k_splits(val_raw, seed=9999)
    test_splits = generate_recall_at_k_splits(te_raw, seed=9999)

    # Deduplicated train sets (both for tr_sub and full train)
    tr_sub_dedup_ct = dedupe(tr_sub_decks)
    tr_full_dedup_ct = dedupe(train_decks)

    def _dedupe_cards_only(decks_in):
        seen, out = set(), []
        for d in decks_in:
            k = frozenset(d["cards"])
            if k not in seen:
                seen.add(k)
                out.append(d)
        return out

    tr_sub_dedup_c = _dedupe_cards_only(tr_sub_decks)
    tr_full_dedup_c = _dedupe_cards_only(train_decks)

    # Configure EASE^R variants: (name, use_tower, use_dedup, use_bias, drop_ref_tower)
    variants = [
        ("easer_cards_raw", False, False, False, False),
        ("easer_cards_tower_raw", True, False, False, False),
        ("easer_cards_rare_towers_raw", True, False, False, True),
    ]
    if include_dedup_variants:
        variants.extend([
            ("easer_cards_dedup", False, True, False, False),
            ("easer_cards_tower_dedup", True, True, False, False),
        ])
    if include_bias_ablation:
        variants.append(("easer_cards_bias_raw", False, False, True, False))

    suite_results = {
        "n_train": len(train_decks),
        "n_test": len(test_decks),
        "n_train_dedup_cards_only": len(tr_full_dedup_c),
        "n_train_dedup_cards_tower": len(tr_full_dedup_ct),
        "test_loo_match_coverage_cards_only": float(test_matched_mask.mean()),
        "easer_variants": {},
        "baselines": {},
    }

    best_B_for_inspection = None

    for name, use_tower, use_dedup, use_bias, drop_ref_tower in variants:
        print(f"  -> Variant: {name}")
        if use_dedup:
            sub_d = tr_sub_dedup_ct if use_tower else tr_sub_dedup_c
            full_d = tr_full_dedup_ct if use_tower else tr_full_dedup_c
            sub_raw, _, sub_tow = decks_to_arrays(sub_d)
            full_raw, _, full_tow = decks_to_arrays(full_d)
        else:
            sub_raw, sub_tow = tr_sub_raw, tr_sub_towers
            full_raw, full_tow = tr_full_raw, tr_full_towers

        # Build validation-train Gram matrix
        X_sub = build_deck_matrix(
            sub_raw, sub_tow, include_tower=use_tower, include_bias=use_bias, drop_reference_tower=drop_ref_tower
        )
        G_sub = (X_sub.T @ X_sub).toarray()

        # Sweep lambdas on val_decks
        sweep = []
        best_val_top1 = -1.0
        best_lam = None
        best_val_B = None
        best_recall_lam = None
        best_val_recall = -1.0

        for lam in lambdas:
            B_val, t_inv_val = fit_easer_from_gram(G_sub, lam)
            val_scores, val_y = score_loo_linear(
                B_val, val_raw, val_towers, include_tower=use_tower, include_bias=use_bias
            )
            # Fast val Top-1/3/5
            ar = np.arange(len(val_y))
            top5_i = np.argpartition(-val_scores, 5, axis=1)[:, :5]
            top5_v = val_scores[ar[:, None], top5_i]
            top5 = top5_i[ar[:, None], np.argsort(-top5_v, axis=1)]
            v_top1 = float((top5[:, 0] == val_y).mean())
            v_top3 = float(np.any(top5[:, :3] == val_y[:, None], axis=1).mean())
            v_top5 = float(np.any(top5 == val_y[:, None], axis=1).mean())
            v_rk = eval_recall_at_k_linear(
                B_val, val_towers, val_splits, include_tower=use_tower, include_bias=use_bias
            )
            sweep.append({
                "lambda": lam,
                "val_top1": v_top1,
                "val_top3": v_top3,
                "val_top5": v_top5,
                "val_mean_recall": v_rk["mean_recall"],
                "val_recall@1": v_rk["recall@1"],
                "val_recall@4": v_rk["recall@4"],
                "val_recall@7": v_rk["recall@7"],
                "inv_time_ms": float(t_inv_val * 1000.0),
            })
            if v_top1 > best_val_top1:
                best_val_top1 = v_top1
                best_lam = lam
                best_val_B = B_val
            if v_rk["mean_recall"] > best_val_recall:
                best_val_recall = v_rk["mean_recall"]
                best_recall_lam = lam

        # Fit post-hoc temperature on val_decks using best_val_B (leak-free)
        val_scores_best, val_y_best = score_loo_linear(
            best_val_B, val_raw, val_towers, include_tower=use_tower, include_bias=use_bias
        )
        temp_star = fit_temperature(val_scores_best, val_y_best)

        # Refit on full train_decks and time every step precisely
        t0 = time.perf_counter()
        X_full = build_deck_matrix(
            full_raw, full_tow, include_tower=use_tower, include_bias=use_bias, drop_reference_tower=drop_ref_tower
        )
        t_x = time.perf_counter() - t0

        t1 = time.perf_counter()
        G_full = (X_full.T @ X_full).toarray()
        t_gram = time.perf_counter() - t1

        B_full, t_inv = fit_easer_from_gram(G_full, best_lam)

        # Evaluate on test_decks
        t2 = time.perf_counter()
        test_scores, test_y = score_loo_linear(
            B_full, te_raw, te_towers, include_tower=use_tower, include_bias=use_bias
        )
        t_inf_loo = time.perf_counter() - t2

        loo_metrics = eval_loo_metrics(test_scores, test_y, temp=temp_star, matched_mask=test_matched_mask)
        del test_scores  # free memory promptly

        rk_metrics = eval_recall_at_k_linear(
            B_full, te_towers, test_splits, include_tower=use_tower, include_bias=use_bias
        )

        # If best_recall_lam differs from best_lam, also evaluate test metrics for best_recall_lam
        recall_lam_test = None
        if best_recall_lam != best_lam:
            B_rec, _ = fit_easer_from_gram(G_full, best_recall_lam)
            B_rec_val, _ = fit_easer_from_gram(G_sub, best_recall_lam)
            vs_rec, vy_rec = score_loo_linear(
                B_rec_val, val_raw, val_towers, include_tower=use_tower, include_bias=use_bias
            )
            t_rec = fit_temperature(vs_rec, vy_rec)
            ts_rec, ty_rec = score_loo_linear(
                B_rec, te_raw, te_towers, include_tower=use_tower, include_bias=use_bias
            )
            recall_lam_test = {
                "lambda": best_recall_lam,
                "loo": eval_loo_metrics(ts_rec, ty_rec, temp=t_rec, matched_mask=test_matched_mask),
                "recall_at_k": eval_recall_at_k_linear(
                    B_rec, te_towers, test_splits, include_tower=use_tower, include_bias=use_bias
                ),
            }
            del ts_rec

        if name == "easer_cards_raw":
            best_B_for_inspection = B_full

        # Weight-shift diagnostics (detects fixed-cardinality collinearity)
        B_play_block = B_full[np.ix_(PLAYABLE_INDICES, PLAYABLE_INDICES)]
        off_mask = ~np.eye(len(PLAYABLE_INDICES), dtype=bool)
        B_lam1, _ = fit_easer_from_gram(G_full, 1.0)
        B_play_1 = B_lam1[np.ix_(PLAYABLE_INDICES, PLAYABLE_INDICES)]
        collinearity_diag = {
            "best_lam_mean_offdiag_card_weight": float(B_play_block[off_mask].mean()),
            "best_lam_mean_tower_to_card_weight": float(B_full[np.ix_(TOWER_INDICES, PLAYABLE_INDICES)].mean()),
            "lam1_mean_offdiag_card_weight": float(B_play_1[off_mask].mean()),
            "lam1_mean_tower_to_card_weight": float(B_lam1[np.ix_(TOWER_INDICES, PLAYABLE_INDICES)].mean()),
        }

        suite_results["easer_variants"][name] = {
            "n_fit_decks": int(full_raw.shape[0]),
            "include_tower": use_tower,
            "dedup": use_dedup,
            "include_bias": use_bias,
            "drop_reference_tower": drop_ref_tower,
            "collinearity_diagnostics": collinearity_diag,
            "val_sweep": sweep,
            "best_lambda_by_val_top1": best_lam,
            "best_lambda_by_val_mean_recall": best_recall_lam,
            "timing": {
                "build_X_ms": float(t_x * 1000.0),
                "gram_XtX_ms": float(t_gram * 1000.0),
                "inv_and_B_ms": float(t_inv * 1000.0),
                "total_fit_ms": float((t_x + t_gram + t_inv) * 1000.0),
                "test_loo_scoring_ms": float(t_inf_loo * 1000.0),
            },
            "test_loo": loo_metrics,
            "test_recall_at_k": rk_metrics,
            "test_at_best_recall_lambda": recall_lam_test,
        }
        ov = loo_metrics["overall"]
        ma = loo_metrics["matched"]
        un = loo_metrics["unmatched"]
        print(
            f"     best_lam={best_lam} | Top-1={ov['top1']:.4f} (M={ma['top1']:.4f}, U={un['top1']:.4f}) "
            f"Top-5={ov['top5']:.4f} NLL={ov['nll_calibrated']:.4f} ECE={ov['ece_calibrated']:.4f} "
            f"MeanR@K={rk_metrics['mean_recall']:.4f} | fit={suite_results['easer_variants'][name]['timing']['total_fit_ms']:.1f}ms "
            f"(inv={t_inv*1000:.2f}ms)"
        )

    # Naive Raw Co-occurrence baselines (X^T X with diag=0)
    for cname, use_tower in [("cooc_cards_raw", False), ("cooc_cards_tower_raw", True)]:
        print(f"  -> Baseline: {cname}")
        X_sub = build_deck_matrix(tr_sub_raw, tr_sub_towers, include_tower=use_tower)
        C_sub = fit_cooccurrence_from_gram((X_sub.T @ X_sub).toarray())
        vs_c, vy_c = score_loo_linear(C_sub, val_raw, val_towers, include_tower=use_tower)
        t_c = fit_temperature(vs_c, vy_c)
        # Scale T proportionally to N_full / N_sub since raw co-occurrence grows linearly with N
        t_c_scaled = t_c * (len(train_decks) / len(tr_sub_decks))

        t0 = time.perf_counter()
        X_full = build_deck_matrix(tr_full_raw, tr_full_towers, include_tower=use_tower)
        C_full = fit_cooccurrence_from_gram((X_full.T @ X_full).toarray())
        t_fit = time.perf_counter() - t0

        ts_c, ty_c = score_loo_linear(C_full, te_raw, te_towers, include_tower=use_tower)
        loo_c = eval_loo_metrics(ts_c, ty_c, temp=t_c_scaled, matched_mask=test_matched_mask)
        del ts_c
        rk_c = eval_recall_at_k_linear(C_full, te_towers, test_splits, include_tower=use_tower)
        suite_results["baselines"][cname] = {
            "total_fit_ms": float(t_fit * 1000.0),
            "test_loo": loo_c,
            "test_recall_at_k": rk_c,
        }
        ov = loo_c["overall"]
        print(
            f"     Top-1={ov['top1']:.4f} Top-5={ov['top5']:.4f} "
            f"NLL={ov['nll_calibrated']:.4f} ECE={ov['ece_calibrated']:.4f} "
            f"MeanR@K={rk_c['mean_recall']:.4f}"
        )

    # Popularity baseline
    print("  -> Baseline: marginal_popularity")
    pop_res = eval_popularity_baseline(tr_full_raw, te_raw, test_splits, test_matched_mask)
    suite_results["baselines"]["marginal_popularity"] = pop_res
    ov = pop_res["loo"]["overall"]
    print(
        f"     Top-1={ov['top1']:.4f} Top-5={ov['top5']:.4f} "
        f"NLL={ov['nll_calibrated']:.4f} MeanR@K={pop_res['recall_at_k']['mean_recall']:.4f}"
    )

    if best_B_for_inspection is not None:
        suite_results["weight_inspection"] = inspect_easer_weights(
            best_B_for_inspection,
            ["Hog Rider", "Lava Hound", "Golem", "Fireball", "The Log", "Knight", "Evo Knight", "X-Bow"],
        )

    return suite_results


# --------------------------------------------------------------------------- #
# Main Driver
# --------------------------------------------------------------------------- #

def main():
    t_start = time.perf_counter()
    print(f"Loading dataset: {DATASET_PATH}")
    decks = clean(load_dataset(str(DATASET_PATH)))
    print(f"Loaded {len(decks):,} clean decks | vocab_size={vocab_size} (hash={vocab_hash})")

    # Canonical 50k split
    rng50 = random.Random(42)
    sample_50k = rng50.sample(decks, 50000)
    train_50k, test_50k = deck_split(sample_50k, test_frac=0.2, seed=42)
    assert len(train_50k) == 40000 and len(test_50k) == 10000

    # Full 200k split
    train_200k, test_200k = deck_split(decks, test_frac=0.2, seed=42)
    print(f"50k split:  train={len(train_50k):,}, test={len(test_50k):,}")
    print(f"200k split: train={len(train_200k):,}, test={len(test_200k):,}")

    results = {
        "meta": {
            "dataset": str(DATASET_PATH),
            "total_clean_decks": len(decks),
            "vocab_size": vocab_size,
            "vocab_hash": vocab_hash,
            "n_playing_cards": len(all_playing_cards),
            "n_evolutions": len(evolvable_cards),
            "n_playable_tokens": len(playable_tokens),
            "n_tower_troops": len(all_tower_troops),
            "tower_troop_distribution": dict(Counter(d["tower_troop"] for d in decks).most_common()),
        },
        "diagnostics_and_ceiling": {},
        "easer_and_baselines": {},
    }

    # ----------------------------------------------------------------------- #
    # Task 1: Empirical Bayes Ceiling & Dataset Diagnostics (50k AND 200k)
    # ----------------------------------------------------------------------- #
    for label, all_d, tr_d, te_d in [
        ("canonical_50k", sample_50k, train_50k, test_50k),
        ("full_200k", decks, train_200k, test_200k),
    ]:
        print(f"\n=== Dataset Diagnostics & Empirical Bayes Ceiling: {label} ===")
        all_raw, all_sorted, all_tow = decks_to_arrays(all_d)
        tr_raw, tr_sorted, tr_tow = decks_to_arrays(tr_d)
        te_raw, te_sorted, te_tow = decks_to_arrays(te_d)

        uniq_stats = deck_uniqueness_stats(all_sorted, all_tow)
        cov_stats = prefix_coverage_diagnostics(tr_sorted, tr_tow, te_raw, te_sorted, te_tow)

        print(f"  Unique decks (cards-only): {uniq_stats['cards_only']['n_unique']:,} / {len(all_d):,} "
              f"(singleton instances: {uniq_stats['cards_only']['singleton_rate_instances']:.2%})")
        print(f"  Unique decks (cards+tower): {uniq_stats['cards_plus_tower']['n_unique']:,} / {len(all_d):,} "
              f"(singleton instances: {uniq_stats['cards_plus_tower']['singleton_rate_instances']:.2%})")
        print(f"  Test LOO coverage (cards-only): 7/7={cov_stats['cards_only']['exact_7of7_coverage']:.2%}, "
              f">=6/7={cov_stats['cards_only']['at_least_6of7_coverage']:.2%} "
              f"(rescues {cov_stats['cards_only']['unmatched_7of7_rescued_by_6of7_rate']:.2%} of 7/7 tail)")

        eb_cards, aux_cards = compute_empirical_bayes_ceiling(all_sorted, all_tow, use_tower=False)
        eb_ct, _ = compute_empirical_bayes_ceiling(all_sorted, all_tow, use_tower=True)

        # Deduplicated-deck structural flex-slot ceiling (cards-only unique decks)
        seen_c, dedup_c = set(), []
        for d in all_d:
            k = frozenset(d["cards"])
            if k not in seen_c:
                seen_c.add(k)
                dedup_c.append(d)
        _, dedup_sorted, dedup_tow = decks_to_arrays(dedup_c)
        eb_dedup, _ = compute_empirical_bayes_ceiling(
            dedup_sorted, dedup_tow, use_tower=False, thresholds=(2, 5, 10, 20)
        )

        # Matched-support tower conditioning (H(c8|S) vs H(c8|S, tower))
        tower_cmp, tower_flips = tower_conditioning_matched_support(all_sorted, all_tow)

        # Unbiased held-out empirical oracle (train -> test)
        oracle_cards = heldout_empirical_oracle(tr_sorted, tr_tow, te_raw, te_tow, use_tower=False)
        oracle_ct = heldout_empirical_oracle(tr_sorted, tr_tow, te_raw, te_tow, use_tower=True)

        for thr in ("ge_5", "ge_10", "ge_20", "ge_50"):
            if thr in eb_cards["by_threshold"]:
                w = eb_cards["by_threshold"][thr]["weighted"]
                print(
                    f"  [Plug-in cards-only {thr}] n_inst={eb_cards['by_threshold'][thr]['n_instances']:,} "
                    f"({eb_cards['by_threshold'][thr]['instance_coverage']:.1%}) | "
                    f"H={w['H_nats']:.3f} nats (MM={w['H_miller_madow_nats']:.3f}, ppl={w['perplexity']:.2f}) | "
                    f"Top1={w['bayes_top1']:.4f} Top3={w['bayes_top3']:.4f} Top5={w['bayes_top5']:.4f}"
                )
        for thr in ("ge_1", "ge_5", "ge_10", "ge_20", "ge_50"):
            oc = oracle_cards["cumulative"][thr]
            if oc["n_rows"] > 0:
                print(
                    f"  [Held-out oracle cards-only train {thr}] n_rows={oc['n_rows']:,} "
                    f"({oc['frac_of_test']:.1%}) | Top1={oc['top1']:.4f} Top3={oc['top3']:.4f} Top5={oc['top5']:.4f}"
                )

        diag_entry = {
            "uniqueness": uniq_stats,
            "prefix_coverage_train_to_test": cov_stats,
            "empirical_bayes_plugin_cards_only": eb_cards,
            "empirical_bayes_plugin_cards_plus_tower": eb_ct,
            "empirical_bayes_plugin_deduplicated_cards_only": eb_dedup,
            "tower_conditioning_matched_support": tower_cmp,
            "heldout_empirical_oracle_cards_only": oracle_cards,
            "heldout_empirical_oracle_cards_plus_tower": oracle_ct,
        }
        if label == "full_200k":
            diag_entry["example_shells"] = extract_example_shells(aux_cards)
            diag_entry["tower_flip_examples"] = tower_flips
        results["diagnostics_and_ceiling"][label] = diag_entry

    # ----------------------------------------------------------------------- #
    # Task 2: EASE^R Closed-Form Baseline & Co-occurrence Comparison
    # ----------------------------------------------------------------------- #
    lambdas_50k = [1, 10, 50, 100, 300, 1000, 3000, 10000]
    lambdas_200k = [1, 10, 50, 100, 300, 1000, 3000, 10000, 30000]

    results["easer_and_baselines"]["canonical_50k"] = run_easer_suite(
        "canonical_50k",
        train_50k,
        test_50k,
        lambdas=lambdas_50k,
        include_dedup_variants=True,
        include_bias_ablation=True,
    )

    results["easer_and_baselines"]["full_200k"] = run_easer_suite(
        "full_200k",
        train_200k,
        test_200k,
        lambdas=lambdas_200k,
        include_dedup_variants=True,
        include_bias_ablation=False,
    )

    total_elapsed = time.perf_counter() - t_start
    results["meta"]["total_runtime_s"] = float(total_elapsed)

    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved all exact results to {out_path} (total runtime: {total_elapsed:.1f}s)")


if __name__ == "__main__":
    main()

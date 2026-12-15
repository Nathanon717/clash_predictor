# encode.py — the leave-one-card-out task framing.
#
# Given a deck of 8 cards + a tower troop, emit 8 samples: hide one card, the
# model must predict it from the other 7 + tower.
#
# evo_mode:
#   "default" — "Evo X" and "X" are separate tokens
#   "ignore"  — strip the "Evo " prefix everywhere ("Evo X" -> "X")
#   "both"    — input sets both the "Evo X" and the "X" bit; target keeps "Evo X"

import numpy as np
from scipy.sparse import csr_matrix

from clash_predictor.vocab import token_to_idx, vocab_size, strip_evo


def _deck_indices(deck, evo_mode):
    cards = deck["cards"]
    tower = deck["tower_troop"]
    if evo_mode == "ignore":
        cards = [strip_evo(c) for c in cards]
    p_idxs = [token_to_idx[c] for c in cards]          # KeyError -> caller skips
    t_idx = token_to_idx[tower]
    base_idxs = []
    if evo_mode == "both":
        for c in cards:
            b = strip_evo(c)
            base_idxs.append(token_to_idx[b] if b != c and b in token_to_idx else None)
    else:
        base_idxs = [None] * len(cards)
    return p_idxs, t_idx, base_idxs


def iter_samples(decks, evo_mode="default"):
    """Yield (context_idxs, extra_input_idxs, target_idx) per leave-one-out sample."""
    for deck in decks:
        try:
            p_idxs, t_idx, base_idxs = _deck_indices(deck, evo_mode)
        except (KeyError, TypeError):
            continue
        if len(p_idxs) != 8:
            continue
        for i in range(8):
            target = p_idxs[i]
            context = p_idxs[:i] + p_idxs[i + 1:] + [t_idx]
            extra = [base_idxs[j] for j in range(8) if j != i and base_idxs[j] is not None]
            yield context, extra, target


def encode_sparse(decks, evo_mode="default"):
    """Multi-hot CSR matrix (n_samples, vocab_size) + target vector. For sklearn."""
    rows, cols, y = [], [], []
    r = 0
    for context, extra, target in iter_samples(decks, evo_mode):
        for c in set(context + extra):
            rows.append(r)
            cols.append(c)
        y.append(target)
        r += 1
    data = np.ones(len(rows), dtype=np.float32)
    X = csr_matrix((data, (rows, cols)), shape=(r, vocab_size), dtype=np.float32)
    return X, np.array(y)


def encode_sequences(decks, evo_mode="default"):
    """List of (context_token_ids, target) with fixed-length context. For torch."""
    samples = []
    for context, extra, target in iter_samples(decks, evo_mode):
        seq = context + extra          # length 8 (default/ignore) or up to 15 (both)
        samples.append((seq, target))
    return samples

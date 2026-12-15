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

from clash_predictor.data.dataset import is_deck_record
from clash_predictor.vocab import PINNED_VOCAB, strip_evo


def unsupported_tokens(cards, tower, evo_mode, vocabulary):
    if evo_mode == "ignore":
        cards = [strip_evo(c) for c in cards]
    return vocabulary.unsupported(cards, tower)


def deck_indices(cards, tower, evo_mode, vocabulary):
    unknown = unsupported_tokens(cards, tower, evo_mode, vocabulary)
    if unknown:
        raise ValueError(f"unsupported inputs for vocabulary {vocabulary.hash}: {', '.join(sorted(unknown))}")
    primary = [strip_evo(c) for c in cards] if evo_mode == "ignore" else cards
    indices = vocabulary.indices
    extras = [indices[strip_evo(card)] if evo_mode == "both" and card.startswith("Evo ") else None
              for card in cards]
    return [indices[card] for card in primary], indices[tower], extras


def iter_encoded_decks(decks, evo_mode, vocabulary):
    if evo_mode not in ("default", "ignore", "both"):
        raise ValueError(f"unknown evolution mode: {evo_mode}")
    for deck in decks:
        if not is_deck_record(deck):
            continue
        try:
            encoded = deck_indices(deck["cards"], deck["tower_troop"], evo_mode, vocabulary)
        except ValueError:
            continue
        yield encoded


def iter_samples(decks, evo_mode="default", vocabulary=PINNED_VOCAB):
    """Yield (context_idxs, extra_input_idxs, target_idx) per leave-one-out sample."""
    for p_idxs, t_idx, base_idxs in iter_encoded_decks(decks, evo_mode, vocabulary):
        for i in range(8):
            target = p_idxs[i]
            context = p_idxs[:i] + p_idxs[i + 1:] + [t_idx]
            extra = [base_idxs[j] for j in range(8) if j != i and base_idxs[j] is not None]
            yield context, extra, target


def encode_sparse(decks, evo_mode="default", vocabulary=PINNED_VOCAB):
    """Multi-hot CSR matrix (n_samples, vocab_size) + target vector. For sklearn."""
    rows, cols, y = [], [], []
    r = 0
    for context, extra, target in iter_samples(decks, evo_mode, vocabulary):
        for c in set(context + extra):
            rows.append(r)
            cols.append(c)
        y.append(target)
        r += 1
    data = np.ones(len(rows), dtype=np.float32)
    X = csr_matrix((data, (rows, cols)), shape=(r, vocabulary.size), dtype=np.float32)
    return X, np.array(y, dtype=np.int64)


def encode_sequences(decks, evo_mode="default", vocabulary=PINNED_VOCAB):
    """List of (context_token_ids, target) with fixed-length context. For torch."""
    samples = []
    for context, extra, target in iter_samples(decks, evo_mode, vocabulary):
        seq = context + extra          # length 8 (default/ignore) or up to 15 (both)
        samples.append((seq, target))
    return samples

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
from clash_predictor.data.splitting import Corpus, DeckView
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
    extras = [indices[strip_evo(card)] if evo_mode == "both" and strip_evo(card) != card else None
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


# Column indices for the eight leave-one-out contexts, including the tower.
_CONTEXT = np.array([[j for j in range(9) if i != j] for i in range(8)])


def _encode_view(view, mode, vocabulary):
    """Translate each distinct name once. Validate roles before expanding rows."""
    if mode not in ("default", "ignore", "both"):
        raise ValueError(f"unknown evolution mode: {mode}")
    names = view.corpus.names
    primary = [strip_evo(c) for c in names] if mode == "ignore" else names
    cards = np.array([vocabulary.indices[c] if c in vocabulary.playable else -1
                      for c in primary], dtype=np.int32)
    towers = np.array([vocabulary.indices[c] if c in vocabulary.towers else -1
                       for c in names], dtype=np.int32)
    rows = np.empty((len(view), 9), dtype=np.int32)
    for start in range(0, len(view), 8192):
        chunk = slice(start, start + 8192)
        tokens = view.corpus.data["tokens"][view.indices[chunk]]
        rows[chunk, :8] = cards[tokens[:, :8]]
        rows[chunk, 8] = towers[tokens[:, 8]]
    usable = rows.min(axis=1) >= 0
    return rows if usable.all() else rows[usable]


class PackedDecks:
    """Store nine token IDs per usable deck, expanding only a batch at a time."""
    def __init__(self, decks, evo_mode, vocabulary):
        self.size = vocabulary.size
        self.extra = None
        if evo_mode == "both":
            self.extra = np.array([
                vocabulary.indices[strip_evo(c)] if strip_evo(c) != c and c in vocabulary.playable
                else self.size for c in vocabulary.tokens
            ], dtype=np.int64)
        if isinstance(decks, DeckView):
            self.rows = _encode_view(decks, evo_mode, vocabulary)
        else:
            self.rows = np.fromiter(
                ((*cards, tower) for cards, tower, _ in iter_encoded_decks(decks, evo_mode, vocabulary)),
                dtype=np.dtype((np.int32, 9)))
        self.n_input = len(decks)
        if not len(self.rows):
            raise ValueError("no usable samples for the selected vocabulary")

    def batches(self, batch, rng=None):
        n = len(self.rows) * 8
        order = None
        if rng is not None:
            order = np.arange(n, dtype=np.int32 if n < 2**31 else np.int64)
            rng.shuffle(order)
        for start in range(0, n, batch):
            ids = (np.arange(start, min(start + batch, n)) if order is None
                   else order[start:start + batch])
            row, hidden = np.divmod(ids, 8)
            x = self.rows[row[:, None], _CONTEXT[hidden]].astype(np.int64)
            if self.extra is not None:
                # Both backends mask padding. Pack extras to avoid seven empty columns.
                extra = self.extra[x[:, :7]]
                mask = extra != self.size
                width = mask.sum(axis=1).max()
                if width:
                    packed = np.full((len(ids), width), self.size, dtype=np.int64)
                    i, j = np.nonzero(mask)
                    packed[i, mask.cumsum(axis=1)[i, j] - 1] = extra[i, j]
                    x = np.column_stack((x, packed))
            yield x, self.rows[row, hidden].astype(np.int64)

    def sparse_batches(self, batch, rng=None):
        for x, y in self.batches(batch, rng):
            i, j = np.nonzero(x != self.size)
            yield csr_matrix((np.ones(len(i), np.float32), (i, x[i, j])),
                             shape=(len(y), self.size)), y


def training_inputs(decks, validation, evo_mode, vocabulary, val_frac, seed):
    if validation is None:
        # Direct model API. The experiment runner supplies its own fixed partitions.
        corpus = Corpus(decks)
        n = len(corpus.data)
        if not 0 < val_frac < 1 or n < 2:
            raise ValueError("need a validation fraction in (0, 1) and at least two valid decks")
        perm = np.random.default_rng(seed).permutation(n)
        cut = max(1, int(n * val_frac))
        decks, validation = DeckView(corpus, perm[cut:]), DeckView(corpus, perm[:cut])
    elif isinstance(decks, DeckView) and isinstance(validation, DeckView):
        if decks.corpus is validation.corpus:
            overlap = np.intersect1d(decks.indices, validation.indices).size
        else:
            def identities(view):
                rows = view.corpus.data[view.indices]
                return rows["identity"][rows["has_id"]]
            overlap = np.intersect1d(identities(decks), identities(validation)).size
        if overlap:
            raise ValueError("training and validation share observations")
    else:
        if isinstance(decks, DeckView) or isinstance(validation, DeckView):
            raise ValueError("use two DeckViews or two collections of original records")
        fit, holdout = Corpus(decks), Corpus(validation)
        if fit.overlap(holdout)["shared_ids"]:
            raise ValueError("training and validation share observations")
        decks = DeckView(fit, np.arange(len(fit.data)))
        validation = DeckView(holdout, np.arange(len(holdout.data)))
    train = PackedDecks(decks, evo_mode, vocabulary)
    val = PackedDecks(validation, evo_mode, vocabulary)
    counts = {"n_train_decks": train.n_input, "n_train_scored_decks": len(train.rows),
              "n_validation_decks": val.n_input, "n_validation_scored_decks": len(val.rows)}
    return train, val, counts

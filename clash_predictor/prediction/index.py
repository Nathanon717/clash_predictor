"""Reusable exact subset lookup over an already partitioned, packed training pool."""

from collections import OrderedDict
from functools import lru_cache

import numpy as np

from clash_predictor.data.encoding import PackedDecks, validate_partial
from clash_predictor.vocab import strip_evo

from .inference import retrieval_unknown


class RetrievalIndex:
    """Keep row multiplicity. Packed rows must already be replay-free and immutable."""

    def __init__(self, train, *, dataset_meta=None):
        self.vocabulary = train.vocabulary
        self.mode = train.evo_mode
        self.dataset_meta = dataset_meta or {}
        self.rows = train.rows
        self.size = train.size
        n = len(self.rows)
        if n > np.iinfo(np.int32).max:
            raise ValueError("too many rows for 32-bit retrieval postings")
        self.present = np.zeros((self.size, (n + 7) // 8), dtype=np.uint8)
        # Scatter into cache-sized blocks. No full (vocabulary x battles) bool matrix.
        for start in range(0, n, 8192):
            cards = self.rows[start:start + 8192, :8]
            block = np.zeros((self.size, len(cards)), dtype=bool)
            block[cards, np.arange(len(cards))[:, None]] = True
            bits = np.packbits(block, axis=1, bitorder="little")
            self.present[:, start // 8:start // 8 + bits.shape[1]] = bits
        self.postings = [np.flatnonzero(np.unpackbits(bits, bitorder="little")).astype(np.int32)
                         for bits in self.present]
        self.frequency = np.array(list(map(len, self.postings)))
        self._pairs = OrderedDict()
        self._pair_bytes = 0
        # Bound dense result storage even with wider future vocabularies.
        limit = max(1, min(8192, (16 << 20) // (8 * self.size)))
        self._lookup = lru_cache(maxsize=limit)(self._retrieve)

    @classmethod
    def from_dataset(cls, path):
        """Read a prediction pool once, without retaining its raw rows or identities."""
        from .retrieval import _pool, open_pool

        with open_pool(path) as (meta, rows, vocabulary, mode):
            packed = PackedDecks(_pool(rows, meta), mode, vocabulary, allow_empty=True)
        return cls(packed, dataset_meta=meta)

    def query(self, cards, tower, *, exact_tower=False):
        """Named query on the packed training index. Return support and all inclusion scores."""
        validate_partial(cards, tower, allow_missing_tower=not exact_tower)
        unknown = retrieval_unknown(cards, tower, self.mode, self.vocabulary)
        if unknown:
            raise ValueError(f"unsupported retrieval inputs: {', '.join(sorted(unknown))}")
        names = map(strip_evo, cards) if self.mode == "ignore" else cards
        primary = [self.vocabulary.indices[c] for c in names]
        tower_id = self.vocabulary.indices.get(tower)
        key = tuple(sorted(primary, key=lambda i: (self.frequency[i], i)))
        n, scores = self._lookup(key, tower_id if exact_tower else None)
        return n, ({self.vocabulary.tokens[i]: float(scores[i]) for i in np.flatnonzero(scores)}
                   if n else {})

    def _filter(self, ids, card):
        return ids[(self.present[card, ids >> 3] & (1 << (ids & 7))) != 0]

    def _pair(self, key):
        if key in self._pairs:
            self._pairs.move_to_end(key)
            return self._pairs[key]
        ids = self._filter(self.postings[key[0]], key[1])
        budget = 16 << 20
        if ids.nbytes <= budget:
            while len(self._pairs) >= 1024 or self._pair_bytes + ids.nbytes > budget:
                self._pair_bytes -= self._pairs.popitem(last=False)[1].nbytes
            self._pairs[key] = ids
            self._pair_bytes += ids.nbytes
        return ids

    def _retrieve(self, seen, tower):
        ids = self.postings[seen[0]] if len(seen) == 1 else self._pair(seen[:2])
        for card in seen[2:]:
            if not len(ids):
                break
            ids = self._filter(ids, card)
        if tower is not None and len(ids):
            ids = ids[self.rows[ids, 8] == tower]
        if not len(ids):
            return 0, None
        counts = np.zeros(self.size, dtype=np.int64)
        for start in range(0, len(ids), 65536):
            cards = self.rows[ids[start:start + 65536], :8]
            counts += np.bincount(cards.ravel(), minlength=self.size)
        counts[list(seen)] = 0
        return len(ids), counts / len(ids)

    def score(self, x, *, exact_tower=False):
        """Internal batch API for primary IDs with tower last, no padding or extras."""
        cards = np.sort(x[:, :-1])
        order = self.frequency[cards].argsort(axis=1, kind="stable")
        ordered = np.take_along_axis(cards, order, axis=1)
        support = np.empty(len(x), dtype=np.int64)
        scores = np.zeros((len(x), self.size))
        towers = x[:, -1].tolist() if exact_tower else None
        for i, key in enumerate(ordered.tolist()):
            support[i], row = self._lookup(tuple(key), towers[i] if exact_tower else None)
            if row is not None:
                scores[i] = row
        return scores, support

"""Training-only reference methods for the same encoded contexts as inference."""

from functools import lru_cache

import numpy as np


class References:
    """One vote per usable training observation, even for recurring builds."""

    def __init__(self, train):
        self.labels = train.labels
        self.cards = train.rows[:, :8]
        size = train.size
        tower = train.rows[:, 8]
        self.by_tower = np.zeros((size, size))
        np.add.at(self.by_tower, (tower[:, None], self.cards), 1)
        self.counts = self.by_tower.sum(axis=0)
        self.by_tower[~self.by_tower.any(axis=1)] = self.counts
        self.by_tower /= self.by_tower.sum(axis=1, keepdims=True) / 8
        self.counts /= len(self.cards)

        # Inverted lists for the first reveal and a bitmap for intersections.
        n = len(self.cards)
        self.present = np.zeros((size, (n + 7) // 8), dtype=np.uint8)
        row = np.arange(n)[:, None]
        np.bitwise_or.at(self.present, (self.cards, row // 8), (1 << (row % 8)).astype(np.uint8))
        self.postings = [np.flatnonzero(np.unpackbits(bits, bitorder="little")).astype(np.int32)
                         for bits in self.present]
        # Bound both caches and their lifetime to this particular training pool.
        self.pair = lru_cache(maxsize=256)(self._pair)
        self.retrieve = lru_cache(maxsize=8192)(self._retrieve)

    def _filter(self, ids, card):
        return ids[(self.present[card, ids >> 3] & (1 << (ids & 7))) != 0]

    def _pair(self, first, second):
        return self._filter(self.postings[first], second)

    def _retrieve(self, seen):
        """Pool towers, exactly like predict. Search rarest cards first."""
        ids = self.postings[seen[0]] if len(seen) == 1 else self.pair(*seen[:2])
        for card in seen[2:]:
            if not len(ids):
                break
            ids = self._filter(ids, card)
        if not len(ids):
            return None
        counts = np.bincount(self.cards[ids].ravel(), minlength=self.labels.size)
        counts[list(seen)] = 0
        return counts / len(ids)

    def score(self, x):
        """x is the primary reveal tokens followed by the tower, without extra bits."""
        cards = x[:, :-1]
        seen = np.zeros((len(x), self.labels.size + 1), dtype=bool)
        seen[np.arange(len(x))[:, None], self.labels.base[cards]] = True
        legal = self.labels.eligible & ~seen[:, self.labels.base[:-1]]
        retrieval = np.zeros((len(x), self.labels.size))
        cards = np.sort(cards)
        ordered = np.take_along_axis(cards, self.counts[cards].argsort(axis=1), axis=1)
        for i, key in enumerate(ordered.tolist()):
            scores = self.retrieve(tuple(key))
            if scores is not None:
                retrieval[i] = scores
        return {"popular": self.counts * legal,
                "tower": self.by_tower[x[:, -1]] * legal,
                "retrieval": retrieval}

"""Training-only reference methods for the same encoded contexts as inference."""

import numpy as np

from clash_predictor.prediction.index import RetrievalIndex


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

        self.index = RetrievalIndex(train)

    def score(self, x, *, with_support=False):
        """x is the primary reveal tokens followed by the tower, without extra bits."""
        cards = x[:, :-1]
        seen = np.zeros((len(x), self.labels.size + 1), dtype=bool)
        seen[np.arange(len(x))[:, None], self.labels.base[cards]] = True
        legal = self.labels.eligible & ~seen[:, self.labels.base[:-1]]
        retrieval, support = self.index.score(x)
        exact, exact_support = self.index.score(x, exact_tower=True)
        scores = {"popular": self.counts * legal,
                  "tower": self.by_tower[x[:, -1]] * legal,
                  "retrieval": retrieval, "retrieval_tower": exact}
        if with_support:
            return scores, {"retrieval": support, "retrieval_tower": exact_support}
        return scores

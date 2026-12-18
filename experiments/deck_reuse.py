"""Zero-reveal deck reuse on the frozen opponent-history validation battles."""

import csv
import sys
from bisect import bisect_right
from collections import defaultdict
from typing import NamedTuple

import numpy as np

from experiments.opponent_history import frozen_pool, history_counts, validation


class Observation(NamedTuple):
    owner: bytes
    mode: str
    battles: int
    hours: float
    diversity: int
    hits: tuple[bool, bool, bool]


def observations(pool, packed, mode, rows, decks):
    histories = history_counts(pool, mode, rows["owner"], packed)
    times = pool.data["time"]
    for row, cards in zip(rows, decks.rows, strict=True):
        owner = row["owner"].tobytes()
        history = histories[owner]
        if not history:
            continue
        latest = max(history, key=lambda deck: times[history[deck][1]])
        favourite = max(history, key=lambda deck: (history[deck][0], times[history[deck][1]]))
        age = row["time"] - times[history[latest][1]]
        if age <= 0:
            raise ValueError("history must precede validation")
        current = frozenset(cards[:8].tolist())
        yield Observation(owner, mode, sum(n for n, _ in history.values()), age / 3_600_000,
                          len(history), (current == latest, current == favourite, current in history))


def summarize(sample):
    owners, inverse, counts = np.unique([obs.owner for obs in sample], return_inverse=True,
                                       return_counts=True)
    hits = np.array([obs.hits for obs in sample])
    # Each player contributes total weight one within this particular slice.
    players = np.average(hits, axis=0, weights=1 / counts[inverse])
    return len(owners), len(sample), *players, *hits.mean(axis=0)


BUCKETS = {
    "battles": ([2, 3, 5, 10], ["1", "2", "3-4", "5-9", "10+"]),
    "hours": ([6, 12, 24, 48, 72, 168], ["<6", "6-12", "12-24", "24-48", "48-72", "72-168", "168+"]),
    "diversity": ([2, 3, 4], ["1", "2", "3", "4+"]),
}


def breakdown(sample):
    yield "overall", "all", summarize(sample)
    for field, (bounds, labels) in BUCKETS.items():
        buckets = defaultdict(list)
        for obs in sample:
            buckets[bisect_right(bounds, getattr(obs, field))].append(obs)
        for i, label in enumerate(labels):
            if buckets[i]:
                yield field, label, summarize(buckets[i])


def main():
    pool, packed = frozen_pool()
    samples = {}
    for name, mode, rows, decks in validation(packed.vocabulary):
        samples[name] = list(observations(pool, packed, mode, rows, decks))
    samples["combined"] = [obs for sample in samples.values() for obs in sample]
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["mode", "group", "bucket", "players", "battles",
                     "player_latest", "player_favourite", "player_any",
                     "battle_latest", "battle_favourite", "battle_any"])
    for name, sample in samples.items():
        for field, label, (players, battles, *rates) in breakdown(sample):
            writer.writerow([name, field, label, players, battles, *(f"{100*r:.4f}" for r in rates)])


if __name__ == "__main__":
    main()

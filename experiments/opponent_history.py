"""Replay the 17 December validation window against the previous day's frozen crawl."""

import numpy as np

from clash_predictor.data.encoding import PackedDecks
from clash_predictor.data.splitting import Corpus, DeckView
from clash_predictor.experiments.evaluation import Masks
from clash_predictor.prediction.index import RetrievalIndex
from clash_predictor.prediction.inference import rank_scores
from clash_predictor.vocab import vocabulary_from_metadata
from experiments.mode_results import paired


START = np.datetime64("2026-12-17T00", "ms")
END = np.datetime64("2026-12-17T05", "ms")


def pack(corpus, indices, vocab):
    decks = PackedDecks(DeckView(corpus, indices), "default", vocab)
    if corpus.counts["missing_player_time"] or len(decks.rows) != len(indices):
        raise ValueError("need dated owner IDs and complete vocabulary coverage")
    return decks


def history_counts(pool, mode, owners, index):
    """Map each requested owner and unordered deck to (battle count, latest row)."""
    counts = {tag: {} for tag in owners.tolist()}
    times = pool.data["time"]
    for i in np.flatnonzero(pool.data["battle_type"] == pool.types.index(mode)):
        builds = counts.get(pool.data["owner"][i].tobytes())
        if builds is None:
            continue
        cards = frozenset(index.rows[i, :8].tolist())
        count, last = builds.get(cards, (0, i))
        builds[cards] = count + 1, i if times[i] > times[last] else last
    return counts


def histories(pool, mode, owners, index):
    """Keep the latest row and the distinct decks ordered by frequency, then recency."""
    tags = owners.tolist()
    counts = history_counts(pool, mode, owners, index)
    times = pool.data["time"]
    ordered = {}
    latest = {}
    for tag, builds in counts.items():
        latest[tag] = max((i for _, i in builds.values()), key=times.__getitem__, default=-1)
        ordered[tag] = sorted(((cards, i) for cards, (_, i) in builds.items()),
                              key=lambda item: (builds[item[0]][0], times[item[1]]), reverse=True)
    return np.array([latest[tag] for tag in tags]), [ordered[tag] for tag in tags]


def compare(index, decks, previous, histories):
    """Recall gains over pooled retrieval, plus the contribution from newly covered masks."""
    latest = np.zeros((len(previous), 7))
    frequent = np.zeros_like(latest)
    recovered = np.zeros_like(latest)
    for r, x, y in Masks().contexts(decks):
        draws = len(x) // len(previous)
        prior = np.repeat(previous, draws)
        known = np.flatnonzero(prior >= 0)
        chosen = np.full(len(x), -1)
        for j in known:
            seen = set(x[j, :r].tolist())
            for cards, i in histories[j // draws]:
                if seen <= cards:
                    chosen[j] = i
                    break
        selected = np.flatnonzero(chosen >= 0)
        if not len(selected):
            continue
        # A compatible prior deck is itself in the pool, so fallback never changes.
        scores, support = index.score(x[selected])
        assert np.all(support > 0)
        ranked = rank_scores(scores, 8 - r, index.vocabulary)
        hidden = y[selected, :, None]

        def recall(cards):
            return (hidden == cards[:, None, :]).any(axis=2).mean(axis=1)

        pooled = recall(ranked)
        last = index.rows[prior[selected], :8]
        compatible = (last[:, :, None] == x[selected, None, :r]).any(axis=1).all(axis=1)
        gain = recall(index.rows[chosen[selected], :8]) - pooled
        for result, values in ((latest, np.where(compatible, recall(last) - pooled, 0)),
                               (frequent, gain), (recovered, np.where(compatible, 0, gain))):
            change = np.zeros(len(x))
            change[selected] = values
            result[:, r - 1] = change.reshape(len(previous), draws).mean(axis=1)
    return latest, frequent, recovered


def frozen_pool():
    pool = Corpus.read("broad_20261216.json.gz")
    if pool.data["time"].astype("datetime64[ms]").max() >= START:
        raise ValueError("history overlaps validation")
    vocab = vocabulary_from_metadata(pool.meta)
    return pool, pack(pool, np.arange(len(pool.data)), vocab)


def validation(vocab):
    for name, mode in (("ladder", "PvP"), ("ranked", "pathOfLegend")):
        corpus = Corpus.read(f"{name}_20261217.json.gz")
        times = corpus.data["time"].astype("datetime64[ms]")
        indices = np.flatnonzero((times >= START) & (times < END)
                                 & (corpus.data["battle_type"] == corpus.types.index(mode)))
        decks = pack(corpus, indices, vocab)
        yield name, mode, corpus.data[indices], decks


def main():
    pool, packed = frozen_pool()
    index = RetrievalIndex(packed)
    for name, mode, rows, decks in validation(index.vocabulary):
        owners = rows["owner"]
        previous, ordered = histories(pool, mode, owners, index)
        known = previous >= 0
        repeats = (np.sort(index.rows[previous[known], :8]) ==
                   np.sort(decks.rows[known, :8])).all(axis=1)
        print(name, len(rows), "battles,", known.sum(), "with history,", repeats.sum(),
              "exact repeats", flush=True)
        latest, frequent, recovered = compare(index, decks, previous, ordered)
        groups = np.unique(owners, return_inverse=True)[1]
        difference = frequent - latest
        for label, delta in (("Latest vs pooled", latest), ("Frequency vs pooled", frequent),
                             ("Frequency vs latest", difference), ("Latest incompatible", recovered),
                             ("Latest compatible", difference - recovered)):
            print(label, "by reveal (points)", (100 * delta.mean(axis=0)).round(4))
            print("Mean and owner-clustered 95% interval",
                  np.round(paired(100 * delta.mean(axis=1), groups), 4), flush=True)


if __name__ == "__main__":
    main()

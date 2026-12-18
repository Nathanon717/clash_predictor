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


def latest_rows(pool, mode, owners):
    """Map each query to its owner's latest battle in this mode, or -1."""
    latest = dict.fromkeys(owners.tolist(), -1)
    times = pool.data["time"]
    for i in np.flatnonzero(pool.data["battle_type"] == pool.types.index(mode)):
        owner = pool.data["owner"][i].tobytes()
        previous = latest.get(owner)
        if previous is not None and (previous == -1 or times[i] > times[previous]):
            latest[owner] = i
    return np.array([latest[tag] for tag in owners.tolist()])


def compare(index, decks, previous):
    """Paired recall change per battle and reveal count. Unchanged queries contribute zero."""
    delta = np.zeros((len(previous), 7))
    for r, x, y in Masks().contexts(decks):
        prior = np.repeat(previous, len(x) // len(previous))
        known = np.flatnonzero(prior >= 0)
        cards = index.rows[prior[known], :8]
        compatible = (cards[:, :, None] == x[known, None, :r]).any(axis=1).all(axis=1)
        selected = known[compatible]
        if not len(selected):
            continue
        # A compatible prior deck is itself in the pool, so fallback never changes.
        scores, support = index.score(x[selected])
        assert np.all(support > 0)
        ranked = rank_scores(scores, 8 - r, index.vocabulary)
        hidden = y[selected, :, None]
        pooled = (hidden == ranked[:, None, :]).any(axis=2)
        personal = (hidden == cards[compatible, None, :]).any(axis=2)
        change = np.zeros(len(x))
        change[selected] = personal.mean(axis=1) - pooled.mean(axis=1)
        delta[:, r - 1] = change.reshape(len(previous), -1).mean(axis=1)
    return delta


def main():
    pool = Corpus.read("broad_20261216.json.gz")
    if pool.data["time"].astype("datetime64[ms]").max() >= START:
        raise ValueError("history overlaps validation")
    vocab = vocabulary_from_metadata(pool.meta)
    index = RetrievalIndex(pack(pool, np.arange(len(pool.data)), vocab))
    for name, mode in (("ladder", "PvP"), ("ranked", "pathOfLegend")):
        corpus = Corpus.read(f"{name}_20261217.json.gz")
        times = corpus.data["time"].astype("datetime64[ms]")
        indices = np.flatnonzero((times >= START) & (times < END)
                                 & (corpus.data["battle_type"] == corpus.types.index(mode)))
        decks = pack(corpus, indices, vocab)
        owners = corpus.data["owner"][indices]
        previous = latest_rows(pool, mode, owners)
        known = previous >= 0
        repeats = (np.sort(index.rows[previous[known], :8]) ==
                   np.sort(decks.rows[known, :8])).all(axis=1)
        print(name, len(indices), "battles,", known.sum(), "with history,", repeats.sum(),
              "exact repeats", flush=True)
        delta = 100 * compare(index, decks, previous)
        groups = np.unique(owners, return_inverse=True)[1]
        print("Gain by reveal (points)", delta.mean(axis=0).round(3))
        print("Mean gain and owner-clustered 95% interval", np.round(paired(delta.mean(axis=1), groups), 3))


if __name__ == "__main__":
    main()

import numpy as np

from clash_predictor.data.splitting import Corpus
from clash_predictor.prediction.index import RetrievalIndex
from experiments.opponent_history import compare, histories, pack
from tests.decks import VOCAB, partial


def battle(owner, day, last, mode="PvP"):
    return dict(partial([*"ABCDEFG", last]), type=mode, id=f"#{owner}_202612{day}T000000.000Z")


def test_history_uses_latest_same_mode_and_only_overrides_compatible_queries():
    pool = Corpus([battle("A", 15, "I"), battle("A", 14, "H"), battle("A", 16, "H", "ranked"),
                   battle("B", 15, "H")])
    validation = Corpus([battle("A", 17, "I"), battle("A", 18, "H"), battle("C", 17, "I")])
    index = RetrievalIndex(pack(pool, np.arange(4), VOCAB))
    previous, ordered = histories(pool, "PvP", validation.data["owner"], index)
    np.testing.assert_array_equal(previous, [0, 0, -1])
    decks = pack(validation, np.arange(3), VOCAB)
    latest, frequent, recovered = compare(index, decks, previous, ordered)
    # Only the mask hiding the eighth card can change the last-card prediction.
    np.testing.assert_allclose(latest[:, -1], [1 / 8, -1 / 8, 0])
    assert not latest[2].any() and not frequent[2].any()
    # Equal counts select the latest compatible deck.
    np.testing.assert_allclose(frequent, latest + recovered)


def test_frequency_beats_recency_and_counts_unordered_decks_across_towers():
    older = battle("A", 13, "H")
    older["cards"].reverse()
    older["tower_troop"] = "East"
    pool = Corpus([battle("A", 15, "I"), older, battle("A", 14, "H"),
                   battle("B", 15, "I"), battle("C", 15, "I")])
    validation = Corpus([battle("A", 17, "H"), battle("A", 18, "I")])
    index = RetrievalIndex(pack(pool, np.arange(5), VOCAB))
    previous, ordered = histories(pool, "PvP", validation.data["owner"], index)
    decks = pack(validation, np.arange(2), VOCAB)
    latest, frequent, recovered = compare(index, decks, previous, ordered)
    # With A-G visible, pooled and latest choose I, but A played H twice.
    np.testing.assert_allclose(latest[:, -1], 0)
    np.testing.assert_allclose(frequent[:, -1], [1 / 8, -1 / 8])
    np.testing.assert_allclose(recovered[:, -1], 0)


def test_older_deck_rescues_a_reveal_missing_from_latest():
    variants = [battle(tag, 14, "H") for tag in "BC"]
    for row in variants:
        row["cards"][1] = "Evo B"
    pool = Corpus([battle("A", 15, "I"), battle("A", 14, "H"), *variants])
    validation = Corpus([battle("A", 17, "H")])
    index = RetrievalIndex(pack(pool, np.arange(4), VOCAB))
    previous, ordered = histories(pool, "PvP", validation.data["owner"], index)
    latest, frequent, recovered = compare(index, pack(validation, np.arange(1), VOCAB), previous, ordered)
    # When H is visible and B is hidden, the older deck correctly beats pooled Evo B.
    assert recovered[0, -1] == 1 / 8
    np.testing.assert_allclose(frequent, latest + recovered)

import numpy as np

from clash_predictor.data.splitting import Corpus
from clash_predictor.prediction.index import RetrievalIndex
from experiments.opponent_history import compare, latest_rows, pack
from tests.decks import VOCAB, partial


def battle(owner, day, last, mode="PvP"):
    return dict(partial([*"ABCDEFG", last]), type=mode, id=f"#{owner}_202612{day}T000000.000Z")


def test_history_uses_latest_same_mode_and_only_overrides_compatible_queries():
    pool = Corpus([battle("A", 15, "I"), battle("A", 14, "H"), battle("A", 16, "H", "ranked"),
                   battle("B", 15, "H")])
    validation = Corpus([battle("A", 17, "I"), battle("A", 18, "H"), battle("C", 17, "I")])
    previous = latest_rows(pool, "PvP", validation.data["owner"])
    np.testing.assert_array_equal(previous, [0, 0, -1])
    index = RetrievalIndex(pack(pool, np.arange(4), VOCAB))
    decks = pack(validation, np.arange(3), VOCAB)
    delta = compare(index, decks, previous)
    # Only the mask hiding the eighth card can change the last-card prediction.
    np.testing.assert_allclose(delta[:, -1], [1 / 8, -1 / 8, 0])
    assert not delta[2].any()

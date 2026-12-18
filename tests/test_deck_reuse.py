import numpy as np
import pytest

from clash_predictor.data.splitting import Corpus
from experiments.deck_reuse import breakdown, observations, summarize
from experiments.opponent_history import pack
from tests.decks import VOCAB, partial


def battle(owner, day, last, mode="PvP"):
    return dict(partial([*"ABCDEFG", last]), type=mode, id=f"#{owner}_202612{day}T000000.000Z")


def replay(history, games):
    pool, validation = Corpus(history), Corpus(games)
    packed = pack(pool, np.arange(len(pool.data)), VOCAB)
    decks = pack(validation, np.arange(len(validation.data)), VOCAB)
    return list(observations(pool, packed, "PvP", validation.data, decks))


def test_zero_reveal_reuse_with_frozen_same_mode_history():
    older = battle("A", 12, "H")
    older["cards"].reverse()
    older["tower_troop"] = "East"
    history = [older, battle("A", 14, "H"), battle("A", 16, "I"), battle("A", 16, "I"),
               battle("B", 15, "I"), battle("B", 16, "H"), battle("C", 16, "I", "ranked")]
    changed = battle("A", 19, "H")
    changed["cards"][1] = "Evo B"
    sample = replay(history, [battle("A", 17, "H"), battle("A", 18, "I"), changed,
                              battle("B", 17, "I"), battle("C", 17, "I")])
    assert [obs.hits for obs in sample] == [(False, True, True), (True, False, True),
                                            (False, False, False), (False, False, True)]
    assert [obs.battles for obs in sample] == [3, 3, 3, 2]
    assert [obs.hours for obs in sample] == [24, 48, 72, 24]
    assert all(obs.diversity == 2 for obs in sample)
    np.testing.assert_allclose(summarize(sample), [2, 4, 1/6, 1/6, 5/6, 1/4, 1/4, 3/4])
    result = {(field, label): stats for field, label, stats in breakdown(sample)}
    assert result["hours", "24-48"][:2] == (2, 2)
    assert result["hours", "48-72"][:2] == (1, 1)
    assert result["diversity", "2"] == result["overall", "all"]


def test_reuse_rejects_overlapping_history():
    with pytest.raises(ValueError, match="precede"):
        replay([battle("A", 17, "H")], [battle("A", 17, "H")])

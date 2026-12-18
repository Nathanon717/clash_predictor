import json

import numpy as np
import pytest

from clash_predictor.data.encoding import PackedDecks
from clash_predictor.data.splitting import Corpus, DeckView
from clash_predictor.prediction.index import RetrievalIndex
from experiments import baseline, mode_retrieval as study
from tests.decks import VOCAB


def deck(cards, mode):
    return dict(cards=list(cards), tower_troop="West", type=mode)


def index(rows):
    return RetrievalIndex(PackedDecks(rows, "default", VOCAB))


class Model:
    def score_contexts(self, x, *, game_modes):
        scores = np.zeros((len(x), VOCAB.size))
        scores[:, VOCAB.indices["I"]] = 1
        return scores


def test_same_first_preserves_local_matches_and_falls_back_in_order():
    ladder = deck("ABCDEFGH", "ladder")
    ranked = deck("ABCDEFGI", "ranked")
    indexes = {0: index([ladder]), 1: index([ranked, ranked])}
    # Both modes match, only the other matches, only this mode matches, neither matches.
    seen = ["ABCDEFG", "ABCDEFG", "ABCDEFH", "ABCDEFH", "ABCDEHI"]
    x = np.array([[VOCAB.indices[c] for c in [*cards, "West"]] for cards in seen])
    y = np.array([[VOCAB.indices[c]] for c in "HIGGF"])
    modes = np.array([0, 1, 1, 0, 1])
    scores, other = study.score_batch([Model()], indexes, x, y, modes, VOCAB)
    np.testing.assert_array_equal(other, [False, False, True, False, False])
    np.testing.assert_array_equal(scores, [
        [0, 1, 0, 0, 0],  # model
        [0, 1, 1, 1, 0],  # pooled, two Ranked votes vs one Ladder
        [1, 1, 0, 1, 0],  # same only
        [1, 1, 1, 1, 0],  # same first
    ])


def test_validation_route_is_fixed_before_test_and_resumes(tmp_path, monkeypatch):
    ladder = deck("ABCDEFGH", "ladder")
    ranked = deck("ABCDEFGI", "ranked")
    indexes = {0: index([ladder]), 1: index([ranked] * 2)}
    data = baseline.Data.__new__(baseline.Data)
    data.corpus = Corpus([ladder, ranked, dict(ranked, type="ladder"), dict(ladder, type="ranked")])
    data.vocab, data.masks = VOCAB, {}
    data.val = DeckView(data.corpus, np.array([0, 1]))
    data.test = DeckView(data.corpus, np.array([2, 3]))
    monkeypatch.setattr(study, "prepare", lambda *_: ([Model()], indexes, "test"))
    study.run(data, tmp_path, device="cpu")
    result = json.loads((tmp_path / "summary.json").read_text())
    assert result["route"][-1] == "same_only"
    test = result["test"]
    assert test["fallback"][-1]["other_only"] == 14
    assert test["fallback"][-1]["other_mode"] == 100
    assert test["scores"]["validation_route"]["by_reveal"][-1] == test["scores"]["same_only"]["by_reveal"][-1]
    assert test["scores"]["same_first"]["by_reveal"][-1] > test["scores"]["same_only"]["by_reveal"][-1]
    monkeypatch.setattr(study, "score_batch", lambda *_: pytest.fail("rescored completed reveal count"))
    study.run(data, tmp_path, device="cpu")
    assert result == json.loads((tmp_path / "summary.json").read_text())

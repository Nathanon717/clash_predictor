import numpy as np
import pytest
import torch

from clash_predictor.data.encoding import PackedDecks
from clash_predictor.experiments.evaluation import Masks, RevealMetrics
from clash_predictor.prediction.index import RetrievalIndex
from clash_predictor.vocab import PINNED_VOCAB
from experiments import backoff_chain as study
from tests.decks import VOCAB, make_decks


def rows(decks):
    return np.array([[VOCAB.indices[c] for c in [*cards, tower]] for cards, tower in decks], dtype=np.uint8)


def query(cards, tower="West"):
    return torch.tensor([[VOCAB.indices[c] for c in [*cards, tower]]])


def test_rungs_widen_from_tower_to_mode_to_any_deck():
    pool = study.Pool(rows([("ABCDEFGH", "West"), ("ABCDEFGH", "West"), ("ABCDEFGI", "East"), ("ABCDEFHI", "West")]),
                      np.array([1, 1, 1, 0]), VOCAB.size, "cpu")
    votes, matches = pool.votes(query("ABCDEF"), torch.tensor([1]))
    assert matches[:, 0].tolist() == [2, 3, 4, 4]
    g, h, i = (VOCAB.indices[c] for c in "GHI")
    assert votes[:, 0, [g, h, i]].tolist() == [[2, 2, 0], [3, 2, 1], [3, 3, 2], [3, 3, 2]]
    # Nothing contains all seven reveals. The nearest decks still vote, on the last row only.
    votes, matches = pool.votes(query("BCDEGHI"), torch.tensor([1]))
    assert matches[:, 0].tolist() == [0, 0, 0, 4]
    assert not votes[:3].any()
    assert pool.matched(query("ABCDEF")).tolist() == [True]
    assert pool.matched(query("BCDEGHI")).tolist() == [False]


def test_any_deck_rung_matches_exact_retrieval():
    decks = make_decks(300, seed=3)
    decks += decks[:40]  # repeated builds keep their votes
    packed = PackedDecks(decks, "default", PINNED_VOCAB)
    index, pool = RetrievalIndex(packed), study.Pool(packed.rows, np.arange(len(decks)) % 2, PINNED_VOCAB.size, "cpu")
    for r, x, _ in Masks(reveals=(1, 3, 7)).contexts(PackedDecks(decks[:30] + make_decks(30, seed=4), "default", PINNED_VOCAB)):
        expected, support = index.score(x)
        votes, matches = pool.votes(torch.as_tensor(x), torch.zeros(len(x), dtype=torch.int64))
        np.testing.assert_array_equal(matches[2], support)
        np.testing.assert_array_equal(pool.matched(torch.as_tensor(x)), support > 0)
        shares = votes[2].numpy() / np.maximum(support, 1)[:, None]
        np.put_along_axis(shares, x[:, :-1], 0, axis=1)
        np.testing.assert_allclose(shares, expected, atol=1e-6)


def test_chain_weights_the_next_rung_as_k_decks():
    votes = torch.tensor([[[0., 0.]], [[2., 0.]], [[2., 2.]]])
    matches = torch.tensor([[0.], [2.], [4.]])
    last = torch.tensor([[0., 1.]])
    any_deck = (np.array([2, 2]) + 3 * np.array([0, 1])) / 7
    same_mode = (np.array([2, 0]) + 3 * any_deck) / 5
    np.testing.assert_allclose(study.chain(votes, matches, last, 3)[0], same_mode, rtol=1e-6)
    np.testing.assert_allclose(study.chain(votes, matches, last, 1e-6)[0], [1, 0], atol=1e-5)
    assert study.first_match(votes, matches, last).tolist() == [[1, 0]]
    assert study.first_match(votes, torch.zeros(3, 1), last).tolist() == last.tolist()


@pytest.mark.parametrize("hidden", (1, 4))
def test_ranking_agrees_with_reveal_metrics_on_ties_and_zeros(hidden):
    rng = np.random.default_rng(0)
    scores = rng.integers(0, 4, (200, VOCAB.size)) / 3.
    scores[rng.random(scores.shape) < 0.5] = 0
    scores[0] = 0
    y = np.stack([rng.permutation(VOCAB.size)[:hidden] for _ in range(200)])
    expected = RevealMetrics(8 - hidden).add(scores, y, VOCAB, calibrate=False)
    top = study.top_cards(torch.as_tensor(scores), hidden, torch.as_tensor(np.argsort(VOCAB.tokens)))
    np.testing.assert_allclose(study.hits(top, torch.as_tensor(y)), expected, rtol=1e-6)


def test_miss_recall_keeps_mean_recall_weights():
    # Two reveal counts with one and two contexts per deck. Miss shares are 1/2 and 1/4.
    recall = [np.array([[80.], [40.]]), np.array([[10., 50.], [90., 70.]])]
    missed = [np.array([[False], [True]]), np.array([[True, False], [False, False]])]
    score = study.miss_recall(recall, missed)
    assert score.mean() == pytest.approx((40 * 1 / 2 + 10 * 1 / 4) / (1 / 2 + 1 / 4))
    better = [recall[0] + 6 * missed[0], recall[1] + 6 * missed[1]]
    gain = study.miss_recall(better, missed).mean() - score.mean()
    overall = np.mean([b.mean() - a.mean() for a, b in zip(recall, better)])
    assert gain == pytest.approx(6) and overall == pytest.approx(6 * 3 / 8)
    with pytest.raises(ValueError, match="every context"):
        study.miss_recall(recall, [m & False for m in missed])


def test_evaluation_uses_mode_and_tower_before_the_model():
    class Model:
        def score_contexts(self, x, *, game_modes):
            scores = np.zeros((len(x), VOCAB.size), dtype=np.float32)
            scores[:, VOCAB.indices["H"]] = 0.5
            return scores

    pool = rows([("ABCDEFGH", "West"), ("ABCDEFGI", "East"), ("ABCDEFGH", "West")])
    held = rows([("ABCDEFGI", "East"), (["A", "Evo B", *"CDEFGH"], "West")])
    data = dict(rows=pool, row_modes=np.array([1, 1, 0]), modes=np.array([1, 0]), groups=np.array([0, 1]))
    for r in study.REVEALS:
        x = held[:, [*range(r), 8]]
        found = [any(set(q[:-1]) <= set(p[:8]) for p in pool.tolist()) for q in x.tolist()]
        data.update({f"x{r}": x, f"y{r}": held[:, r:8], f"missed{r}": ~np.array(found)})
    assert data["missed7"].tolist() == [False, True]
    scores, _ = study.evaluate(data, VOCAB, study.study_arms([Model(), Model()], "cpu"), "cpu")
    last_card = {name: a[:, 6].tolist() for name, a in scores.items()}
    # Only the tower separates I from H in the first deck. The second deck matches nothing.
    assert last_card["chain k=0.001"] == [100, 100]
    assert last_card["earlier route"] == last_card["MLP alone"] == [0, 100]
    # B leads the nearest decks' votes, but a revealed Evo B rules it out.
    assert last_card["chain, nearest decks last"] == [100, 100]
    np.testing.assert_array_equal(study.cross_fit(scores, data["groups"])[:, 6], [100, 100])

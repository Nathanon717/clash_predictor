import math

import numpy as np
import pytest
import torch

from experiments import additive_rungs as study
from experiments import backoff_chain as chain
from tests.decks import VOCAB


def rows(decks):
    return np.array([[VOCAB.indices[c] for c in [*cards, tower]] for cards, tower in decks], dtype=np.uint8)


POOL = [("ABCDEFGH", "West"), ("ABCDEFGI", "West"), ("ABCDEFHI", "East"),
        (["Evo B", *"ACDEFGH"], "East"), ("BCDEFGHI", "West")]
MODES = np.array([1, 1, 0, 0, 1])


def brute_logit(candidate, reveals, tower, mode, alpha=1.0):
    """The naive Bayes formula, counted deck by deck."""
    decks = [(set(cards), t, m) for (cards, t), m in zip(POOL, MODES)]
    n = len(decks)
    holding = [d for d in decks if candidate in d[0]]
    others = [d for d in decks if candidate not in d[0]]

    def term(within, outside, categories):
        return (math.log((within + alpha) / (len(holding) + categories * alpha))
                - math.log((outside + alpha) / (len(others) + categories * alpha)))

    logit = math.log((len(holding) + alpha) / (n - len(holding) + alpha))
    for r in reveals:
        if any(r in d[0] for d in decks):
            logit += term(sum(r in d[0] for d in holding), sum(r in d[0] for d in others), 2)
    logit += term(sum(d[1] == tower for d in holding), sum(d[1] == tower for d in others), len(VOCAB.towers))
    logit += term(sum(d[2] == mode for d in holding), sum(d[2] == mode for d in others), 2)
    return logit


def query(cards, tower):
    return np.array([[VOCAB.indices[c] for c in [*cards, tower]]])


@pytest.mark.parametrize("reveals, tower, mode", [("A", "West", 1), ("CG", "East", 0), (["Evo C", "D", "H"], "West", 0)])
def test_naive_bayes_matches_counts_deck_by_deck(reveals, tower, mode):
    model = study.NaiveBayes(rows(POOL), MODES, VOCAB, "cpu")
    x = query(reveals, tower)
    logits = model.logits(torch.as_tensor(x, dtype=torch.int64), torch.tensor([mode]))[0]
    for card in "ABCDEFGHI":
        if card not in reveals:
            assert logits[VOCAB.indices[card]].item() == pytest.approx(brute_logit(card, reveals, tower, mode))


def test_naive_bayes_scores_only_legal_cards_seen_in_training():
    model = study.NaiveBayes(rows(POOL), MODES, VOCAB, "cpu")
    p = model(query(["Evo C", "Evo[2] A"], "West"), [1])[0]
    positive = {VOCAB.tokens[i] for i in np.flatnonzero(p.numpy())}
    # Revealed families are ruled out in every variant. Evo A never appears in training.
    assert positive == {"B", "D", "E", "F", "G", "H", "I", "Evo B"}
    assert p.max() < 1 and model.queries == 1 and model.saturated == 0


def test_popularity_ignores_the_reveals():
    model = study.NaiveBayes(rows(POOL), MODES, VOCAB, "cpu", reveals=False)
    one, two = (model.logits(torch.as_tensor(query(c, "East"), dtype=torch.int64), torch.tensor([0]))
                for c in ("AB", "GH"))
    torch.testing.assert_close(one, two)
    assert one[0, VOCAB.indices["I"]] != one[0, VOCAB.indices["H"]]


def test_miss_recall_and_rungs_through_the_chain():
    pool = rows([("ABCDEFGH", "West"), ("ABCDEFGI", "East"), ("ABCDEFGH", "West")])
    held = rows([("ABCDEFGI", "East"), (["A", "Evo B", *"CDEFGH"], "West")])
    data = dict(rows=pool, row_modes=np.array([1, 1, 0]), modes=np.array([1, 0]), groups=np.array([0, 1]))
    for r in chain.REVEALS:
        x = held[:, [*range(r), 8]]
        found = [any(set(q[:-1]) <= set(p[:8]) for p in pool.tolist()) for q in x.tolist()]
        data.update({f"x{r}": x, f"y{r}": held[:, r:8], f"missed{r}": ~np.array(found)})

    def guess_h(x, modes, nearest):
        scores = torch.zeros((len(x), VOCAB.size))
        scores[:, VOCAB.indices["H"]] = 0.5
        return [scores]

    recalls, on_misses = chain.evaluate(data, VOCAB, study.arms({"H": guess_h}), "cpu")
    # The second deck misses from two reveals on, because no pool deck has Evo B.
    assert [data[f"missed{r}"].tolist() for r in (1, 2)] == [[False, False], [False, True]]
    misses = chain.from_misses(on_misses["H alone"], data)
    assert misses.mean() == pytest.approx(recalls["H alone"][1, 1:].mean())
    per_context = [recalls["H alone"][:, [r - 1]] for r in chain.REVEALS]
    np.testing.assert_allclose(misses, chain.miss_recall(per_context, [data[f"missed{r}"][:, None] for r in chain.REVEALS]))
    # On a miss every rung is empty, so the chain passes the last rung through.
    np.testing.assert_array_equal(on_misses["H last, strict"], on_misses["H alone"])
    np.testing.assert_array_equal(on_misses["H last, k=1"], on_misses["H alone"])
    assert recalls["H last, strict"][0].tolist() == [100] * 7


def test_verdict_uses_the_whole_interval():
    assert study.verdict(0.2, 0.9) == "matches the MLP"
    assert study.verdict(1.1, 3.0) == "MLP clearly better"
    assert study.verdict(0.5, 1.5) == "unresolved"

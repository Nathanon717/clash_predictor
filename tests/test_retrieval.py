import pytest

from clash_predictor.prediction.retrieval import predict

TOWER = "Tower Princess"


def test_frequency_and_fallback_order():
    decks = [{"cards": ["Knight", card]} for card in ("Zap", "Zap", "Arrows")]
    source, scores = predict(["Knight"], TOWER, decks, model="unused.pt")
    assert source == "retrieval"
    assert scores == [("Zap", 2 / 3), ("Arrows", 1 / 3)]
    assert predict(["Knight", "Fireball"], TOWER, decks) == ("no match", [])


def test_router_on_miss(monkeypatch):
    monkeypatch.setattr("clash_predictor.prediction.retrieval.historical_scores",
                        lambda cards, tower: {"Knight": .7, "Evo Knight": .2, "Zap": .1})
    assert predict(["Knight"], TOWER, model="historical") == ("historical", [("Zap", .1)])
    with pytest.raises(ValueError):
        predict(["Knight", "Evo Knight"], TOWER)

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from clash_predictor.data import dataset as datamod
from clash_predictor.experiments import evaluation as evalmod
from clash_predictor.vocab import vocab_size, vocab_hash
from tests.test_pipeline import make_decks


def test_transformer_train_eval_save_load(tmp_path):
    from clash_predictor import models
    decks = make_decks(200, seed=7)
    train, test = datamod.deck_split(decks, 0.2, 7)
    model = models.train_transformer(train, d_model=32, nhead=4, num_layers=2,
                                     max_epochs=3, batch=128, dataset="synthetic",
                                     log=lambda *_: None)
    probs, y = model.proba(test)
    assert probs.shape == (len(test) * 8, vocab_size)
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-3)

    f = tmp_path / "m.pt"
    model.save(f)
    back = models.load_model(f)
    assert isinstance(back, models.TransformerModel)
    assert back.meta["vocab_hash"] == vocab_hash
    p1, _ = model.proba(test[:4])
    p2, _ = back.proba(test[:4])
    assert np.allclose(p1, p2, atol=1e-5)

    rep = evalmod.full_report(model, test, robustness=True)
    for k in ("top1", "top3", "top5", "robust@k2", "robust@k6"):
        assert 0.0 <= rep[k] <= 1.0


def test_transformer_rejects_bad_head_dim():
    from clash_predictor import models
    decks = make_decks(40, seed=1)
    with pytest.raises(ValueError):
        models.train_transformer(decks, d_model=30, nhead=4, log=lambda *_: None)

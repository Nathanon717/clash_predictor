import numpy as np
import pytest

torch = pytest.importorskip("torch")

from clash_predictor.data import dataset as datamod
from clash_predictor.experiments import evaluation as evalmod
from clash_predictor.vocab import vocab_size, vocab_hash
from tests.test_pipeline import make_decks


def test_torch_train_eval_save_load(tmp_path):
    from clash_predictor import models
    decks = make_decks(200, seed=7)
    train, test = datamod.deck_split(decks, 0.2, 7)
    model = models.train_torch(train, embed_dim=16, hidden=(32,), max_epochs=3,
                               batch=128, dataset="synthetic", log=lambda *_: None)
    probs, y = model.proba(test)
    assert probs.shape == (len(test) * 8, vocab_size)
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-3)

    f = tmp_path / "m.pt"
    model.save(f)
    back = models.TorchModel.load(f)
    assert back.meta["vocab_hash"] == vocab_hash
    p1, _ = model.proba(test[:4])
    p2, _ = back.proba(test[:4])
    assert np.allclose(p1, p2, atol=1e-5)

    rep = evalmod.full_report(model, test, robustness=True)
    for k in ("top1", "top3", "top5", "robust@k2", "robust@k6"):
        assert 0.0 <= rep[k] <= 1.0

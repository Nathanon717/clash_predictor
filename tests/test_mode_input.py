import json

import numpy as np
import pytest
import torch

from clash_predictor.data.encoding import PackedDecks, game_mode_ids
from clash_predictor.data.splitting import Corpus, DeckView
from clash_predictor.experiments.evaluation import Masks
from clash_predictor.models.mlp import TorchModel, train_torch
from clash_predictor.vocab import PINNED_VOCAB
from experiments import baseline, mode_input
from tests.decks import make_decks


def observations(n):
    rows = make_decks(n)
    for i, row in enumerate(rows):
        row["type"] = ("PvP", "pathOfLegend")[i % 2]
        row["tower_troop"] = ("Cannoneer", "Tower Princess")[i % 2]
    return rows


def test_modes_follow_masks_and_shuffle_without_changing_cards():
    view = DeckView(Corpus(observations(20)), np.random.default_rng(42).permutation(20))
    plain = PackedDecks(view, "default", PINNED_VOCAB)
    packed = PackedDecks(view, "default", PINNED_VOCAB)
    packed.attach_game_modes(view)
    modes = game_mode_ids(view)
    np.testing.assert_array_equal(modes, view.indices % 2)
    for (r, x, y), (_, augmented, targets) in zip(Masks().contexts(plain), Masks().contexts(packed)):
        np.testing.assert_array_equal(augmented[:, :-1], x)
        np.testing.assert_array_equal(augmented[:, -1], np.repeat(modes, 8 if r == 7 else 3))
        np.testing.assert_array_equal(targets, y)
    for x, _ in packed.masked_batches(7, np.random.default_rng(0), shuffle=np.random.default_rng(1)):
        ranked = (x[:, :-1] == PINNED_VOCAB.indices["Tower Princess"]).any(axis=1)
        np.testing.assert_array_equal(x[:, -1], ranked)


@pytest.mark.parametrize("variant", mode_input.VARIANTS)
def test_resume_and_predict_with_mode(tmp_path, variant):
    rows = observations(18)
    state = tmp_path / "epoch.train"
    args = dict(device="cpu", embed_dim=8, hidden=(16,), validation_decks=rows[14:],
                max_epochs=2, task="multilabel", game_mode=variant)

    def interrupt(line):
        if line.startswith("epoch"):
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        train_torch(rows[:14], state_path=state, log=interrupt, **args)
    model = train_torch(rows[:14], state_path=state, resume=True, **args)
    reference = train_torch(rows[:14], **args)
    for a, b in zip(model.net.parameters(), reference.net.parameters()):
        assert torch.equal(a, b)
    path = tmp_path / "model.pt"
    model.save(path)
    restored = TorchModel.load(path)
    partial = dict(cards=rows[0]["cards"][:3], tower_troop=rows[0]["tower_troop"])
    inputs = [dict(partial, type=t) for t in ("ladder", "ranked")]
    scores = restored.score_partial(inputs)
    np.testing.assert_array_equal(scores, model.score_partial(inputs))
    assert not np.array_equal(scores[0], scores[1])
    assert not scores[:, [model.vocabulary.indices[c] for c in partial["cards"]]].any()
    with pytest.raises(ValueError, match="game mode"):
        restored.score_partial([partial])
    with pytest.raises(ValueError, match="game mode"):
        train_torch([dict(rows[0], type="war")], **args)


def test_miniature_study(tmp_path, monkeypatch):
    monkeypatch.setattr(baseline, "OUT", tmp_path / "baseline")
    monkeypatch.setattr(baseline, "EPOCHS", 2)
    monkeypatch.setattr(mode_input, "V1", dict(mode_input.V1, embed=8, hidden=[16], batch=8, warmup=2))
    data = baseline.Data.__new__(baseline.Data)
    data.corpus = Corpus(observations(36))
    data.vocab, data.masks = PINNED_VOCAB, {}
    data.train = DeckView(data.corpus, np.arange(20))
    data.val = DeckView(data.corpus, np.arange(20, 28))
    data.test = DeckView(data.corpus, np.arange(28, 36))
    for seed in mode_input.SEEDS:
        path = mode_input.reference(seed)
        model = baseline.train(data, mode_input.V1, seed, path, device="cpu")
        for split in ("val", "test"):
            baseline.score(data, model, split, path.with_suffix(f".{split}.npz"))

    out = tmp_path / "study"
    mode_input.run(data, out, device="cpu")
    assert len(list(out.glob("*.pt"))) == 10
    assert not list(out.glob("*.train"))
    result = json.loads((out / "summary.json").read_text())
    for variant in mode_input.VARIANTS:
        screen = result["screen"][variant]
        assert result["selected_lr"][variant] == float(max(screen, key=screen.get))
        assert len(result["test"]["scores"][variant]["by_seed"]) == 3
        assert len(result["test"]["scores"][variant + "_flipped"]["by_reveal"]) == 7
    assert "embedding - binary" in result["test"]["differences_pp"]
    monkeypatch.setattr(baseline, "train", lambda *a, **k: pytest.fail("retrained a completed fit"))
    mode_input.run(data, out, device="cpu")
    assert result == json.loads((out / "summary.json").read_text())
    data.test.indices = data.test.indices[::-1]
    with pytest.raises(AssertionError):
        mode_input.preflight(data)

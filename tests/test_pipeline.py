import random

import numpy as np
import pytest

from clash_predictor.vocab import full_vocab, vocab_size, token_to_idx, idx_to_token, vocab_hash, strip_evo
from clash_predictor.data import encoding as encode
from clash_predictor.data import dataset as datamod
from clash_predictor.experiments import evaluation as evalmod


CARDS = [c for c in full_vocab if c not in {"Cannoneer", "Dagger Duchess", "Royal Chef",
                                            "Tower Princess"} and not c.startswith("Evo ")]
TOWERS = ["Cannoneer", "Dagger Duchess", "Royal Chef", "Tower Princess"]


def make_decks(n, seed=0):
    rng = random.Random(seed)
    out = []
    for i in range(n):
        cards = rng.sample(CARDS, 8)
        out.append({"id": f"#T{i}_x", "arena": "Test", "cards": cards,
                    "tower_troop": rng.choice(TOWERS)})
    return out


# --- vocab -----------------------------------------------------------------

def test_vocab_roundtrip():
    assert len(full_vocab) == vocab_size == len(set(full_vocab))
    for i, t in idx_to_token.items():
        assert token_to_idx[t] == i
    assert len(vocab_hash) == 12


def test_strip_evo():
    assert strip_evo("Evo Knight") == "Knight"
    assert strip_evo("Knight") == "Knight"


# --- encode --------------------------------------------------------------- -

def test_leave_one_out_shapes():
    decks = make_decks(20)
    X, y = encode.encode_sparse(decks)
    assert X.shape == (20 * 8, vocab_size)
    assert len(y) == 20 * 8
    # each row: 7 remaining cards + 1 tower = 8 set bits
    assert X.getnnz(axis=1).min() == 8 and X.getnnz(axis=1).max() == 8


def test_target_not_in_context():
    decks = make_decks(10)
    for ctx, extra, target in encode.iter_samples(decks):
        assert target not in ctx


def test_evo_ignore_collapses():
    d = [{"id": "x", "cards": ["Evo Knight"] + CARDS[:7], "tower_troop": "Cannoneer"}]
    # 'Evo Knight' would KeyError under default only if not in vocab; it is, so
    # check ignore maps it to 'Knight'
    seqs = encode.encode_sequences(d, evo_mode="ignore")
    ids = {i for s, _ in seqs for i in s} | {t for _, t in seqs}
    assert token_to_idx["Knight"] in ids
    assert token_to_idx["Evo Knight"] not in ids


# --- data ----------------------------------------------------------------- -

def test_split_is_deck_level_and_disjoint():
    decks = make_decks(100)
    for i, d in enumerate(decks):
        d["id"] = f"#deck{i}"
    train, test = datamod.deck_split(decks, 0.25, seed=1)
    assert len(test) == 25 and len(train) == 75
    assert set(d["id"] for d in train).isdisjoint(d["id"] for d in test)


def test_save_load_roundtrip(tmp_path):
    decks = make_decks(15)
    p = tmp_path / "d.json.gz"
    datamod.save_dataset(decks, str(p), meta={"note": "hi"})
    loaded, meta = datamod.load_dataset(str(p), with_meta=True)
    assert len(loaded) == 15 and meta["note"] == "hi" and "_meta" not in loaded[0]


def test_clean_drops_bad_decks():
    decks = make_decks(5) + [
        {"cards": CARDS[:7], "tower_troop": "Cannoneer"},                # 7 cards
        {"cards": CARDS[:1] * 8, "tower_troop": "Cannoneer"},            # dups
        {"cards": CARDS[:8], "tower_troop": "Nope"},                     # bad tower
    ]
    assert len(datamod.clean(decks)) == 5


# --- model + eval (sklearn, tiny) ----------------------------------------- -

def test_sklearn_train_eval_smoke():
    from clash_predictor import models
    decks = make_decks(120, seed=3)
    train, test = datamod.deck_split(decks, 0.2, 3)
    model = models.train_sklearn(train, hidden=(32,), max_iter=8, dataset="synthetic")
    probs, y = model.proba(test)
    assert probs.shape == (len(test) * 8, vocab_size)
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-3)
    rep = evalmod.full_report(model, test, robustness=True)
    for k in ("top1", "top3", "top5", "ece", "robust@k4"):
        assert 0.0 <= rep[k] <= 1.0


def test_sklearn_save_load(tmp_path):
    from clash_predictor import models
    decks = make_decks(80, seed=4)
    model = models.train_sklearn(decks, hidden=(16,), max_iter=5, dataset="synthetic")
    f = tmp_path / "m.pkl"
    model.save(f)
    back = models.SklearnModel.load(f)
    assert back.meta["vocab_hash"] == vocab_hash
    p1, _ = model.proba(decks[:5])
    p2, _ = back.proba(decks[:5])
    assert np.allclose(p1, p2)


def test_report_reuses_predictions():
    from unittest.mock import Mock

    model = Mock(meta={})
    model.proba.return_value = (np.eye(8), np.arange(8))
    decks = make_decks(1)
    report = evalmod.full_report(model, decks, robustness=False)
    model.proba.assert_called_once_with(decks, "default")
    assert report["top1"] == 1 and report["ece"] == 0

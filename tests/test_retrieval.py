import json
import sys

import numpy as np
import pytest

from clash_predictor import cli
from clash_predictor.data.dataset import save_dataset
from clash_predictor.data.encoding import PackedDecks
from clash_predictor.data.splitting import Corpus, DeckView
from clash_predictor.prediction.index import RetrievalIndex
from clash_predictor.vocab import Vocabulary

from clash_predictor.prediction.retrieval import predict, retrieve

TOWER = "Tower Princess"


def test_frequency_and_fallback_order():
    decks = [{"cards": ["Knight", card]} for card in ("Zap", "Zap", "Arrows")]
    source, scores = predict(["Knight"], TOWER, decks, model="unused.pt")
    assert source == "retrieval"
    assert scores == [("Zap", 2 / 3), ("Arrows", 1 / 3)]
    assert predict(["Knight", "Fireball"], TOWER, decks) == ("no match", [])


def test_router_on_miss(monkeypatch):
    from clash_predictor.vocab import PINNED_VOCAB

    from clash_predictor.models.mlp import TorchModel, _build_net
    import torch

    net = _build_net(2, [], 0)
    with torch.no_grad():
        net.mlp[0].weight.zero_()
        net.mlp[0].bias.fill_(-1000)
        for name in ("Knight", "Evo Knight", "Zap", TOWER):
            net.mlp[0].bias[PINNED_VOCAB.indices[name]] = 0
    model = TorchModel(net, {**PINNED_VOCAB.metadata(), "task": "multilabel"})
    monkeypatch.setattr("clash_predictor.models.historical.historical_model", lambda n: model)
    assert predict(["Knight"], TOWER, model="historical") == ("historical", [("Zap", .5)])
    with pytest.raises(ValueError):
        predict(["Knight", "Evo Knight"], TOWER)


TOKENS = [*'ABCDEFGHIJ', 'Evo A', 'Evo[2] A']
VOCAB = Vocabulary(dict(tokens=['T', *TOKENS, 'U', 'V'], tower_troops=list('TUV'),
                        playable_tokens=TOKENS, variant_policy='levels'))


def build(first='A', last='H', tower='T', **kwargs):
    return dict(cards=[first, *'BCDEFG', last], tower_troop=tower, **kwargs)


@pytest.mark.parametrize("mode", ["default", "both", "ignore"])
@pytest.mark.parametrize("exact", [False, True])
def test_stream_and_index_agree_on_levels_replays_and_towers(mode, exact):
    a = build("Evo[2] A", id="a")
    data = [a, {**a, "cards": a["cards"][::-1]}, build("Evo A", "I", "U"),
            build(tower="unknown"), build(last="A"), build(last="unknown"),
            *([build(last="J")] * 9)]
    corpus = Corpus(data)
    view = DeckView(corpus, np.arange(len(corpus.data)))
    index = RetrievalIndex(PackedDecks(view, mode, VOCAB))
    for cards in (["B"], ["B", "A"], ["Evo A"], ["Evo[2] A", *"BCDEFG"], ["I", "J"]):
        for tower in "TUV":
            n, scores = retrieve(cards, tower, iter(data), vocabulary=VOCAB,
                                 retrieval_evo=mode, exact_tower=exact)
            assert index.query(cards[::-1], tower, exact_tower=exact) == (n, scores)
            assert sum(scores.values()) == pytest.approx(8 - len(cards) if n else 0)
            if cards == ["B"]:
                assert n == ({"T": 10, "U": 1, "V": 0}[tower] if exact else 11)
            if cards == ["B", "A"] and not exact:
                assert n == (11 if mode == "ignore" else 9)
    with pytest.raises(ValueError, match="distinct"):
        index.query(["A", "Evo[2] A"], "T")
    with pytest.raises(ValueError, match="unsupported"):
        index.query(["Evo[1] A"], "T")


def test_conflicting_replay_cannot_hide_behind_query_or_projection():
    for conflict in (build("Evo A"), build(tower="U"), build(last="I")):
        with pytest.raises(ValueError, match="conflicting"):
            retrieve(["H"], "T", [build(id="x"), dict(conflict, id="x")],
                     vocabulary=VOCAB, exact_tower=True, retrieval_evo="ignore")


def test_cli_support_and_retrieval_only(tmp_path, monkeypatch, capsys):
    path = save_dataset([build(), build(last="I", tower="U")], tmp_path / "pool.gz",
                        meta=VOCAB.metadata())
    args = ["exp.py", "predict", "--seen", *"ABCDEFG", "--dataset", str(path),
            "--details", "--model", "none", "--tower"]
    for suffix, expected, n in [(["V"], "retrieval\n 50.00%  H\n 50.00%  I\n", 2),
                                (["T", "--exact-tower"], "retrieval\n100.00%  H\n", 1),
                                (["V", "--exact-tower"], "no match\n", 0)]:
        monkeypatch.setattr(sys, "argv", args + suffix)
        assert cli.main() is None
        out = capsys.readouterr()
        assert out.out == expected and f"matches={n}" in out.err


def test_chunked_index_counts_across_bitmap_and_count_boundaries():
    packed = PackedDecks([build(), build(last="I")], "default", VOCAB)
    packed.rows = np.repeat(packed.rows, [65536, 1], axis=0)
    index = RetrievalIndex(packed)
    assert index.query(list("ABCDEFG"), "T") == (65537, {"H": 65536/65537, "I": 1/65537})
    assert index.present.nbytes == VOCAB.size * 8193
    assert sum(ids.nbytes for ids in index.postings) == 32 * 65537


def test_export_and_reusable_index_follow_frozen_vocabulary(tmp_path, monkeypatch, capsys):
    source = save_dataset([build("Evo[2] A")] * 20, tmp_path / "source.gz")
    vocab = tmp_path / "vocab.json"
    vocab.write_text(json.dumps(VOCAB.export()))
    pool = tmp_path / "pool.gz"
    manifest = tmp_path / "fixed.json"
    monkeypatch.setattr(sys, "argv", ["exp.py", "split", "--dataset", str(source),
                                     "--train-out", str(pool), "--benchmark-out", str(manifest),
                                     "--vocab", str(vocab), "--evo", "ignore"])
    assert cli.main() is None
    capsys.readouterr()
    index = RetrievalIndex.from_dataset(pool)
    assert index.query(list("BCDEFGH"), "T") == (14, {"A": 1.})
    assert index.query(["Evo A"], "V", exact_tower=True) == (0, {})
    monkeypatch.setattr(sys, "argv", ["exp.py", "predict", "--dataset", str(pool),
                                     "--seen", *"BCDEFGH", "--tower", "T", "--model", "none"])
    assert cli.main() is None
    assert capsys.readouterr().out == "retrieval\n100.00%  A\n"

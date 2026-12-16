"""End-to-end routing with controlled logits, independent of local artifacts."""
import json
import sys

import numpy as np
import pytest
import torch

from clash_predictor import cli, models
from clash_predictor.data.dataset import save_dataset
from clash_predictor.data.encoding import PackedDecks
from clash_predictor.models import historical
from clash_predictor.models.mlp import TorchModel, _build_net
from clash_predictor.prediction import Predictor, RetrievalIndex
from clash_predictor.prediction.inference import rank_scores
from clash_predictor.prediction.retrieval import predict
from clash_predictor.vocab import Vocabulary


CARDS = [*reversed("ABCDEFGHIJKLMNO"), "Evo A", "Evo B"]
VOCAB = Vocabulary(dict(tokens=["T", *CARDS, "U"], playable_tokens=CARDS, tower_troops=["T", "U"]))


def record(cards, tower="T"):
    return dict(cards=list(cards), tower_troop=tower)


def network(task="multilabel", **meta):
    net = _build_net(2, [], 0, size=VOCAB.size)
    with torch.no_grad():
        net.mlp[0].weight.zero_()
        net.mlp[0].bias.zero_()
    return TorchModel(net, {**VOCAB.metadata(), "task": task, **meta})


def pool():
    return RetrievalIndex(PackedDecks([record("ABCDEFGH"), record("ABCDEFGI", "U")],
                                      "default", VOCAB))


def test_lazy_mixed_routing_order_ties_and_reuse(monkeypatch):
    partial, last = network(), network("loo")
    loads, batches = [], []

    def load(path, *, snapshot):
        loads.append((path, snapshot))
        return {"early.pt": partial, "late.pt": last}[path]

    monkeypatch.setattr(models, "load_model", load)
    partial.net.register_forward_pre_hook(lambda net, args: batches.append(len(args[0])))
    router = Predictor(pool(), "early.pt", last_card_model="late.pt", snapshot="old.json")
    hit = router.predict(list("GFEDCBA"), "T", top=1)
    assert hit.scores == (("H", .5),) and hit.matches == hit.candidates == 2
    assert hit.score_kind == "frequency" and not loads
    queries = [record("JI"), record("ABCDEFG"), record("BCDEFGJ"), record("K")]
    early, again, late, other = router.predict_many(iter(queries), top=1)
    assert again == hit
    assert early.scores == other.scores == (("A", .5),)
    assert early.matches == late.matches == 0
    assert early.score_kind == "inclusion" and late.score_kind == "last_card"
    assert late.scores[0][0] == "A" and late.scores[0][1] == pytest.approx(1 / late.candidates)
    assert batches == [2]
    assert router.predict(["I", "J"], "T", top=1) == early
    assert loads == [("early.pt", "old.json"), ("late.pt", "old.json")]
    assert router.predict_many([]) == []


def test_historical_pair_selected_once_per_route(monkeypatch):
    calls = []

    def choose(n):
        calls.append(n)
        return network("loo" if n == 7 else "multilabel")

    monkeypatch.setattr(historical, "historical_model", choose)
    router = Predictor(model="historical")
    results = router.predict_many(record("ABCDEFG"[:n]) for n in (6, 7, 1, 7))
    assert calls == [6, 7]
    assert [r.task for r in results] == ["multilabel", "loo"] * 2
    assert all(r.source == "historical" and r.matches is None for r in results)


def test_missing_tower_only_allows_pooled_retrieval():
    router = Predictor(pool(), "unused.pt")
    assert router.predict(["A"]).matches == 2
    miss = router.predict(["J"])
    assert miss.source == "no match" and miss.matches == 0 and "tower" in miss.notices[0]
    for other in (Predictor(pool(), exact_tower=True), Predictor(model="unused.pt")):
        with pytest.raises(ValueError, match="tower"):
            other.predict(["A"])
    with pytest.raises(ValueError, match="unsupported retrieval"):
        Predictor(pool()).predict(["A"], "unknown")
    assert predict(["A"], "T", [{"cards": ["A"]}], vocabulary=VOCAB) == ("no match", [])


def test_fallback_has_own_mapping_and_row_specific_warnings():
    ids = [VOCAB.indices[c] for c in "ABCDEFGHT"]
    net = network(evo_mode="both", train_input_ids=ids)
    router = Predictor(pool(), net)
    unusual, known = router.predict_many([record(["Evo B"], "U"), record("HI")])
    assert unusual.score_kind == "ranking" and "Evo B, U" in unusual.notices[0]
    assert "B" not in dict(unusual.scores) and "Evo B" not in dict(unusual.scores)
    assert "I" in known.notices[0] and "Evo B" not in known.notices[0]
    ignored = Predictor(pool(), network(evo_mode="ignore")).predict(["Evo[2] A"], "T", top=50)
    assert ignored.matches is None and "retrieval unsupported" in ignored.notices[0]
    assert ignored.evo_mode == "ignore" and ignored.vocab_hash == VOCAB.hash
    assert [name for name, _ in ignored.scores] == list("BCDEFGHIJKLMNO")
    with pytest.raises(ValueError, match="unsupported inputs"):
        router.predict(["Z"], "T")


def test_out_of_distribution_scores_and_invalid_requests():
    router = Predictor(model=network(hidden_weights=[1, 0, 0, 0, 0, 0, 0]))
    assert router.predict(["A"], "T").score_kind == "ranking"
    assert router.predict(list("ABCDEFG"), "T").score_kind == "inclusion"
    assert Predictor(model=network("loo")).predict(["A"], "T").score_kind == "ranking"
    for top in (0, -1, True, 1.5):
        with pytest.raises(ValueError, match="positive"):
            router.predict(["A"], "T", top=top)
    for bad in (None, {}, record([]), record(["A", "Evo A"]), record("ABCDEFGH")):
        with pytest.raises(ValueError):
            router.predict_many([bad])


def test_ranking_matches_reference_at_both_widths():
    rows = np.random.default_rng(42).integers(0, 4, (32, VOCAB.size)).astype(float)
    rows[0] = 0
    before = rows.copy()
    for k in (1, 8, 12, 13, 30):
        for row, ids in zip(rows, rank_scores(rows, k, VOCAB)):
            expected = sorted(np.flatnonzero(row), key=lambda i: (-row[i], VOCAB.tokens[i]))
            assert list(ids[ids >= 0]) == expected[:k]
    np.testing.assert_array_equal(rows, before)


def test_cli_json_support_and_ranking_display(tmp_path, monkeypatch, capsys):
    path = save_dataset([record("ABCDEFGH")], tmp_path / "pool.gz", meta=VOCAB.metadata())
    args = ["exp.py", "predict", "--seen", "A", "--dataset", str(path)]
    monkeypatch.setattr(sys, "argv", args + ["--json", "--top", "1"])
    assert cli.main() is None
    data = json.loads(capsys.readouterr().out)
    assert "one matching observation" in data["notices"][0]
    assert data["matches"] == 1 and data["scores"] == [["B", 1.]]
    assert data["candidates"] == data["hidden"] == 7 and data["tower_policy"] == "pooled"
    monkeypatch.setattr(models, "load_model", lambda *a, **kw: network("loo"))
    monkeypatch.setattr(sys, "argv", ["exp.py", "predict", "--seen", "J", "--tower", "T",
                                     "--model", "unused.pt", "--top", "1"])
    assert cli.main() is None
    output = capsys.readouterr()
    assert "ranking weights" in output.err and "%" not in output.out

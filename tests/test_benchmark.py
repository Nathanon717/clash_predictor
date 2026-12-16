"""Hand-scored fixtures plus replay through the public runner."""

import json
import sys
from itertools import combinations
from math import comb

import numpy as np
import pytest

from clash_predictor import cli
from clash_predictor.data.dataset import save_dataset
from clash_predictor.data.encoding import PackedDecks
from clash_predictor.data.splitting import Corpus
from clash_predictor.experiments import evaluation, training
from clash_predictor.experiments.benchmark import benchmark, freeze
from clash_predictor.experiments.comparison import paired
from clash_predictor.experiments.references import References
from clash_predictor.prediction.retrieval import predict
from clash_predictor.vocab import Vocabulary, strip_evo


VOCAB = Vocabulary({"cards": list("ABCDEFGHIJ"), "evolutions": ["A"], "tower_troops": ["T", "U", "V"]})
CARDS = ["Evo A", *"BCDEFGH"]


def deck(cards=CARDS, tower="T"):
    return {"cards": list(cards), "tower_troop": tower}


def test_any_hit_precision_recall_abstention_and_top_calibration():
    m = evaluation.RevealMetrics(6, bins=2)
    # First context gets both hidden cards in three guesses. Second gets
    # one at rank two. Third abstains. Scores of zero never fill a slot.
    scores = np.array([[.9, .8, .7, 0], [.5, .1, 0, 0], [0, 0, 0, 0]])
    targets = np.array([[0, 2], [1, 3], [0, 1]])
    recalls = [m.add(p, y, None, calibrate=True) for p, y in zip(
        np.split(scores, [1]), np.split(targets, [1]))]
    np.testing.assert_array_equal(np.concatenate(recalls), [.5, .5, 0.])
    row = m.report(reliability=True)
    assert row["coverage"] == row["top3"] == 2/3
    assert row["top1"] == row["recall_at_hidden"] == 1/3
    assert row["recall3"] == row["recall5"] == .5
    assert row["precision3"] == 1/3 and row["precision5"] == .2
    assert row["calibration_contexts"] == 2
    assert row["ece"] == pytest.approx(.2)
    assert row["brier"] == pytest.approx((.1**2 + .5**2) / 2)
    assert row["inclusion_brier"] == pytest.approx((.1**2 + .8**2 + .3**2 + .5**2 + .9**2 + 1) / 2)
    assert row["predicted_count"] == pytest.approx(1.5)
    assert row["reliability"] == [dict(bin=1, count=2, accuracy=.5, confidence=.7)]
    for bad in (np.nan, np.inf, -.1, 1.1):
        with pytest.raises(ValueError, match="finite"):
            m.add(np.array([[bad, .5]]), targets[:1], None, calibrate=True)


def test_exhaustive_masks_are_the_254_distinct_proper_subsets():
    packed = PackedDecks([deck()], "default", VOCAB)
    seen = set()
    for r, x, y in evaluation.Masks(exhaustive=True).contexts(packed):
        assert len(x) == comb(8, r)
        for context, hidden in zip(x, y):
            assert context[-1] == VOCAB.indices["T"]
            reveal = frozenset(context[:-1])
            assert len(reveal) == r and not reveal.intersection(hidden)
            assert reveal.union(hidden) == set(packed.rows[0, :8])
            seen.add(reveal)
    assert len(seen) == 254
    reversed_deck = PackedDecks([deck(CARDS[::-1])], "default", VOCAB)
    for (_, x, y), (_, alt_x, alt_y) in zip(evaluation.Masks(range(1, 7), exhaustive=True).contexts(packed),
                                             evaluation.Masks(exhaustive=True).contexts(reversed_deck)):
        np.testing.assert_array_equal(x, alt_x)
        np.testing.assert_array_equal(y, alt_y)


def test_candidate_ceiling_support_and_top_confidence():
    metric = evaluation.RevealMetrics(6)
    scores = np.array([[1., 1., 0., 0.], [1., .5, .5, 0.], [0., 0., 0., 0.]])
    targets = np.array([[1, 2], [0, 2], [2, 3]])
    for _ in range(2):
        metric.add(scores, targets, None, calibrate=True, support=np.array([1, 2, 0]))
    row = metric.report()
    assert row["candidate_recall"] == .5
    assert row["recall_at_hidden"] == 1/3
    assert row["by_support"]["1"] == dict(contexts=2, recall_at_hidden=.5, top1=0., confidence=1.)
    assert row["by_support"]["miss"]["confidence"] is None
    assert row["by_support"]["2-9"]["top1"] == 1.


def test_retrieval_routes_exclude_held_tower_and_replay(tmp_path):
    rows = [dict(deck(tower="U" if 14 <= i < 16 else "T"),
                 id=f"#P{i}_20260101T0000{i:02d}.000Z") for i in range(20)]
    corpus = Corpus([*rows, rows[14]])
    _, partition = corpus.partition()
    path = tmp_path / "manifest.json"
    freeze(path, partition, VOCAB, False)
    report = benchmark(corpus, path, compare=("retrieval_tower", "retrieval"))
    by_name = {r["method"]: r for r in report["results"]}
    assert by_name["retrieval"]["mean_recall"] == 1
    assert by_name["retrieval_tower"]["mean_recall"] == 0
    for row in by_name["retrieval_tower"]["by_reveal"].values():
        assert row["miss"]["contexts"] == row["contexts"]
        assert row["candidate_recall"] == row["coverage"] == 0


@pytest.mark.parametrize("mode", ["default", "ignore"])
def test_index_matches_live_frequencies_across_variants_towers_and_misses(mode):
    # Cross multiple bitmap bytes with repeated training observations.
    data = [deck()] * 10 + [deck("ABCDEFGI", "U")] * 7 + [deck("BCDEFGHI")]
    refs = References(PackedDecks(data, mode, VOCAB))
    for r in range(1, 8):
        choices = list(combinations([*CARDS, "J"], r))
        x = np.array([[VOCAB.indices[strip_evo(c) if mode == "ignore" else c] for c in cards]
                      + [VOCAB.indices["V"]] for cards in choices])
        scores = refs.score(x)
        np.testing.assert_array_equal(scores["popular"], scores["tower"])  # Unseen tower
        for cards, row, prior in zip(choices, scores["retrieval"], scores["popular"]):
            _, results = predict(cards, "V", data, vocabulary=VOCAB, top=20, retrieval_evo=mode)
            assert {VOCAB.tokens[i]: row[i] for i in np.flatnonzero(row)} == dict(results)
            assert not ({strip_evo(VOCAB.tokens[i]) for i in np.flatnonzero(prior)}
                        & set(map(strip_evo, cards)))
    priors = refs.score(np.array([[VOCAB.indices["B"], VOCAB.indices["U"]]]))
    assert priors["tower"][0, VOCAB.indices["I"]] == 1
    assert priors["popular"][0, VOCAB.indices["I"]] == pytest.approx(8/18)


def test_paired_inference_retains_battle_weights_and_separates_seed_error():
    # Three observations but only two owners. The common owner contributes
    # twice to the point estimate and once to the cluster variance.
    a = {9: np.array([1., 1., 0]), 8: np.array([.5, .5, 0])}
    b = {None: np.zeros(3)}
    report = paired(a, b, np.array([0, 0, 1]))
    assert report["delta"] == .5
    assert report["held_out"]["clusters"] == 2
    assert report["held_out"]["se"] == pytest.approx(1/3)
    assert 0 < report["held_out"]["p_two_sided"] < 1
    assert report["training"]["seeds"] == [8, 9]
    assert report["training"]["deltas"] == [1/3, 2/3]
    assert report["training"]["sd"] == pytest.approx(np.sqrt(2)/6)
    reverse = paired(b, a, np.array([0, 0, 1]))
    np.testing.assert_allclose(reverse["training"]["ci95"], -np.array(report["training"]["ci95"])[::-1])
    for clusters in (np.zeros(3, dtype=int), np.arange(3)):
        identical = paired(b, b, clusters)
        assert identical["delta"] == 0
        assert identical["held_out"]["p_two_sided"] is identical["training"]["ci95"] is None
    with pytest.raises(ValueError, match="identical training seeds"):
        paired(a, {8: b[None]}, np.arange(3))


def test_frozen_exhaustive_benchmark_population_and_replay_guards(tmp_path):
    path = tmp_path / "fixed.json"
    data = [deck()] * 21 + [deck("ABCDEFGI"), deck("BCDEFGHI"), deck("BCDEFGHX")] + [deck()] * 6
    # Set validation to exactly these three rows, including one unsupported deck.
    for i, d in enumerate(data):
        data[i] = {**d, "id": f"#P{i%5}_20260101T0000{i:02d}.000Z", "arena": "A", "type": "PvP"}
    corpus = Corpus(data)
    _, partition = corpus.partition()
    digest = freeze(path, partition, VOCAB, True)
    with pytest.raises(FileExistsError):
        freeze(path, partition, VOCAB, False)
    report = benchmark(corpus, path, compare=("retrieval", "popular"))
    assert report["benchmark_sha256"] == digest
    assert report["coverage"]["held_out"] == 2 and report["coverage"]["held_out_input"] == 3
    assert report["coverage"]["unseen_target_slots"] == 3
    assert report["comparison"]["held_out"]["clusters"] == 2
    retrieval = report["results"][2]
    assert retrieval["populations"]["base_deck/new"]["decks"] == 2
    assert retrieval["populations"]["arena/A"]["decks"] == 2
    assert retrieval["populations"]["player/seen"]["decks"] == 2
    assert retrieval["populations"]["type/PvP"]["decks"] == 2
    for r, row in retrieval["by_reveal"].items():
        assert row["contexts"] == 2 * comb(8, int(r))
        assert row["match"]["contexts"] == row["answered"]
        assert row["miss"]["recall_at_hidden"] == 0
    assert retrieval["by_reveal"]["7"]["top1"] == 0
    with pytest.raises(ValueError, match="differs"):
        benchmark(Corpus(data[::-1]), path)
    spec = json.loads(path.read_text())
    spec["evaluation_version"] += 1
    path.write_text(json.dumps(spec))
    with pytest.raises(ValueError, match="differs"):
        benchmark(corpus, path)


def test_unknown_players_are_singletons_and_absent_matches_have_no_calibration(tmp_path):
    corpus = Corpus([deck()] * 20)
    parts, partition = corpus.partition()
    data = [deck()] * 20
    # Include a new card in each validation build, keeping all masks supported.
    for i in parts["validation"].indices:
        data[i] = deck("BCDEFGIJ")
    corpus = Corpus(data)
    _, partition = corpus.partition()
    path = tmp_path / "random.json"
    freeze(path, partition, VOCAB, False)
    report = benchmark(corpus, path, compare=("popular", "retrieval"))
    assert report["comparison"]["held_out"]["clusters"] == 2
    run = report["results"][2]
    assert run["populations"]["player/unknown"]["decks"] == 2
    last = run["by_reveal"]["7"]
    assert last["coverage"] == last["top5"] == 0
    assert last["brier"] is last["ece"] is None


def test_cli_sweep_replay_hybrid_routes_and_incompatible_runs(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(training, "MODEL_DIR", tmp_path)
    monkeypatch.setattr(training, "RESULTS_LOG", tmp_path / "log.jsonl")
    data = [deck()] * 21 + [deck(), deck("BCDEFGIJ"), deck("ABCDEFGH")] + [deck()] * 6
    data = [{**row, "id": f"#P{i%5}_20260101T0000{i:02d}.000Z"} for i, row in enumerate(data)]
    path = save_dataset(data, tmp_path / "d.gz", meta=VOCAB.metadata())
    manifest = tmp_path / "fixed.json"

    def cmd(*args, fail=False):
        monkeypatch.setattr(sys, "argv", ["exp.py", *map(str, args), "--dataset", str(path)])
        assert cli.main() == (1 if fail else None)
        capture = capsys.readouterr()
        return capture.err if fail else capture.out

    cmd("split", "--benchmark-out", manifest, "--vocab", "dataset")
    fit = ["--backend", "torch", "--vocab", "dataset", "--hidden", 8, "--max-iter", 1]
    sweep = ["sweep", *fit, "--evo", "both", "--seed", "1,2"]
    assert "distinct" in cmd(*sweep, "--save", "m.pt", fail=True)
    cmd(*sweep, "--save", "m{seed}.pt")
    assert "already exists" in cmd(*sweep, "--save", "m{seed}.pt", fail=True)
    base = ["benchmark", "--manifest", manifest, "--model", "net", tmp_path / "m1.pt"]
    two = [*base, "--model", "net", tmp_path / "m2.pt"]
    out = tmp_path / "report.json"
    summary = json.loads(cmd(*two, "--compare", "hybrid/net", "net", "--out", out))
    assert "results" not in summary and summary["partition"] == "validation"
    report = json.loads(out.read_text())
    assert report["comparison"]["training"]["seeds"] == [1, 2]
    validation = report["contexts_sha256"]
    assert json.loads(cmd("benchmark", "--manifest", manifest))["contexts_sha256"] == validation
    test = json.loads(cmd("benchmark", "--manifest", manifest, "--partition", "test"))
    assert test["contexts_sha256"] != validation and test["coverage"]["held_out"] == 6
    assert report["summary"]["net"]["runs"] == 2
    retrieval, net, hybrid = report["results"][2:5]
    record = training.read_results()[0]
    assert net["mean_recall"] == pytest.approx(record["metrics"]["mean_recall"])
    for r, row in net["by_reveal"].items():
        assert row["recall_at_hidden"] == record["metrics"][f"recall_h{8-int(r)}"]
        routed = hybrid["by_reveal"][r]
        assert routed["match"] == retrieval["by_reveal"][r]["match"]
        assert routed["miss"] == row["miss"]
        assert (row["ece"] is None) == (r != "7")
    assert 0 < retrieval["by_reveal"]["7"]["coverage"] < 1
    assert "duplicate" in cmd(*base, "--model", "net", tmp_path / "m1.pt", fail=True)
    assert "identical" in cmd(*two, "--model", "other", tmp_path / "m1.pt",
                              "--compare", "net", "other", fail=True)
    for extra in (["--evo", "ignore"], ["--sample", 10], ["--split", "random"]):
        bad = extra[0][2:] + "-bad.pt"
        cmd("run", *fit, *extra, "--save", bad, "--evaluate", "validation")
        assert "differs" in cmd(*base, "--model", "bad", tmp_path / bad, fail=True)

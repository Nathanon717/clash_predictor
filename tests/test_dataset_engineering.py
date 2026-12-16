import gzip
import json
import sys
from copy import deepcopy

import numpy as np
import pytest

from clash_predictor import cli
from clash_predictor.data import dataset, encoding, inspection, preparation
from clash_predictor.data.observations import SOURCE_SCHEMA
from clash_predictor.data.splitting import Corpus, export_training
from clash_predictor.experiments import evaluation, training
from clash_predictor.models import load_model
from clash_predictor.vocab import PINNED_VOCAB, strip_evo, vocabulary_from_metadata
from tests.decks import make_decks

CARDS = ["Knight", "Zap", "P.E.K.K.A", "Fireball", "Arrows", "Miner", "Poison", "Witch"]
TOWER = "Tower Princess"


def rows(n=40):
    # Repeated owners, builds and timestamp ties. Deliberately reverse file order.
    return [{"id": f"#P{i % 5}_20260101T0000{i // 2:02d}.000Z",
             "cards": ["Evo Knight" if i % 2 else "Knight", *CARDS[1:-1],
                       ("Witch", "Giant", "Balloon", "Wizard")[i % 4]],
             "tower_troop": TOWER if i % 3 else "Cannoneer"} for i in reversed(range(n))]


@pytest.fixture
def command(monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(training, "RESULTS_LOG", tmp_path / "log.jsonl")
    monkeypatch.setattr(training, "MODEL_DIR", tmp_path)

    def invoke(*args, expected=None):
        monkeypatch.setattr(sys, "argv", ["exp.py", *map(str, args)])
        code = cli.main()
        output = capsys.readouterr()
        assert code == expected, output
        return output.err if expected else output.out
    return invoke


def test_observation_identity_conflicts_and_base_collisions():
    good = rows()
    replay = {**good[0], "cards": good[0]["cards"][::-1]}
    collision = {**good[0], "cards": ["Knight", "Evo Knight", *CARDS[2:]]}
    for mode in ("both", "default", "ignore"):
        assert not encoding.encode_sequences([collision], mode)
    corpus = Corpus([*good, replay, good[0], collision])
    assert corpus.counts == {"input": 43, "duplicate_ids": 2, "invalid": 1, "retained": 40}
    assert list(corpus.partition()[0]["test"])[0]["cards"] == good[0]["cards"]
    with pytest.raises(ValueError, match="conflicting"):
        Corpus([*good, {**replay, "tower_troop": "Royal Chef"}])


def test_chronological_split_ties_and_disjoint_groups():
    corpus = Corpus(rows())
    parts, report = corpus.partition(test_frac=.23, val_frac=.17)
    assert report["settings"]["strategy"] == "time"
    assert report["train"]["to_utc"] < report["validation"]["from_utc"]
    assert report["validation"]["to_utc"] < report["test"]["from_utc"]
    assert sorted(i for p in parts.values() for i in p.indices) == list(range(40))
    assert 0 <= report["test"]["card_total_variation"] <= 1

    for strategy, key in (("player", "player"), ("deck", "base_deck")):
        parts, report = corpus.partition(strategy=strategy)
        assert report["test"][f"rows_with_{key}_in_train"] == 0
        assert report["validation"][f"rows_with_{key}_in_train"] == 0
        groups = {}
        for label, part in parts.items():
            for i in part.indices:
                d = rows()[i]
                group = (dataset.player_time(d)[0] if strategy == "player"
                         else frozenset(map(strip_evo, d["cards"])))
                assert groups.setdefault(group, label) == label


def test_build_split_ignores_tower_order_and_variants():
    decks = rows()
    for i, d in enumerate(decks):
        if i % 8 < 4:
            d["cards"][0] = "Evo Knight" if d["cards"][0] == "Knight" else "Knight"
            d["cards"].reverse()
    corpus = Corpus(decks)
    parts, report = corpus.partition(strategy="deck")
    assert report["test"]["rows_with_base_deck_in_train"] == 0
    assert all(len(p) % 10 == 0 for p in parts.values())
    _, base = corpus.partition(weighting="unique", evo_mode="ignore")
    _, exact = corpus.partition(weighting="unique")
    assert base["train"]["rows"] < exact["train"]["rows"]


def test_holdouts_are_fixed_under_training_only_changes():
    corpus = Corpus(rows())
    parts, original = corpus.partition()
    assert [len(part) for part in parts.values()] == [28, 4, 8]
    for policy in ("unique", "frequency", "player-deck", "player"):
        weighted, report = corpus.partition(weighting=policy)
        for fold in ("validation", "test"):
            assert original[fold]["ordinal_sha256"] == report[fold]["ordinal_sha256"]
        if policy == "player":
            assert len(weighted["train"]) == 5
        if policy == "unique":
            assert len(weighted["train"]) == report["train"]["distinct_builds"]
        if policy == "player-deck":
            expected = {(dataset.player_time(d)[0], frozenset(d["cards"]), d["tower_troop"])
                        for d in rows()[12:]}
            assert len(weighted["train"]) == len(expected)
    small, _ = corpus.partition(sample=4)
    large, _ = corpus.partition(sample=8)
    assert set(small["train"].indices) < set(large["train"].indices)
    assert corpus.partition(sample=4)[1] == corpus.partition(sample=4)[1]


@pytest.mark.parametrize("kwargs", [{"test_frac": 0}, {"val_frac": -.2}, {"test_frac": .9},
                                    {"sample": 0}, {"strategy": "time"}, {"strategy": "player"},
                                    {"weighting": "player"}])
def test_bad_partition_requests_fail_closed(kwargs):
    with pytest.raises(ValueError):
        Corpus(make_decks(20)).partition(**kwargs)


def test_missing_invalid_or_constant_timestamps():
    data = rows()
    data[0]["id"] = "#ABC_20260231T000000.000Z"
    with pytest.raises(ValueError, match="collector"):
        Corpus(data).partition()
    assert Corpus(data).partition(strategy="random")[1]["counts"]["missing_player_time"] == 1
    assert Corpus(make_decks(20)).partition()[1]["settings"]["strategy"] == "random"
    with pytest.raises(ValueError, match="three distinct"):
        Corpus(rows()[-4:]).partition()
    with pytest.raises(ValueError, match="three distinct"):
        Corpus([rows()[0]] * 2 + rows()[4::4]).partition(strategy="deck")


def test_strict_read_export_and_version_guards(tmp_path, command):
    source, output = tmp_path / "source.gz", tmp_path / "index.gz"
    data = rows()
    dataset.save_dataset(data, source)
    report = json.loads(command("split", "--dataset", source, "--sample", 6,
                                "--train-out", output, "--compare", source))
    assert report["overlap"]["shared_ids"] == 40
    train, meta = dataset.load_dataset(output, with_meta=True)
    assert len(train) == 6 and meta["subset"] == "train"
    assert all(d in data[12:] for d in train)
    parts, manifest = Corpus.read(source).partition(sample=6)
    with pytest.raises(FileExistsError):
        export_training(source, parts["train"], manifest, output)
    dataset.save_dataset(data[::-1], source)
    with pytest.raises(ValueError, match="changed"):
        export_training(source, parts["train"], manifest, tmp_path / "changed.gz")
    assert not (tmp_path / "changed.gz").exists()
    for meta in ({"deck_count": 1}, {"deck_rows_sha256": "wrong"}, {"deck_schema": "other"}):
        dataset.save_dataset(data, source, meta=meta)
        with pytest.raises(ValueError):
            Corpus.read(source)
    with gzip.open(source, "wt", encoding="utf-8") as file:
        file.write('{}\nmalformed\n')
    assert "line 2" in command("split", "--dataset", source, expected=1)
    dataset.save_dataset([data[0], {"_meta": True}], source)
    with pytest.raises(ValueError, match="single leading"):
        Corpus.read(source)


def test_frequency_stats_and_observed_checksum(tmp_path):
    source = tmp_path / "f.gz"
    decks = rows()[:4]
    dataset.save_dataset([*decks, decks[0], {"cards": []}], source, meta={"deck_rows_sha256": "bad"})
    r = inspection.inspect_dataset(source)
    freq = r["observed"]["frequency"]
    assert freq["builds"]["singletons"] == 3
    assert freq["players"]["max_rows"] == 2
    assert freq["builds"]["inverse_simpson"] == pytest.approx(25 / 7)
    assert sum(r["observed"]["tokens"]["cards"].values()) == 40
    assert r["coverage"]["exclusions"] == {"invalid_deck": 1}
    assert len(r["issues"]) == 2


def test_level_projection_replay_across_batches(tmp_path, monkeypatch, command):
    snapshot = {"snapshot_id": "cached", "entries": {
        "cards": {str(i): {"name": name, "maxEvolutionLevel": 2 if i == 1 else 0}
                  for i, name in enumerate(CARDS, 1)}, "towers": {"20": {"name": TOWER}}}}
    monkeypatch.setattr(preparation, "load_snapshot", lambda _: snapshot)
    template = {"arena": {"name": "Arena"}, "game_mode": {"name": "Ladder"},
                "battle_type": "PvP", "support_cards": [{"id": 20}],
                "cards": [{"id": i} for i in range(1, 9)]}
    observations = []
    for i in range(520):
        row = deepcopy(template)
        row["id"] = f"#P{i}_20260101T000000.000Z"
        row["cards"][0]["evolutionLevel"] = i % 3
        observations.append(row)
    src, dest = tmp_path / "observations.gz", tmp_path / "training.gz"
    header = {"source_schema": SOURCE_SCHEMA, "catalogue_snapshot_id": "cached"}
    dataset.save_dataset(observations, src, meta=header)
    args = ("prepare", "--source", src, "--out", dest, "--vocab", "catalogue",
            "--variants", "levels", "--dedupe")
    report = json.loads(command(*args, expected=0))
    assert (report["deck_count"], report["collapsed"]) == (3, 517)
    decks, meta = dataset.load_dataset(dest, with_meta=True)
    assert [d["cards"][0] for d in decks] == ["Knight", "Evo Knight", "Evo[2] Knight"]
    assert all(d["type"] == "PvP" for d in decks)
    assert inspection.inspect_dataset(dest)["issues"] == []
    assert Corpus.read(dest).sha256 == report["deck_rows_sha256"]
    vocab = vocabulary_from_metadata(meta)
    assert vocab.interpretation["variant_policy"] == "levels"
    assert len(encoding.encode_sequences(decks, "both", vocab)) == 24
    assert encoding.encode_sequences(decks[2:], "ignore", vocab) == encoding.encode_sequences(decks[:1], "ignore", vocab)
    dataset.save_dataset([*observations, observations[0]], src, meta=header)
    assert "duplicate" in command(*args, "--replace", expected=1)
    assert dataset.load_dataset(dest) == decks


@pytest.mark.parametrize("mode", ["both", "ignore", "default"])
def test_batch_encoding_matches_reference_including_padding(mode):
    decks = rows()
    decks[0]["cards"][1] = "Evo Zap"
    packed = encoding.PackedDecks(decks, mode, PINNED_VOCAB)
    actual = [(row[row != packed.size].tolist(), y) for x, targets in packed.batches(13)
              for row, y in zip(x, targets)]
    assert actual == encoding.encode_sequences(decks, mode)


def test_batch_metrics_use_global_calibration_bins():
    class Model:
        meta = {}
        calls = 0

        def proba(self, decks, mode):
            assert len(decks) <= 512
            self.calls += 1
            return np.tile([.6, .4], (len(decks) * 8, 1)), np.full(len(decks) * 8, self.calls - 1)

    m = Model()
    report = evaluation.full_report(m, rows() * 20, robustness=False)
    assert m.calls == 2
    assert report["top1"] == 512 / 800
    assert report["ece"] == pytest.approx(abs(512 / 800 - .6))


def test_sweep_validation_and_checkpoint_replay(command, tmp_path):
    path, model = tmp_path / "data.gz", tmp_path / "fit.pt"
    data = rows()
    dataset.save_dataset(data, path)
    options = ("--dataset", path, "--backend", "torch", "--hidden", 8,
               "--batch", 13, "--max-iter", 1, "--sample", 12, "--split-seed", 19)
    command("sweep", *options, "--seed", "1,2")
    first, second = training.read_results()
    assert first["evaluated"] == second["evaluated"] == "validation"
    assert first["partition"] == second["partition"]
    assert first["metrics"]["n_scored_decks"] == 4
    command("run", *options, "--save", model.name, "--evaluate", "test")
    record = training.read_results()[-1]
    meta = load_model(model).meta
    assert meta["partition"] == record["partition"]
    assert (meta["n_train_scored_decks"], meta["n_validation_scored_decks"]) == (12, 4)
    assert record["metrics"]["n_scored_decks"] == 8
    args = ("eval", "--dataset", path, "--model", model)
    out = command(*args)
    assert "8 decks, test" in out
    assert "4 decks, validation" in command(*args, "--partition", "validation")
    assert "overrides" in command(*args, "--seed", 3, expected=1)
    other = tmp_path / "other.gz"
    dataset.save_dataset(data[4:8], other)
    assert "shares 4" in command("eval", "--dataset", other, "--model", model, "--external", expected=1)
    dataset.save_dataset([{**d, "id": d["id"].replace("2026", "2027")} for d in data], other)
    assert "40 decks, external" in command("eval", "--dataset", other, "--model", model, "--external")
    report = json.loads(command("eval", "--dataset", other, "--model", model, "--external", "--json"))
    assert report["shared_players"] == 5 and report["metrics"]["n_scored_decks"] == 40
    assert report["partition"] == "external, disjoint IDs"
    dataset.save_dataset(data[::-1], path)
    assert "differs" in command(*args, expected=1)


def test_fixed_windows_include_lower_bounds_and_only_recorded_type():
    decks = rows()
    for i, d in enumerate(decks):
        d["type"] = "PvP" if i % 2 else "trail"
    corpus = Corpus(decks)
    opts = dict(battle_type="PvP", val_from="2026-01-01T00:00:10Z", test_from="2026-01-01T00:00:15Z")
    parts, report = corpus.partition(**opts)
    assert [len(p) for p in parts.values()] == [10, 5, 5]
    assert report["selected"] == 20
    assert report["test"]["from_utc"] == "2026-01-01T00:00:15+00:00"
    assert corpus.partition(**report["settings"])[1] == report
    with pytest.raises(ValueError, match="empty partition"):
        corpus.partition(**{**opts, "val_from": "2025-01-01"})
    with pytest.raises(ValueError, match="fixed UTC"):
        corpus.partition(**opts, strategy="player")
    with pytest.raises(ValueError, match="battle type"):
        corpus.partition(battle_type="pathOfLegend")


@pytest.mark.parametrize("mode", ["both", "ignore", "default"])
def test_compact_role_checks_and_unsupported_decks(mode):
    data = rows()
    data[0]["cards"][2] = "Evo[2] P.E.K.K.A"
    data[1]["tower_troop"] = "Knight"
    data[2]["cards"][2] = TOWER
    parts, _ = Corpus(data).partition()
    test = parts["test"]
    fast = encoding.PackedDecks(test, mode, PINNED_VOCAB)
    reference = encoding.PackedDecks(list(test), mode, PINNED_VOCAB)
    np.testing.assert_array_equal(fast.rows, reference.rows)
    assert len(fast.rows) == (6 if mode == "ignore" else 5)


def test_extension_rejects_modified_or_reinterpreted_rows(tmp_path):
    from clash_predictor.data.collection import _import_baseline
    from unittest.mock import Mock

    path = tmp_path / "f.gz"
    metadata = PINNED_VOCAB.metadata()
    dataset.save_dataset(rows(), path, meta={**metadata, "deck_rows_sha256": "wrong"})
    with pytest.raises(ValueError, match="deck_rows_sha256"):
        _import_baseline(Mock(), path, None, None, "digest")
    metadata.pop("mapping_sha256")
    metadata["mapping"]["variant_policy"] = "base"
    dataset.save_dataset(rows(), path, meta=metadata)
    with pytest.raises(ValueError, match="projection policy"):
        _import_baseline(Mock(), path, None, None, "digest")


def test_retrieval_counts_replays_once_and_checks_digest(tmp_path, command):
    path = tmp_path / "pool.gz"
    data = rows()
    a, b = data[0], data[4]
    b["cards"][-1] = "Giant"
    args = ("predict", "--dataset", path, "--seen", *a["cards"][:7], "--tower", TOWER)
    dataset.save_dataset([a, b, {**a, "cards": a["cards"][::-1]}], path)
    assert command(*args).count("50.00%") == 2
    dataset.save_dataset([a, {**b, "id": a["id"]}], path)
    assert "conflicting" in command(*args, expected=1)
    dataset.save_dataset([a], path, meta={"deck_rows_sha256": "invalid"})
    assert "deck_rows_sha256" in command(*args, expected=1)


def test_one_shot_stream_and_model_coverage(tmp_path):
    from clash_predictor.models import train_torch

    data = rows()
    model = train_torch(data, hidden=(8,), max_epochs=1, evo_mode="ignore")
    data[0]["cards"][2] = "Evo[2] P.E.K.K.A"
    path = tmp_path / "decks.gz"
    dataset.save_dataset(data, path)
    report = inspection.inspect_dataset(path, model_vocab=model.vocabulary, model_evo="ignore")
    assert report["coverage"]["usable"] == 39
    assert report["coverage"]["model_coverage"]["usable"] == 40
    assert evaluation.full_report(model, iter(data)) == evaluation.full_report(model, data)


def test_direct_train_api_refuses_shared_validation_observations(tmp_path):
    data = rows()
    with pytest.raises(ValueError, match="share observations"):
        encoding.training_inputs(data, data[:2], "default", PINNED_VOCAB, .1, 42)
    part = Corpus(data).partition()[0]["train"]
    with pytest.raises(ValueError, match="share observations"):
        encoding.training_inputs(part, part, "default", PINNED_VOCAB, .1, 42)
    path = tmp_path / "conflict.gz"
    dataset.save_dataset([*data, {**data[0], "tower_troop": "Royal Chef"}], path)
    assert inspection.inspect_dataset(path)["observed"]["conflicting_ids"] == 1


def test_printed_reports_summarize_trophy_histograms():
    from clash_predictor.data.population import printable

    report = {"population_coverage": {"starting_trophies": {"6000": 2, "6250": 1, "6300": 6, "7000": 1},
                                      "modes": {"ladder": 10}},
              "probes": [{"owner_coverage": {"starting_trophies": {}}}]}
    assert printable(report) == {
        "population_coverage": {"starting_trophies": {"count": 10, "min": 6000, "p10": 6000,
                                                      "median": 6300, "p90": 6300, "max": 7000},
                                "modes": {"ladder": 10}},
        "probes": [{"owner_coverage": {"starting_trophies": {"count": 0}}}],
    }

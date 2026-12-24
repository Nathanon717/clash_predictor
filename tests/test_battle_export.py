import argparse
from datetime import datetime

import pytest

from clash_predictor.data import battle_export
from clash_predictor.data.battle_store import BattleStore
from clash_predictor.data.dataset import load_dataset
from clash_predictor.vocab import PINNED_MAPPING


def observation(tick, *, mode="pathOfLegend", valid=True):
    return {
        "id": f"#EXPORT_20261220T123456.{tick:03d}Z",
        "battle_time": f"2026-12-20T12:34:56.{tick:03d}Z",
        "battle_type": mode,
        "game_mode": {"name": mode},
        "arena": {"name": "Arena"},
        "cards": [{"name": name} for name in PINNED_MAPPING["playable_tokens"]
                  if not name.startswith("Evo ")][:8],
        "support_cards": [{"name": PINNED_MAPPING["tower_troops"][0]}] if valid else [],
    }


def export(store, output, *options):
    parser = argparse.ArgumentParser()
    battle_export.add_arguments(parser)
    args = parser.parse_args(["--store", str(store), "--out", str(output), *options])
    assert battle_export.run(args) == 0
    return load_dataset(output, with_meta=True, strict=True)


@pytest.mark.parametrize("scoped", [False, True])
def test_repeat_after_deck_and_sighting_growth(tmp_path, scoped):
    path = tmp_path / "store.sqlite3"
    original = tmp_path / "original.json.gz"
    output = tmp_path / "repeat.json.gz"
    old, older, extra = observation(2), observation(1), observation(3)
    with BattleStore(path) as store:
        seed = store.create_crawl("seed")
        first = store.create_crawl("first")
        second = store.create_crawl("second")
        store.add_batch(seed, [old, older, extra])
        store.add_batch(first, [older, old, observation(6, valid=False)])
        store.add_batch(second, [old, observation(7, mode="PvP")])

        options = ("--crawl", "first", "--crawl", "second") if scoped else ()
        rows, meta = export(path, original, "--mode", "ranked", *options)
        expected = [older, old] if scoped else [old, older, extra]
        assert [row["id"] for row in rows] == [row["id"] for row in expected]
        newest = (old if scoped else extra)["battle_time"]
        assert datetime.fromisoformat(meta["newest_battle_time"].replace("Z", "+00:00")) == (
            datetime.fromisoformat(newest.replace("Z", "+00:00"))
        )
        assert meta["store_export"]["last_deck_id"] == 5
        assert meta["store_export"]["crawls"] == (
            [{"name": "first", "last_sighting_seq": 3},
             {"name": "second", "last_sighting_seq": 2}] if scoped else []
        )

        store.add_batch(first, [extra, observation(8)])
        store.add(second, observation(9))
        assert export(path, output, "--repeat", str(original)) == (rows, meta)

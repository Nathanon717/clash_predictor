import json

import pytest

from clash_predictor.config import OWN_TAG
from clash_predictor.data.battle_store import BattleStore
from clash_predictor.data.observations import build_observation
from experiments import own_opponents as own

DECK = list("ABCDEFGH")


def battle(owner, opponent, stamp, cards=DECK, kind="pathOfLegend"):
    return {"type": kind, "deckSelection": "collection", "battleTime": stamp,
            "arena": {"name": "Arena"}, "gameMode": {"name": "Ranked"},
            "team": [{"tag": owner, "cards": [{"name": c} for c in "IJKLMNOP"]}],
            "opponent": [{"tag": opponent, "cards": [{"name": c} for c in cards],
                          "supportCards": [{"name": "Tower"}]}]}


def observation(owner, player, stamp, collected, cards=DECK):
    when = f"{stamp[:4]}-{stamp[4:6]}-{stamp[6:8]}T{stamp[9:11]}:{stamp[11:13]}:{stamp[13:]}"
    return build_observation(battle(owner, player, stamp, cards), f"{player}_{stamp}", player, owner,
                             when, collected)


@pytest.fixture
def store_path(tmp_path, monkeypatch):
    monkeypatch.setattr(own, "OUT", tmp_path / "out")
    monkeypatch.setattr(own, "BATTLES", tmp_path / "own.jsonl")
    pool = tmp_path / "battles.sqlite3"
    rows = [
        # Collected before the second own battle only.
        observation("#X1", "#OPP", "20261219T000000.000Z", "2026-12-19T01:00:00.000Z"),
        # Collected after both own battles: never in a pool.
        observation("#X2", "#LATE", "20261219T000000.000Z", "2026-12-19T09:00:00.000Z",
                    cards=list("ABCDEFGZ")),
        # Read from the owner's log: always excluded.
        observation(OWN_TAG, "#OWNLOG", "20261218T000000.000Z", "2026-12-18T01:00:00.000Z",
                    cards=list("ABCDEFGY")),
    ]
    with BattleStore(pool) as store:
        crawl = store.create_crawl("sample")
        store.add_batch(crawl, rows)
        later = store.create_crawl("first_in_name_order")
        store.add(later, {**rows[0], "collected_at": "2026-12-19T10:00:00.000Z"})
        own_log = {**rows[2], "player": rows[2]["opponent"], "opponent": rows[2]["player"],
                   "id": OWN_TAG + "_20261218T000000.000Z", "log": {"side": "owner"}}
        store.add(later, own_log)
    with own.BATTLES.open("w", encoding="utf-8") as out:
        for stamp in ("20261219T003000.000Z", "20261219T020000.000Z"):
            entry = {"fetched_at": "2026-12-19T03:00:00.000Z",
                     "battle": battle(OWN_TAG, "#OPP", stamp)}
            out.write(json.dumps(entry) + "\n")
        casual = battle(OWN_TAG, "#CASUAL", "20261219T021000.000Z", kind="casual1v1")
        out.write(json.dumps({"fetched_at": "x", "battle": casual}) + "\n")
    return pool


def test_pool_is_frozen_before_each_battle_and_excludes_the_owners_log(store_path):
    data, crawls = own.build_pool(store_path=store_path)
    assert crawls == ["first_in_name_order", "sample"]
    pool = own.Pool(data)
    assert len(pool.collected) == 2
    early, late = (pool.cutoff(own._ms(t)) for t in ("2026-12-19T00:30:00.000Z",
                                                     "2026-12-19T02:00:00.000Z"))
    assert (early, late) == (0, 1)
    assert pool.retrieve(list("ABC"), early) == (0, None)
    n, freq = pool.retrieve(list("ABC"), late)
    assert n == 1 and freq[pool.index["H"]] == 1 and "Y" not in pool.index
    assert not pool.deck_seen(DECK, early) and pool.deck_seen(DECK, late)
    assert pool.deck_seen(list(reversed(DECK)), late)
    assert not pool.deck_seen(list("ABCDEFGZ"), late)


def test_score_reports_recurrence_and_retrieval_gain(store_path):
    class Args:
        model, pool, store = [], ["sample"], store_path

    own.score(Args)
    summary = json.loads((own.OUT / "summary.json").read_text())
    assert summary["battles"] == 2 and summary["skipped"] == {"mode_or_format": 1}
    assert summary["seen_deck_pct"] == 50.0 and summary["seen_player_pct"] == 50.0
    retrieval = summary["arms"]["retrieval"]
    # The later battle's deck is the only pool deck, so retrieval recovers it fully.
    assert retrieval["seen_deck"] == [100.0] * 7
    assert retrieval["new_deck"] == [0.0] * 7
    assert summary["retrieval_gain"]["reference"] == "popularity"
    assert summary["code_revision"]

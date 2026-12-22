import gzip
import json

import numpy as np
import pytest

from experiments import confirm_dec17 as look
from experiments.mode_results import paired
from tests.decks import VOCAB


def battle(i, kind, owner=None):
    cards = list("ABCDEFGHI")
    cards.pop(i % 9)
    return dict(id=f"#P{owner or i}_20261217T13{i // 60:02d}{i % 60:02d}.000Z", arena="Test", type=kind, cards=cards, tower_troop="West")


def crawl(path, rows):
    with gzip.open(path, "wt") as f:
        f.writelines(json.dumps(r) + "\n" for r in [{"_meta": True}, *rows])
    return path


def test_sample_is_fixed_by_id_and_limited_to_sealed_battles(tmp_path):
    rows = [battle(i, "pathOfLegend" if i % 3 else "PvP") for i in range(90)]
    sealed = {r["id"].encode() for r in rows[:60]}
    path = crawl(tmp_path / "a.gz", rows + rows[:5])
    picked = look.sample(path, sealed, 7)
    assert [r["type"] for r in picked] == ["ranked"] * 7 + ["ladder"] * 7
    ids = [r["id"] for r in picked]
    assert len(set(ids)) == 14 and {i.encode() for i in ids} <= sealed
    for mode, kind in (("ranked", "pathOfLegend"), ("ladder", "PvP")):
        ranked = sorted((r["id"] for r in rows[:60] if r["type"] == kind), key=lambda i: look.order(i.encode()))
        assert [r["id"] for r in picked if r["type"] == mode] == ranked[:7]
    assert look.sample(crawl(tmp_path / "b.gz", rows[::-1]), sealed, 7) == picked
    with pytest.raises(ValueError, match="found 60 of 61"):
        look.sample(path, sealed | {b"#MISSING_1"}, 7)
    with pytest.raises(ValueError, match="only"):
        look.sample(path, sealed, 30)


def test_contexts_follow_the_standard_protocol():
    rows = [dict(battle(i, None, owner=i // 2 + 1), type="ranked" if i < 6 else "ladder") for i in range(10)]
    data, dropped = look.contexts(rows, VOCAB)
    assert dropped == 0 and data["modes"].tolist() == [1] * 6 + [0] * 4
    assert np.bincount(data["groups"]).tolist() == [2] * 5
    assert [len(data[f"x{r}"]) for r in range(1, 8)] == [30] * 6 + [80]
    assert [data[f"x{r}"].shape[1] + data[f"y{r}"].shape[1] for r in range(1, 8)] == [9] * 7
    with pytest.raises(ValueError, match="1 of 10"):
        look.contexts([dict(rows[0], cards=[*"ABCDEFG", "New Card"]), *rows[1:]], VOCAB)


def test_decision_needs_the_whole_adjusted_interval_above_zero():
    rng = np.random.default_rng(0)
    groups, modes = np.repeat(np.arange(200), 2), np.tile([0, 1], 200)
    noise = rng.normal(size=(400, 7))
    base = np.full((400, 7), 40.)
    recalls = {"Baseline v1": base, "mode-aware MLP": base + 1 + noise,
               "any, MLP": base, "same mode, any, MLP": base + noise - noise.mean(),
               "earlier route": base, "chain k=1": base - 1 + noise}
    result = look.decide(recalls, modes, groups)
    assert [d["confirmed"] for d in result.values()] == [True, False, False]
    change, low, high = look.interval((recalls["mode-aware MLP"] - base).mean(axis=1), groups, z=1.96)
    assert (change, low, high) == pytest.approx(paired((recalls["mode-aware MLP"] - base).mean(axis=1), groups))
    wide = result["mode input"]
    assert wide["low"] < low and wide["high"] > high


def test_window_is_scored_once(tmp_path, monkeypatch):
    monkeypatch.setattr(look, "RESULT", tmp_path / "result.json")
    monkeypatch.setattr(look, "PLAN", tmp_path / "plan.json")
    monkeypatch.setattr(look, "settings", lambda: {"k": 1})
    monkeypatch.setattr(look.seal, "load", lambda *_: pytest.fail("opened the sealed window"))
    look.plan()
    with pytest.raises(SystemExit, match="already frozen"):
        look.plan()
    monkeypatch.setattr(look.seal, "revision", lambda: "abc-dirty")
    with pytest.raises(SystemExit, match="commit"):
        look.score("cpu")
    monkeypatch.setattr(look.seal, "revision", lambda: "abc")
    monkeypatch.setattr(look, "settings", lambda: {"k": 2})
    with pytest.raises(SystemExit, match="differ"):
        look.score("cpu")
    look.RESULT.write_text("{}")
    with pytest.raises(SystemExit, match="scored once"):
        look.score("cpu")

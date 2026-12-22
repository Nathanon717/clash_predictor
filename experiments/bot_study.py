"""Reproduce the ayoships.com Trophy Road bot analysis on our crawls.

Each observation is the opponent's deck from a fetched log, so a battle between two
players whose logs were both fetched is recorded once from each side. The page's
log check applies directly: a real player's match is in their own log too, a bot's
is not. Its profile rule (1,000+ battles and no star points) needs player profiles,
which `profiles` fetches for a stratified sample of deck owners.

    python -m experiments.bot_study extract broad_20261216.json.gz --out rows.jsonl
    python -m experiments.bot_study profiles --rows rows.jsonl --out profiles.json
    python -m experiments.bot_study report --rows rows.jsonl --profiles profiles.json
    python -m experiments.bot_study predictability --rows rows.jsonl
"""

import argparse
import json
import random
import sqlite3
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

STATE = Path("data/datasets/.collection")
# Battles in the sealed window are never explored (docs/sealed_test.md).
SEALED = ("2026-12-17T12:35:06", "2026-12-18T00:00:00")
LADDER = "PvP"
PROFILE_FIELDS = ("battleCount", "starPoints", "expLevel", "expPoints", "totalExpPoints",
                  "trophies", "bestTrophies", "wins", "losses", "totalDonations")


def standard_level(card):
    level, top = card.get("level"), card.get("maxLevel")
    return None if level is None or top is None else level + 16 - top


def rows(db):
    for (payload,) in db.execute("select payload from observations order by seq"):
        o = json.loads(payload)
        if (o.get("log") or {}).get("side") == "owner":
            # A saved owner deck replaces the mirrored row that the in_log label needs.
            raise ValueError("this study needs a crawl that kept only opponents' decks")
        stamp = o["battle_time"]
        if SEALED[0] <= stamp < SEALED[1]:
            continue
        levels = [x for x in map(standard_level, o["cards"]) if x is not None]
        p, q = o["player"], o["opponent"]
        yield {
            "owner": p["tag"], "log": q["tag"], "time": stamp, "type": o["battle_type"],
            "mode": o["game_mode"]["name"], "arena": o["arena"]["name"],
            "trophies": p["startingTrophies"], "change": p["trophyChange"],
            "log_trophies": q["startingTrophies"], "log_change": q["trophyChange"],
            "result": o["result"], "level": float(np.mean(levels)) if levels else None,
            "cards": sorted(c["name"] for c in o["cards"]),
            "evos": sum(bool(c.get("evolutionLevel")) for c in o["cards"]),
            "tower": (o["support_cards"] or [{}])[0].get("name"),
        }


def extract(name, out):
    db = sqlite3.connect(f"file:{STATE / (name + '.sqlite3')}?mode=ro", uri=True)
    fetched = [t for (t,) in db.execute("select tag from players where state='done'")]
    with open(out, "w") as f:
        f.write(json.dumps({"source": name, "fetched": fetched}) + "\n")
        for n, row in enumerate(rows(db)):
            f.write(json.dumps(row) + "\n")
            if n % 250000 == 0:
                print(n, file=sys.stderr)


def load(path):
    with open(path) as f:
        head = json.loads(f.readline())
        return head, [json.loads(line) for line in f]


def label(head, obs):
    """Mark each deck owner's battle in_log, not_in_log or unfetched, with their log size.

    log_size counts the battles the crawl kept from the owner's fetched log, so it
    is a lower bound on the log's length when the crawl filtered modes or dates.
    """
    fetched = set(head["fetched"])
    size = Counter(o["log"] for o in obs)
    keys = {(o["log"], o["owner"], o["time"]) for o in obs}
    for o in obs:
        if o["owner"] not in fetched:
            o["label"], o["log_size"] = "unfetched", None
        else:
            o["log_size"] = size[o["owner"]]
            o["label"] = "in_log" if (o["owner"], o["log"], o["time"]) in keys else "not_in_log"
    return obs


def stratum(o):
    if o["label"] != "not_in_log":
        return o["label"]
    return "not_in_log_le3" if o["log_size"] <= 3 else (
        "not_in_log_4_10" if o["log_size"] <= 10 else "not_in_log_gt10")


def fetch_profiles(tags, workers=8):
    from clash_predictor.config import API_BASE
    from clash_predictor.data.collection import get_api_key
    import requests

    headers = {"Authorization": f"Bearer {get_api_key()}"}
    session = requests.Session()

    def one(tag):
        for attempt in range(5):
            try:
                r = session.get(f"{API_BASE}/players/%23{tag[1:]}", headers=headers, timeout=15)
            except requests.RequestException:
                time.sleep(1 + attempt)
                continue
            if r.status_code == 200:
                p = r.json()
                return tag, {**{k: p.get(k) for k in PROFILE_FIELDS}, "clan": "clan" in p}
            if r.status_code in (400, 404):
                return tag, {"missing": True}
            time.sleep(1.5 * (attempt + 1))
        return tag, None

    with ThreadPoolExecutor(workers) as pool:
        return {t: p for t, p in pool.map(one, tags) if p is not None}


def sample_profiles(path, out, seed=0, per=400, randoms=1500):
    head, obs = load(path)
    obs = label(head, [o for o in obs if o["type"] == LADDER])
    rng = random.Random(seed)
    groups = defaultdict(list)
    for o in obs:
        groups[stratum(o)].append(o["owner"])
    chosen = {"random": rng.sample([o["owner"] for o in obs], randoms)}
    for name, tags in sorted(groups.items()):
        tags = sorted(set(tags))
        chosen[name] = rng.sample(tags, min(per, len(tags)))
    tags = sorted({t for ts in chosen.values() for t in ts})
    print(f"fetching {len(tags)} profiles", file=sys.stderr)
    profiles = fetch_profiles(tags)
    with open(out, "w") as f:
        json.dump({"source": head["source"], "seed": seed, "groups": chosen,
                   "fetched_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                   "profiles": profiles}, f)


def profile_bot(p):
    """The page's rule: 1,000 or more battles and no star points."""
    return (p.get("battleCount") or 0) >= 1000 and not p.get("starPoints")


def rate(xs):
    xs = list(xs)
    return [round(100 * sum(xs) / len(xs), 1), len(xs)] if xs else [None, 0]


def mean(xs):
    xs = [x for x in xs if x is not None]
    return round(float(np.mean(xs)), 2) if xs else None


def signals(sub):
    """The page's per-match signals, seen from the log owner's side."""
    return {
        "battles": len(sub),
        "log_owner_win": rate(o["result"] == "loss" for o in sub if o["result"] != "draw"),
        "trophies_within_5": rate(abs(o["trophies"] - o["log_trophies"]) <= 5 for o in sub
                                  if o["trophies"] is not None and o["log_trophies"] is not None),
        "log_owner_trophy_change": mean(o["log_change"] for o in sub),
        "median_trophies": int(np.median([o["log_trophies"] for o in sub
                                          if o["log_trophies"] is not None] or [0])),
    }


def card_shift(bots, humans, top=8):
    """Cards most over- and under-used by bots relative to humans, in percentage points."""
    def usage(sub):
        c = Counter(card for o in sub for card in o["cards"])
        return {k: 100 * v / len(sub) for k, v in c.items()}
    b, h = usage(bots), usage(humans)
    diff = sorted(((round(b.get(k, 0) - h.get(k, 0), 1), k) for k in set(b) | set(h)))
    return {"over": [(k, d) for d, k in diff[::-1][:top]], "under": [(k, d) for d, k in diff[:top]]}


def report(path, profiles_path):
    head, obs = load(path)
    obs = label(head, obs)
    out = {"source": head["source"], "observations": len(obs),
           "types": Counter(o["type"] for o in obs).most_common(8)}
    ladder = [o for o in obs if o["type"] == LADDER]
    out["ladder_strata"] = {s: signals([o for o in ladder if stratum(o) == s])
                            for s in ("in_log", "not_in_log_le3", "not_in_log_4_10",
                                      "not_in_log_gt10", "unfetched")}
    out["other_types_not_in_log_le3"] = {
        t: rate(stratum(o) == "not_in_log_le3" for o in obs if o["type"] == t and o["label"] != "unfetched")
        for t, _ in out["types"]}
    proxy = [o for o in ladder if o["label"] != "unfetched"]
    bots = [o for o in proxy if stratum(o) == "not_in_log_le3"]
    humans = [o for o in proxy if o["label"] == "in_log"]
    out["proxy_bot_share_of_fetched_owner_ladder"] = rate(stratum(o) == "not_in_log_le3" for o in proxy)
    bands = defaultdict(list)
    for o in proxy:
        if o["log_trophies"] is not None:
            bands[min(o["log_trophies"] // 2000 * 2000, 12000)].append(stratum(o) == "not_in_log_le3")
    out["proxy_bot_share_by_trophies"] = {k: rate(v) for k, v in sorted(bands.items())}
    out["decks"] = {name: {"mean_level": mean(o["level"] for o in sub),
                           "evos": mean(o["evos"] for o in sub),
                           "towers": Counter(o["tower"] for o in sub).most_common(4)}
                    for name, sub in (("bot_proxy", bots), ("human", humans))}
    out["card_shift_bot_minus_human"] = card_shift(bots, humans)
    if profiles_path:
        prof = json.load(open(profiles_path))
        profiles = prof["profiles"]
        out["profile_rule_by_group"] = {}
        for g, tags in prof["groups"].items():
            ps = [profiles[t] for t in tags if t in profiles and not profiles[t].get("missing")]
            out["profile_rule_by_group"][g] = {
                "profile_bot": rate(map(profile_bot, ps)),
                "no_star_points": rate(not p.get("starPoints") for p in ps),
                "zero_total_exp": rate(not p.get("totalExpPoints") for p in ps),
                "no_clan": rate(not p["clan"] for p in ps),
                "median_battles": int(np.median([p.get("battleCount") or 0 for p in ps] or [0])),
                "missing": sum(1 for t in tags if profiles.get(t, {}).get("missing")),
            }
        # Agreement between the log check and the profile rule, owners labelled both ways.
        pairs = [(profile_bot(profiles[t]), g == "not_in_log_le3")
                 for g in ("in_log", "not_in_log_le3") for t in prof["groups"].get(g, [])
                 if t in profiles and not profiles[t].get("missing")]
        out["agreement_in_log_vs_not_in_log_le3"] = rate(a == b for a, b in pairs)
        by_tag = defaultdict(list)
        for o in ladder:
            by_tag[o["owner"]].append(o)
        # The random group is drawn per battle, so its rule rate estimates the bot share
        # of all ladder observations, unfetched owners included.
        sample = [o for t in prof["groups"]["random"] if t in profiles
                  and not profiles[t].get("missing") for o in by_tag[t][:1]]
        rb = [o for o in sample if profile_bot(profiles[o["owner"]])]
        rh = [o for o in sample if not profile_bot(profiles[o["owner"]])]
        out["random_ladder_sample"] = {"profile_bot_share": rate(profile_bot(profiles[o["owner"]]) for o in sample),
                                       "bot": signals(rb), "human": signals(rh)}
    print(json.dumps(out, indent=1, default=str))
    return out


def predictability(path, pool_before="2026-12-16", query_before="2026-12-17", seed=0, n=3000):
    """Co-occurrence retrieval recall of hidden cards, bot-like versus human ladder decks.

    Pool: ladder battles before pool_before. Queries: battles up to query_before, so the
    Dec 17 dev-test fold and the sealed window are never touched.
    """
    head, obs = load(path)
    obs = label(head, [o for o in obs if o["type"] == LADDER])
    pool = [frozenset(o["cards"]) for o in obs if o["time"] < pool_before]
    queries = [o for o in obs if pool_before <= o["time"] < query_before]
    index = defaultdict(set)
    for i, deck in enumerate(pool):
        for card in deck:
            index[card].add(i)
    rng = random.Random(seed)

    def recall(sub, k):
        hits = total = 0
        for o in rng.sample(sub, min(n, len(sub))):
            cards = list(o["cards"])
            rng.shuffle(cards)
            seen, hidden = cards[:k], set(cards[k:])
            ids = set.intersection(*(index[c] for c in seen))
            votes = Counter(c for i in ids for c in pool[i] if c not in seen)
            hits += len(hidden & {c for c, _ in votes.most_common(8 - k)})
            total += len(hidden)
        return round(100 * hits / total, 1)

    groups = {"bot_like": [o for o in queries if stratum(o) == "not_in_log_le3"],
              "human": [o for o in queries if o["label"] == "in_log"], "all": queries}
    out = {"pool": len(pool), "queries": {g: len(v) for g, v in groups.items()},
           "recall": {k: {g: recall(v, k) for g, v in groups.items()} for k in (2, 4, 6)}}
    bots = Counter(frozenset(o["cards"]) for o in obs if stratum(o) == "not_in_log_le3")
    total = sum(bots.values())
    cover = np.cumsum([v for _, v in bots.most_common()]) / total
    out["bot_deck_pool"] = {"battles": total, "distinct": len(bots),
                            **{f"top{k}_cover": round(100 * float(cover[k - 1]), 1)
                               for k in (10, 50, 100, 200) if k <= len(cover)}}
    print(json.dumps(out, indent=1))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract")
    e.add_argument("name")
    e.add_argument("--out", required=True)
    p = sub.add_parser("profiles")
    p.add_argument("--rows", required=True)
    p.add_argument("--out", required=True)
    r = sub.add_parser("report")
    r.add_argument("--rows", required=True)
    r.add_argument("--profiles")
    r.add_argument("--json")
    q = sub.add_parser("predictability")
    q.add_argument("--rows", required=True)
    q.add_argument("--json")
    a = ap.parse_args(argv)
    if a.cmd == "extract":
        extract(a.name, a.out)
    elif a.cmd == "profiles":
        sample_profiles(a.rows, a.out)
    else:
        out = report(a.rows, a.profiles) if a.cmd == "report" else predictability(a.rows)
        if a.json:
            Path(a.json).write_text(json.dumps(out, indent=1, default=str) + "\n")


if __name__ == "__main__":
    main()

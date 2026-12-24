"""Score predictions on the owner's real opponents, with a pool frozen before each battle.

The crawl finds test players by snowballing from the same players that fill the
retrieval pool, so they recur in it more than a random opponent would. The
owner's own battles (config.OWN_TAG) are a sample of the real target, and the
crawl never reads the owner's log.

  python -m experiments.own_opponents log
      Fetch the owner's battle log and append new battles to data/raw/own_battles.jsonl.
      The log keeps only the latest battles, so run it at least every few hours of play.

  python -m experiments.own_opponents score [--model PATH ...] [--pool CRAWL ...]
      For each logged Ranked or Trophy Road battle, the pool is every observation
      collected before that battle started, from the selected store crawls,
      excluding sightings read from the owner's log. Contexts are uniform random reveals of the
      opponent's deck, EVAL_DRAWS per reveal count, as in the studies.

Arms: popularity; exact pooled retrieval (no answer without a match); retrieval
first with popularity as fallback; and with --model, the model alone and
retrieval first with the model as fallback. The result, with the code revision,
goes to experiments/local/own/summary.json.
"""

import argparse
import hashlib
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import requests

from clash_predictor.config import API_BASE, OWN_TAG, get_api_key
from clash_predictor.data import collection
from clash_predictor.data.battle_store import STORE_PATH, BattleStore
from clash_predictor.data.catalogue import utc_now
from clash_predictor.data.observations import build_observation, legacy_deck
from clash_predictor.data.task import EVAL_DRAWS, EVAL_SEED

BATTLES = Path("data/raw/own_battles.jsonl")
OUT = Path("experiments/local/own")
TYPES = {"pathOfLegend": "ranked", "PvP": "ladder"}


def _ms(stamp):
    return np.datetime64(stamp.rstrip("Z"), "ms").astype(np.int64)


def _revision():
    sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                         check=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True,
                           check=True).stdout.strip()
    return sha + ("-dirty" if dirty else "")


# Logging ---------------------------------------------------------------------

def stored():
    if not BATTLES.exists():
        return []
    return [json.loads(line) for line in BATTLES.read_text(encoding="utf-8").splitlines() if line]


def log():
    response = requests.get(f"{API_BASE}/players/%23{OWN_TAG[1:]}/battlelog",
                            headers={"Authorization": f"Bearer {get_api_key()}"}, timeout=30)
    response.raise_for_status()
    battles = response.json()
    fetched_at = utc_now()
    previous = stored()
    known = {entry["battle"]["battleTime"] for entry in previous}
    new = [b for b in battles if b.get("battleTime") not in known]
    BATTLES.parent.mkdir(parents=True, exist_ok=True)
    with BATTLES.open("a", encoding="utf-8") as out:
        for battle in sorted(new, key=lambda b: b["battleTime"]):
            out.write(json.dumps({"fetched_at": fetched_at, "battle": battle}) + "\n")
    print(f"{len(new)} new of {len(battles)} in the log; {len(previous) + len(new)} stored")
    # When every battle in the log is new, battles were probably missed in between.
    if previous and battles and len(new) == len(battles):
        print("warning: every battle in the log is new, so some battles were probably missed. "
              "Run this more often.", file=sys.stderr)


def own_contexts():
    """Each logged Ranked or Trophy Road battle: opponent deck, tower, mode and start time."""
    rows, skipped = [], Counter()
    for entry in stored():
        battle = entry["battle"]
        try:
            identity = collection._identity(battle)
        except ValueError:
            identity = None
        if identity is None or battle["type"] not in TYPES:
            skipped["mode_or_format"] += 1
            continue
        tag, opposing, observation_id, battle_time = identity
        obs = build_observation(battle, observation_id, tag, opposing, battle_time,
                                entry["fetched_at"])
        deck = legacy_deck(obs["id"], obs["arena"]["name"], obs["game_mode"]["name"],
                           obs["cards"], obs["support_cards"])
        rows.append({"id": obs["id"], "opponent": tag, "time": _ms(battle_time),
                     "mode": TYPES[battle["type"]], "cards": deck["cards"],
                     "tower": deck["tower_troop"]})
    return rows, skipped


# Pool ------------------------------------------------------------------------

def build_pool(crawls=None, store_path=STORE_PATH):
    """Use each deck's earliest eligible sighting in the selected crawl prefixes."""
    with BattleStore(store_path, readonly=True) as store:
        if not crawls:
            crawls = [name for name, in store._db.execute("SELECT name FROM crawls ORDER BY name")]
        _, limits = store.export_limits(crawls)
        path = Path(store_path).resolve()
        fingerprint = hashlib.sha256(json.dumps(
            [str(path), path.stat().st_ctime_ns, OWN_TAG, list(limits.items())]
        ).encode()).hexdigest()[:16]
        cache = OUT / f"pool_{fingerprint}.npz"
        if cache.exists():
            with np.load(cache, allow_pickle=False) as data:
                return {key: data[key] for key in data.files}, list(limits)
        pool = _read_pool(store, limits)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(cache, **pool)
    return pool, list(limits)


def _read_pool(store, limits):
    names, players, seen = {}, {}, {}
    cards, collected, owners = [], [], []
    counts = Counter()
    for name, (crawl_id, through) in limits.items():
        for saved in store.iter_observations(crawl_id, through=through):
            obs = saved.observation
            counts["read"] += 1
            if obs["battle_type"] not in TYPES:
                continue
            side = (obs.get("log") or {}).get("side")
            log_owner = obs["player"] if side == "owner" else obs["opponent"]
            if log_owner["tag"] == OWN_TAG:
                counts["own_log"] += 1
                continue
            when = _ms(obs["collected_at"])
            if saved.deck_id in seen:
                i = seen[saved.deck_id]
                collected[i] = min(collected[i], when)
                counts["duplicate"] += 1
                continue
            try:
                deck = legacy_deck(obs["id"], None, None, obs["cards"], obs["support_cards"])
            except ValueError:
                counts["unsupported"] += 1
                continue
            seen[saved.deck_id] = len(collected)
            cards.append([names.setdefault(c, len(names)) for c in deck["cards"]])
            collected.append(when)
            owners.append(players.setdefault(obs["player"]["tag"], len(players)))
        print(f"  read {name}: {counts['read']:,} rows so far", flush=True)
    order = np.argsort(np.array(collected, dtype=np.int64), kind="stable")
    return {"cards": np.array(cards, dtype=np.int16).reshape(-1, 8)[order],
            "collected": np.array(collected, dtype=np.int64)[order],
            "player": np.array(owners, dtype=np.int32)[order],
            "names": np.array(list(names)), "players": np.array(list(players)),
            "counts": np.array(json.dumps(counts))}


def _deck_keys(cards):
    """A 64-bit key per deck composition, whatever the card order."""
    decks = np.sort(np.atleast_2d(cards).astype(np.int64), axis=1)
    with np.errstate(over="ignore"):
        return decks @ (np.int64(1_000_003) ** np.arange(8, dtype=np.int64))


class Pool:
    def __init__(self, data):
        self.cards = data["cards"].astype(np.int64)
        self.collected = data["collected"]
        self.names = [str(n) for n in data["names"]]
        self.index = {n: i for i, n in enumerate(self.names)}
        n = len(self.cards)
        self.present = np.zeros((len(self.names), (n + 7) // 8), dtype=np.uint8)
        for start in range(0, n, 1 << 16):
            block = self.cards[start:start + (1 << 16)]
            mask = np.zeros((len(self.names), len(block)), dtype=bool)
            mask[block, np.arange(len(block))[:, None]] = True
            bits = np.packbits(mask, axis=1, bitorder="little")
            self.present[:, start // 8:start // 8 + bits.shape[1]] = bits
        self.postings = [np.flatnonzero(np.unpackbits(bits, count=n, bitorder="little"))
                         for bits in self.present]
        # Earliest pool row of each deck composition and each observed player; rows
        # are in collection order, so the first occurrence is the earliest.
        keys, first = np.unique(_deck_keys(self.cards), return_index=True)
        self.first_deck = dict(zip(keys.tolist(), first.tolist()))
        players, first = np.unique(data["player"], return_index=True)
        tags = data["players"]
        self.first_player = {str(tags[p]): i for p, i in zip(players.tolist(), first.tolist())}

    def cutoff(self, when):
        return int(np.searchsorted(self.collected, when, side="left"))

    def deck_seen(self, cards, cut):
        if any(c not in self.index for c in cards):
            return False
        key = int(_deck_keys([self.index[c] for c in cards])[0])
        return self.first_deck.get(key, cut) < cut

    def popularity(self, cut):
        return np.array([np.searchsorted(p, cut) for p in self.postings], dtype=np.float64)

    def retrieve(self, revealed, cut):
        """Matches among rows collected before cut, and each card's frequency in them."""
        if any(c not in self.index for c in revealed):
            return 0, None
        order = sorted((self.index[c] for c in revealed), key=lambda c: len(self.postings[c]))
        first = self.postings[order[0]]
        ids = first[:np.searchsorted(first, cut)]
        for card in order[1:]:
            if not len(ids):
                break
            ids = ids[(self.present[card, ids >> 3] & (1 << (ids & 7)).astype(np.uint8)) != 0]
        if not len(ids):
            return 0, None
        return len(ids), np.bincount(self.cards[ids].ravel(), minlength=len(self.names)) / len(ids)


def recall(scores, revealed, hidden):
    """Recall@H with descending score, alphabetical ties and positive scores only."""
    candidates = [(s, n) for n, s in scores.items() if s > 0 and n not in revealed]
    top = {n for _, n in sorted(candidates, key=lambda pair: (-pair[0], pair[1]))[:len(hidden)]}
    return len(top & set(hidden)) / len(hidden)


# Scoring ---------------------------------------------------------------------

def paired(delta, groups):
    center = delta.mean()
    sums = np.bincount(groups, weights=delta - center)
    se = np.linalg.norm(sums) / len(delta)
    return center, center - 1.96 * se, center + 1.96 * se


def model_scores(paths, contexts):
    """Per model, inclusion scores by name for each context, or None when inputs are unsupported."""
    from clash_predictor.models.mlp import TorchModel
    from clash_predictor.data.encoding import unsupported_tokens
    from clash_predictor.data.task import model_mode
    from clash_predictor.prediction.inference import encode_partial
    device = "cuda" if __import__("torch").cuda.is_available() else "cpu"
    results = []
    for path in paths:
        model = TorchModel.load(path, device=device)
        mode = model_mode(model.meta)
        ok = [i for i, (cards, tower, _) in enumerate(contexts)
              if not unsupported_tokens(cards, tower, mode, model.vocabulary)]
        decks = [{"cards": sorted(contexts[i][0]), "tower_troop": contexts[i][1]} for i in ok]
        modes = None
        if model.meta.get("game_mode") is not None:
            modes = np.array([int(contexts[i][2] == "ranked") for i in ok])
        scores = model.score_contexts(encode_partial(model, decks), game_modes=modes) if ok else []
        tokens = model.vocabulary.tokens
        out = [None] * len(contexts)
        for i, row in zip(ok, scores):
            out[i] = {tokens[j]: float(row[j]) for j in np.flatnonzero(row > 0)}
        results.append(out)
    return results


def score(args):
    battles, skipped = own_contexts()
    if not battles:
        raise SystemExit(f"no Ranked or Trophy Road battles in {BATTLES}; run the log command first")
    data, crawls = build_pool(args.pool, args.store)
    pool = Pool(data)
    rng = np.random.default_rng(EVAL_SEED)
    contexts, meta = [], []
    for b in battles:
        cut = pool.cutoff(b["time"])
        seen_deck = pool.deck_seen(b["cards"], cut)
        seen_player = pool.first_player.get(b["opponent"], cut) < cut
        for r in range(1, 8):
            for _ in range(EVAL_DRAWS):
                order = rng.permutation(8)
                revealed = [b["cards"][i] for i in order[:r]]
                hidden = [b["cards"][i] for i in order[r:]]
                contexts.append((revealed, b["tower"], b["mode"]))
                meta.append((b, cut, r, hidden, seen_deck, seen_player))
    models = model_scores(args.model, contexts) if args.model else []
    popularity_cache = {}
    arms = {name: np.empty(len(contexts)) for name in
            ("popularity", "retrieval", "retrieval_then_popularity",
             *(("model", "retrieval_then_model") if models else ()))}
    matched = np.zeros(len(contexts), bool)
    for i, ((revealed, _, _), (b, cut, r, hidden, _, _)) in enumerate(zip(contexts, meta)):
        if cut not in popularity_cache:
            popularity_cache[cut] = dict(zip(pool.names, pool.popularity(cut)))
        popular = recall(popularity_cache[cut], revealed, hidden)
        n, freq = pool.retrieve(revealed, cut)
        matched[i] = n > 0
        retrieved = recall(dict(zip(pool.names, freq)), revealed, hidden) if n else 0.0
        arms["popularity"][i] = popular
        arms["retrieval"][i] = retrieved
        arms["retrieval_then_popularity"][i] = retrieved if n else popular
        if models:
            alone = np.mean([recall(m[i], revealed, hidden) if m[i] is not None else 0.0
                             for m in models])
            arms["model"][i] = alone
            arms["retrieval_then_model"][i] = retrieved if n else alone
    reveals = np.array([m[2] for m in meta])
    opponents = np.unique([m[0]["opponent"] for m in meta], return_inverse=True)[1]
    seen_deck = np.array([m[4] for m in meta])
    seen_player = np.array([m[5] for m in meta])
    modes = np.array([m[0]["mode"] for m in meta])

    def by_reveal(values, mask=None):
        mask = np.ones(len(values), bool) if mask is None else mask
        return [round(100 * values[mask & (reveals == r)].mean(), 2) if (mask & (reveals == r)).any()
                else None for r in range(1, 8)]

    summary = {
        "code_revision": _revision(), "scored_at": utc_now(), "battles": len(battles),
        "skipped": dict(skipped), "opponents": int(opponents.max() + 1),
        "modes": dict(Counter(b["mode"] for b in battles)),
        "pool_crawls": crawls, "pool_rows": len(pool.collected),
        "draws_per_reveal": EVAL_DRAWS, "models": [str(p) for p in args.model],
        "seen_player_pct": round(100 * np.mean([pool.first_player.get(b["opponent"], pool.cutoff(b["time"]))
                                               < pool.cutoff(b["time"]) for b in battles]), 1),
        "seen_deck_pct": round(100 * np.mean([pool.deck_seen(b["cards"], pool.cutoff(b["time"]))
                                             for b in battles]), 1),
        "match_pct_by_reveal": by_reveal(matched.astype(float)),
        "arms": {name: {"mean": round(100 * v.mean(), 3), "by_reveal": by_reveal(v),
                        "seen_deck": by_reveal(v, seen_deck), "new_deck": by_reveal(v, ~seen_deck),
                        "seen_player": round(100 * v[seen_player].mean(), 3) if seen_player.any() else None,
                        "new_player": round(100 * v[~seen_player].mean(), 3) if (~seen_player).any() else None,
                        **{mode: round(100 * v[modes == mode].mean(), 3) for mode in TYPES.values()
                           if (modes == mode).any()}}
                 for name, v in arms.items()},
    }
    base = "model" if models else "popularity"
    first = "retrieval_then_model" if models else "retrieval_then_popularity"
    # Per battle means first, so each battle counts once; clustered by opponent.
    per = lambda v: np.array([v[i:i + 7 * EVAL_DRAWS].mean() for i in range(0, len(v), 7 * EVAL_DRAWS)])
    battle_groups = opponents[::7 * EVAL_DRAWS]
    d, lo, hi = paired(100 * (per(arms[first]) - per(arms[base])), battle_groups)
    summary["retrieval_gain"] = {"arm": first, "reference": base, "change": round(d, 3),
                                 "interval_95": [round(lo, 3), round(hi, 3)]}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("log")
    scorer = sub.add_parser("score")
    scorer.add_argument("--model", action="append", default=[], type=Path,
                        help="checkpoint for the model arms (repeat for seeds, averaged)")
    scorer.add_argument("--store", type=Path, default=STORE_PATH)
    scorer.add_argument("--pool", action="append", help="crawl name (default: all crawls)")
    args = parser.parse_args()
    log() if args.action == "log" else score(args)

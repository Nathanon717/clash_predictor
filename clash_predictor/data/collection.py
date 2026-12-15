# collect.py — breadth-first battle-log crawl against the Clash Royale API.
#
#   python collect.py --target 200000 --out ranked_200k.json.gz
#   python collect.py --target 50000  --out ladder.json.gz --extend   # resume/grow
#
# Walks opponent tags outward from a seed player, keeping every opponent deck
# from a ranked / ladder collection-deck 1v1. Writes gzipped ndjson with a
# leading _meta line, and prints a JSON stats blob at the end.

import argparse
import json
import time
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests

from clash_predictor.config import API_BASE, DEFAULT_SEED_TAG, get_api_key
from clash_predictor.data.dataset import dataset_path, is_valid_deck

# Supercell replaced "Ladder" with "Path of Legend" / Ranked. Filter on the
# things that actually still discriminate: a 1v1 PvP battle where both players
# picked from their collection (not a draft / touchdown / event mode).
VALID_TYPES = {"PvP", "pathOfLegend", "riverRacePvP", "casual1v1"}
VALID_DECK_SELECTIONS = {"collection"}


def _headers():
    return {"Authorization": f"Bearer {get_api_key()}"}


def get_battlelog(tag, session, retries=3):
    url = f"{API_BASE}/players/{tag.replace('#', '%23')}/battlelog"
    for attempt in range(retries):
        try:
            r = session.get(url, headers=_headers(), timeout=15)
        except requests.RequestException:
            time.sleep(1.5 * (attempt + 1))
            continue
        if r.status_code == 200:
            return r.json()
        if r.status_code == 429:
            time.sleep(2.0 * (attempt + 1))
            continue
        if r.status_code in (500, 502, 503, 504):
            time.sleep(1.5 * (attempt + 1))
            continue
        return None
    return None


def extract_deck(battle):
    opp = battle["opponent"][0]
    cards = []
    for c in opp["cards"]:
        name = c["name"]
        if c.get("evolutionLevel", 0) >= 1:
            name = f"Evo {name}"
        cards.append(name)
    tower = None
    support = opp.get("supportCards") or []
    if support:
        tower = support[0].get("name")
    return {
        "id": f"{opp.get('tag')}_{battle.get('battleTime')}",
        "arena": (battle.get("arena") or {}).get("name"),
        "mode": (battle.get("gameMode") or {}).get("name"),
        "cards": cards,
        "tower_troop": tower,
    }


def crawl(seed, target, existing_ids=None, arena=None, max_workers=8,
          max_time=None, print_every=500):
    session = requests.Session()
    existing_ids = existing_ids or set()
    seen_ids = set(existing_ids)
    visited = {seed}
    queue = deque([seed])
    decks = []
    arenas = Counter()
    skipped = rejected = 0
    t0 = time.time()

    while queue and len(decks) < target:
        if max_time and time.time() - t0 > max_time:
            break
        batch = [queue.popleft() for _ in range(min(max_workers, len(queue)))]
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            futs = {ex.submit(get_battlelog, t, session): t for t in batch}
            for fut in as_completed(futs):
                battles = fut.result()
                if not battles:
                    continue
                for b in battles:
                    try:
                        opp = (b.get("opponent") or [{}])[0]
                        bid = f"{opp.get('tag')}_{b.get('battleTime')}"
                        if bid in seen_ids:
                            skipped += 1
                            continue
                        seen_ids.add(bid)
                        if b.get("type") not in VALID_TYPES:
                            continue
                        if b.get("deckSelection") not in VALID_DECK_SELECTIONS:
                            continue
                        if len(b.get("team", [{}])) != 1 or len(b.get("opponent", [{}])) != 1:
                            continue
                        deck = extract_deck(b)
                        if arena and deck["arena"] != arena:
                            rejected += 1
                        elif is_valid_deck(deck):
                            decks.append(deck)
                            arenas[deck["arena"]] += 1
                        else:
                            rejected += 1
                        opp_tag = opp.get("tag")
                        if opp_tag and opp_tag not in visited:
                            visited.add(opp_tag)
                            queue.append(opp_tag)
                    except (IndexError, KeyError, TypeError):
                        continue
                    if len(decks) >= target:
                        break
        if print_every and len(decks) and len(decks) % print_every < max_workers * 20:
            rate = len(decks) / (time.time() - t0 + 1e-9)
            eta = (target - len(decks)) / rate if rate else 0
            print(f"\r{len(decks):,}/{target:,}  {rate:.0f}/s  "
                  f"queue={len(queue):,}  ETA {eta/60:.1f}m   ", end="", flush=True)

    print()
    stats = {
        "collected": len(decks),
        "elapsed_s": round(time.time() - t0, 1),
        "players_visited": len(visited),
        "battles_skipped_dup": skipped,
        "decks_rejected": rejected,
        "queue_remaining": len(queue),
        "top_arenas": arenas.most_common(8),
    }
    return decks, stats


def add_arguments(ap):
    ap.add_argument("--out", required=True, help="dataset filename (under data/datasets/)")
    ap.add_argument("--target", type=int, default=50000, help="number of decks to collect")
    ap.add_argument("--seed", default=DEFAULT_SEED_TAG, help="starting player tag")
    ap.add_argument("--arena", default=None, help="keep only decks from this arena")
    ap.add_argument("--extend", action="store_true",
                    help="append to --out, skipping battle IDs already in it")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-time", type=float, default=None, help="hard wall-clock cap (s)")
    ap.add_argument("--dedupe", action="store_true", help="collapse identical decks before saving")


def main():
    ap = argparse.ArgumentParser(description="BFS crawl the Clash Royale API for opponent decks")
    add_arguments(ap)
    run(ap.parse_args())


def run(args):
    path = dataset_path(args.out)
    existing, existing_ids = [], set()
    if args.extend and path.exists():
        from clash_predictor.data.dataset import load_dataset
        existing = load_dataset(args.out)
        existing_ids = {d.get("id") for d in existing}
        print(f"Extending {path.name}: {len(existing):,} decks already present")

    decks, stats = crawl(args.seed, args.target, existing_ids=existing_ids,
                         arena=args.arena, max_workers=args.workers, max_time=args.max_time)

    all_decks = existing + decks
    if args.dedupe:
        from clash_predictor.data.dataset import dedupe
        before = len(all_decks)
        all_decks = dedupe(all_decks)
        stats["deduped_out"] = before - len(all_decks)

    meta = {
        "seed": args.seed, "arena": args.arena, "target": args.target,
        "collected_at": time.strftime("%Y-%m-%d"), "deck_count": len(all_decks),
        "crawl_stats": stats,
    }
    from clash_predictor.data.dataset import save_dataset
    save_dataset(all_decks, args.out, meta=meta)
    print(json.dumps({"saved": str(path), "total_decks": len(all_decks), **stats}, indent=2))


if __name__ == "__main__":
    main()

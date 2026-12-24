"""Bounded supplement to the December broad crawl, without changing collector defaults."""

import argparse
import gzip
import json
import random
import time
import zlib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import local

import requests

from clash_predictor.data.battle_store import BattleStore
from clash_predictor.data.collection import BattleLogClient, get_api_key
from clash_predictor.vocab import variant_token


def source_players():
    name = "broad_20261216"
    with BattleStore(readonly=True) as store:
        _, crawls = store.export_limits((name,))
        return store.fetched_players(crawls[name][0])


def main(follow):
    folder = Path("experiments/local/modes")
    folder.mkdir(parents=True, exist_ok=True)
    players = source_players()
    if not players:
        raise ValueError("broad_20261216 has no fetched players in the store")
    random.Random(42).shuffle(players)
    suffix = "_follow" if follow else ""
    visited = set()
    if follow:
        # A concurrent gzip writer may have an unfinished final record.
        data = (folder / "supplement.jsonl.gz").read_bytes()
        lines = zlib.decompressobj(31).decompress(data).splitlines()[:-1]
        visited.update(players[:12000])
        players = list(dict.fromkeys(json.loads(line)["id"].split("_")[0] for line in lines))
        players = [tag for tag in players if tag not in visited]
        visited.update(players)
    client = BattleLogClient(time.monotonic() + (480 if follow else 720),
                             {"Authorization": "Bearer " + get_api_key()})
    sessions = local()

    def fetch(tag):
        if not hasattr(sessions, "http"):
            sessions.http = requests.Session()
        status, rows = client.fetch(tag, sessions.http)
        client.record_player(status)
        return rows or []

    counts, kept, seen = Counter(), Counter(), set()
    with gzip.open(folder / f"supplement{suffix}.jsonl.gz", "xt", encoding="utf-8") as out, \
            ThreadPoolExecutor(max_workers=4 if follow else 8) as pool:
        start = 0
        while start < min(len(players), 5000 if follow else 12000):
            batch = players[start:start + 100]
            for battles in pool.map(fetch, batch):
                for b in battles:
                    kind = b.get("type")
                    mode = (b.get("gameMode") or {}).get("name")
                    counts[f"{kind}/{mode}/{b.get('deckSelection')}"] += 1
                    if (kind not in {"friendly", "clanMate", "challenge", "grandChallenge",
                                    "classicChallenge", "tournament", "globalTournament", "casual1v1"}
                            or b.get("deckSelection") != "collection"
                            or len(b.get("team", [])) != 1 or len(b.get("opponent", [])) != 1):
                        continue
                    for side in ("opponent", "team"):
                        owner = b[side][0]
                        key = owner["tag"] + "_" + b["battleTime"]
                        if key in seen or len(owner.get("cards", [])) != 8:
                            continue
                        seen.add(key)
                        towers = owner.get("supportCards") or []
                        row = dict(id=key, mode=mode, arena=None,
                                   tower_troop=towers[0]["name"] if len(towers) == 1 else None)
                        row["cards"] = [variant_token(c["name"], c.get("evolutionLevel"))
                                        for c in owner["cards"]]
                        row["type"] = kind
                        print(json.dumps(row), file=out)
                        if "20261210" <= b["battleTime"][:8] < "20261216":
                            kept[mode] += 1
                        if follow and mode in ("Friendly", "Tournament") and owner["tag"] not in visited:
                            visited.add(owner["tag"])
                            players.append(owner["tag"])
            start += len(batch)
            report = dict(requests=client.requests, errors=client.errors, modes=counts, kept=kept)
            (folder / f"capture{suffix}.json").write_text(json.dumps(report, indent=2))
            if start % 500 == 0:
                print(client.requests, kept, client.errors, flush=True)
            if (client.remaining() == 0 or client.authentication_failed.is_set()
                    or kept["Friendly"] >= 6500 or sum(client.errors.values()) > 75):
                break
    print(client.requests, kept, counts.most_common(30))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--follow", action="store_true", help="Follow opponents in the initial sample")
    main(parser.parse_args().follow)

# refresh_cards.py — pull the authoritative card list from the API into cards.json.
#
#   python refresh_cards.py
#
# cards.json is the input to vocab.py. Refreshing it when Supercell adds cards or
# evolutions changes vocab_size and therefore invalidates every saved model, so
# retrain after running this (a new vocab_hash makes stale runs obvious in
# `exp.py list`).

import json
import time
from pathlib import Path

import requests

from clash_predictor.config import API_BASE, get_api_key

CARDS_JSON = Path(__file__).parent / "cards.json"


def fetch():
    r = requests.get(f"{API_BASE}/cards", headers={"Authorization": f"Bearer {get_api_key()}"},
                     timeout=20)
    r.raise_for_status()
    j = r.json()
    cards = sorted(c["name"] for c in j["items"])
    evo = sorted(c["name"] for c in j["items"] if c.get("maxEvolutionLevel"))
    towers = sorted(s["name"] for s in j.get("supportItems", []))
    return {
        "fetched_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "cards": cards, "evolutions": evo, "tower_troops": towers,
    }


def main():
    old = json.loads(CARDS_JSON.read_text()) if CARDS_JSON.exists() else {}
    new = fetch()
    CARDS_JSON.write_text(json.dumps(new, indent=1) + "\n")
    for key in ("cards", "evolutions", "tower_troops"):
        added = set(new[key]) - set(old.get(key, []))
        removed = set(old.get(key, [])) - set(new[key])
        print(f"{key}: {len(new[key])}"
              + (f"  +{sorted(added)}" if added else "")
              + (f"  -{sorted(removed)}" if removed else ""))


if __name__ == "__main__":
    main()

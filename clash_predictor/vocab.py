# vocab.py — the single source of truth for tokens.
#
# Built from the pinned cards.json. Live catalogue refreshes are independent. Any model's
# input/output dimension is `vocab_size`; `vocab_hash` is stamped into every
# checkpoint and result record so stale comparisons are obvious.

import hashlib
import json
from pathlib import Path

_CARDS = json.loads((Path(__file__).resolve().parents[1] / "cards.json").read_text())

all_playing_cards = set(_CARDS["cards"])
evolvable_cards = set(_CARDS["evolutions"])
all_tower_troops = set(_CARDS["tower_troops"])

# "Evo X" is a distinct token from "X".
all_tokens = all_playing_cards | {f"Evo {c}" for c in evolvable_cards}

full_vocab = sorted(all_tokens) + sorted(all_tower_troops)
token_to_idx = {name: i for i, name in enumerate(full_vocab)}
idx_to_token = {i: t for t, i in token_to_idx.items()}
vocab_size = len(full_vocab)

def hash_tokens(tokens):
    return hashlib.sha1("\n".join(tokens).encode()).hexdigest()[:12]


vocab_hash = hash_tokens(full_vocab)

# Cards that can appear as tokens (playing cards + their Evo variants).
playable_tokens = all_tokens

PINNED_MAPPING = {
    "vocab_hash": vocab_hash,
    "tokens": full_vocab,
    "playable_tokens": sorted(playable_tokens),
    "tower_troops": sorted(all_tower_troops),
}


def strip_evo(card):
    return card[4:] if card.startswith("Evo ") else card


if __name__ == "__main__":
    print(f"{vocab_size} tokens  (hash {vocab_hash})")
    print(f"  {len(all_playing_cards)} cards + {len(evolvable_cards)} evolutions "
          f"+ {len(all_tower_troops)} tower troops")
    print(f"  cards.json fetched_at {_CARDS.get('fetched_at')}")

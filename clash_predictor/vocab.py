"""Pinned defaults and validated model-local token mappings."""

import hashlib
import json
import re
from pathlib import Path

_CARDS = json.loads((Path(__file__).resolve().parents[1] / "cards.json").read_text(encoding="utf-8-sig"))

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


def variant_token(name, level):
    """Preserve the API's numeric evolutionLevel without guessing a game label."""
    if not level:
        return name
    return f"Evo {name}" if level == 1 else f"Evo[{level}] {name}"


def strip_evo(card):
    if card.startswith("Evo "):
        base = card[4:]
    elif card.startswith("Evo["):
        # Level one has its own spelling. Never silently accept malformed
        # variants as known base cards in ignore mode.
        base = re.sub(r"^Evo\[(?:[2-9]|[1-9][0-9]+)\] ", "", card)
    else:
        return card
    return card if base.startswith(("Evo ", "Evo[")) else base


def _unique_names(data, key):
    names = data.get(key)
    if (not isinstance(names, list)
            or any(not isinstance(name, str) or not name.strip() or "\n" in name for name in names)
            or len(set(names)) != len(names)):
        raise ValueError(f"{key} must contain distinct token names")
    return names


def mapping_digest(mapping):
    encoded = json.dumps(mapping, sort_keys=True, ensure_ascii=True).encode("ascii")
    return hashlib.sha256(encoded).hexdigest()


class Vocabulary:
    def __init__(self, data):
        if not isinstance(data, dict):
            raise ValueError("expected a vocabulary mapping object")
        towers = _unique_names(data, "tower_troops")
        if "tokens" in data:
            tokens = _unique_names(data, "tokens")
            playable = _unique_names(data, "playable_tokens")
        else:
            cards = _unique_names(data, "cards")
            evolutions = _unique_names(data, "evolutions")
            playable = sorted(cards + [f"Evo {card}" for card in evolutions])
            tokens = playable + sorted(towers)
        self.playable = frozenset(playable)
        self.towers = frozenset(towers)
        if (not playable or not towers or self.playable & self.towers
                or set(tokens) != self.playable | self.towers
                or len(tokens) != len(self.playable) + len(self.towers)
                or any(strip_evo(token) not in self.playable
                       or strip_evo(token).startswith(("Evo ", "Evo["))
                       for token in playable)):
            raise ValueError("invalid vocabulary roles or missing base tokens")
        self.hash = hash_tokens(tokens)
        if data.get("vocab_hash", self.hash) != self.hash:
            raise ValueError("vocabulary hash does not match the ordered tokens")
        self.tokens = tuple(tokens)
        self.indices = {token: i for i, token in enumerate(tokens)}
        self.size = len(tokens)
        self.interpretation = {k: data[k] for k in ("variant_policy", "names") if k in data}
        # A base projection can reuse a wider mapping to preserve column IDs.
        policy = self.interpretation.get("variant_policy")
        self.card_tokens = self.playable
        if policy == "base":
            self.card_tokens = frozenset(c for c in playable if strip_evo(c) == c)
        elif policy in ("legacy", "strict"):
            self.card_tokens = frozenset(c for c in playable if not c.startswith("Evo["))

    @classmethod
    def read(cls, path):
        return cls(json.loads(Path(path).read_text(encoding="utf-8-sig")))

    def export(self):
        return {"tokens": list(self.tokens), "vocab_hash": self.hash,
                "playable_tokens": sorted(self.playable), "tower_troops": sorted(self.towers),
                **self.interpretation}

    def metadata(self):
        mapping = self.export()
        return {"vocab_hash": self.hash, "mapping": mapping, "mapping_sha256": mapping_digest(mapping)}

    def unsupported(self, cards, tower):
        unknown = set(cards) - self.card_tokens
        if tower not in self.towers:
            unknown.add(tower)
        return unknown


PINNED_VOCAB = Vocabulary(PINNED_MAPPING)


def vocabulary_from_metadata(meta):
    mapping = meta["mapping"]
    vocabulary = Vocabulary(mapping)
    if vocabulary.hash != meta.get("vocab_hash"):
        raise ValueError("vocabulary hash does not match the recorded hash")
    if "mapping_sha256" in meta and mapping_digest(mapping) != meta["mapping_sha256"]:
        raise ValueError("vocabulary mapping digest does not match the recorded digest")
    return vocabulary


def resolve_model_vocabulary(meta, snapshot=None):
    """Resolve legacy checkpoints by their recorded token hash."""
    if "mapping" in meta:
        return vocabulary_from_metadata(meta)
    expected = meta.get("vocab_hash")
    if not isinstance(expected, str) or len(expected) != 12 or any(
        char not in "0123456789abcdef" for char in expected
    ):
        raise ValueError("checkpoint has no verifiable vocabulary hash")
    if snapshot is not None:
        vocab = Vocabulary.read(snapshot)
        if vocab.hash != expected:
            raise ValueError(f"checkpoint vocabulary hash {expected} does not match snapshot {vocab.hash}")
        return vocab
    if PINNED_VOCAB.hash == expected:
        return PINNED_VOCAB

    from clash_predictor.data.catalogue import CATALOGUE_DIR

    for folder in (Path(__file__).with_name("vocabularies"), CATALOGUE_DIR / "vocabularies"):
        path = folder / f"{expected}.json"
        if path.is_file():
            vocab = Vocabulary.read(path)
            if vocab.hash != expected:
                raise ValueError(f"vocabulary snapshot {path} does not match checkpoint hash {expected}")
            return vocab
    raise ValueError(f"unknown checkpoint vocabulary {expected}; supply its matching snapshot with --vocab")


if __name__ == "__main__":
    print(f"{vocab_size} tokens  (hash {vocab_hash})")
    print(f"  {len(all_playing_cards)} cards + {len(evolvable_cards)} evolutions "
          f"+ {len(all_tower_troops)} tower troops")
    print(f"  cards.json fetched_at {_CARDS.get('fetched_at')}")

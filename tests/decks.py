"""Deterministic pinned decks and a small vocabulary for variant tests."""

import random

from clash_predictor.vocab import Vocabulary, full_vocab


TOWERS = ["Cannoneer", "Dagger Duchess", "Royal Chef", "Tower Princess"]
BASE_CARDS = [c for c in full_vocab if c not in TOWERS and not c.startswith("Evo ")]


def make_decks(n, seed=0):
    rng = random.Random(seed)
    out = []
    for i in range(n):
        cards = rng.sample(BASE_CARDS, 8)
        out.append({"id": f"#T{i}_x", "arena": "Test", "cards": cards,
                    "tower_troop": rng.choice(TOWERS)})
    return out


CARDS = ["Evo[2] A", "Evo B", "C", "D", "E", "F", "G", "H"]
DECK = {"cards": CARDS, "tower_troop": "West"}
TOKENS = list("ABCDEFGHI") + ["Evo A", "Evo[2] A", "Evo B", "Evo C"]
VOCAB = Vocabulary({"tokens": ["East", *reversed(TOKENS), "West"],
                    "tower_troops": ["West", "East"], "playable_tokens": TOKENS,
                    "variant_policy": "levels"})


def partial(cards):
    return {"cards": cards, "tower_troop": "West"}

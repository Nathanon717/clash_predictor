# data.py — dataset I/O and splitting.
#
# Datasets are gzipped newline-delimited JSON in data/datasets/. An optional
# first line {"_meta": true, ...} carries collection provenance and is skipped
# on load. Each deck record: {id, arena, cards[8], tower_troop}.

import gzip
import json
import os
import random
import tempfile
from pathlib import Path

from clash_predictor.config import DATASET_DIR
from clash_predictor.vocab import token_to_idx


def dataset_path(name):
    p = Path(name)
    return p if p.is_absolute() or p.exists() else Path(DATASET_DIR) / name


def iter_decks(name):
    """Stream valid records without retaining a large dataset in memory."""
    for entry in iter_entries(name):
        if not entry.get("_meta") and is_valid_deck(entry):
            yield entry


def iter_entries(name, *, strict=False):
    path = dataset_path(name)
    if not path.exists():
        raise FileNotFoundError(path)
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError as error:
                if strict:
                    raise ValueError(f"invalid JSON in {path}") from error
                continue
            if isinstance(entry, dict):
                yield entry
            elif strict:
                raise ValueError(f"expected a JSON object in {path}")


def load_dataset(name, with_meta=False, *, strict=False):
    decks, meta = [], None
    for entry in iter_entries(name, strict=strict):
        if entry.get("_meta"):
            if strict and (meta is not None or decks):
                raise ValueError("expected a single leading metadata record")
            meta = entry
        else:
            decks.append(entry)
    return (decks, meta) if with_meta else decks


def save_dataset(decks, name, meta=None, *, replace=True):
    path = dataset_path(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".dataset-", suffix=".tmp",
                                         delete=False) as tmp:
        temporary_path = Path(tmp.name)
    try:
        with gzip.open(temporary_path, "wt", encoding="utf-8") as f:
            if meta:
                f.write(json.dumps({**meta, "_meta": True}) + "\n")
            for d in decks:
                f.write(json.dumps(d) + "\n")
        with temporary_path.open("r+b") as durable:
            os.fsync(durable.fileno())
        if replace:
            temporary_path.replace(path)
        else:
            # Publish atomically while refusing to overwrite a competing writer.
            os.link(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)
    return path


def is_valid_deck(d):
    """8 known cards, no dups, a known tower troop."""
    try:
        cards, tower = d["cards"], d["tower_troop"]
    except (KeyError, TypeError):
        return False
    if not cards or len(cards) != 8 or len(set(cards)) != 8:
        return False
    if tower not in token_to_idx:
        return False
    return all(c in token_to_idx for c in cards)


def clean(decks):
    return [d for d in decks if is_valid_deck(d)]


def dedupe(decks):
    """Collapse decks with the same card set + tower troop."""
    seen, out = set(), []
    for d in decks:
        try:
            key = (frozenset(d["cards"]), d["tower_troop"])
        except (KeyError, TypeError):
            continue
        if key not in seen:
            seen.add(key)
            out.append(d)
    return out


def deck_split(decks, test_frac=0.2, seed=42):
    """Deck-level train/test split. All leave-one-out rows of a deck stay on the
    same side, so the encoder never leaks a deck across the boundary."""
    rng = random.Random(seed)
    shuffled = decks[:]
    rng.shuffle(shuffled)
    n_test = int(len(shuffled) * test_frac)
    return shuffled[n_test:], shuffled[:n_test]

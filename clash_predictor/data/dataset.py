# data.py — dataset I/O and splitting.
#
# Datasets are gzipped newline-delimited JSON in data/datasets/. An optional
# first line {"_meta": true, ...} carries collection provenance and is skipped
# on load. Each deck record: {id, arena, cards[8], tower_troop}.

import gzip
import json
import os
import random
import re
import tempfile
from contextlib import closing, contextmanager
from datetime import datetime, timezone
from itertools import chain
from pathlib import Path

from clash_predictor.config import DATASET_DIR
from clash_predictor.vocab import PINNED_VOCAB, strip_evo


DECK_SCHEMA = "clash-royale-deck-v1"
_PLAYER_BATTLE_ID = re.compile(r"(#[A-Z0-9]+)_(\d{8}T\d{6}\.\d{3}Z)")


def player_time(row):
    """Only collector IDs with a real UTC instant imply an owner and time."""
    identity = row.get("id")
    match = isinstance(identity, str) and _PLAYER_BATTLE_ID.fullmatch(identity)
    if match:
        try:
            stamp = datetime.strptime(match[2], "%Y%m%dT%H%M%S.%fZ")
            return match[1], stamp.replace(tzinfo=timezone.utc)
        except ValueError:
            pass
    return None, None


def check_deck_header(meta):
    if "source_schema" in meta and "mapping" not in meta:
        raise ValueError("use exp.py export to build a training dataset from the battle store")
    if "deck_schema" in meta and (meta["deck_schema"] != DECK_SCHEMA
                                  or not {"deck_count", "deck_rows_sha256"} <= meta.keys()):
        raise ValueError("unknown or incomplete deck schema")
    if "mapping" in meta:
        from clash_predictor.vocab import vocabulary_from_metadata
        vocabulary_from_metadata(meta)


def check_deck_rows(meta, count, digest):
    if type(meta.get("deck_count", count)) is not int or meta.get("deck_count", count) != count:
        raise ValueError("deck_count disagrees with dataset rows")
    if meta.get("deck_rows_sha256", digest) != digest:
        raise ValueError("deck_rows_sha256 disagrees with dataset rows")


def dataset_path(name):
    p = Path(name)
    root = Path(DATASET_DIR)
    if p.is_absolute() or p.is_relative_to(root) or p.exists():
        return p
    return root / p


def iter_decks(name, vocabulary=PINNED_VOCAB):
    """Stream valid records without retaining a large dataset in memory."""
    for entry in iter_entries(name):
        if not entry.get("_meta") and is_valid_deck(entry, vocabulary):
            yield entry


def iter_entries(name, *, strict=False):
    path = dataset_path(name)
    if not path.exists():
        raise FileNotFoundError(path)
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for number, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError as error:
                if strict:
                    raise ValueError(f"invalid JSON in {path} line {number}") from error
                continue
            if isinstance(entry, dict):
                yield entry
            elif strict:
                raise ValueError(f"expected a JSON object in {path} line {number}")


@contextmanager
def open_dataset(name):
    """Strict, single-pass header and record reader for research workflows."""
    def records(entries):
        for row in entries:
            if row.get("_meta"):
                raise ValueError("expected a single leading metadata record")
            yield row

    with closing(iter_entries(name, strict=True)) as entries:
        first = next(entries, None)
        if first and first.get("_meta"):
            yield first, records(entries)
        else:
            yield {}, records(entries if first is None else chain([first], entries))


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


def distinct_cards(cards, minimum, maximum):
    return (isinstance(cards, (list, tuple)) and minimum <= len(cards) <= maximum
            and all(isinstance(card, str) and card.strip() for card in cards)
            and len({strip_evo(card) for card in cards}) == len(cards))


def is_deck_record(d):
    """Check the structure of a complete deck independently of its vocabulary."""
    try:
        cards, tower = d["cards"], d["tower_troop"]
    except (KeyError, TypeError):
        return False
    return distinct_cards(cards, 8, 8) and isinstance(tower, str) and bool(tower.strip())


def is_valid_deck(d, vocabulary=PINNED_VOCAB):
    return is_deck_record(d) and not vocabulary.unsupported(d["cards"], d["tower_troop"])


def clean(decks, vocabulary=PINNED_VOCAB):
    return [d for d in decks if is_valid_deck(d, vocabulary)]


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
    """Legacy random row split. Use data.splitting for research partitions."""
    rng = random.Random(seed)
    shuffled = decks[:]
    rng.shuffle(shuffled)
    n_test = int(len(shuffled) * test_frac)
    return shuffled[n_test:], shuffled[:n_test]

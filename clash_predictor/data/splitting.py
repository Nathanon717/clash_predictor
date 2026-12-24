"""Compact research inputs. Choose holdouts before sampling or encoding."""
import hashlib
from collections import Counter
from datetime import datetime, timedelta, timezone

import numpy as np

from clash_predictor.data.dataset import (
    check_deck_header, check_deck_rows, is_deck_record, open_dataset, player_time,
)
from clash_predictor.data.observations import canonical_source_line
from clash_predictor.data.population import _date_bound
from clash_predictor.vocab import strip_evo

VERSION = 1
SPLITS = ("auto", "time", "player", "deck", "random")
WEIGHTINGS = ("frequency", "unique", "player-deck", "player")
_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
_MILLISECOND = timedelta(milliseconds=1)
_MISSING = np.iinfo(np.int64).min
# Fixed-width identifiers avoid keeping a million Python strings and dicts alive.
_ROW = np.dtype([("ordinal", "<i8"), ("identity", "V16"), ("has_id", "?"), ("owner", "V16"),
                 ("time", "<i8"), ("battle_type", "<u4"), ("arena", "<u4"), ("tokens", "<u4", 9)])


def _key(value):
    return hashlib.blake2b(value.encode(), digest_size=16).digest()


def _utc(stamp):
    if stamp == _MISSING:
        return None
    return (_EPOCH + timedelta(milliseconds=int(stamp))).isoformat()


def _keys(matrix):
    """Treat adjacent integers as one opaque key, with no lossy hashing."""
    matrix = np.ascontiguousarray(matrix)
    return matrix.view(np.dtype((np.void, matrix.dtype.itemsize * matrix.shape[1]))).ravel()


class Corpus:
    """One compact record per observation, including out-of-vocabulary decks."""

    @classmethod
    def read(cls, path):
        with open_dataset(path) as (meta, rows):
            check_deck_header(meta)
            return cls(rows, meta)

    def __init__(self, rows, meta=None):
        self.meta = meta or {}
        self.newest_battle_time = None
        self.counts = Counter()
        digest = hashlib.sha256()
        names, types, arenas = {}, {}, {}

        def records():
            for i, row in enumerate(rows):
                digest.update(canonical_source_line(row))
                self.counts["input"] += 1
                tag, when = player_time(row) if isinstance(row, dict) else (None, None)
                if when is not None and (self.newest_battle_time is None or when > self.newest_battle_time):
                    self.newest_battle_time = when
                if not is_deck_record(row):
                    self.counts["invalid"] += 1
                    continue
                identity = row.get("id")
                has_id = isinstance(identity, str) and bool(identity.strip())
                if has_id:
                    key = _key("id:" + identity)
                else:
                    self.counts["missing_id"] += 1
                    key = _key(f"row:{i}")
                if when is None:
                    self.counts["missing_player_time"] += 1
                tokens = [names.setdefault(c, len(names)) for c in (*row["cards"], row["tower_troop"])]
                stamp = (when - _EPOCH) // _MILLISECOND if when else _MISSING
                battle_type = row.get("type")
                if not isinstance(battle_type, str) or not battle_type.strip():
                    battle_type = None
                code = types.setdefault(battle_type, len(types))
                arena = row.get("arena")
                if not isinstance(arena, str) or not arena.strip():
                    arena = None
                arena_code = arenas.setdefault(arena, len(arenas))
                yield i, key, has_id, _key(tag) if tag else bytes(16), stamp, code, arena_code, tokens

        data = np.fromiter(records(), dtype=_ROW)
        self.sha256 = digest.hexdigest()
        check_deck_rows(self.meta, self.counts["input"], self.sha256)
        self.names = tuple(names)
        self.types = tuple(types)
        self.arenas = tuple(arenas)
        self.data = self._remove_replays(data)
        self.counts["retained"] = len(self.data)

    def _remove_replays(self, data):
        order = np.argsort(data["identity"], kind="stable")
        ids = data["identity"][order]
        same = np.flatnonzero(ids[:-1] == ids[1:])
        if not len(same):
            return data
        a, b = order[same], order[same + 1]
        tokens = data["tokens"]
        if (np.any(tokens[a, 8] != tokens[b, 8]) or
                np.any(np.sort(tokens[a, :8]) != np.sort(tokens[b, :8]))):
            raise ValueError("conflicting compositions for the same observation ID")
        self.counts["duplicate_ids"] = len(same)
        return np.delete(data, b)

    def overlap(self, reference):
        """Compare retained IDs even if labels, vocabulary or row order changed."""
        def ids(data):
            return data["identity"][data["has_id"]]

        def players(data):
            return np.unique(data["owner"][data["time"] != _MISSING])

        return {
            "reference_sha256": reference.sha256, "reference_counts": dict(reference.counts),
            "shared_ids": len(np.intersect1d(ids(self.data), ids(reference.data), assume_unique=True)),
            "shared_players": len(np.intersect1d(players(self.data), players(reference.data),
                                                 assume_unique=True)),
        }

    def partition(self, *, strategy="auto", split_seed=42, test_frac=0.2, val_frac=0.1,
                  weighting="frequency", sample=None, evo_mode="default", battle_type=None,
                  val_from=None, test_from=None):
        if strategy not in SPLITS or weighting not in WEIGHTINGS:
            raise ValueError("unknown split strategy or weighting")
        fixed = val_from is not None or test_from is not None
        if fixed and (not val_from or not test_from or strategy not in ("auto", "time")):
            raise ValueError("fixed UTC boundaries require --val-from and --test-from with a time split")
        if fixed and (test_frac, val_frac) not in ((0.2, 0.1), (None, None)):
            raise ValueError("choose fixed UTC boundaries or split fractions")
        if not fixed and not (0 < test_frac < 1 and 0 < val_frac < 1 - test_frac):
            raise ValueError("validation and test fractions must be positive and sum to less than one")
        if sample is not None and sample < 1:
            raise ValueError("sample must be positive")
        if evo_mode not in ("default", "ignore", "both"):
            raise ValueError("unknown evolution mode")
        if battle_type is None:
            selected = np.arange(len(self.data))
        elif battle_type in self.types:
            selected = np.flatnonzero(self.data["battle_type"] == self.types.index(battle_type))
        else:
            raise ValueError(f"no rows with recorded battle type {battle_type!r}")
        n = len(selected)
        if n < 3:
            raise ValueError("need at least three valid observations for train, validation and test")
        when = self.data["time"]
        if strategy == "auto":
            strategy = "time" if fixed or np.any(when[selected] != _MISSING) else "random"
        if strategy in ("time", "player") and np.any(when[selected] == _MISSING):
            raise ValueError(f"{strategy} split requires collector player/time IDs on all rows")
        owners = self.data["owner"]
        tokens = self.data["tokens"]
        bases = {}
        base_indices = np.array([bases.setdefault(strip_evo(c), len(bases))
                                 for c in self.names], dtype="<u4")
        base = np.sort(base_indices[tokens[:, :8]])
        decks = _keys(base)
        builds = _keys(np.column_stack((base if evo_mode == "ignore" else np.sort(tokens[:, :8]),
                                        tokens[:, 8])))
        groups = {"time": when, "player": owners, "deck": decks, "random": None}[strategy]
        if fixed:
            test_frac = val_frac = None
            train, val, test = _time_windows(selected, when, val_from, test_from)
        else:
            selected_groups = None if groups is None else groups[selected]
            indices = _partition(n, selected_groups, strategy, split_seed, val_frac, test_frac)
            train, val, test = (selected[idx] for idx in indices)
        available = len(train)
        # One deterministic permutation for nested sample sizes and unbiased representatives.
        if weighting != "frequency" or sample is not None:
            train = np.random.default_rng(split_seed).permutation(train)
        if weighting != "frequency":
            if weighting.startswith("player") and np.any(when[train] == _MISSING):
                raise ValueError("player weighting requires collector player/time IDs")
            if weighting == "unique":
                keys = builds[train]
            elif weighting == "player":
                keys = owners[train]
            else:
                keys = np.rec.fromarrays([owners[train], builds[train]], names="owner,build")
            first = np.unique(keys, return_index=True)[1]
            train = train[np.sort(first)]
        weighted = len(train)
        train = train[:sample]
        parts = {k: DeckView(self, np.sort(indices)) for k, indices in
                 (("train", train), ("validation", val), ("test", test))}
        report = {
            "version": VERSION, "rows_sha256": self.sha256,
            "source": {k: self.meta[k] for k in ("deck_schema", "deduplicated", "mapping_sha256",
                       "source_rows_sha256", "catalogue_snapshot_id", "population_filters",
                       "projection_exclusions", "extension_warnings") if k in self.meta},
            "counts": dict(self.counts), "selected": n, "train_before_weighting": available,
            "train_after_weighting": weighted,
            "settings": dict(strategy=strategy, split_seed=split_seed, test_frac=test_frac,
                             val_frac=val_frac, weighting=weighting, sample=sample, evo_mode=evo_mode,
                             battle_type=battle_type, val_from=val_from, test_from=test_from),
        }
        report.update(self._summaries(parts, builds, decks, base_indices, evo_mode))
        return parts, report

    def _summaries(self, parts, builds, decks, base_indices, evo_mode):
        when, owners, tokens = (self.data[key] for key in ("time", "owner", "tokens"))
        train = parts["train"].indices
        report = {}
        # Token drift is in fractions of playing-card slots. Tower drift uses one slot per row.
        card_ids = base_indices if evo_mode == "ignore" else np.arange(len(self.names))
        for name, view in parts.items():
            idx = view.indices
            stamps = when[idx]
            known = stamps != _MISSING
            counts = np.bincount(self.data["battle_type"][idx])
            summary = {
                "battle_types": {self.types[i] or "unknown": int(c) for i, c in enumerate(counts) if c},
                "rows": len(idx), "ordinal_sha256": hashlib.sha256(
                    self.data["ordinal"][idx].astype("<i8", copy=False)).hexdigest(),
                "from_utc": _utc(stamps[known].min()) if known.any() else None,
                "to_utc": _utc(stamps.max()), "known_players_rows": int(known.sum()),
                "distinct_builds": len(np.unique(builds[idx])),
                "distinct_players": len(np.unique(owners[idx[known]])),
            }
            cards = np.bincount(card_ids[tokens[idx, :8]].ravel(), minlength=len(self.names))
            towers = np.bincount(tokens[idx, 8], minlength=len(self.names))
            if name == "train":
                train_cards, train_towers = cards, towers
            else:
                summary["card_slots_unseen_in_train"] = int(cards[train_cards == 0].sum())
                summary["towers_unseen_in_train"] = int(towers[train_towers == 0].sum())
                for label, freq, ref in (("card", cards, train_cards), ("tower", towers, train_towers)):
                    summary[f"{label}_total_variation"] = float(
                        0.5 * abs(freq / freq.sum() - ref / ref.sum()).sum())
                for label, keys in (("build", builds), ("base_deck", decks), ("player", owners)):
                    relevant = idx[known] if label == "player" else idx
                    summary[f"rows_with_{label}_in_train"] = int(np.isin(keys[relevant], keys[train]).sum())
            report[name] = summary
        return report


class DeckView:
    """Re-iterable model inputs. Never expose player IDs or dates to a model."""
    def __init__(self, corpus, indices):
        self.corpus = corpus
        self.indices = indices

    def __len__(self):
        return len(self.indices)

    def __iter__(self):
        names = self.corpus.names
        tokens = self.corpus.data["tokens"]
        for index in self.indices:
            row = tokens[index]
            yield {"cards": [names[i] for i in row[:8]], "tower_troop": names[row[8]]}


def _time_windows(selected, when, val_from, test_from):
    starts = [_date_bound(bound) for bound in (val_from, test_from)]
    if starts[0] >= starts[1]:
        raise ValueError("--val-from must precede --test-from")
    # Round up sub-millisecond boundaries to the next representable collector instant.
    cutoffs = [-((_EPOCH - start) // _MILLISECOND) for start in starts]
    fold = np.searchsorted(cutoffs, when[selected], side="right")
    parts = [selected[fold == i] for i in range(3)]
    if any(not len(p) for p in parts):
        raise ValueError("fixed UTC boundaries leave an empty partition")
    return parts


def _partition(n, groups, strategy, seed, val_frac, test_frac):
    n_test, n_val = max(1, int(n * test_frac)), max(1, int(n * val_frac))
    if n_test + n_val >= n:
        raise ValueError("fractions leave no training rows")
    rng = np.random.default_rng(seed)
    if strategy == "random":
        order = rng.permutation(n)
        return order[n_test + n_val:], order[n_test:n_test + n_val], order[:n_test]
    if strategy != "time":
        distinct, inverse = np.unique(groups, return_inverse=True)
        groups = rng.permutation(len(distinct))[inverse]
    order = np.argsort(groups, kind="stable")
    values = groups[order]
    cuts = np.flatnonzero(values[1:] != values[:-1]) + 1
    if len(cuts) < 2:
        raise ValueError(f"{strategy} split requires at least three distinct groups")
    # Nearest legal cuts, reserving at least one group for each partition.
    right = 1 + np.argmin(abs(cuts[1:] - (n - n_test)))
    left = np.argmin(abs(cuts[:right] - (n - n_test - n_val)))
    return np.split(order, [cuts[left], cuts[right]])


def export_training(source, train, manifest, output, *, vocabulary=None):
    """Preserve original metadata fields on each row and verify the second pass."""
    from contextlib import closing
    import sqlite3

    from clash_predictor.data.dataset import save_dataset
    from clash_predictor.data.preparation import TrainingStage

    ordinals = train.corpus.data["ordinal"][train.indices]
    newest = _utc(train.corpus.data["time"][train.indices].max(initial=_MISSING))

    def selected():
        digest = hashlib.sha256()
        wanted = iter(ordinals)
        target = next(wanted, None)
        with open_dataset(source) as (_, rows):
            for i, row in enumerate(rows):
                digest.update(canonical_source_line(row))
                if i == target:
                    yield row
                    target = next(wanted, None)
        if digest.hexdigest() != train.corpus.sha256:
            raise ValueError("dataset changed while exporting the training partition")

    meta = {k: train.corpus.meta[k] for k in ("vocab_hash", "mapping", "mapping_sha256")
            if k in train.corpus.meta}
    if vocabulary is not None:
        meta.update(vocabulary.metadata())
    with closing(sqlite3.connect("")) as db:
        stage = TrainingStage(db, deduplicate=False)
        stage.add(selected())
        meta.update(partition=manifest, subset="train", newest_battle_time=newest, **stage.metadata())
        save_dataset(stage.rows(), output, meta=meta, replace=False)

"""Run a paired model comparison on a new, resumable battle-log crawl."""

import argparse
import json
import math
import re
import subprocess
import sys
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from uuid import uuid4

import numpy as np

from clash_predictor.data import collection, population
from clash_predictor.data.battle_store import STORE_PATH, BattleStore
from clash_predictor.data.collection_state import CrawlState, crawl_lock
from clash_predictor.data.dataset import check_deck_header, dataset_path, open_dataset, player_time
from clash_predictor.data.encoding import PackedDecks
from clash_predictor.data.task import model_mode
from clash_predictor.experiments import registry
from clash_predictor.experiments.comparison import paired
from clash_predictor.experiments.evaluation import DRAWS, EVAL_SEED, EVALUATION_VERSION, Masks
from clash_predictor.prediction.inference import rank_scores
from clash_predictor.vocab import Vocabulary

ROOT = Path(__file__).resolve().parents[2]
JOURNAL = ROOT / "experiments" / "fresh_tests.jsonl"
NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}")
PROTOCOL = {"version": 1, "metric": "mean_recall_at_hidden",
            "masks": {"version": EVALUATION_VERSION, "seed": EVAL_SEED, "draws": DRAWS}}


@dataclass(frozen=True)
class Contender:
    """A checkpoint, exported retrieval pool, or retrieval with checkpoint fallback."""

    name: str
    checkpoint: str | Path | None = None
    pool: str | Path | None = None
    checkpoint_cutoff: str | None = None
    pool_cutoff: str | None = None
    exact_tower: bool = False


@dataclass(frozen=True)
class FreshTest:
    """Population and finite sighting target. Reuse the same name and settings to resume."""

    modes: tuple[str, ...]
    size: int
    name: str | None = None
    arenas: tuple[str, ...] = ()
    trophies: tuple[tuple[int | None, int | None], ...] = ()
    leagues: tuple[int, ...] = ()
    seeds: tuple[str, ...] = ()
    leaderboard: str | None = None
    workers: int = collection.DEFAULT_WORKERS
    max_time: float | None = None


def _revision():
    try:
        # Journal events from other tests and previous attempts may be uncommitted.
        dirty = subprocess.check_output(
            ["git", "status", "--porcelain", "--", ".", ":(exclude)experiments/fresh_tests.jsonl"],
            cwd=ROOT, timeout=5, stderr=subprocess.PIPE,
        )
        head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, timeout=5)
    except (OSError, subprocess.SubprocessError) as error:
        raise ValueError("could not check the repository revision") from error
    if dirty:
        raise ValueError("commit working tree changes before running a fresh test")
    return head.decode().strip()


def _cutoff(value, description):
    stamp = population._timestamp(value)
    if stamp is None:
        raise ValueError(f"{description} needs an ISO 8601 UTC cutoff")
    return stamp


def _dataset_cutoff(path, expected_digest=None):
    import hashlib
    from clash_predictor.data.observations import canonical_source_line

    with open_dataset(path) as (meta, rows):
        check_deck_header(meta)
        value = meta.get("newest_battle_time")
        if value is not None and expected_digest is None:
            return _cutoff(value, "dataset")
        digest = hashlib.sha256() if expected_digest is not None else None
        newest = None
        for row in rows:
            if digest is not None:
                digest.update(canonical_source_line(row))
            _, stamp = player_time(row)
            if stamp is not None and (newest is None or stamp > newest):
                newest = stamp
        if digest is not None and digest.hexdigest() != expected_digest:
            return None
        return _cutoff(value, "dataset") if value is not None else newest


def _artifact_cutoff(meta, source, supplied, description, cache, *, expected_digest=None):
    value = meta.get("newest_battle_time")
    known = _cutoff(value, description) if value is not None else None
    if known is None and source:
        key = source, expected_digest
        if key not in cache:
            try:
                cache[key] = _dataset_cutoff(*key)
            except FileNotFoundError:
                cache[key] = None
        known = cache[key]
    if supplied is not None:
        explicit = _cutoff(supplied, description)
        if known is not None and explicit < known:
            raise ValueError(f"{description} cutoff precedes recorded source cutoff")
        # A supplied cutoff attests a source that is unavailable, including its folds.
        return explicit
    if known is None:
        raise ValueError(f"{description} has no source cutoff. Supply its newest battle time.")
    return known


def _load(arms, device, manifest):
    from clash_predictor.models import load_model
    from clash_predictor.prediction.index import RetrievalIndex

    cutoffs, models, pools, resolved = {}, {}, {}, {}
    for spec in arms:
        entry = {"name": spec.name, "exact_tower": spec.exact_tower}
        manifest.append(entry)
        for kind, path in (("checkpoint", spec.checkpoint), ("pool", spec.pool)):
            if path is not None:
                path = Path(path) if kind == "checkpoint" else dataset_path(path)
                entry[kind] = {"sha256": registry.checksum(path)}
        if spec.checkpoint is not None:
            if spec.checkpoint not in models:
                models[spec.checkpoint] = load_model(spec.checkpoint, device=device)
            model = models[spec.checkpoint]
            stamp = _artifact_cutoff(model.meta, model.meta.get("dataset"), spec.checkpoint_cutoff,
                                     f"{spec.name} checkpoint", cutoffs,
                                     expected_digest=(model.meta.get("partition") or {}).get("rows_sha256"))
            entry["checkpoint"]["cutoff"] = population._utc(stamp)
        else:
            model = None
        if spec.pool is not None:
            if spec.pool not in pools:
                pools[spec.pool] = RetrievalIndex.from_dataset(spec.pool)
            index = pools[spec.pool]
            stamp = _artifact_cutoff(index.dataset_meta, spec.pool, spec.pool_cutoff,
                                     f"{spec.name} pool", cutoffs)
            entry["pool"]["cutoff"] = population._utc(stamp)
        else:
            index = None
        resolved[spec.name] = (index, model, spec.exact_tower)
    return resolved, max(_cutoff(entry[kind]["cutoff"], kind) for entry in manifest
                         for kind in ("checkpoint", "pool") if kind in entry)


def _scoring_vocabulary(arms):
    vocabularies, modes = [], []
    for index, model, _ in arms.values():
        if index is not None:
            vocabularies.append(index.vocabulary)
            modes.append(index.mode)
        if model is not None:
            vocabularies.append(model.vocabulary)
            modes.append(model_mode(model.meta))
    policies = {(v.interpretation.get("variant_policy", "legacy"),
                 v.interpretation.get("names", "observed")) for v in vocabularies}
    if len(policies) != 1 or len({mode == "ignore" for mode in modes}) != 1:
        raise ValueError("fresh tests require compatible target projection and evolution labels")
    variants, names = policies.pop()
    cards = sorted(set.union(*(set(v.playable) for v in vocabularies)))
    towers = sorted(set.union(*(set(v.towers) for v in vocabularies)))
    vocab = Vocabulary(dict(tokens=cards + towers, playable_tokens=cards, tower_troops=towers,
                            variant_policy=variants, names=names))
    return vocab, "ignore" if modes[0] == "ignore" else "default"


def _token_ids(source, target):
    return np.array([target.indices.get(token, target.size) for token in source.tokens])


def _rank(index, model, exact_tower, x, mode_ids, vocab, hidden):
    ranks = np.full((len(x), hidden), -1)
    fallback = np.ones(len(x), dtype=bool)
    if index is not None:
        ids = _token_ids(vocab, index.vocabulary)[x]
        eligible = (ids < index.vocabulary.size).all(axis=1)
        if eligible.any():
            scores, support = index.score(ids[eligible], exact_tower=exact_tower)
            route = np.flatnonzero(eligible)[support > 0]
            if len(route):
                choice = rank_scores(scores[support > 0], hidden, index.vocabulary)
                ranks[route] = np.where(choice >= 0, _token_ids(index.vocabulary, vocab)[choice], -1)
            fallback[route] = False
    if model is not None:
        ids = _token_ids(vocab, model.vocabulary)[x]
        eligible = fallback & (ids < model.vocabulary.size).all(axis=1)
        aware = model.meta.get("game_mode") is not None
        if aware:
            eligible &= np.isin(mode_ids, [0, 1])
        if eligible.any():
            scores = model.score_contexts(model.labels.add_extras(ids[eligible]),
                                          game_modes=mode_ids[eligible] if aware else None)
            choice = rank_scores(scores, hidden, model.vocabulary)
            ranks[eligible] = np.where(choice >= 0, _token_ids(model.vocabulary, vocab)[choice], -1)
    return ranks


def _score(rows, arms, baseline, vocab, encoding, snapshot, cutoff):
    from clash_predictor.data.observations import project_observations

    fields = [population.BattleFields(row) for row in rows]
    if any(field.battle_time is None or field.battle_time <= cutoff for field in fields):
        raise ValueError("test crawl contains a battle at or before the cutoff")
    modes = np.array([field.mode or "unknown" for field in fields])
    owners = np.array([row["id"].partition("_")[0] for row in rows])
    masks = Masks()
    recalls = {name: np.zeros((len(rows), 7)) for name in arms}
    projected = 0
    for start in range(0, len(rows), 256):
        block = rows[start:start + 256]
        decks, _, _ = project_observations(
            block, snapshot, vocab.export(), names=vocab.interpretation["names"],
            variant_policy=vocab.interpretation["variant_policy"], ignore_levels=encoding == "ignore",
        )
        by_id = {deck["id"]: deck for deck in decks}
        packed = PackedDecks([by_id.get(row["id"]) for row in block], encoding, vocab, allow_empty=True)
        positions = (np.arange(len(block)) if packed.positions is None else packed.positions) + start
        projected += len(positions)
        mode_ids = np.array([{"ladder": 0, "ranked": 1}.get(modes[i], -1) for i in positions], dtype=int)
        for r, x, y in masks.contexts(packed):
            repeats = len(x) // len(positions)
            for name, (index, model, exact_tower) in arms.items():
                ranks = _rank(index, model, exact_tower, x, np.repeat(mode_ids, repeats), vocab, 8 - r)
                hits = (ranks[:, :, None] == y[:, None, :]).any(axis=2)
                recalls[name][positions, r - 1] = hits.sum(axis=1).reshape(-1, repeats).mean(axis=1) / (8 - r)

    def report(subset):
        values = {name: recall[subset] for name, recall in recalls.items()}
        reference = values[baseline].mean(axis=1)
        return {"decks": len(reference),
                "scores": {name: {"mean_recall": float(recall.mean()),
                                  "by_reveal": recall.mean(axis=0).tolist()}
                           for name, recall in values.items()},
                "comparisons": {name: paired({None: recall.mean(axis=1)}, {None: reference}, owners[subset])
                                for name, recall in values.items() if name != baseline}}

    return {"unprojectable_decks": len(rows) - projected, "overall": report(slice(None)),
            "by_mode": {mode: report(modes == mode) for mode in sorted(set(modes))}}


def _run(store, crawl, config, selection, resume, arms, baseline, vocab, encoding, cutoff, result):
    db = store._db
    row = db.execute("SELECT crawl_id, settings, status FROM crawls WHERE name = ?", (crawl,)).fetchone()
    if row is None:
        if resume:
            raise ValueError("unknown fresh test to resume")
        crawl_id = store.create_crawl(crawl, settings=config, filters=selection.settings,
                                      started_at=registry.now())
        previous = "running"
    else:
        crawl_id, stored, previous = row
        stored = json.loads(stored)
        leaderboard = stored.get("leaderboard")
        expected = {**stored, "leaderboard": {"scope": leaderboard["scope"]} if leaderboard else None}
        if not resume or expected != config or previous == "test_completed":
            raise ValueError("resume requires the same unfinished fresh test, artifacts and settings")
        config = stored
    work = CrawlState(store, crawl_id, count_sightings=True)
    stats = json.loads(db.execute("SELECT stats FROM crawls WHERE crawl_id = ?", (crawl_id,)).fetchone()[0])
    try:
        if work.sightings < config["target"]:
            stats = collection._crawl_named(work, config, selection, retry_exhausted=previous == "exhausted")
            work.finish(stats["status"], stats, None)
    except KeyboardInterrupt:
        work.finish("interrupted", stats, None)
        raise
    finally:
        result.update(sightings=work.sightings, known_decks=work.sightings - work.saved)
    if work.sightings != config["target"]:
        result.update(status="short", crawl_status=stats["status"])
        return
    rows = [row.observation for row in store.iter_observations(crawl_id, through=work.sightings)]
    if len(rows) != work.sightings:
        raise ValueError("test sighting count differs from the crawl")
    catalogue = stats.get("catalogue", {}).get("snapshot_id")
    snapshot = collection.load_snapshot(catalogue) if catalogue else None
    result.update(_score(rows, arms, baseline, vocab, encoding, snapshot, cutoff),
                  catalogue_snapshot_id=catalogue, status="completed")
    return work, stats


def evaluate(contenders, test, *, baseline, resume=False, store_path=STORE_PATH, device="cpu"):
    """Crawl and score all named contenders on identical sightings, paired against baseline."""
    contenders = tuple(contenders)
    names = [spec.name for spec in contenders]
    if (len(names) < 2 or baseline not in names or len(set(names)) != len(names)
            or any(not NAME.fullmatch(name) for name in names)):
        raise ValueError("give at least two distinct contender names and identify the baseline")
    if any((spec.checkpoint is None and spec.pool is None)
           or (spec.checkpoint is None and spec.checkpoint_cutoff is not None)
           or (spec.pool is None and (spec.pool_cutoff is not None or spec.exact_tower))
           for spec in contenders):
        raise ValueError("each contender needs a checkpoint, retrieval pool, or both")
    if type(test.size) is not int or test.size < 1:
        raise ValueError("test size must be a positive number of sightings")
    if type(test.workers) is not int or test.workers < 1:
        raise ValueError("workers must be a positive integer")
    if test.max_time is not None and (not math.isfinite(test.max_time) or test.max_time <= 0):
        raise ValueError("max_time must be finite and positive")
    if (test.name is None and resume) or (test.name is not None and not NAME.fullmatch(test.name)):
        raise ValueError("resume requires a valid fresh test name")
    if not test.modes or not set(test.modes).issubset(population.MODES.values()):
        raise ValueError("select at least one supported mode")
    if test.leaderboard is not None and (test.seeds or test.leaderboard not in collection.LEADERBOARD_SCOPES):
        raise ValueError("choose a valid leaderboard scope or manual seeds")
    name = test.name or uuid4().hex[:12]
    crawl = f"test-{name}"
    manifest = []
    settings = {"size": test.size, "modes": list(test.modes), "arenas": list(test.arenas),
                "trophies": [list(bounds) for bounds in test.trophies], "leagues": list(test.leagues),
                "manual_seeds": len(test.seeds), "leaderboard": test.leaderboard,
                "workers": test.workers, "max_time": test.max_time, "device": str(device)}
    record = {"id": uuid4().hex, "test": name, "crawl": crawl, "resume": resume,
              "contenders": manifest, "baseline": baseline, "settings": settings, "cutoff": None,
              "protocol": PROTOCOL}
    result = {"id": record["id"], "test": name, "crawl": crawl}
    started = registry.now()
    stage = "revision"

    def log_start():
        registry.append(JOURNAL, dict(record, status="started", ts=started))

    logged = False
    try:
        record["revision"] = _revision()
        stage = "artifacts"
        arms, cutoff = _load(contenders, device, manifest)
        record["cutoff"] = population._utc(cutoff)
        vocab, encoding = _scoring_vocabulary(arms)
        selection = population.Population(modes=test.modes, arenas=test.arenas, trophies=test.trophies,
                                          leagues=test.leagues,
                                          battle_from=population._utc(cutoff + timedelta(microseconds=1)))
        config = {"seed": list(test.seeds), "target": test.size, "workers": test.workers,
                  "max_time": test.max_time, "max_store_gb": None, "selection": selection.settings,
                  "leaderboard": {"scope": test.leaderboard} if test.leaderboard else None,
                  "source_schema": collection.SOURCE_SCHEMA,
                  "fresh_test": {"baseline": baseline, "contenders": manifest, "protocol": PROTOCOL}}
        log_start()
        logged = True
        stage = "crawl_or_score"
        print(f"Fresh test {name}, cutoff {record['cutoff']}", file=sys.stderr, flush=True)
        store_path = Path(store_path).resolve()
        with crawl_lock(store_path, crawl), BattleStore(store_path) as store:
            completed = _run(store, crawl, config, selection, resume, arms, baseline, vocab,
                             encoding, cutoff, result)
            registry.append(JOURNAL, dict(result, ts=registry.now()))
            if completed is not None:
                work, stats = completed
                work.finish("test_completed", stats, registry.now())
    except (Exception, KeyboardInterrupt) as error:
        if not logged:
            log_start()
        registry.append(JOURNAL, dict(result, ts=registry.now(), stage=stage,
                                     status="interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                                     error_type=type(error).__name__))
        raise
    return result


def add_arguments(parser):
    parser.add_argument("--model", nargs=2, metavar=("NAME", "CHECKPOINT"), action="append", default=[])
    parser.add_argument("--pool", nargs=2, metavar=("NAME", "DATASET"), action="append", default=[],
                        help="use the same name as a checkpoint for retrieval-first hybrid scoring")
    parser.add_argument("--model-cutoff", nargs=2, metavar=("NAME", "UTC"), action="append", default=[])
    parser.add_argument("--pool-cutoff", nargs=2, metavar=("NAME", "UTC"), action="append", default=[])
    parser.add_argument("--exact-tower", metavar="NAME", action="append", default=[])
    parser.add_argument("--baseline", required=True, help="name of the paired reference contender")
    parser.add_argument("--size", type=collection._positive_int, required=True, help="sightings to score")
    name = parser.add_mutually_exclusive_group()
    name.add_argument("--name", help="name of a new test")
    name.add_argument("--resume", metavar="NAME", help="resume a test with its original options")
    parser.add_argument("--mode", action="append", type=population._mode, required=True)
    parser.add_argument("--arena", action="append", default=[])
    parser.add_argument("--trophies", action="append", type=population._trophy_range, default=[])
    parser.add_argument("--league", action="append", type=population._league, default=[])
    parser.add_argument("--seed", action="append", default=[])
    parser.add_argument("--leaderboard", choices=collection.LEADERBOARD_SCOPES)
    parser.add_argument("--workers", type=collection._positive_int, default=collection.DEFAULT_WORKERS)
    parser.add_argument("--max-time", type=collection._duration, help="crawl time per attempt")
    parser.add_argument("--store", type=Path, default=STORE_PATH)
    parser.add_argument("--device", default="cpu")
    parser.set_defaults(func=run)


def run(args):
    specs = {}
    for field, options in (("checkpoint", args.model), ("pool", args.pool),
                           ("checkpoint_cutoff", args.model_cutoff), ("pool_cutoff", args.pool_cutoff),
                           ("exact_tower", [(name, True) for name in args.exact_tower])):
        for name, value in options:
            fields = specs.setdefault(name, {})
            if field in fields:
                raise ValueError(f"duplicate {field} for {name}")
            fields[field] = value
    test = FreshTest(args.mode, args.size, args.name or args.resume, args.arena, args.trophies,
                     args.league, args.seed, args.leaderboard, args.workers, args.max_time)
    result = evaluate([Contender(name, **fields) for name, fields in specs.items()], test,
                      baseline=args.baseline, resume=args.resume is not None,
                      store_path=args.store, device=args.device)
    print(json.dumps(result, indent=2, allow_nan=False))
    if result["status"] == "short":
        print(f"Collected {result['sightings']:,} of {test.size:,} sightings "
              f"({result['crawl_status']}). Resume with --resume {result['test']}.", file=sys.stderr)
        return 1
    return 0

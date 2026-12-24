"""Export an immutable prefix of the shared battle store as a training dataset."""

import hashlib
import json
import sqlite3
import sys
import zlib
from collections import Counter
from contextlib import closing
from itertools import chain, islice
from pathlib import Path

from clash_predictor.data import population, preparation
from clash_predictor.data.battle_store import STORE_PATH, BattleStore
from clash_predictor.data.catalogue import load_snapshot
from clash_predictor.data.dataset import check_deck_header, check_deck_rows, dataset_path
from clash_predictor.data.dataset import open_dataset, save_dataset
from clash_predictor.data.observations import canonical_source_line, project_observations


def add_arguments(parser):
    parser.add_argument("--store", type=Path, default=STORE_PATH, help="battle store SQLite file")
    parser.add_argument("--out", required=True, help="new output training gzip")
    parser.add_argument("--crawl", action="append", help="crawl name (repeatable, in export order)")
    parser.add_argument("--repeat", help="repeat a previous export using its training gzip header")
    parser.add_argument("--catalogue", help="full cached catalogue snapshot ID or none (default)")
    population.add_arguments(parser)
    preparation.add_projection_arguments(parser)


def _recipe(store, names, previous):
    last_deck_id, crawls = store.export_limits(names)
    if previous is None:
        return {
            "version": 1,
            "last_deck_id": last_deck_id,
            "crawls": [{"name": name, "last_sighting_seq": limit}
                       for name, (_, limit) in crawls.items()],
        }, crawls

    def available(limit, current):
        return type(limit) is int and 0 <= limit <= current

    if not available(previous["last_deck_id"], last_deck_id) or any(
        not available(crawl["last_sighting_seq"], crawls[crawl["name"]][1])
        for crawl in previous["crawls"]
    ):
        raise ValueError("the store does not contain the recorded export prefix")
    return previous, crawls


def _observations(store, recipe, crawls, db):
    last_deck_id = recipe["last_deck_id"]
    if not crawls:
        yield from store.iter_observations(through=last_deck_id)
        return
    rows = chain.from_iterable(
        store.iter_observations(crawls[crawl["name"]][0], through=crawl["last_sighting_seq"])
        for crawl in recipe["crawls"]
    )
    if len(crawls) > 1:
        db.execute("CREATE TABLE seen_decks (id INTEGER PRIMARY KEY)")
    for row in rows:
        if row.deck_id > last_deck_id:
            raise ValueError("a recorded sighting refers to a deck outside the export prefix")
        if len(crawls) == 1 or db.execute(
            "INSERT OR IGNORE INTO seen_decks VALUES (?)", (row.deck_id,)
        ).rowcount:
            yield row


def _project(rows, db, selection, snapshot, mapping, variants, names, dedupe):
    stage = preparation.TrainingStage(db, dedupe)
    digest = hashlib.sha256()
    rejections, exclusions, catalogue_coverage = Counter(), Counter(), Counter()
    coverage = population.PopulationCoverage()
    source_count = projected_count = 0
    newest = None
    while batch := list(islice(rows, 256)):
        selected = []
        times = {}
        source_count += len(batch)
        for row in batch:
            observation = row.observation
            digest.update(canonical_source_line(observation))
            fields = population.BattleFields(observation)
            reason = selection.rejection(fields)
            if reason:
                rejections[reason] += 1
            else:
                selected.append(observation)
                times[observation["id"]] = fields.battle_time
                coverage.record(fields)
        decks, omitted, items = project_observations(
            selected, snapshot, mapping, variant_policy=variants, names=names)
        projected_count += len(decks)
        exclusions.update(omitted)
        catalogue_coverage.update(items)
        for deck in decks:
            before = stage.count
            stage.add((deck,))
            stamp = times[deck["id"]]
            if stage.count > before and stamp is not None:
                newest = max(newest or stamp, stamp)
    return stage, {
        **preparation.projection_metadata(
            digest.hexdigest(), snapshot, mapping, variant_policy=variants, names=names,
            deduplicated=dedupe),
        **stage.metadata(),
        "population_filters": selection.settings,
        "population_coverage": coverage.report(),
        "source_count": source_count,
        "selection_rejections": dict(rejections),
        "projection_exclusions": dict(exclusions),
        "catalogue_coverage": dict(catalogue_coverage),
        "projected": projected_count,
        "collapsed": projected_count - stage.count,
        "newest_battle_time": newest.isoformat().replace("+00:00", "Z") if newest else None,
    }


def _setup(args):
    if args.repeat is None:
        snapshot = load_snapshot(args.catalogue) if args.catalogue not in (None, "none") else None
        mapping, variants, names = preparation.resolve_projection(snapshot, args)
        return (None, tuple(dict.fromkeys(args.crawl or ())), population.Population.from_args(args),
                snapshot, mapping, variants, names, args.dedupe)
    if any((args.crawl, args.mode, args.arena, args.trophies, args.league, args.battle_from,
            args.battle_to, args.max_battle_age is not None, args.catalogue, args.vocab,
            args.variants, args.names, args.dedupe)):
        raise ValueError("--repeat takes its crawl, filter and projection settings from the header")
    with open_dataset(args.repeat) as (meta, _):
        check_deck_header(meta)
    recipe = meta.get("store_export")
    if not isinstance(recipe, dict) or recipe.get("version") != 1:
        raise ValueError("--repeat requires a supported store export header")
    if meta.get("deck_schema") is None:
        raise ValueError("--repeat requires a training dataset")
    crawls = tuple(crawl["name"] for crawl in recipe["crawls"])
    snapshot_id = meta["catalogue_snapshot_id"]
    snapshot = load_snapshot(snapshot_id) if snapshot_id is not None else None
    mapping = meta["mapping"]
    return (meta, crawls, population.Population.from_settings(meta["population_filters"]),
            snapshot, mapping, mapping["variant_policy"], mapping["names"], meta["deduplicated"])


def run(args):
    try:
        output = dataset_path(args.out).absolute()
        if output.exists():
            raise FileExistsError(output)
        previous, crawl_names, selection, snapshot, mapping, variants, names, dedupe = _setup(args)
        with BattleStore(args.store, readonly=True) as store, closing(sqlite3.connect("")) as db:
            recipe, crawls = _recipe(store, crawl_names, previous["store_export"] if previous else None)
            rows = _observations(store, recipe, crawls, db)
            stage, meta = _project(rows, db, selection, snapshot, mapping, variants, names, dedupe)
            if previous is not None:
                check_deck_rows(previous, stage.count, meta["deck_rows_sha256"])
                if meta["source_rows_sha256"] != previous["source_rows_sha256"]:
                    raise ValueError("source observations disagree with the recorded export")
            save_dataset(stage.rows(), output, meta={**meta, "store_export": recipe}, replace=False)
    except (sqlite3.Error, OSError, EOFError, ValueError, TypeError, KeyError, OverflowError,
            zlib.error) as error:
        print(f"Export failed: {error}", file=sys.stderr)
        return 1
    print(json.dumps({"path": str(output), **stage.metadata(),
                      "newest_battle_time": meta["newest_battle_time"]}, indent=2))
    return 0

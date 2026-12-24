"""Rebuild training datasets from saved observations without API access."""

import hashlib
import json
import sqlite3
import sys
from collections import Counter
from contextlib import closing
from itertools import islice

from clash_predictor.data import population
from clash_predictor.data.catalogue import load_snapshot
from clash_predictor.data.dataset import DECK_SCHEMA, dataset_path, open_dataset, save_dataset
from clash_predictor.data.observations import SOURCE_SCHEMA, canonical_source_line, project_observations
from clash_predictor.vocab import PINNED_MAPPING, Vocabulary, mapping_digest, variant_token


def load_mapping(path):
    """Accept an ordered vocabulary export or a cards.json-style vocabulary."""
    return Vocabulary.read(path).export()


def catalogue_mapping(snapshot, policy):
    """Freeze a vocabulary from catalogue metadata alone, without scanning holdouts."""
    if not snapshot:
        raise ValueError("--vocab catalogue requires a catalogue snapshot")
    entries = snapshot["entries"]
    playable = []
    for item in entries["cards"].values():
        maximum = item.get("maxEvolutionLevel", 0)
        if policy == "base":
            maximum = 0
        elif policy != "levels":
            maximum = min(maximum, 1)
        playable.extend(variant_token(item["name"], level) for level in range(maximum + 1))
    towers = sorted(t["name"] for t in entries["towers"].values())
    return Vocabulary({"tokens": sorted(playable) + towers, "playable_tokens": playable,
                       "tower_troops": towers}).export()


def merge_mappings(*mappings):
    """Union vocabularies in catalogue order, so a growing catalogue keeps every earlier token."""
    vocabularies = [Vocabulary(mapping) for mapping in mappings]
    playable = sorted(set().union(*(v.playable for v in vocabularies)))
    towers = sorted(set().union(*(v.towers for v in vocabularies)))
    return Vocabulary({"tokens": playable + towers, "playable_tokens": playable,
                       "tower_troops": towers}).export()


def projection_defaults(snapshot, vocab=None, variants=None, names=None):
    """Default to the selected catalogue with numeric levels, or the pinned legacy projection without one."""
    vocab = vocab or ("catalogue" if snapshot else "pinned")
    variants = variants or ("levels" if vocab == "catalogue" else "legacy")
    names = names or ("catalogue" if snapshot and vocab == "catalogue" else "observed")
    return vocab, variants, names


def projection_metadata(source_digest, snapshot, mapping=PINNED_MAPPING, *,
                        variant_policy="legacy", names="observed", deduplicated=False):
    interpretation = {**mapping, "variant_policy": variant_policy, "names": names}
    return {
        "source_schema": SOURCE_SCHEMA,
        "source_rows_sha256": source_digest,
        "catalogue_snapshot_id": snapshot["snapshot_id"] if snapshot else None,
        "vocab_hash": mapping["vocab_hash"],
        "mapping": interpretation,
        "mapping_sha256": mapping_digest(interpretation),
        "deduplicated": deduplicated,
    }


class TrainingStage:
    """Disk-backed projection shared by collection and offline preparation."""
    def __init__(self, db, deduplicate):
        self.db = db
        self.deduplicate = deduplicate
        self.count = 0
        self.digest = hashlib.sha256()
        db.execute("PRAGMA temp_store = FILE")
        db.execute("CREATE TEMP TABLE training (seq INTEGER PRIMARY KEY, payload TEXT NOT NULL)")
        db.execute("CREATE TEMP TABLE compositions (key TEXT PRIMARY KEY)")

    def add(self, rows):
        for row in rows:
            if self.deduplicate:
                try:
                    key = json.dumps([sorted(set(row["cards"]), key=repr), row["tower_troop"]])
                except (KeyError, TypeError):
                    continue
                inserted = self.db.execute("INSERT OR IGNORE INTO compositions VALUES (?)", (key,))
                if not inserted.rowcount:
                    continue
            line = canonical_source_line(row)
            self.digest.update(line)
            self.db.execute("INSERT INTO training (payload) VALUES (?)", (line.decode("ascii"),))
            self.count += 1

    def rows(self):
        for payload, in self.db.execute("SELECT payload FROM training ORDER BY seq"):
            yield json.loads(payload)

    def metadata(self):
        return {"deck_schema": DECK_SCHEMA, "deck_count": self.count,
                "deck_rows_sha256": self.digest.hexdigest()}


def add_arguments(parser):
    parser.add_argument("--source", required=True, help="saved observation gzip")
    parser.add_argument("--out", required=True, help="output training gzip")
    population.add_arguments(parser)
    parser.add_argument("--catalogue", default="source",
                        help="source, none, or the full ID of a cached catalogue snapshot")
    add_projection_arguments(parser)
    parser.add_argument("--replace", action="store_true", help="replace an existing output")


def add_projection_arguments(parser):
    parser.add_argument("--vocab",
                        help="catalogue (default with a snapshot), pinned (default without one), "
                             "or path to an ordered vocabulary or cards.json file")
    parser.add_argument("--variants", choices=("legacy", "strict", "base", "levels"),
                        help="map positive evolution levels to Evo, reject unfamiliar variants "
                             "with strict, use base tokens, or preserve numeric levels "
                             "(default levels with the catalogue vocabulary, otherwise legacy)")
    parser.add_argument("--names", choices=("observed", "catalogue"),
                        help="prefer observed names or names from the selected snapshot "
                             "(default catalogue with the catalogue vocabulary, otherwise observed)")
    parser.add_argument("--dedupe", action="store_true", help="collapse identical compositions")


def resolve_projection(snapshot, args):
    vocab, variants, names = projection_defaults(snapshot, args.vocab, args.variants, args.names)
    if names == "catalogue" and snapshot is None:
        raise ValueError("--names catalogue requires a catalogue snapshot")
    if vocab == "catalogue":
        mapping = catalogue_mapping(snapshot, variants)
    else:
        mapping = PINNED_MAPPING if vocab == "pinned" else load_mapping(vocab)
    return mapping, variants, names


def run(args):
    try:
        selection = population.Population.from_args(args)
        source = dataset_path(args.source).resolve()
        output = dataset_path(args.out).absolute()
        if source == output.resolve():
            raise ValueError("source and output must be different files")
        with open_dataset(source) as (meta, observations), closing(sqlite3.connect("")) as db:
            report, provenance = _prepare(args, selection, source, output, meta, observations, db)
    except (sqlite3.Error, OSError, EOFError, ValueError, TypeError, KeyError, OverflowError) as error:
        print(f"Preparation failed: {error}", file=sys.stderr)
        return 1
    print(json.dumps({**report, "path": str(output), "vocab_hash": provenance["vocab_hash"],
                      "mapping_sha256": provenance["mapping_sha256"],
                      "catalogue_snapshot_id": provenance["catalogue_snapshot_id"]}, indent=2))
    return 0


def _prepare(args, selection, source, output, meta, observations, db):
    if meta.get("source_schema") != SOURCE_SCHEMA or "deck_count" in meta:
        raise ValueError(f"expected source observations with schema {SOURCE_SCHEMA}")
    catalogue_id = meta["catalogue_snapshot_id"] if args.catalogue == "source" else args.catalogue
    snapshot = None if catalogue_id in (None, "none") else load_snapshot(catalogue_id)
    mapping, variants, names = resolve_projection(snapshot, args)
    stage = TrainingStage(db, args.dedupe)
    db.execute("CREATE TABLE identities (id TEXT PRIMARY KEY)")
    digest = hashlib.sha256()
    selection_rejections, excluded, coverage = Counter(), Counter(), Counter()
    population_coverage = population.PopulationCoverage()
    source_count = selected_count = projected = 0
    while batch := list(islice(observations, 256)):
        selected = []
        source_count += len(batch)
        for observation in batch:
            digest.update(canonical_source_line(observation))
            identity = observation.get("id")
            if isinstance(identity, str) and identity.strip():
                if not db.execute("INSERT OR IGNORE INTO identities VALUES (?)", (identity,)).rowcount:
                    raise ValueError("duplicate observation ID in source")
            fields = population.BattleFields(observation)
            reason = selection.rejection(fields)
            if reason:
                selection_rejections[reason] += 1
            else:
                selected.append(observation)
                population_coverage.record(fields)
        selected_count += len(selected)
        decks, omitted, items = project_observations(
            selected, snapshot, mapping, variant_policy=variants, names=names)
        projected += len(decks)
        excluded.update(omitted)
        coverage.update(items)
        stage.add(decks)
    crawl = meta.get("crawl_stats", {})
    if not isinstance(crawl, dict) or crawl.get("accepted", source_count) != source_count:
        raise ValueError("source row count disagrees with crawl_stats.accepted")
    report = {"source_path": str(source), "source_count": source_count,
              "selected": selected_count, "selection_rejections": dict(selection_rejections),
              "population_filters": selection.settings,
              "population_coverage": population_coverage.report(),
              "projected": projected, "projection_exclusions": dict(excluded),
              "catalogue_coverage": dict(coverage), "collapsed": projected - stage.count,
              **stage.metadata()}
    provenance = projection_metadata(
        digest.hexdigest(), snapshot, mapping, variant_policy=variants, names=names,
        deduplicated=args.dedupe)
    save_dataset(stage.rows(), output, meta={**provenance, **report}, replace=args.replace)
    return report, provenance

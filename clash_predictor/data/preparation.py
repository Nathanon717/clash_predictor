"""Rebuild training datasets from saved observations without API access."""

import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

from clash_predictor.data import population
from clash_predictor.data.catalogue import load_snapshot
from clash_predictor.data.dataset import dataset_path, dedupe, load_dataset, save_dataset
from clash_predictor.data.observations import SOURCE_SCHEMA, project_observations
from clash_predictor.vocab import PINNED_MAPPING, hash_tokens, strip_evo


def _encoded(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=True).encode("ascii")


def _unique_names(vocab, key):
    names = vocab[key]
    if (not isinstance(names, list)
            or any(not isinstance(name, str) or not name.strip() or "\n" in name for name in names)
            or len(set(names)) != len(names)):
        raise ValueError(f"{key} must contain distinct token names")
    return names


def load_mapping(path):
    """Accept an ordered vocabulary export or a cards.json-style vocabulary."""
    data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    towers = _unique_names(data, "tower_troops")
    if "tokens" in data:
        tokens = _unique_names(data, "tokens")
        playable = _unique_names(data, "playable_tokens")
    else:
        cards = _unique_names(data, "cards")
        evolutions = _unique_names(data, "evolutions")
        playable = sorted(cards + [f"Evo {card}" for card in evolutions])
        tokens = playable + sorted(towers)
    if (not playable or not towers or set(playable) & set(towers)
            or set(tokens) != set(playable) | set(towers)
            or len(tokens) != len(playable) + len(towers)
            or any(strip_evo(token) not in playable for token in playable)):
        raise ValueError("invalid vocabulary roles or missing base tokens")
    vocab_hash = hash_tokens(tokens)
    if data.get("vocab_hash", vocab_hash) != vocab_hash:
        raise ValueError("vocabulary hash does not match the ordered tokens")
    return {"tokens": tokens, "playable_tokens": sorted(playable),
            "tower_troops": sorted(towers), "vocab_hash": vocab_hash}


def projection_metadata(observations, snapshot, mapping=PINNED_MAPPING, *,
                        variant_policy="legacy", names="observed", deduplicated=False):
    source_hash = hashlib.sha256()
    for row in observations:
        source_hash.update(_encoded(row) + b"\n")
    interpretation = {**mapping, "variant_policy": variant_policy, "names": names}
    return {
        "source_schema": SOURCE_SCHEMA,
        "source_rows_sha256": source_hash.hexdigest(),
        "catalogue_snapshot_id": snapshot["snapshot_id"] if snapshot else None,
        "vocab_hash": mapping["vocab_hash"],
        "mapping": interpretation,
        "mapping_sha256": hashlib.sha256(_encoded(interpretation)).hexdigest(),
        "deduplicated": deduplicated,
    }


def add_arguments(parser):
    parser.add_argument("--source", required=True, help="saved observation gzip")
    parser.add_argument("--out", required=True, help="output training gzip")
    population.add_arguments(parser)
    parser.add_argument("--catalogue", default="source",
                        help="source, none, or the full ID of a cached catalogue snapshot")
    parser.add_argument("--vocab", default="pinned",
                        help="pinned, or path to an ordered vocabulary or cards.json file")
    parser.add_argument("--variants", choices=("legacy", "strict", "base"), default="legacy",
                        help="map positive evolution levels to Evo, reject unfamiliar variants "
                             "with strict, or use base tokens with strict validation")
    parser.add_argument("--names", choices=("observed", "catalogue"), default="observed",
                        help="prefer observed names or names from the selected snapshot")
    parser.add_argument("--dedupe", action="store_true", help="collapse identical compositions")
    parser.add_argument("--replace", action="store_true", help="replace an existing output")


def run(args):
    try:
        selection = population.Population.from_args(args)
        source = dataset_path(args.source).resolve()
        output = dataset_path(args.out).absolute()
        if source == output.resolve():
            raise ValueError("source and output must be different files")
        observations, meta = load_dataset(source, with_meta=True, strict=True)
        if not meta or meta.get("source_schema") != SOURCE_SCHEMA or "deck_count" in meta:
            raise ValueError(f"expected source observations with schema {SOURCE_SCHEMA}")
        catalogue_id = args.catalogue
        if catalogue_id == "source":
            catalogue_id = meta["catalogue_snapshot_id"]
        snapshot = None if catalogue_id in (None, "none") else load_snapshot(catalogue_id)
        if args.names == "catalogue" and snapshot is None:
            raise ValueError("--names catalogue requires a catalogue snapshot")
        mapping = PINNED_MAPPING if args.vocab == "pinned" else load_mapping(args.vocab)
        selected = []
        selection_rejections = Counter()
        population_coverage = population.PopulationCoverage()
        for observation in observations:
            fields = population.BattleFields(observation)
            reason = selection.rejection(fields)
            if reason:
                selection_rejections[reason] += 1
            else:
                selected.append(observation)
                population_coverage.record(fields)
        decks, excluded, coverage = project_observations(
            selected, snapshot, mapping, variant_policy=args.variants, names=args.names,
        )
        rows = dedupe(decks) if args.dedupe else decks
        report = {"source_path": str(source), "source_count": len(observations),
                  "selected": len(selected), "selection_rejections": dict(selection_rejections),
                  "population_filters": selection.settings,
                  "population_coverage": population_coverage.report(),
                  "projected": len(decks), "projection_exclusions": excluded,
                  "catalogue_coverage": coverage, "collapsed": len(decks) - len(rows),
                  "deck_count": len(rows)}
        provenance = projection_metadata(
            observations, snapshot, mapping, variant_policy=args.variants, names=args.names,
            deduplicated=args.dedupe,
        )
        save_dataset(rows, output, meta={**provenance, **report}, replace=args.replace)
    except (OSError, EOFError, ValueError, TypeError, KeyError, OverflowError) as error:
        print(f"Preparation failed: {error}", file=sys.stderr)
        return 1
    print(json.dumps({**report, "path": str(output), "vocab_hash": provenance["vocab_hash"],
                      "mapping_sha256": provenance["mapping_sha256"],
                      "catalogue_snapshot_id": provenance["catalogue_snapshot_id"]}, indent=2))
    return 0

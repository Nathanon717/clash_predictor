"""Audit saved observation and training files without contacting the API."""

import hashlib
import json
import re
from collections import Counter
from contextlib import closing
from datetime import datetime, timezone
from itertools import chain, islice

from clash_predictor.data.catalogue import load_snapshot, valid_id
from clash_predictor.data.dataset import dataset_path, is_deck_record, iter_entries
from clash_predictor.data.observations import SOURCE_SCHEMA, canonical_source_line, project_observations
from clash_predictor.data.population import BattleFields, Population, PopulationCoverage
from clash_predictor.vocab import PINNED_VOCAB, resolve_model_vocabulary


_PLAYER_BATTLE_ID = re.compile(r"(#[A-Z0-9]+)_(\d{8}T\d{6}\.\d{3}Z)")


def _label(value):
    return value if isinstance(value, str) and value.strip() else None


def _raw_item_key(item):
    if not isinstance(item, dict):
        return None
    identity = item.get("id")
    name = _label(item.get("name"))
    if not valid_id(identity) and name is None:
        return None
    variants = {field: value for field, value in item.items()
                if field != "maxEvolutionLevel" and value not in (None, False, 0, "", [], {})
                and any(part in field.lower() for part in ("variant", "evolution", "hero"))}
    return canonical_source_line([identity if valid_id(identity) else name, variants])


def _build(row, raw):
    if not raw:
        if is_deck_record(row):
            return frozenset(row["cards"]), row["tower_troop"]
        return None
    cards, support = row.get("cards"), row.get("support_cards")
    if isinstance(cards, list) and len(cards) == 8 and isinstance(support, list) and len(support) == 1:
        keys = frozenset(map(_raw_item_key, cards))
        tower = _raw_item_key(support[0])
        if None not in keys and tower is not None and len(keys) == 8:
            return keys, tower
    return None


def _training_fields(row):
    arena = row.get("arena")
    fields = BattleFields({"arena": arena if isinstance(arena, dict) else {"name": arena},
                           "battle_type": row.get("type")})
    match = _PLAYER_BATTLE_ID.fullmatch(_label(row.get("id")) or "")
    if not match:
        return fields, None
    try:
        fields.battle_time = datetime.strptime(match[2], "%Y%m%dT%H%M%S.%fZ").replace(
            tzinfo=timezone.utc)
    except ValueError:
        return fields, None
    return fields, match[1]


class Audit:
    def __init__(self, *, raw, selection):
        self.raw = raw
        self.selection = selection
        self.rows = 0
        self.ids = Counter()
        self.players = set()
        self.builds = set()
        self.missing = Counter()
        self.population = PopulationCoverage()
        self.days = Counter()
        self.game_modes = Counter()
        self.battle_types = Counter()
        self.filter_violations = Counter()
        self.digest = hashlib.sha256()

    def record(self, row):
        self.rows += 1
        identity = _label(row.get("id"))
        build = _build(row, self.raw)
        if identity:
            self.ids[identity] += 1
        if self.raw:
            self.digest.update(canonical_source_line(row))
            fields = BattleFields(row)
            player = row.get("player")
            tag = _label(player.get("tag")) if isinstance(player, dict) else None
            mode = row.get("game_mode")
            battle_type = _label(row.get("battle_type"))
        else:
            fields, tag = _training_fields(row)
            mode = row.get("mode") or row.get("gameMode")
            battle_type = _label(row.get("type"))
        game_mode = _label(mode.get("name") if isinstance(mode, dict) else mode)
        if tag:
            self.players.add(tag)
        if build is not None:
            self.builds.add(build)
        for field, value in (("id", identity), ("player", tag), ("build", build),
                             ("game_mode", game_mode), ("battle_type", battle_type)):
            if value is None:
                self.missing[field] += 1
        self.population.record(fields)
        if fields.battle_time is not None:
            self.days[fields.battle_time.date().isoformat()] += 1
        if game_mode:
            self.game_modes[game_mode] += 1
        if battle_type:
            self.battle_types[battle_type] += 1
        if self.selection:
            reason = self.selection.rejection(fields)
            if reason:
                self.filter_violations[reason] += 1

    def report(self):
        coverage = self.population.report()
        missing = {**coverage["missing_fields"], **self.missing}
        ranked_rows = self.population.modes["ranked"]
        applicable = {"ranked_league": ranked_rows, "ranked_battle_league": ranked_rows}
        unavailable = sorted(field for field, count in missing.items()
                             if count == applicable.get(field, self.rows))
        return {
            "rows": self.rows, "distinct_ids": len(self.ids),
            "duplicate_ids": sum(count > 1 for count in self.ids.values()),
            "duplicate_id_rows": sum(count - 1 for count in self.ids.values()),
            "distinct_players": len(self.players) if self.players else None,
            "distinct_builds": len(self.builds),
            "unavailable_fields": unavailable,
            "population": {**coverage, "missing_fields": missing,
                           "battle_dates_utc": self.days, "game_modes": self.game_modes,
                           "battle_types": self.battle_types},
            "filter_violations": dict(self.filter_violations) if self.selection else None,
            "source_rows_sha256": self.digest.hexdigest() if self.raw else None,
        }


def _count_checks(meta, crawl, audit, kind, issues):
    rows = audit.rows
    if kind == "raw":
        checks = [("crawl_stats.accepted", crawl.get("accepted"), rows),
                  ("deck_count", meta.get("deck_count"), rows)]
        if crawl.get("status") == "target_reached":
            checks.append(("target", meta.get("target"), rows))
        if "population_coverage" in meta:
            checks.append(("population_coverage", meta["population_coverage"],
                           audit.population.report()))
        if audit.filter_violations:
            issues.append("saved observations violate recorded population filters")
    else:
        checks = [("deck_count", meta.get("deck_count"), rows),
                  ("crawl_stats.saved", crawl.get("saved"), rows),
                  ("unique_count", meta.get("unique_count"), len(audit.builds))]
        counts = crawl if crawl else meta
        if "projected" in counts and "collapsed" in counts:
            _check_total(counts, {"existing": 1, "projected": 1, "collapsed": -1},
                         rows, "published deck count", issues)
        if "selected" in counts:
            _check_total(counts, {"selected": 1, "selection_rejections": 1},
                         counts.get("source_count"), "source count", issues)
            _check_total(counts, {"projected": 1, "projection_exclusions": 1},
                         counts["selected"], "selected count", issues)
        elif "projected" in crawl:
            _check_total(crawl, {"projected": 1, "projection_exclusions": 1},
                         crawl.get("accepted"), "accepted count", issues)
        arena = _label(meta.get("arena"))
        if kind == "legacy" and arena and set(audit.population.arenas) - {arena}:
            issues.append("recorded arena label disagrees with observed arenas")
    for label, recorded, observed in checks:
        if recorded is not None and (recorded != observed
                                     or isinstance(observed, int) and type(recorded) is not int):
            issues.append(f"{label} disagrees with observed data (observed {observed})")
    if len(audit.ids) < rows - audit.missing["id"]:
        issues.append("duplicate row IDs")


def _check_total(counts, fields, recorded, label, issues):
    total = 0
    for field, sign in fields.items():
        value = counts.get(field, 0)
        values = list(value.values()) if isinstance(value, dict) else [value]
        if any(type(number) is not int or number < 0 for number in values):
            issues.append(f"{field} contains invalid counts")
            return
        total += sign * sum(values)
    if type(recorded) is not int or total != recorded:
        issues.append(f"{label} does not reconcile with recorded component counts")


def _snapshot(meta, issues):
    snapshot_id = meta.get("catalogue_snapshot_id")
    if snapshot_id is None:
        return None
    try:
        return load_snapshot(snapshot_id)
    except FileNotFoundError:
        issues.append("recorded catalogue snapshot is unavailable locally")
    except (OSError, ValueError, TypeError, KeyError) as error:
        issues.append(f"invalid recorded catalogue snapshot ({error})")
    return None


def _scan(rows, audit, vocabulary, snapshot, model_vocab):
    coverage, exclusions, unsupported, model_exclusions = (Counter() for _ in range(4))
    usable = model_usable = 0
    mapping = vocabulary.export()
    while batch := list(islice(rows, 512)):
        for row in batch:
            audit.record(row)
        if audit.raw:
            decks, rejected, items = project_observations(batch, snapshot, mapping)
            exclusions.update(rejected)
            coverage.update(items)
        else:
            decks = [row for row in batch if is_deck_record(row)]
            exclusions["invalid_deck"] += len(batch) - len(decks)
        for deck in decks:
            cards, tower = deck["cards"], deck["tower_troop"]
            if vocabulary.unsupported(cards, tower):
                exclusions["unsupported_tokens"] += 1
            else:
                usable += 1
        if model_vocab:
            if audit.raw:
                # Resolve raw names independently so a checkpoint can cover more than the pinned mapping.
                model_decks, rejected, _ = project_observations(batch, snapshot, model_vocab.export())
                model_usable += len(model_decks)
                model_exclusions.update(rejected)
                continue
            for deck in decks:
                cards, tower = deck["cards"], deck["tower_troop"]
                names = model_vocab.unsupported(cards, tower)
                unsupported.update(names)
                model_usable += not names
                model_exclusions["unsupported_tokens"] += bool(names)
            model_exclusions["invalid_deck"] += len(batch) - len(decks)
    return {
        "vocab_hash": vocabulary.hash, "usable": usable,
        "exclusions": {reason: n for reason, n in exclusions.items() if n},
        "catalogue_coverage": dict(coverage) if audit.raw else None,
        "model_coverage": None if model_vocab is None else {
            "vocab_hash": model_vocab.hash, "usable": model_usable, "skipped": audit.rows - model_usable,
            "exclusions": {reason: n for reason, n in model_exclusions.items() if n},
            "unsupported_tokens": None if audit.raw else dict(unsupported),
        },
    }


def inspect_dataset(path, *, model_vocab=None):
    path = dataset_path(path)
    issues = []
    with closing(iter_entries(path, strict=True)) as entries:
        first = next(entries, None)
        meta = first if first is not None and first.get("_meta") else {}
        rows = entries if meta or first is None else chain([first], entries)
        first_row = next(rows, None)
        if first_row is not None:
            rows = chain([first_row], rows)
        rows = (row for row in rows if _data_row(row, issues))
        crawl = meta.get("crawl_stats", {})
        if not isinstance(crawl, dict):
            issues.append("invalid crawl_stats metadata")
            crawl = {}
        schema = meta.get("source_schema")
        kind = "legacy"
        if schema == SOURCE_SCHEMA:
            if first_row is not None and ("support_cards" in first_row or "battle_type" in first_row):
                kind = "raw"
            else:
                kind = "prepared" if "mapping" in meta or "source_rows_sha256" in meta else "raw"
        elif schema is not None:
            issues.append("unknown source schema")
        elif "mapping" in meta:
            kind = "prepared"
        selection = None
        if kind == "raw" and "population_filters" in meta:
            try:
                selection = Population.from_settings(meta["population_filters"])
            except (TypeError, ValueError, KeyError) as error:
                issues.append(f"invalid recorded population filters ({error})")
        vocabulary = PINNED_VOCAB
        if kind != "raw" and ("mapping" in meta or "vocab_hash" in meta):
            try:
                vocabulary = resolve_model_vocabulary(meta)
            except ValueError as error:
                issues.append(f"recorded vocabulary unavailable ({error}); checked against pinned vocabulary")
        audit = Audit(raw=kind == "raw", selection=selection)
        snapshot = _snapshot(meta, issues) if audit.raw else None
        checked = _scan(rows, audit, vocabulary, snapshot, model_vocab)
        _count_checks(meta, crawl, audit, kind, issues)

    recorded = {key: value for key, value in meta.items() if key != "_meta"}
    return {"path": str(path), "kind": kind, "recorded": recorded, "observed": audit.report(),
            "coverage": checked, "issues": issues}


def _data_row(row, issues):
    if row.get("_meta"):
        issues.append("unexpected metadata record after the first row")
        return False
    return True


def add_arguments(parser):
    parser.add_argument("--dataset", required=True, help="observation or training gzip")
    parser.add_argument("--model", help="trusted checkpoint for model vocabulary coverage")
    parser.add_argument("--vocab", help="matching vocabulary snapshot for a legacy checkpoint")


def run(args):
    if args.vocab and not args.model:
        raise ValueError("--vocab requires --model")
    model_vocab = None
    if args.model:
        from clash_predictor.models import load_model

        model_vocab = load_model(args.model, snapshot=args.vocab).vocabulary
    try:
        report = inspect_dataset(args.dataset, model_vocab=model_vocab)
    except EOFError as error:
        raise ValueError("incomplete gzip file") from error
    print(json.dumps(report, indent=2))
    return 0

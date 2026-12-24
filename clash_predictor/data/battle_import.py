"""Migrate and verify the legacy raw observations in the shared battle store."""

import argparse
import hashlib
import json
import re
import sqlite3
from collections import Counter, defaultdict
from contextlib import ExitStack, closing, contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta
from itertools import islice, zip_longest
from pathlib import Path

from clash_predictor.data.battle_store import STORE_PATH, BattleStore, _json, _tag_key
from clash_predictor.data.collection_state import output_lock
from clash_predictor.data.dataset import open_dataset
from clash_predictor.data.observations import SOURCE_SCHEMA, canonical_source_line


_RAW_NAME = re.compile(r"(?P<output>.+\.json\.gz)\.(?P<run>[0-9a-f]{32})\.(?P<rows>[0-9]+)\.json\.gz")
_TRAINING_FIELDS = frozenset(("id", "cards", "support_cards", "arena", "game_mode", "battle_type"))
_SIGHTING_FIELDS = frozenset(("collected_at", "log"))


@dataclass(frozen=True)
class Source:
    path: Path
    output: str
    rows: int
    header: dict

    @property
    def started_at(self):
        return self.header["collected_at"]


def sources(root, timing_only):
    groups = defaultdict(list)
    roots = (root / "observations", root / "audit-20261216-000334" / "observations")
    for folder in roots:
        if timing_only and folder != roots[0]:
            continue
        for path in sorted(folder.glob("*.json.gz")):
            match = _RAW_NAME.fullmatch(path.name)
            if match is None:
                raise ValueError(f"unrecognized raw file: {path.name}")
            output, run_id, count = match.groups()
            if timing_only and not output.startswith("league_timing_L"):
                continue
            with open_dataset(path) as (header, _):
                stats = header.get("crawl_stats", {})
                if (header.get("source_schema") != SOURCE_SCHEMA
                        or header.get("collection_run_id") != run_id
                        or stats.get("accepted") != int(count) or not header.get("collected_at")):
                    raise ValueError(f"invalid raw header: {path.name}")
            groups[run_id].append(Source(path, output, int(count), header))

    if not groups:
        raise ValueError("no raw observation files found")
    by_output = defaultdict(list)
    for run_id, files in groups.items():
        files.sort(key=lambda source: source.rows, reverse=True)
        main = files[0]
        if len(files) > 1 and (
            main.output != "crawl_20261218.json.gz" or len(files) != 2
            or files[1].output != main.output or files[1].started_at != main.started_at
            or files[1].rows >= main.rows
        ):
            raise ValueError(f"unexpected multiple raw exports for {run_id}")
        by_output[main.output.removesuffix(".json.gz")].append(files)
    named = []
    for output, runs in sorted(by_output.items()):
        if len(runs) > 1 and not output.startswith("leagues_L"):
            raise ValueError(f"unexpected multiple runs for {output}")
        for number, files in enumerate(sorted(runs, key=lambda group: group[0].started_at), 1):
            name = f"{output}_{number}" if output.startswith("leagues_L") else output
            named.append((name, files))
    return sorted(named, key=lambda pair: pair[1][0].started_at, reverse=True)


@contextmanager
def old_state(root, source):
    path = root / ".collection" / f"{source.output}.sqlite3"
    if source.path.parent != root / "observations" or not path.is_file():
        yield None
        return
    # Immutable mode avoids creating or modifying any of the legacy SQLite files.
    wal = path.with_name(path.name + "-wal")
    if wal.exists() and wal.stat().st_size:
        raise ValueError(f"legacy state has an uncheckpointed WAL: {path.name}")
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        row = db.execute("SELECT payload FROM config WHERE key = 'run'").fetchone()
        yield db if row and json.loads(row[0])["run_id"] == source.header["collection_run_id"] else None


def fetched_players(db):
    columns = {row[1] for row in db.execute("PRAGMA table_info(players)")}
    league = "league" if "league" in columns else "NULL"
    return db.execute(f"SELECT seq, tag, {league} FROM players WHERE state = 'done' ORDER BY seq")


def differences(raw, stored, ignored):
    """Return canonical JSON differences by field, including absent versus null."""
    for field in sorted((raw.keys() | stored.keys()) - ignored):
        before = canonical_source_line(raw[field]) if field in raw else None
        after = canonical_source_line(stored[field]) if field in stored else None
        if before == after:
            continue
        if isinstance(raw.get(field), dict) and isinstance(stored.get(field), dict):
            for path, old, new in differences(raw[field], stored[field], frozenset()):
                yield f"{field}.{path}", old, new
        else:
            yield field, before, after


class DifferenceReport:
    def __init__(self, saved=None):
        saved = saved or {}
        self.fields = Counter(saved.get("fields", {}))
        self.examples = saved.get("examples", {})
        self.chain = saved.get("sha256", "")
        self.rows = saved.get("rows", 0)

    def compare(self, seq, raw, stored, *, ignored=frozenset()):
        if ignored:
            raw = {key: value for key, value in raw.items() if key not in ignored}
        if canonical_source_line(raw) == canonical_source_line(stored):
            return
        self.rows += 1
        for field, before, after in differences(raw, stored, frozenset()):
            self.fields[field] += 1
            example = {"row": seq, "id": raw["id"], "field": field,
                       "raw": before.decode("ascii").rstrip() if before is not None else None,
                       "stored": after.decode("ascii").rstrip() if after is not None else None}
            self.chain = hashlib.sha256(self.chain.encode("ascii") + canonical_source_line(example)).hexdigest()
            samples = self.examples.setdefault(field, [])
            if len(samples) < 3:
                samples.append(example)

    def data(self):
        return {"rows": self.rows, "fields": dict(self.fields), "sha256": self.chain,
                "examples": self.examples}


def _crawl(db, name):
    return db.execute(
        "SELECT crawl_id, settings, stats, status, sightings, checkpoint FROM crawls WHERE name = ?",
        (name,),
    ).fetchone()


def _start_import(store, root, name, files):
    source = files[0]
    with old_state(root, source) as state, store._write():
        settings = {"legacy_sources": {f.path.relative_to(root).as_posix(): f.header for f in files},
                    "collection_run_id": source.header["collection_run_id"]}
        stats = {"original": source.header["crawl_stats"], "fetched_players": None}
        crawl_id = store.create_crawl(name, settings=settings, stats=stats,
                                      filters=source.header.get("population_filters"),
                                      started_at=source.started_at, status="importing")
        if state is not None:
            store._db.executemany(
                """INSERT INTO crawl_players (crawl_id, seq, tag, state, league)
                   VALUES (?, ?, ?, 'done', ?)""",
                ((crawl_id, seq, _tag_key(tag), league) for seq, tag, league in fetched_players(state)),
            )
            stats["fetched_players"] = store._db.execute(
                "SELECT count(*) FROM crawl_players WHERE crawl_id = ?", (crawl_id,)
            ).fetchone()[0]
            store._db.execute("UPDATE crawls SET stats = ? WHERE crawl_id = ?", (_json(stats), crawl_id))
    return _crawl(store._db, name)


def _source_headers(root, files):
    return {f.path.relative_to(root).as_posix(): f.header for f in files}


def _validate_sources(root, files, settings):
    expected = {"legacy_sources": _source_headers(root, files),
                "collection_run_id": files[0].header["collection_run_id"]}
    if json.loads(settings) != expected:
        raise ValueError(f"stored source differs for {files[0].output}")


def import_crawl(store, root, name, files, batch_size):
    source = files[0]
    crawl = _crawl(store._db, name)
    if crawl is None:
        crawl = _start_import(store, root, name, files)
    crawl_id, settings, stats, status, done, checkpoint = crawl
    _validate_sources(root, files, settings)
    if status == "finished":
        return
    if status != "importing":
        raise ValueError(f"unexpected status for {name}: {status}")
    print(f"Importing {name} at {done:,}/{source.rows:,}", flush=True)
    report = DifferenceReport(json.loads(checkpoint) if checkpoint else None)
    with open_dataset(source.path) as (_, rows):
        for _ in islice(rows, done):
            pass
        while batch := list(islice(rows, batch_size)):
            prepared = store._prepare_batch(batch)
            with store._write():
                results = store._add_prepared_batch(crawl_id, prepared)
                for seq, (raw, saved) in enumerate(zip(batch, results), done + 1):
                    if not saved.new_sighting:
                        raise ValueError(f"duplicate sighting within {name} at row {seq}")
                    if not saved.new_deck:
                        codec, payload = store._db.execute(
                            "SELECT codec, payload FROM decks WHERE deck_id = ?", (saved.deck_id,)
                        ).fetchone()
                        report.compare(seq, raw, store._decode(codec, payload, None),
                                       ignored=_SIGHTING_FIELDS)
                store._db.execute("UPDATE crawls SET checkpoint = ? WHERE crawl_id = ?",
                                  (_json(report.data()), crawl_id))
            done += len(batch)
            if done % 100_000 < len(batch):
                print(f"  {name}: {done:,}/{source.rows:,}", flush=True)
    if done != source.rows:
        raise ValueError(f"row count for {name}: expected {source.rows}, got {done}")
    stats = {**json.loads(stats), "differences": report.data()}
    finished = datetime.fromisoformat(source.started_at.replace("Z", "+00:00")) + timedelta(
        seconds=stats["original"]["elapsed_s"]
    )
    store._db.execute(
        """UPDATE crawls SET stats = ?, status = 'finished', finished_at = ?, checkpoint = NULL
           WHERE crawl_id = ?""",
        (_json(stats), finished.isoformat(timespec="milliseconds").replace("+00:00", "Z"), crawl_id),
    )


def check_players(store, root, name, source, crawl_id, stats):
    actual = store._db.execute(
        "SELECT seq, tag, league, state, fetched_at FROM crawl_players WHERE crawl_id = ? ORDER BY seq",
        (crawl_id,),
    )
    with old_state(root, source) as db:
        if db is None:
            if stats["fetched_players"] is not None or actual.fetchone() is not None:
                raise ValueError(f"unexpected fetched players for {name}")
            return
        expected = ((seq, _tag_key(tag), league, "done", None) for seq, tag, league in fetched_players(db))
        count = 0
        for old, new in zip_longest(expected, actual):
            if old != new:
                raise ValueError(f"fetched players differ for {name} at position {count + 1}")
            count += 1
        if stats["fetched_players"] != count:
            raise ValueError(f"fetched player count differs for {name}")


def check_crawl(store, root, name, files, batch_size):
    source, *subsets = files
    crawl = _crawl(store._db, name)
    if crawl is None or crawl[3:5] != ("finished", source.rows) or crawl[5] is not None:
        raise ValueError(f"incomplete crawl: {name}")
    crawl_id, settings, stats, *_ = crawl
    _validate_sources(root, files, settings)
    stats = json.loads(stats)
    check_players(store, root, name, source, crawl_id, stats)
    report = DifferenceReport()
    with ExitStack() as stack:
        _, raw_rows = stack.enter_context(open_dataset(source.path))
        smaller = [
            iter(stack.enter_context(open_dataset(subset.path))[1]) for subset in subsets
        ]
        pending = [next(rows, None) for rows in smaller]
        matched = [0 for _ in subsets]
        observations = store.iter_observations(crawl_id, batch_size=batch_size)
        count = 0
        for seq, (raw, rebuilt) in enumerate(zip_longest(raw_rows, observations), 1):
            if raw is None or rebuilt is None or rebuilt.sighting_seq != seq:
                raise ValueError(f"missing row {seq} for {name}")
            if raw["id"] != rebuilt.observation["id"]:
                raise ValueError(f"incorrect identity at {name} row {seq}")
            report.compare(seq, raw, rebuilt.observation)
            for index, row in enumerate(pending):
                if row is not None and row["id"] == raw["id"]:
                    if canonical_source_line(row) != canonical_source_line(raw):
                        raise ValueError(f"subset row differs for {name} at row {seq}")
                    matched[index] += 1
                    pending[index] = next(smaller[index], None)
            count = seq
            if seq % 100_000 == 0:
                print(f"  {name}: checked {seq:,}/{source.rows:,}", flush=True)
        if (count != source.rows or any(row is not None for row in pending)
                or matched != [subset.rows for subset in subsets]):
            raise ValueError(f"raw or subset row count differs for {name}")
    if report.data() != stats["differences"]:
        raise ValueError(f"reconstructed differences disagree with import for {name}")
    return report.data(), stats["fetched_players"]


def run_import(store_path, root, runs, batch_size):
    with output_lock(store_path.parent, f".{store_path.name}.legacy-import"), BattleStore(store_path) as store:
        for name, files in runs:
            import_crawl(store, root, name, files, batch_size)


def run_check(store_path, root, runs, batch_size, report_path, after):
    old_results = {}
    if after:
        previous = json.loads(report_path.read_text(encoding="utf-8"))
        if previous["store"] != str(store_path) or previous["root"] != str(root):
            raise ValueError("resume report belongs to a different store or source directory")
        names = [name for name, _ in runs]
        old_results = {name: previous["crawls"][name] for name in names[:names.index(after) + 1]}
    results = dict(old_results)
    report = {"store": str(store_path), "root": str(root), "crawls": results}

    def save():
        temporary = report_path.with_suffix(report_path.suffix + ".tmp")
        temporary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        temporary.replace(report_path)

    with BattleStore(store_path, readonly=True) as store:
        for name, files in runs:
            if name in old_results:
                continue
            print(f"Checking {name}", flush=True)
            differences_found, players = check_crawl(store, root, name, files, batch_size)
            new_decks, = store._db.execute("SELECT new_decks FROM crawls WHERE name = ?", (name,)).fetchone()
            results[name] = {"files": {file.path.name: file.rows for file in files},
                             "duplicates": files[0].rows - new_decks, "new_decks": new_decks,
                             "fetched_players": players, "differences": differences_found}
            save()
            print(f"Checked {name}", flush=True)
        fields = Counter()
        for result in results.values():
            fields.update(result["differences"]["fields"])
        unsafe = {field: count for field, count in fields.items()
                  if field.partition(".")[0] in _TRAINING_FIELDS}
        report["summary"] = {
            "crawls": len(results), "raw_files": sum(len(r["files"]) for r in results.values()),
            "raw_rows": sum(sum(r["files"].values()) for r in results.values()),
            "imported_decks": sum(r["new_decks"] for r in results.values()),
            "duplicate_decks": sum(r["duplicates"] for r in results.values()),
            "store_decks": store.deck_count, "store_bytes": store.size_bytes,
            "missing_player_lists": sum(r["fetched_players"] is None for r in results.values()),
            "differing_rows": sum(r["differences"]["rows"] for r in results.values()),
            "differing_fields": dict(fields), "training_differences": unsafe,
        }
        save()
        print(json.dumps(report["summary"], indent=2), flush=True)
        if unsafe:
            raise ValueError("legacy observations differ in fields used for training")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("import", "check"))
    parser.add_argument("--store", type=Path, default=STORE_PATH)
    parser.add_argument("--datasets", type=Path, default=STORE_PATH.parent)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--league-timing", action="store_true", help="use only the timing crawls")
    parser.add_argument("--batch-size", type=int, default=1000)
    parser.add_argument("--after", help="resume a check after a crawl saved in its report")
    parser.add_argument("--shard", nargs=2, type=int, metavar=("INDEX", "COUNT"),
                        help="check one of COUNT size-balanced crawl groups (INDEX starts at 1)")
    args = parser.parse_args()
    if args.shard:
        index, count = args.shard
        if args.command != "check" or not args.report or not 1 <= index <= count:
            parser.error("--shard requires check, an explicit --report and 1 <= INDEX <= COUNT")
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.league_timing and args.store.resolve() == STORE_PATH.resolve():
        parser.error("--league-timing requires a separate --store")
    store = args.store.resolve()
    root = args.datasets.resolve()
    runs = sources(root, args.league_timing)
    if args.shard:
        if count > len(runs):
            parser.error("--shard COUNT cannot exceed the number of crawls")
        loads = [0] * count
        assignments = {}
        for name, files in sorted(runs, key=lambda run: run[1][0].rows, reverse=True):
            slot = min(range(count), key=loads.__getitem__)
            assignments[name] = slot
            loads[slot] += files[0].rows
        runs = [(name, files) for name, files in runs if assignments[name] == index - 1]
    if args.command == "import":
        if args.after or args.report:
            parser.error("--after and --report are for check only")
        run_import(store, root, runs, args.batch_size)
    else:
        report = args.report or store.parent / (store.name + ".legacy-check.json")
        run_check(store, root, runs, args.batch_size, report, args.after)


if __name__ == "__main__":
    main()

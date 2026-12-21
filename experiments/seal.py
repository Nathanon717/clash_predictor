"""Seal a confirmatory test window: freeze its battle IDs before anyone scores it.

  python -m experiments.seal freeze NAME   write the window's ID list and manifest (once)
  python -m experiments.seal verify [NAME] check ID lists still match their manifests

Windows:

  dec17_late     Dec 17 12:35:06 to Dec 18 00:00 UTC, Ranked and Trophy Road
                 from the crawl published on Dec 18. The Dec 17 05:00-12:35 test
                 fold had been scored by five studies, so it works as a second
                 validation set; this window replaces it.
  leagues_dec21  Dec 21 00:00 UTC onwards, every Ranked battle in the seven
                 per-league crawls leagues_L1..L7 published on Dec 21. Frozen
                 before the per-league study (experiments/league_study.py) read
                 those files.

The ID list holds player tags, so it stays in the git-ignored experiments/local/.
The manifest (counts, hashes, window, code revision) is committed, and
docs/sealed_test.md holds the decision rule and the log of every look.

Rules: nothing from battles in the window, sealed or collected later, goes
into training, validation, tuning or a retrieval pool. It confirms models
trained on data before the window start. A model trained on newer data needs
a later window, sealed the same way.
"""

import argparse
import gzip
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

DATA = Path("data/datasets")
TYPES = {"pathOfLegend": "ranked", "PvP": "ladder"}
WINDOWS = {
    "dec17_late": dict(
        start="2026-12-17T12:35:06", end="2026-12-18T00:00:00",
        sources={"crawl": DATA / "crawl_20261218.json.gz"},
        # Every older training projection: an ID already in one of them is not fresh.
        older=tuple(DATA / name for name in ("broad_20261216.json.gz", "ladder_20261217.json.gz",
                                             "ranked_20261217.json.gz", "ranked_top.json.gz")),
        types=("ranked", "ladder"), by="type"),
    "leagues_dec21": dict(
        start="2026-12-21T00:00:00", end=None,
        sources={f"L{n}": DATA / f"leagues_L{n}.json.gz" for n in range(1, 8)},
        older=tuple(DATA / name for name in ("broad_20261216.json.gz", "ladder_20261217.json.gz",
                                             "ranked_20261217.json.gz", "ranked_top.json.gz",
                                             "crawl_20261218.json.gz")),
        types=("ranked",), by="source"),
}


def ids_path(name):
    return Path("experiments/local/sealed") / f"{name}.ids.gz"


def manifest_path(name):
    return Path("experiments/sealed") / f"{name}.json"


def battle_time(identity):
    stamp = identity.rsplit("_", 1)[1]
    return (f"{stamp[:4]}-{stamp[4:6]}-{stamp[6:8]}T"
            f"{stamp[9:11]}:{stamp[11:13]}:{stamp[13:15]}")


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def rows(path):
    with gzip.open(path) as src:
        header = json.loads(next(src))
        assert header.get("_meta"), path
        for line in src:
            yield json.loads(line)


def ids_sha256(ids):
    return hashlib.sha256("".join(f"{i}\n" for i in ids).encode("ascii")).hexdigest()


def revision():
    sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                         check=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True,
                           check=True).stdout.strip()
    return sha + ("-dirty" if dirty else "")


def freeze(name):
    spec = WINDOWS[name]
    ids_file, manifest_file = ids_path(name), manifest_path(name)
    if manifest_file.exists() or ids_file.exists():
        raise SystemExit(f"{name} is already sealed; a window is frozen once")
    older = set()
    for path in spec["older"]:
        older.update(row["id"] for row in rows(path))
    start, end = spec["start"], spec["end"] or "9999"
    allowed = {key for key, mode in TYPES.items() if mode in spec["types"]}
    window, counts = {}, {"older_duplicates": 0, "other_types": 0}
    for label, path in spec["sources"].items():
        for row in rows(path):
            if not start <= battle_time(row["id"]) < end:
                continue
            if row.get("type") not in allowed:
                counts["other_types"] += 1
            elif row["id"] in older:
                counts["older_duplicates"] += 1
            elif row["id"] not in window:
                window[row["id"]] = label if spec["by"] == "source" else TYPES[row["type"]]
    ids = sorted(window)
    for group in sorted(set(window.values())):
        counts[group] = sum(value == group for value in window.values())
    ids_file.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(ids_file, "wt", encoding="ascii") as out:
        out.writelines(f"{i}\n" for i in ids)
    sources = spec["sources"]
    manifest_file.parent.mkdir(parents=True, exist_ok=True)
    manifest_file.write_text(json.dumps({
        "name": name, "window": {"start": spec["start"], "end": spec["end"], "zone": "UTC"},
        "battles": len(ids), "counts": counts, "ids_sha256": ids_sha256(ids),
        **({"source": {"path": sources["crawl"].as_posix(), "sha256": file_sha256(sources["crawl"])}}
           if list(sources) == ["crawl"] else
           {"sources": {path.as_posix(): file_sha256(path) for path in sources.values()}}),
        "older": {path.as_posix(): file_sha256(path) for path in spec["older"]},
        "sealed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "code_revision": revision(),
    }, indent=2) + "\n")
    print(manifest_file.read_text())


def load(name="dec17_late"):
    """The sealed IDs, after checking them against the committed manifest."""
    manifest = json.loads(manifest_path(name).read_text())
    with gzip.open(ids_path(name), "rt", encoding="ascii") as src:
        ids = src.read().splitlines()
    if ids_sha256(ids) != manifest["ids_sha256"] or len(ids) != manifest["battles"]:
        raise SystemExit(f"{ids_path(name)} does not match {manifest_path(name)}")
    return ids, manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("freeze", "verify"))
    parser.add_argument("name", nargs="?", choices=tuple(WINDOWS))
    args = parser.parse_args()
    if args.action == "freeze":
        if not args.name:
            parser.error("freeze needs a window name")
        freeze(args.name)
    else:
        for name in [args.name] if args.name else [n for n in WINDOWS if manifest_path(n).exists()]:
            ids, manifest = load(name)
            print(f"{manifest['name']}: {len(ids):,} battles match {manifest['ids_sha256']}")

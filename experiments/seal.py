"""Seal a confirmatory test window: freeze its battle IDs before anyone scores it.

The Dec 17 05:00-12:35 test fold has been scored by five studies, so it now
works as a second validation set. This freezes a fresh window right after it,
Dec 17 12:35:06 to Dec 18 00:00 UTC, from the crawl published on Dec 18.

  python -m experiments.seal freeze   write the ID list and its manifest (once)
  python -m experiments.seal verify   check the ID list still matches the manifest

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

NAME = "dec17_late"
START, END = "2026-12-17T12:35:06", "2026-12-18T00:00:00"
SOURCE = Path("data/datasets/crawl_20261218.json.gz")
# Every older training projection: an ID already in one of them is not fresh.
OLDER = (Path("data/datasets/broad_20261216.json.gz"),
         Path("data/datasets/ladder_20261217.json.gz"),
         Path("data/datasets/ranked_20261217.json.gz"),
         Path("data/datasets/ranked_top.json.gz"))
TYPES = {"pathOfLegend": "ranked", "PvP": "ladder"}
IDS = Path("experiments/local/sealed") / f"{NAME}.ids.gz"
MANIFEST = Path("experiments/sealed") / f"{NAME}.json"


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


def freeze():
    if MANIFEST.exists() or IDS.exists():
        raise SystemExit(f"{NAME} is already sealed; a window is frozen once")
    older = set()
    for path in OLDER:
        older.update(row["id"] for row in rows(path))
    window, counts = {}, {"older_duplicates": 0, "other_types": 0}
    for row in rows(SOURCE):
        if not START <= battle_time(row["id"]) < END:
            continue
        if row.get("type") not in TYPES:
            counts["other_types"] += 1
        elif row["id"] in older:
            counts["older_duplicates"] += 1
        else:
            window[row["id"]] = TYPES[row["type"]]
    ids = sorted(window)
    for mode in TYPES.values():
        counts[mode] = sum(value == mode for value in window.values())
    IDS.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(IDS, "wt", encoding="ascii") as out:
        out.writelines(f"{i}\n" for i in ids)
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps({
        "name": NAME, "window": {"start": START, "end": END, "zone": "UTC"},
        "battles": len(ids), "counts": counts, "ids_sha256": ids_sha256(ids),
        "source": {"path": SOURCE.as_posix(), "sha256": file_sha256(SOURCE)},
        "older": {path.as_posix(): file_sha256(path) for path in OLDER},
        "sealed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "code_revision": revision(),
    }, indent=2) + "\n")
    print(MANIFEST.read_text())


def load():
    """The sealed IDs, after checking them against the committed manifest."""
    manifest = json.loads(MANIFEST.read_text())
    with gzip.open(IDS, "rt", encoding="ascii") as src:
        ids = src.read().splitlines()
    if ids_sha256(ids) != manifest["ids_sha256"] or len(ids) != manifest["battles"]:
        raise SystemExit(f"{IDS} does not match {MANIFEST}")
    return ids, manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("freeze", "verify"))
    if parser.parse_args().action == "freeze":
        freeze()
    else:
        ids, manifest = load()
        print(f"{manifest['name']}: {len(ids):,} battles match {manifest['ids_sha256']}")

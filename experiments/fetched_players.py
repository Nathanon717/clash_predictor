"""Read the archived fetched-player lists in their original queue order."""

import gzip
import json
from pathlib import Path

from clash_predictor.config import DATA_DIR


ARCHIVE = Path(DATA_DIR) / "raw" / "legacy_fetched_players_20261224.jsonl.gz"


def fetched_players(crawl, archive=ARCHIVE):
    with gzip.open(archive, "rt", encoding="utf-8") as stream:
        return [tag for name, _, tag, _ in map(json.loads, stream) if name == crawl]

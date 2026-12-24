"""Project stored battle observations into training datasets."""

import hashlib
import json

from clash_predictor.data.dataset import DECK_SCHEMA
from clash_predictor.data.observations import SOURCE_SCHEMA, canonical_source_line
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
    """Disk-backed training rows with optional composition deduplication."""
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

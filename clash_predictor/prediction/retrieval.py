"""Frequency-weighted exact retrieval and optional model fallback."""
import hashlib
import json
import sqlite3
import sys
from collections import Counter
from contextlib import closing, contextmanager, nullcontext
from dataclasses import asdict, dataclass

from clash_predictor.data.dataset import check_deck_rows, distinct_cards, is_deck_record
from clash_predictor.data.observations import canonical_source_line
from clash_predictor.data.encoding import validate_partial
from clash_predictor.vocab import PINNED_VOCAB, resolve_model_vocabulary, strip_evo

from .api import Predictor
from .inference import retrieval_unknown


def _tokens(cards, mode):
    return {strip_evo(c) for c in cards} if mode == "ignore" else set(cards)


def _pool(rows, meta):
    """Check all valid IDs before filtering by query, tower or vocabulary.

    Keep the replay ledger on temporary storage. Only the cards-only Python
    shorthand permits partial builds. Files always require full observations.
    """
    digest = hashlib.sha256()
    count = 0
    with closing(sqlite3.connect("")) as db:
        db.execute("CREATE TABLE observations (id TEXT PRIMARY KEY, build BLOB) WITHOUT ROWID")
        for row in rows:
            count += 1
            if meta is not None and "deck_rows_sha256" in meta:
                digest.update(canonical_source_line(row))
            if not is_deck_record(row):
                if (meta is None and isinstance(row, dict) and row.keys() == {"cards"}
                        and distinct_cards(row["cards"], 1, 8)):
                    yield row
                continue
            identity = row.get("id")
            if isinstance(identity, str) and identity.strip():
                composition = canonical_source_line([sorted(row["cards"]), row["tower_troop"]])
                build = hashlib.sha256(composition).digest()
                inserted = db.execute("INSERT OR IGNORE INTO observations VALUES (?, ?)", (identity, build))
                if not inserted.rowcount:
                    previous, = db.execute("SELECT build FROM observations WHERE id=?", (identity,)).fetchone()
                    if previous != build:
                        raise ValueError("conflicting compositions for the same observation ID")
                    continue
            yield row
    if meta is not None:
        check_deck_rows(meta, count, digest.hexdigest())


def retrieve(cards, tower, decks, *, vocabulary=PINNED_VOCAB, retrieval_evo="default",
             exact_tower=False, dataset_meta=None):
    """Return observation support and inclusion frequencies, without fallback or truncation."""
    validate_partial(cards, tower, allow_missing_tower=not exact_tower)
    unsupported = retrieval_unknown(cards, tower, retrieval_evo, vocabulary)
    if unsupported:
        raise ValueError(f"unsupported retrieval inputs: {', '.join(sorted(unsupported))}")
    seen = _tokens(cards, retrieval_evo)
    counts = Counter()
    matches = 0
    for deck in _pool(decks, dataset_meta):
        troop = deck.get("tower_troop")
        if troop is not None and troop not in vocabulary.towers:
            continue
        if exact_tower and tower != troop:
            continue
        tokens = _tokens(deck["cards"], retrieval_evo)
        if seen < tokens and tokens <= vocabulary.card_tokens:
            matches += 1
            counts.update(tokens - seen)
    return matches, {card: count / matches for card, count in counts.items()}


@dataclass
class _Stream:
    rows: object
    vocabulary: object
    mode: str
    meta: dict | None

    def query(self, cards, tower, *, exact_tower):
        return retrieve(cards, tower, self.rows, vocabulary=self.vocabulary, retrieval_evo=self.mode,
                        exact_tower=exact_tower, dataset_meta=self.meta)


def _report(result, notice, details, mode):
    if details and result.matches is not None:
        count = result.candidates if result.source == "retrieval" else 0
        details(f"retrieval matches={result.matches} candidates={count} tower={result.tower_policy} evo={mode}")
    if details:
        details(f"source={result.source} score={result.score_kind} hidden={result.hidden} "
                f"vocab={result.vocab_hash} evo={result.evo_mode}")
    for message in result.notices:
        if notice or details:
            (notice or details)(message)


def predict(cards, tower, decks=None, model=None, top=8, *, vocabulary=PINNED_VOCAB,
            snapshot=None, retrieval_evo="default", notice=None, exact_tower=False,
            dataset_meta=None, details=None):
    """Compatibility interface for a single streaming query."""
    pool = None
    if decks is not None or model is None or dataset_meta is not None:
        pool = _Stream(() if decks is None else decks, vocabulary, retrieval_evo, dataset_meta)
    result = Predictor(pool, model, snapshot=snapshot, exact_tower=exact_tower).predict(
        cards, tower, top=top)
    _report(result, notice, details, retrieval_evo)
    return result.source, list(result.scores)


@contextmanager
def open_pool(path):
    """Resolve the same vocabulary and projection for scans and repeated queries."""
    from clash_predictor.data.dataset import check_deck_header, open_dataset

    reader = open_dataset(path) if path else nullcontext(({}, ()))
    with reader as (meta, rows):
        check_deck_header(meta)
        vocabulary = PINNED_VOCAB
        if "mapping" in meta or meta.get("vocab_hash"):
            vocabulary = resolve_model_vocabulary(meta)
        partition = meta.get("partition", {})
        if not isinstance(partition, dict) or not isinstance(partition.get("settings", {}), dict):
            raise ValueError("invalid retrieval partition metadata")
        mode = partition.get("settings", {}).get("evo_mode", "default")

        yield meta, rows, vocabulary, mode


def cmd_predict(args):
    def stderr(message):
        print(message, file=sys.stderr)

    with open_pool(args.dataset) as (meta, rows, vocabulary, mode):
        pool = _Stream(rows, vocabulary, mode, meta) if args.dataset else None
        predictor = Predictor(pool, args.model, last_card_model=args.last_card_model,
                              snapshot=args.vocab, exact_tower=args.exact_tower)
        result = predictor.predict(args.seen, args.tower, top=args.top)
    _report(result, stderr, stderr if args.details else None, mode)
    if args.json:
        print(json.dumps(asdict(result), allow_nan=False))
        return
    print(result.source)
    for card, score in result.scores:
        value = f"{score:.6g}" if result.score_kind == "ranking" else f"{score:7.2%}"
        print(f"{value}  {card}")

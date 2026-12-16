"""Frequency-weighted exact retrieval and optional model fallback."""
import hashlib
import sqlite3
import sys
from collections import Counter
from contextlib import closing, nullcontext

from clash_predictor.data.encoding import unsupported_tokens, validate_partial
from clash_predictor.vocab import PINNED_VOCAB, resolve_model_vocabulary, strip_evo


def historical_scores(cards, tower):
    from clash_predictor.models.historical import historical_scores as score
    return score(cards, tower)


def _tokens(cards, mode):
    return {strip_evo(c) for c in cards} if mode == "ignore" else set(cards)


def predict(cards, tower, decks=(), model=None, top=8, *, vocabulary=PINNED_VOCAB,
            snapshot=None, retrieval_evo="default", notice=None):
    """Use matching deck frequencies, then the selected fallback on a miss."""
    validate_partial(cards, tower)
    seen = _tokens(cards, retrieval_evo)
    bases = {strip_evo(c) for c in seen}
    if top < 1:
        raise ValueError("Expected a positive result count")

    counts = Counter()
    matches = 0
    unsupported = unsupported_tokens(cards, tower, retrieval_evo, vocabulary)
    if not unsupported:
        for deck in decks:
            tokens = _tokens(deck["cards"], retrieval_evo)
            if seen <= tokens and tokens <= vocabulary.card_tokens:
                matches += 1
                counts.update(tokens - seen)
    if matches:
        scores = {card: count / matches for card, count in counts.items()}
        source = "retrieval"
    elif model == "historical":
        scores = historical_scores(list(cards), tower)
        source = "historical"
    elif model:
        from .inference import score_partial
        from clash_predictor.models import load_model

        net = load_model(model, snapshot=snapshot)
        row = score_partial(net, [{"cards": cards, "tower_troop": tower}], notice=notice)[0]
        scores = {c: float(row[net.vocabulary.indices[c]]) for c in net.vocabulary.playable}
        source = "model"
        if notice:
            if net.meta.get("task", "loo") == "loo" and len(cards) < 7:
                notice("LOO model with fewer than seven reveals. Treat scores as ranking weights only.")
            elif net.meta.get("task") == "multilabel":
                notice("Independent card inclusion scores. They need not sum to one.")
    else:
        if unsupported:
            raise ValueError(f"unsupported retrieval inputs: {', '.join(sorted(unsupported))}")
        return "no match", []
    ranked = [(c, p) for c, p in scores.items()
              if strip_evo(c) not in bases and p > 0]
    return source, sorted(ranked, key=lambda pair: (-pair[1], pair[0]))[:top]


def _matching_decks(rows, meta, vocabulary, seen, mode):
    """Count each matching observation ID once, without an unbounded Python set."""
    from clash_predictor.data.dataset import check_deck_rows, is_deck_record
    from clash_predictor.data.observations import canonical_source_line

    digest = hashlib.sha256()
    count = 0
    with closing(sqlite3.connect("")) as db:
        db.execute("CREATE TABLE matches (id TEXT PRIMARY KEY, build BLOB)")
        for row in rows:
            count += 1
            if "deck_rows_sha256" in meta:
                digest.update(canonical_source_line(row))
            if (not is_deck_record(row) or not seen <= _tokens(row["cards"], mode)
                    or unsupported_tokens(row["cards"], row["tower_troop"], mode, vocabulary)):
                continue
            identity = row.get("id")
            if isinstance(identity, str) and identity.strip():
                build = canonical_source_line([sorted(row["cards"]), row["tower_troop"]])
                if not db.execute("INSERT OR IGNORE INTO matches VALUES (?, ?)", (identity, build)).rowcount:
                    if db.execute("SELECT build FROM matches WHERE id=?", (identity,)).fetchone()[0] != build:
                        raise ValueError("conflicting compositions for the same matching observation ID")
                    continue
            yield row
    check_deck_rows(meta, count, digest.hexdigest())


def cmd_predict(args):
    from clash_predictor.data.dataset import check_deck_header, open_dataset

    reader = open_dataset(args.dataset) if args.dataset else nullcontext(({}, ()))
    with reader as (meta, rows):
        check_deck_header(meta)
        vocabulary = PINNED_VOCAB
        if "mapping" in meta or meta.get("vocab_hash"):
            vocabulary = resolve_model_vocabulary(meta)
        mode = meta.get("partition", {}).get("settings", {}).get("evo_mode", "default")
        decks = _matching_decks(rows, meta, vocabulary, _tokens(args.seen, mode), mode) if args.dataset else ()
        source, results = predict(args.seen, args.tower, decks, args.model, args.top,
                                  vocabulary=vocabulary, snapshot=args.vocab, retrieval_evo=mode,
                                  notice=lambda message: print(message, file=sys.stderr))
    print(source)
    for card, score in results:
        print(f"{score:7.2%}  {card}")

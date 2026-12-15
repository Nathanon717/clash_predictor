"""Frequency-weighted exact retrieval and optional model fallback."""
from collections import Counter
from contextlib import closing
from itertools import chain

from clash_predictor.vocab import PINNED_VOCAB, resolve_model_vocabulary, strip_evo


def historical_scores(cards, tower):
    from clash_predictor.models.historical import historical_scores as score
    return score(cards, tower)


def predict(cards, tower, decks=(), model=None, top=8, *, vocabulary=PINNED_VOCAB, snapshot=None):
    """Use matching deck frequencies, then the selected fallback on a miss."""
    seen = set(cards)
    bases = {strip_evo(c) for c in seen}
    if not 1 <= len(cards) <= 7 or len(bases) != len(cards):
        raise ValueError("Provide 1 to 7 distinct playing cards")
    if top < 1:
        raise ValueError("Expected a positive result count")

    counts = Counter()
    matches = 0
    unsupported = vocabulary.unsupported(cards, tower)
    if not unsupported:
        for deck in decks:
            if seen.issubset(deck["cards"]):
                matches += 1
                counts.update((set(deck["cards"]) & vocabulary.playable) - seen)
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
        row = score_partial(net, [{"cards": cards, "tower_troop": tower}])[0]
        scores = {c: float(row[net.vocabulary.indices[c]]) for c in net.vocabulary.playable}
        source = "model"
    else:
        if unsupported:
            raise ValueError(f"unsupported retrieval inputs: {', '.join(sorted(unsupported))}")
        return "no match", []
    ranked = [(c, p) for c, p in scores.items()
              if strip_evo(c) not in bases and p > 0]
    return source, sorted(ranked, key=lambda pair: (-pair[1], pair[0]))[:top]


def cmd_predict(args):
    from clash_predictor.data.dataset import is_valid_deck, iter_entries

    with closing(iter_entries(args.dataset) if args.dataset else (row for row in ())) as entries:
        first = next(entries, {})
        vocabulary = PINNED_VOCAB
        if first.get("_meta"):
            if "mapping" in first or first.get("vocab_hash"):
                vocabulary = resolve_model_vocabulary(first)
            rows = entries
        else:
            rows = chain((first,), entries)
        decks = (row for row in rows if is_valid_deck(row, vocabulary))
        source, results = predict(args.seen, args.tower, decks, args.model, args.top,
                                  vocabulary=vocabulary, snapshot=args.vocab)
    print(source)
    for card, score in results:
        print(f"{score:7.2%}  {card}")

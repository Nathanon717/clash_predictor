"""Frequency-weighted exact retrieval and optional model fallback."""
from collections import Counter

from clash_predictor.vocab import all_tower_troops, playable_tokens, strip_evo, token_to_idx


def historical_scores(cards, tower):
    from clash_predictor.models.historical import historical_scores as score
    return score(cards, tower)


def predict(cards, tower, decks=(), model=None, top=8):
    """Use matching deck frequencies, then the selected fallback on a miss."""
    seen = set(cards)
    bases = {strip_evo(c) for c in seen}
    if not 1 <= len(cards) <= 7 or len(bases) != len(cards) or not seen <= playable_tokens:
        raise ValueError("Provide 1 to 7 distinct playing cards from cards.json")
    if tower not in all_tower_troops or top < 1:
        raise ValueError("Expected a known tower troop and a positive result count")

    counts = Counter()
    matches = 0
    for deck in decks:
        if seen.issubset(deck["cards"]):
            matches += 1
            counts.update(set(deck["cards"]) - seen)
    if matches:
        scores = {card: count / matches for card, count in counts.items()}
        source = "retrieval"
    elif model == "historical":
        scores = historical_scores(cards, tower)
        source = "historical"
    elif model:
        from .inference import score_partial
        from clash_predictor.models import load_model

        net = load_model(model)
        mode = net.meta.get("evo_mode", "default")
        context = list(cards)
        if mode == "ignore":
            context = sorted(bases)
        elif mode == "both":
            context.extend(sorted(bases - seen))
        row = score_partial(net, [{"cards": context, "tower_troop": tower}])[0]
        scores = {c: float(row[token_to_idx[c]]) for c in playable_tokens}
        source = "model"
    else:
        return "no match", []
    ranked = [(c, p) for c, p in scores.items()
              if c in playable_tokens and strip_evo(c) not in bases and p > 0]
    return source, sorted(ranked, key=lambda pair: (-pair[1], pair[0]))[:top]


def cmd_predict(args):
    from clash_predictor.data.dataset import iter_decks

    decks = iter_decks(args.dataset) if args.dataset else ()
    try:
        source, results = predict(args.seen, args.tower, decks, args.model, args.top)
    except (ValueError, FileNotFoundError) as error:
        raise SystemExit(str(error)) from error
    print(source)
    for card, score in results:
        print(f"{score:7.2%}  {card}")

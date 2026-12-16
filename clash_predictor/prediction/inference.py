"""Score batches with the same input IDs and output roles used by fitting."""

import numpy as np

from clash_predictor.data.encoding import (
    PackedDecks, primary_indices, pad_contexts, sparse_contexts, validate_partial,
)
from clash_predictor.data.task import LabelSpace, model_mode


def score_partial(model, decks, evo_mode=None, *, notice=None):
    """Score one to seven distinct reveals per row. Reject unsupported inputs."""
    mode = model_mode(model.meta, evo_mode)
    contexts = []
    for deck in decks:
        if not isinstance(deck, dict):
            raise ValueError("expected a partial deck record")
        cards, tower = deck.get("cards"), deck.get("tower_troop")
        validate_partial(cards, tower)
        primary, tower_id = primary_indices(cards, tower, mode, model.vocabulary)
        contexts.append(primary + [tower_id])
    labels = LabelSpace(model.vocabulary, mode)
    x = labels.add_extras(pad_contexts(contexts, labels.size))
    if notice and "train_input_ids" in model.meta:
        unseen = set(np.unique(x)) - set(model.meta["train_input_ids"]) - {labels.size}
        if unseen:
            names = sorted(model.vocabulary.tokens[i] for i in unseen)
            notice(f"Inputs absent from training decks: {', '.join(names)}")
    return score_encoded_contexts(model, x)


def score_encoded_contexts(model, contexts):
    size = model.vocabulary.size
    x = pad_contexts(contexts, size)
    if model.kind == "sklearn":
        x = sparse_contexts(x, size)
    return model.score_contexts(x)


def score_loo(model, decks, evo_mode=None):
    mode = model_mode(model.meta, evo_mode)
    packed = PackedDecks(decks, mode, model.vocabulary, allow_empty=True)
    return score_packed(model, packed)


def score_packed(model, packed):
    """Only materialize the result arrays required by the legacy proba API."""
    n = 8 * len(packed.rows)
    scores = np.empty((n, packed.size), dtype=np.float32)
    targets = np.empty(n, dtype=np.int64)
    start = 0
    for x, y in packed.batches(4096):
        end = start + len(y)
        scores[start:end] = score_encoded_contexts(model, x)
        targets[start:end] = y
        start = end
    return scores, targets

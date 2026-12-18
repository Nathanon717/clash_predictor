"""Score batches with the same input IDs and output roles used by fitting."""

import numpy as np

from clash_predictor.data.encoding import (
    PackedDecks, game_mode_id, primary_indices, pad_contexts, unsupported_tokens, validate_partial,
)
from clash_predictor.data.task import LabelSpace, model_mode
from clash_predictor.vocab import Vocabulary


def retrieval_unknown(cards, tower, mode, vocabulary):
    unknown = unsupported_tokens(cards, tower, mode, vocabulary)
    # Pooled queries may omit the tower. Never ignore a supplied unknown name.
    unknown.discard(None)
    return unknown


def rank_scores(probs, k, vocabulary=None):
    """Match predict's descending score, alphabetical ties and positive scores only."""
    width = min(k, probs.shape[1])
    order = (np.argsort(vocabulary.tokens) if isinstance(vocabulary, Vocabulary)
             else np.arange(probs.shape[1]))
    scores = np.ascontiguousarray(probs[:, order])
    if width > 12:
        indices = np.argsort(-scores, axis=1, kind="stable")[:, :width]
        return np.where(np.take_along_axis(scores, indices, axis=1) > 0, order[indices], -1)
    rows = np.arange(len(scores))
    ranked = np.empty((len(scores), width), dtype=np.int64)
    for i in range(width):
        best = scores.argmax(axis=1)
        ranked[:, i] = np.where(scores[rows, best] > 0, order[best], -1)
        scores[rows, best] = 0
    return ranked


def encode_partial(model, decks, evo_mode=None):
    """Use the same primary, tower and extra features as training."""
    mode = model_mode(model.meta, evo_mode)
    contexts = []
    for deck in decks:
        if not isinstance(deck, dict):
            raise ValueError("expected a partial deck record")
        cards, tower = deck.get("cards"), deck.get("tower_troop")
        validate_partial(cards, tower)
        primary, tower_id = primary_indices(cards, tower, mode, model.vocabulary)
        contexts.append(primary + [tower_id])
    labels = getattr(model, "labels", None) or LabelSpace(model.vocabulary, mode)
    return labels.add_extras(pad_contexts(contexts, labels.size))


def unseen_notice(vocab, x, inputs):
    unseen = set(x.flat) - inputs - {vocab.size}
    if unseen:
        names = sorted(vocab.tokens[i] for i in unseen)
        return f"Inputs absent from training decks: {', '.join(names)}"


def score_partial(model, decks, evo_mode=None, *, notice=None):
    """Score one to seven distinct reveals per row. Reject unsupported inputs."""
    if model.meta.get("game_mode"):
        decks = list(decks)
    x = encode_partial(model, decks, evo_mode)
    if notice and "train_input_ids" in model.meta:
        message = unseen_notice(model.vocabulary, x, set(model.meta["train_input_ids"]))
        if message:
            notice(message)
    if model.meta.get("game_mode"):
        return model.score_contexts(x, game_modes=[game_mode_id(d.get("type")) for d in decks])
    return model.score_contexts(x)


def score_encoded_contexts(model, contexts):
    size = model.vocabulary.size
    x = pad_contexts(contexts, size)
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

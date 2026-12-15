import numpy as np

from clash_predictor.data.encoding import deck_indices


def score_partial(model, decks, evo_mode=None):
    """Score revealed cards and towers using the model's vocabulary."""
    evo_mode = model.meta.get("evo_mode", "default") if evo_mode is None else evo_mode
    contexts = []
    for d in decks:
        cards, tower, extras = deck_indices(d["cards"], d["tower_troop"], evo_mode, model.vocabulary)
        contexts.append(cards + [tower] + [extra for extra in extras if extra is not None])
    return score_encoded_contexts(model, contexts)


def score_encoded_contexts(model, contexts):
    if model.kind == "sklearn":
        from scipy.sparse import csr_matrix
        r, c = [], []
        for i, ctx in enumerate(contexts):
            for j in set(ctx):
                r.append(i)
                c.append(j)
        X = csr_matrix((np.ones(len(r), np.float32), (r, c)),
                       shape=(len(contexts), model.vocabulary.size), dtype=np.float32)
        return model.score_contexts(X)
    return model.score_contexts(contexts)

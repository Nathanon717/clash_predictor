import numpy as np

from clash_predictor.vocab import token_to_idx, vocab_size


def score_partial(model, decks):
    """Score partial decks: multi-hot the revealed cards + tower, one row each."""
    idxs_list = []
    for d in decks:
        ctx = [token_to_idx[c] for c in d["cards"]] + [token_to_idx[d["tower_troop"]]]
        idxs_list.append(ctx)

    if model.kind == "sklearn":
        from scipy.sparse import csr_matrix
        r, c = [], []
        for i, ctx in enumerate(idxs_list):
            for j in set(ctx):
                r.append(i)
                c.append(j)
        X = csr_matrix((np.ones(len(r), np.float32), (r, c)),
                       shape=(len(idxs_list), vocab_size), dtype=np.float32)
        return model.score_contexts(X)
    return model.score_contexts(idxs_list)

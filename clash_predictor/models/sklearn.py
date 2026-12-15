import json
import time
from pathlib import Path

import numpy as np

from clash_predictor.vocab import vocab_size, vocab_hash
from clash_predictor.data.encoding import encode_sparse


# ---------------------------------------------------------------------------
# sklearn backend
# ---------------------------------------------------------------------------

class SklearnModel:
    kind = "sklearn"

    def __init__(self, clf, meta):
        self.clf = clf
        self.meta = meta

    def proba(self, decks, evo_mode="default"):
        X, y = encode_sparse(decks, evo_mode)
        return self.score_contexts(X), y

    def score_contexts(self, X):
        if X.shape[1] != self.clf.n_features_in_:
            X = X[:, : self.clf.n_features_in_]
        p = self.clf.predict_proba(X)
        full = np.zeros((p.shape[0], vocab_size), dtype=np.float32)
        full[:, self.clf.classes_] = p
        return full

    def save(self, path):
        import joblib
        path = Path(path)
        joblib.dump(self.clf, path)
        path.with_suffix(".meta.json").write_text(json.dumps(self.meta, indent=2))
        return path

    @classmethod
    def load(cls, path):
        import joblib
        path = Path(path)
        clf = joblib.load(path)
        meta_p = path.with_suffix(".meta.json")
        meta = json.loads(meta_p.read_text()) if meta_p.exists() else {}
        return cls(clf, meta)


def train_sklearn(train_decks, *, hidden=(512, 128), evo_mode="default", alpha=1e-4,
                  lr=1e-3, batch=512, max_iter=120, patience=10, seed=42, dataset=None):
    from sklearn.neural_network import MLPClassifier

    X, y = encode_sparse(train_decks, evo_mode)
    if X.shape[0] == 0:
        raise ValueError("no usable samples (need 8-card decks with tower troops)")
    clf = MLPClassifier(
        hidden_layer_sizes=tuple(hidden), activation="relu", solver="adam",
        alpha=alpha, batch_size=batch, learning_rate_init=lr, max_iter=max_iter,
        early_stopping=True, n_iter_no_change=patience, random_state=seed, verbose=False,
    )
    t0 = time.time()
    clf.fit(X, y)
    meta = {
        "kind": "sklearn", "vocab_hash": vocab_hash, "dataset": dataset,
        "hidden": list(hidden), "evo_mode": evo_mode, "alpha": alpha, "lr": lr,
        "batch": batch, "seed": seed, "n_iter": int(clf.n_iter_),
        "n_train_decks": len(train_decks), "train_time_s": round(time.time() - t0, 1),
        "stop_reason": "converged" if clf.n_iter_ < max_iter else "max_iter",
    }
    return SklearnModel(clf, meta)

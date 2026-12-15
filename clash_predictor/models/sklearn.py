import json
import time
from pathlib import Path

import numpy as np

from clash_predictor.vocab import PINNED_VOCAB, resolve_model_vocabulary
from clash_predictor.data.encoding import encode_sparse


# ---------------------------------------------------------------------------
# sklearn backend
# ---------------------------------------------------------------------------

class SklearnModel:
    kind = "sklearn"

    def __init__(self, clf, meta):
        self.clf = clf
        self.meta = meta
        self.vocabulary = resolve_model_vocabulary(meta)
        if (clf.n_features_in_ != self.vocabulary.size
                or not np.issubdtype(clf.classes_.dtype, np.integer)
                or np.any((clf.classes_ < 0) | (clf.classes_ >= self.vocabulary.size))):
            raise ValueError("classifier features or labels do not match its saved vocabulary")

    def proba(self, decks, evo_mode=None):
        evo_mode = self.meta.get("evo_mode", "default") if evo_mode is None else evo_mode
        X, y = encode_sparse(decks, evo_mode, self.vocabulary)
        return self.score_contexts(X), y

    def score_contexts(self, X):
        if X.shape[1] != self.vocabulary.size:
            raise ValueError("input features do not match the model vocabulary")
        if not X.shape[0]:
            return np.empty((0, self.vocabulary.size), dtype=np.float32)
        p = self.clf.predict_proba(X)
        full = np.zeros((p.shape[0], self.vocabulary.size), dtype=np.float32)
        full[:, self.clf.classes_] = p
        return full

    def save(self, path):
        import joblib
        path = Path(path)
        joblib.dump({"classifier": self.clf, "meta": self.meta}, path)
        path.with_suffix(".meta.json").write_text(json.dumps(self.meta, indent=2))
        return path

    @classmethod
    def load(cls, path, *, snapshot=None):
        import joblib
        path = Path(path)
        saved = joblib.load(path)
        if isinstance(saved, dict):
            clf, meta = saved["classifier"], saved["meta"]
        else:
            clf = saved
            meta_p = path.with_suffix(".meta.json")
            meta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.exists() else {}
        vocab = resolve_model_vocabulary(meta, snapshot)
        return cls(clf, {**meta, **vocab.metadata()})


def train_sklearn(train_decks, *, hidden=(512, 128), evo_mode="default", alpha=1e-4,
                  lr=1e-3, batch=512, max_iter=120, patience=10, seed=42, dataset=None,
                  vocabulary=PINNED_VOCAB):
    from sklearn.neural_network import MLPClassifier

    X, y = encode_sparse(train_decks, evo_mode, vocabulary)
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
        "kind": "sklearn", **vocabulary.metadata(), "dataset": dataset,
        "hidden": list(hidden), "evo_mode": evo_mode, "alpha": alpha, "lr": lr,
        "batch": batch, "seed": seed, "n_iter": int(clf.n_iter_),
        "n_train_decks": len(train_decks), "n_train_scored_decks": len(y) // 8,
        "train_time_s": round(time.time() - t0, 1),
        "stop_reason": "converged" if clf.n_iter_ < max_iter else "max_iter",
    }
    return SklearnModel(clf, meta)

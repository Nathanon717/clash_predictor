from copy import deepcopy
import json
import time
from pathlib import Path

import numpy as np

from clash_predictor.vocab import PINNED_VOCAB, resolve_model_vocabulary
from clash_predictor.data.encoding import training_inputs
from clash_predictor.data.task import LabelSpace, model_mode, task_settings
from clash_predictor.prediction.inference import score_loo


# ---------------------------------------------------------------------------
# sklearn backend
# ---------------------------------------------------------------------------

class SklearnModel:
    kind = "sklearn"

    def __init__(self, clf, meta):
        self.clf = clf
        self.meta = meta
        self.vocabulary = resolve_model_vocabulary(meta)
        if meta.get("task", "loo") != "loo":
            raise ValueError("sklearn supports only the loo task")
        self.labels = LabelSpace(self.vocabulary, model_mode(meta))
        if (clf.n_features_in_ != self.vocabulary.size
                or not np.issubdtype(clf.classes_.dtype, np.integer)
                or np.any((clf.classes_ < 0) | (clf.classes_ >= self.vocabulary.size))):
            raise ValueError("classifier features or labels do not match its saved vocabulary")

    def proba(self, decks, evo_mode=None):
        return score_loo(self, decks, evo_mode)

    def score_contexts(self, X):
        if X.shape[1] != self.vocabulary.size:
            raise ValueError("input features do not match the model vocabulary")
        if not X.shape[0]:
            return np.empty((0, self.vocabulary.size), dtype=np.float32)
        p = self.clf.predict_proba(X)
        full = np.zeros((p.shape[0], self.vocabulary.size), dtype=np.float32)
        full[:, self.clf.classes_] = p
        full[~self.labels.sparse_candidates(X)] = 0
        total = full.sum(axis=1, keepdims=True)
        return np.divide(full, total, out=full, where=total > 0)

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
                  vocabulary=PINNED_VOCAB, validation_decks=None, val_frac=0.1):
    from sklearn.neural_network import MLPClassifier

    if batch < 1 or max_iter < 1:
        raise ValueError("batch and max_iter must be positive")
    train, val, counts = training_inputs(train_decks, validation_decks, evo_mode, vocabulary,
                                         val_frac, seed)
    classes = np.asarray(counts["train_target_ids"], dtype=np.int64)
    clf = MLPClassifier(
        hidden_layer_sizes=tuple(hidden), activation="relu", solver="adam",
        alpha=alpha, batch_size=batch, learning_rate_init=lr,
        early_stopping=False, shuffle=False, random_state=seed, verbose=False,
    )
    # sklearn's internal early stopping would split sibling examples across folds.
    t0 = time.time()
    rng = np.random.default_rng(seed)
    best, high, stale = None, -1, 0
    scorer = None
    reason = "max_iter"
    for epoch in range(1, max_iter + 1):
        for x, y in train.sparse_batches(batch, rng):
            clf.batch_size = len(y)
            clf.partial_fit(x, y, classes=classes)
        if scorer is None:
            scorer = SklearnModel(clf, {**vocabulary.metadata(), "evo_mode": evo_mode})
        correct = sum(int((scorer.score_contexts(x).argmax(1) == y).sum())
                      for x, y in val.sparse_batches(8192))
        if correct > high:
            best, high, stale = deepcopy(clf), correct, 0
        else:
            stale += 1
            if stale >= patience:
                reason = "early_stopping"
                break
    meta = {
        "kind": "sklearn", **task_settings("loo"), **vocabulary.metadata(), "dataset": dataset,
        "hidden": list(hidden), "evo_mode": evo_mode, "alpha": alpha, "lr": lr,
        "batch": batch, "seed": seed, "n_iter": epoch, **counts,
        "train_time_s": round(time.time() - t0, 1), "stop_reason": reason,
    }
    return SklearnModel(best, meta)

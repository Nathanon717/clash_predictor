"""Retrieval-first deck completion. Load each selected checkpoint on first use."""

from collections import defaultdict
from dataclasses import dataclass
from os import PathLike

import numpy as np

from clash_predictor.data.encoding import validate_partial
from clash_predictor.data.task import model_mode

from .inference import encode_partial, rank_scores, retrieval_unknown, unseen_notice


@dataclass(frozen=True)
class Prediction:
    source: str
    scores: tuple[tuple[str, float], ...]
    score_kind: str
    hidden: int
    matches: int | None
    candidates: int
    evo_mode: str | None
    vocab_hash: str | None
    notices: tuple[str, ...] = ()
    task: str | None = None
    tower_policy: str | None = None


def _interpret(model, hidden, notices):
    if model.task == "loo":
        if hidden == 1:
            return "last_card"
        notices.append("LOO model with fewer than seven reveals. Treat scores as ranking weights only.")
        return "ranking"
    weights = model.meta.get("hidden_weights")
    if weights is not None and weights[hidden - 1] == 0:
        notices.append(f"Training excluded {hidden} hidden cards. Treat scores as ranking weights only.")
        return "ranking"
    notices.append("Independent card inclusion scores. They need not sum to one.")
    return "inclusion"


class Predictor:
    """Reuse an optional RetrievalIndex and path or loaded model across calls."""

    def __init__(self, index=None, model=None, *, last_card_model=None, snapshot=None,
                 exact_tower=False):
        self.index = index
        self.model = model
        self.last_card_model = last_card_model
        self.snapshot = snapshot
        self.exact_tower = exact_tower
        self._loaded = {}
        self._policy = ("exact" if exact_tower else "pooled") if index is not None else None

    def _resolve(self, spec, reveals):
        if spec == "historical":
            from clash_predictor.models.historical import historical_model
            key = ("historical", reveals == 7)
            if key not in self._loaded:
                self._loaded[key] = historical_model(reveals)
            return self._loaded[key]
        if isinstance(spec, (str, PathLike)):
            if spec not in self._loaded:
                from clash_predictor.models import load_model
                self._loaded[spec] = load_model(spec, snapshot=self.snapshot)
            return self._loaded[spec]
        from clash_predictor.models import DeckModel
        if not isinstance(spec, DeckModel):
            raise ValueError("expected a loaded deck model, checkpoint path, historical or none")
        return spec

    def predict(self, cards, tower=None, *, top=8):
        return self.predict_many([{"cards": cards, "tower_troop": tower}], top=top)[0]

    def predict_many(self, decks, *, top=8):
        """Return results in input order. Batch only misses sharing a network."""
        if type(top) is not int or top < 1:
            raise ValueError("Expected a positive result count")
        results = []
        groups = defaultdict(list)
        for deck in decks:
            if not isinstance(deck, dict):
                raise ValueError("expected a partial deck record")
            cards, tower = deck.get("cards"), deck.get("tower_troop")
            validate_partial(cards, tower, allow_missing_tower=self._policy == "pooled")
            hidden = 8 - len(cards)
            matches = None
            notices = []
            unknown = None
            if self.index is not None:
                mode, vocab = self.index.mode, self.index.vocabulary
                unknown = retrieval_unknown(cards, tower, mode, vocab)
                if unknown:
                    notices.append(f"retrieval unsupported: {', '.join(sorted(unknown))}")
                else:
                    matches, scores = self.index.query(cards, tower, exact_tower=self.exact_tower)
                    if matches:
                        if matches == 1:
                            notices.append("Only one matching observation. Its frequencies do not establish certainty.")
                        ranked = tuple(sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))[:top])
                        results.append(Prediction("retrieval", ranked, "frequency", hidden,
                                                  matches, len(scores), mode, vocab.hash,
                                                  tuple(notices), tower_policy=self._policy))
                        continue

            spec = self.last_card_model if hidden == 1 and self.last_card_model is not None else self.model
            if spec is None or spec == "none" or tower is None:
                if unknown:
                    raise ValueError(f"unsupported retrieval inputs: {', '.join(sorted(unknown))}")
                if tower is None and spec is not None and spec != "none":
                    notices.append("Neural fallback requires a tower troop.")
                results.append(Prediction("no match", (), "none", hidden, matches, 0, None, None,
                                          tuple(notices), tower_policy=self._policy))
                continue
            net = self._resolve(spec, len(cards))
            source = "historical" if spec == "historical" else "model"
            # Canonicalize only at the named API boundary. Encoded evaluation
            # and legacy tensor APIs retain the caller's column order.
            record = {"cards": sorted(cards), "tower_troop": tower}
            groups[net].append((len(results), record, matches, notices, source))
            results.append(None)

        for net, group in groups.items():
            for start in range(0, len(group), 4096):
                self._score(net, group[start:start + 4096], results, top)
        return results

    def _score(self, net, group, results, top):
        vocab = net.vocabulary
        mode = model_mode(net.meta)
        inputs = set(net.meta["train_input_ids"]) if "train_input_ids" in net.meta else None
        x = encode_partial(net, [entry[1] for entry in group])
        rows = net.score_contexts(x)
        ranked = rank_scores(rows, top, vocab)
        counts = np.count_nonzero(rows, axis=1)
        for i, (position, deck, matches, notices, source) in enumerate(group):
            hidden = 8 - len(deck["cards"])
            if self.index is not None and (self.index.mode == "ignore") != (mode == "ignore"):
                notices.append(f"Fallback changes evolution mode from {self.index.mode} to {mode}.")
            message = unseen_notice(vocab, x[i], inputs) if inputs is not None else None
            if message:
                notices.append(message + ". Treat scores as ranking weights only.")
                kind = "ranking"
            else:
                kind = _interpret(net, hidden, notices)
            if not counts[i]:
                notices.append("No positive model scores. No candidates returned.")
                kind = "none"
            scores = tuple((vocab.tokens[j], float(rows[i, j])) for j in ranked[i] if j >= 0)
            results[position] = Prediction(source, scores, kind, hidden, matches, int(counts[i]),
                                           mode, vocab.hash, tuple(notices), net.task, self._policy)

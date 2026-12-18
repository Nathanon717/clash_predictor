"""Common prediction contract for both learned deck completion models."""

import numpy as np
import torch

from clash_predictor.data.encoding import pad_contexts
from clash_predictor.data.task import LabelSpace, model_mode, task_settings
from clash_predictor.prediction.inference import score_loo, score_partial
from clash_predictor.vocab import resolve_model_vocabulary

MODEL_VERSION = 2


def positive_int(name, value):
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def check_dropout(value):
    if type(value) not in (int, float) or not 0 <= value < 1:
        raise ValueError("dropout must be in [0, 1)")


def _check_ids(ids, size, name):
    ids = np.asarray(ids)
    if (ids.ndim != 1 or not np.issubdtype(ids.dtype, np.integer)
            or np.any((ids < 0) | (ids >= size)) or len(np.unique(ids)) != len(ids)):
        raise ValueError(f"invalid training {name} IDs for checkpoint vocabulary")
    return ids


def _target_support(labels, ids):
    # Old models did not record target coverage. Preserve their legal output space.
    if ids is None:
        return labels.eligible
    ids = _check_ids(ids, labels.size, "target")
    if not labels.eligible[ids].all() or np.unique(labels.base[ids]).size < 8:
        raise ValueError("invalid training target IDs for checkpoint vocabulary")
    support = np.zeros(labels.size, dtype=bool)
    support[ids] = True
    return support


def token_layout(meta):
    if meta.get("model_version", 1) == 1:
        return None
    vocab = resolve_model_vocabulary(meta)
    labels = LabelSpace(vocab, model_mode(meta))
    outputs = np.flatnonzero(labels.eligible).tolist()
    inputs = sorted(outputs + [vocab.indices[t] for t in vocab.towers])
    return inputs, outputs


class DeckModel:
    """An evaluation-mode network and the token and label contract it learned."""

    def __init__(self, net, meta):
        self.vocabulary = resolve_model_vocabulary(meta)
        self.meta = meta
        self.labels = LabelSpace(self.vocabulary, model_mode(meta))
        self.support = _target_support(self.labels, meta.get("train_target_ids"))
        if "train_input_ids" in meta:
            inputs = _check_ids(meta["train_input_ids"], self.labels.size, "input")
            if "train_target_ids" in meta:
                required = set(meta["train_target_ids"])
                if self.labels.extra is not None:
                    required.update(self.labels.base[list(required)].tolist())
                towers = {self.vocabulary.indices[t] for t in self.vocabulary.towers}
                if set(inputs) - towers != required or not towers.intersection(inputs):
                    raise ValueError("training input IDs disagree with targets or lack a tower")
        self.task = task_settings(meta.get("task", "loo"), meta.get("mask_seed"),
                                  meta.get("hidden_weights"))["task"]
        self.net = net.eval()
        self._device = None

    def proba(self, decks, evo_mode=None):
        """Exhaustive last-card scores and labels for complete decks."""
        return score_loo(self, decks, evo_mode)

    def score_partial(self, decks, evo_mode=None, *, notice=None):
        """Score records containing one to seven reveals and a tower."""
        return score_partial(self, decks, evo_mode, notice=notice)

    def score_contexts(self, seqs, *, game_modes=None):
        """Score encoded contexts. Mode-aware MLPs require 0 (ladder) or 1 (ranked) per row."""
        batch = 4096
        size = self.vocabulary.size
        if (game_modes is None) != (self.meta.get("game_mode") is None):
            raise ValueError("game mode inputs must match the model configuration")
        if game_modes is not None:
            game_modes = np.asarray(game_modes)
            if game_modes.shape != (len(seqs),) or not np.isin(game_modes, [0, 1]).all():
                raise ValueError("expected one game mode per context, 0 for ladder or 1 for ranked")
        if not len(seqs):
            return np.empty((0, size), dtype=np.float32)
        dev = next(self.net.parameters()).device
        if dev != self._device:
            self._candidates = self.labels.torch_candidates(dev)
            self._support = torch.as_tensor(self.support, device=dev)
            self._device = dev
        if self.net.training:
            self.net.eval()
        with torch.inference_mode():
            if len(seqs) <= batch:
                return self._score_batch(seqs, game_modes)
            scores = np.empty((len(seqs), size), dtype=np.float32)
            for i in range(0, len(seqs), batch):
                modes = None if game_modes is None else game_modes[i:i + batch]
                scores[i:i + batch] = self._score_batch(seqs[i:i + batch], modes)
            return scores

    def _score_batch(self, seqs, modes):
        size = self.vocabulary.size
        array = pad_contexts(seqs, size)
        if not array.size or array.min() < 0 or array.max() > size:
            raise ValueError("invalid encoded context IDs")
        x = torch.from_numpy(np.ascontiguousarray(array)).to(self._device)
        allowed = self._candidates(x) & self._support
        out = self.net(x) if modes is None else self.net(x, torch.as_tensor(modes, dtype=torch.long, device=self._device))
        logits = out.float().masked_fill_(~allowed, -torch.inf)
        p = logits.sigmoid() if self.task == "multilabel" else logits.softmax(1)
        result = p.cpu().numpy()
        if not np.isfinite(result).all():
            raise ValueError("nonfinite model scores or no legal candidates")
        return result

    def save(self, path):
        from .checkpoint import save_checkpoint
        return save_checkpoint(self, path)

    @classmethod
    def load(cls, path, device=None, *, snapshot=None):
        from .checkpoint import load_checkpoint
        return load_checkpoint(path, device=device, snapshot=snapshot)

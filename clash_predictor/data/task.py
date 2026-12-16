"""Prediction contract shared by fitting, checkpoint scoring and evaluation."""

import numpy as np

from clash_predictor.vocab import strip_evo

TASK_VERSION = 2
TASKS = ("loo", "multilabel")
EVO_MODES = ("default", "ignore", "both")
EVAL_SEED = 0


def check_mode(mode):
    if mode not in EVO_MODES:
        raise ValueError(f"unknown evolution mode: {mode}")
    return mode


def model_mode(meta, override=None):
    if meta.get("task_version", 1) not in (1, TASK_VERSION):
        raise ValueError("unsupported checkpoint task version")
    if "task_version" in meta and meta.get("task") not in TASKS:
        raise ValueError("missing or unsupported checkpoint task")
    mode = check_mode(meta.get("evo_mode", "default"))
    if override is not None and override != mode:
        raise ValueError(f"requested evolution mode {override} differs from checkpoint mode {mode}")
    return mode


def task_settings(task, mask_seed=None, hidden_weights=None):
    if task not in TASKS:
        raise ValueError(f"unknown prediction task: {task}")
    settings = {"task": task, "task_version": TASK_VERSION}
    if task == "loo":
        if hidden_weights is not None or mask_seed is not None:
            raise ValueError("mask seed and hidden weights require --task multilabel")
        return settings
    if mask_seed is None:
        mask_seed = 0
    if type(mask_seed) is not int or mask_seed < 0:
        raise ValueError("mask seed must be a nonnegative integer")
    weights = np.asarray([1.] * 7 if hidden_weights is None else hidden_weights, dtype=float)
    if (weights.shape != (7,) or not np.isfinite(weights).all() or (weights < 0).any()
            or weights.max() <= 0):
        raise ValueError("expected seven finite nonnegative hidden weights with positive sum")
    return dict(settings, mask_seed=mask_seed, hidden_weights=weights.tolist())


class LabelSpace:
    """Map all variants to their base for exclusion, keeping target IDs intact."""

    def __init__(self, vocabulary, mode):
        check_mode(mode)
        self.size = vocabulary.size
        # Towers and padding share a sentinel that cannot exclude a playing card.
        self.base = np.full(self.size + 1, self.size, dtype=np.int64)
        self.eligible = np.zeros(self.size, dtype=bool)
        self.order = np.zeros(self.size, dtype=np.int64)
        rank = {token: i for i, token in enumerate(sorted(vocabulary.playable))}
        for token in vocabulary.playable:
            i = vocabulary.indices[token]
            base = strip_evo(token)
            self.base[i] = vocabulary.indices[base]
            self.eligible[i] = token in vocabulary.card_tokens and (mode != "ignore" or token == base)
            self.order[i] = rank[base]
        self.extra = None
        if mode == "both":
            self.extra = np.where(self.base == np.arange(self.size + 1), self.size, self.base)

    def add_extras(self, x):
        if self.extra is None or not len(x):
            return x
        extra = self.extra[x]
        mask = extra != self.size
        width = mask.sum(axis=1).max()
        if not width:
            return x
        packed = np.full((len(x), width), self.size, dtype=np.int64)
        i, j = np.nonzero(mask)
        packed[i, mask.cumsum(axis=1)[i, j] - 1] = extra[i, j]
        return np.column_stack((x, packed))

    def sparse_candidates(self, x):
        seen = np.zeros((x.shape[0], self.size + 1), dtype=bool)
        rows, cols = x.nonzero()
        seen[rows, self.base[cols]] = True
        return self.eligible & ~seen[:, self.base[:-1]]

    def torch_candidates(self, device):
        """Keep lookup tables on the network device across batches."""
        import torch
        base = torch.as_tensor(self.base, device=device)
        eligible = torch.as_tensor(self.eligible, device=device)

        def candidates(x):
            seen = torch.zeros((len(x), self.size + 1), dtype=torch.bool, device=device)
            seen.scatter_(1, base[x], True)
            return eligible & ~seen[:, base[:-1]]

        return candidates

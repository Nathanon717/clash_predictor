"""Shared masks, rankings and streaming metrics for deck completion."""

from itertools import combinations, islice

import numpy as np

from clash_predictor.data.encoding import PackedDecks
from clash_predictor.data.splitting import DeckView
from clash_predictor.data.task import EVAL_DRAWS as DRAWS, EVAL_SEED, model_mode
from clash_predictor.prediction.inference import rank_scores as _rank, score_encoded_contexts
from clash_predictor.vocab import Vocabulary

EVALUATION_VERSION = 1
REVEALS = range(1, 8)


def basic_metrics(model, test_decks, evo_mode=None):
    report = full_report(model, test_decks, evo_mode, robustness=False)
    return {k: report[k] for k in ("top1", "top3", "top5", "n_samples")}


def calibration_error(model, test_decks, evo_mode=None, bins=10):
    return full_report(model, test_decks, evo_mode, robustness=False, bins=bins)["ece"]


def _batches(rows, size=512):
    if isinstance(rows, DeckView):
        for start in range(0, len(rows), size):
            yield DeckView(rows.corpus, rows.indices[start:start + size])
    else:
        rows = iter(rows)
        while batch := list(islice(rows, size)):
            yield batch


class Masks:
    """One stream per reveal count. Keep siblings contiguous for paired scoring."""

    def __init__(self, reveals=REVEALS, draws=DRAWS, seed=EVAL_SEED, *, exhaustive=False):
        reveals = tuple(reveals)
        if not reveals or any(type(r) is not int or r not in REVEALS for r in reveals):
            raise ValueError("expected reveal counts from 1 to 7")
        if type(draws) is not int or draws < 1:
            raise ValueError("n_contexts must be positive")
        self.rngs = {r: np.random.default_rng([seed, r]) for r in reveals}
        self.draws = draws
        self.exhaustive = exhaustive

    def contexts(self, packed):
        for r, rng in self.rngs.items():
            if r == 7:
                # The last-card case is always exact, in original LOO order.
                if len(packed.rows):
                    x, y = next(packed.batches(8 * len(packed.rows)))
                    yield r, x, y[:, None]
                continue
            if self.exhaustive:
                if not len(packed.rows):
                    continue
                choices = np.array(list(combinations(range(8), r)))
                # Unique ranks keep token order reproducible across sort implementations.
                ranks = np.tile(np.arange(8, 16, dtype=np.int8), (len(choices), 1))
                np.put_along_axis(ranks, choices, np.arange(r), axis=1)
                draws = np.tile(ranks, (len(packed.rows), 1))
            else:
                for x, y in packed.sampled_batches(max(1, packed.n_input), rng, r, self.draws):
                    yield r, x, y
                continue
            rows = np.repeat(packed.rows, len(draws) // len(packed.rows), axis=0)
            yield r, *packed.masked(rows, draws, 8 - r)


class RevealMetrics:
    """Accumulate one reveal count globally. Never average bin errors across batches."""

    def __init__(self, reveals, bins=10):
        if type(bins) is not int or bins < 1:
            raise ValueError("bins must be positive")
        self.h = 8 - reveals
        self.support = {}
        self.reachable = 0
        self.n = self.matched = self.answered = 0
        self.hits = dict.fromkeys((1, 3, 5), 0)
        self.any_hit = self.hits.copy()
        self.edges = np.linspace(0, 1, bins + 1)
        self.counts = np.zeros(bins, dtype=np.int64)
        self.confidence = np.zeros(bins)
        self.success = np.zeros(bins)
        self.squared_error = self.inclusion_error = self.predicted_count = 0.

    def add(self, probs, targets, vocabulary, *, calibrate, support=None):
        """Return recall@H per context for paired comparisons and population slices."""
        if (probs.ndim != 2 or not probs.size or targets.shape != (len(probs), self.h)
                or (isinstance(vocabulary, Vocabulary) and probs.shape[1] != vocabulary.size)
                or not np.issubdtype(targets.dtype, np.integer)
                or targets.min() < 0 or targets.max() >= probs.shape[1]
                or not np.isfinite(probs).all() or probs.min() < 0 or probs.max() > 1):
            raise ValueError("expected finite scores in [0, 1] aligned with contexts and vocabulary")
        ranked = _rank(probs, max(self.h, 5), vocabulary)
        correct = (ranked[:, :, None] == targets[:, None, :]).any(axis=2)
        matched = correct[:, :self.h].sum(axis=1)
        self.matched += int(matched.sum())
        self.n += len(probs)
        for k in self.hits:
            self.hits[k] += int(correct[:, :k].sum())
            self.any_hit[k] += int(correct[:, :k].any(axis=1).sum())
        answered = ranked[:, 0] >= 0
        self.answered += int(answered.sum())
        if support is not None:
            if support.shape != answered.shape or np.any((support > 0) != answered):
                raise ValueError("retrieval support disagrees with answers")
            self.reachable += int(np.count_nonzero(np.take_along_axis(probs, targets, axis=1)))
            buckets = np.searchsorted([1, 2, 10, 100], support, side="right")
            confidence = probs.max(axis=1)
            for i, label in enumerate(("miss", "1", "2-9", "10-99", "100+")):
                mask = buckets == i
                totals = self.support.setdefault(label, np.zeros(4))
                totals += (mask.sum(), matched[mask].sum(), correct[mask, 0].sum(),
                           confidence[mask].sum())
        if calibrate:
            # Abstentions have no stated confidence. Ranking still counts them as misses.
            p = probs.max(axis=1)[answered].astype(float)
            y = correct[answered, 0]
            idx = np.searchsorted(self.edges[1:-1], p, side="right")
            self.counts += np.bincount(idx, minlength=len(self.counts))
            self.confidence += np.bincount(idx, weights=p, minlength=len(self.counts))
            self.success += np.bincount(idx, weights=y, minlength=len(self.counts))
            self.squared_error += float(np.square(y - p).sum())
            # Subtract at positive IDs instead of materializing dense targets.
            errors = probs.astype(float)
            self.predicted_count += float(errors.sum())
            errors[np.arange(len(probs))[:, None], targets] -= 1
            self.inclusion_error += float(np.einsum("ij,ij->i", errors, errors)[answered].sum())
        return matched / self.h

    def report(self, *, reliability=False):
        n = self.n
        m = {"contexts": n, "hidden": self.h, "answered": self.answered,
             "coverage": self.answered / n if n else None,
             "recall_at_hidden": self.matched / (n * self.h) if n else None}
        for k in self.hits:
            m[f"top{k}"] = self.any_hit[k] / n if n else None
            m[f"recall{k}"] = self.hits[k] / (n * self.h) if n else None
            m[f"precision{k}"] = self.hits[k] / (n * k) if n else None
        count = int(self.counts.sum())
        m.update(calibration_contexts=count,
                 ece=float(abs(self.success - self.confidence).sum() / count) if count else None,
                 brier=self.squared_error / count if count else None,
                 inclusion_brier=self.inclusion_error / count if count else None,
                 predicted_count=self.predicted_count / count if count else None)
        if self.support:
            m["candidate_recall"] = self.reachable / (n * self.h)
            m["by_support"] = {
                label: dict(contexts=int(total), recall_at_hidden=float(hits / (total * self.h)),
                            top1=float(success / total),
                            confidence=float(score / total) if label != "miss" else None)
                for label, (total, hits, success, score) in self.support.items() if total
            }
        if reliability and count:
            m["reliability"] = [
                dict(bin=i, count=int(c), accuracy=float(self.success[i] / c),
                     confidence=float(self.confidence[i] / c))
                for i, c in enumerate(self.counts) if c
            ]
        return m


def robustness_curve(model, test_decks, ks=(2, 4, 6), n_contexts=DRAWS, seed=EVAL_SEED, evo_mode=None):
    """Expected top-five hit on a uniform hidden target, averaging all hidden labels."""
    mode = model_mode(model.meta, evo_mode)
    masks = Masks(ks, n_contexts, seed)
    metrics = {k: RevealMetrics(k) for k in masks.rngs}
    for batch in _batches(test_decks):
        packed = PackedDecks(batch, mode, model.vocabulary, allow_empty=True)
        for k, x, y in masks.contexts(packed):
            metrics[k].add(score_encoded_contexts(model, x), y, model.vocabulary, calibrate=False)
    return {f"robust@k{k}": metric.report()["recall5"] for k, metric in metrics.items()}


def full_report(model, test_decks, evo_mode=None, robustness=True, *, bins=10):
    """Compute global bins and coverage over one bounded pass through the holdout."""
    mode = model_mode(model.meta, evo_mode)
    vocab = getattr(model, "vocabulary", None)
    masks = Masks(REVEALS if robustness else (7,))
    metrics = {r: RevealMetrics(r, bins) for r in masks.rngs}
    total = invalid = unseen = unseen_inputs = 0
    names = set()
    seen_ids = model.meta.get("train_target_ids")
    input_ids = model.meta.get("train_input_ids")
    for batch in _batches(test_decks):
        total += len(batch)
        if isinstance(vocab, Vocabulary) and hasattr(model, "score_contexts"):
            packed = PackedDecks(batch, mode, vocab, allow_empty=True)
            if input_ids is not None:
                # A lone unseen card is a feature in seven of the eight LOO rows.
                missing = ~np.isin(packed.rows, input_ids)
                unseen_inputs += int((8 * missing.any(axis=1)
                                      - ((missing.sum(axis=1) == 1) & ~missing[:, 8])).sum())
            invalid += packed.invalid
            names.update(packed.unsupported)
            if seen_ids is not None:
                unseen += int((~np.isin(packed.rows[:, :8], seen_ids)).sum())
            for r, x, y in masks.contexts(packed):
                metrics[r].add(score_encoded_contexts(model, x), y, vocab,
                               calibrate=r == 7 or model.meta.get("task") == "multilabel")
        else:
            if robustness:
                raise ValueError("partial evaluation requires a vocabulary and context scorer")
            probs, y = model.proba(batch, mode)
            if len(y):
                metrics[7].add(probs, y[:, None], vocab, calibrate=True)
                if seen_ids is not None:
                    unseen += int((~np.isin(y, seen_ids)).sum())

    curve = {str(r): metric.report() for r, metric in metrics.items()}
    last = curve["7"]
    n = last["contexts"]
    m = {key: last[key] for key in ("top1", "top3", "top5", "ece", "brier")}
    m.update(evaluation_version=EVALUATION_VERSION, by_reveal=curve, n_samples=n,
             n_input_decks=total, n_scored_decks=n // 8, n_skipped_decks=total - n // 8,
             n_invalid_decks=invalid, n_unsupported_decks=total - n // 8 - invalid,
             n_unseen_input_samples=unseen_inputs if input_ids is not None else None,
             unsupported_tokens=sorted(names), n_unseen_targets=unseen if seen_ids is not None else None)
    if robustness:
        for r in REVEALS:
            row = curve[str(r)]
            m[f"robust@k{r}"] = row["recall5"]
            m[f"precision1_h{8-r}"] = row["precision1"]
            m[f"recall_h{8-r}"] = row["recall_at_hidden"]
        m["mean_recall"] = sum(m[f"recall_h{h}"] for h in REVEALS) / 7 if n else None
        m["n_contexts_per_reveal"] = curve["1"]["contexts"]
        m["eval_mask_seed"] = EVAL_SEED
    return m

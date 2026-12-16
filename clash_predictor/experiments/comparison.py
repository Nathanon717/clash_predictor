"""Paired uncertainty for the primary endpoint, with distinct sampling units."""

import numpy as np
from scipy.stats import t


def _interval(delta, se, units):
    if units < 2 or se <= np.finfo(float).eps:
        return {"ci95": None, "p_two_sided": None}
    half = float(t.ppf(.975, units - 1) * se)
    return {"ci95": [delta - half, delta + half],
            "p_two_sided": float(2 * t.sf(abs(delta) / se, units - 1))}


def comparison_seeds(candidate, reference):
    if {None} not in (candidate, reference) and candidate != reference:
        raise ValueError("paired model comparisons require identical training seeds")
    return sorted(reference if candidate == {None} else candidate)


def paired(candidate, reference, clusters):
    """Inputs map initialization seed (None for fixed methods) to deck means."""
    seeds = comparison_seeds(set(candidate), set(reference))
    per_seed = []
    differences = np.zeros_like(next(iter(candidate.values())), dtype=float)
    for seed in seeds:
        diff = candidate.get(seed, candidate.get(None)) - reference.get(seed, reference.get(None))
        differences += diff
        per_seed.append(float(diff.mean()))
    differences /= len(seeds)
    delta = float(differences.mean())

    # Sandwich SE of an observation-weighted mean, clustered by owner. Center
    # before summing so owners with different numbers of battles retain weight.
    _, inverse = np.unique(clusters, return_inverse=True)
    sums = np.bincount(inverse, weights=differences - delta)
    g = len(sums)
    se = float(np.sqrt(g / (g - 1) * (sums @ sums)) / len(differences)) if g > 1 else None
    sd = float(np.std(per_seed, ddof=1)) if len(seeds) > 1 else None
    return {
        "delta": delta,
        "held_out": {"clusters": g, "se": se, **_interval(delta, se, g)},
        "training": {"seeds": seeds, "deltas": per_seed, "sd": sd,
                     **_interval(delta, sd / np.sqrt(len(seeds)) if sd is not None else None,
                                 len(seeds))},
    }


def summarize(runs):
    values = [float(deck_means.mean()) for deck_means in runs.values()]
    return {"mean_recall": float(np.mean(values)), "runs": len(runs),
            "seed_sd": float(np.std(values, ddof=1)) if len(values) > 1 else None}

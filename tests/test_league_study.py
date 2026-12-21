import numpy as np

from experiments import league_study as ls


def test_contrast_matches_clustered_mean_se():
    rng = np.random.default_rng(0)
    v = rng.normal(size=400)
    owners = {1: np.repeat(np.arange(100), 4)}
    est, se = ls.contrast([(1, v, 1)], owners)
    sums = np.bincount(owners[1], weights=v - v.mean())
    expected = np.sqrt(100 / 99 * (sums @ sums)) / len(v)
    assert np.isclose(est, v.mean()) and np.isclose(se, expected)


def test_contrast_slope_recovers_linear_trend():
    owners = {n: np.arange(50) + 100 * n for n in ls.LEAGUES}
    x = np.array(ls.LEAGUES, float)
    w = (x - x.mean()) / ((x - x.mean()) ** 2).sum()
    terms = [(wi, np.full(50, 2.0 * n + 1), n) for wi, n in zip(w, ls.LEAGUES)]
    est, se = ls.contrast(terms, owners)
    assert np.isclose(est, 2.0) and np.isclose(se, 0.0)


def test_holm_is_monotone_and_capped():
    adjusted = ls.holm({"a": 0.01, "b": 0.04, "c": 0.03, "d": 0.5})
    assert adjusted == {"a": 0.04, "c": 0.09, "b": 0.09, "d": 0.5}


def test_spearman_exact_on_perfect_order():
    rho, p = ls.spearman_exact([1, 2, 3, 4, 5, 6, 7])
    assert rho == 1.0 and np.isclose(p, 2 / 5040)


def test_route_prefers_retrieval_only_where_it_wins():
    model = {r: np.full(10, 0.5) for r in range(1, 8)}
    ret = {r: np.full(10, 0.9 if r >= 4 else 0.1) for r in range(1, 8)}
    sup = {r: np.full(10, 3) for r in range(1, 8)}
    assert ls.route(model, ret, sup) == [0, 0, 0, 1, 1, 1, 1]

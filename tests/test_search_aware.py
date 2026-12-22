import numpy as np
import pytest

from backtest_leak_auditor.audit.search_aware import (
    build_null_library, library_test, optuna_search, period_average_null, search_aware_test, sharpe,
    sign_flip_null,
)


def ma_rule(r, fast, slow):
    price = np.cumsum(r)
    c = np.concatenate([[0.0], np.cumsum(price)])
    ma = lambda w: np.concatenate([np.full(w - 1, np.nan), (c[w:] - c[:-w]) / w])
    pos = np.nan_to_num(np.sign(ma(fast) - ma(max(slow, fast + 2))))
    out = np.zeros(len(r))
    out[1:] = pos[:-1] * r[1:]                     # position decided at t-1
    return out


def random_search(n_trials=30):
    """A small non-Optuna search: random (fast, slow) pairs, seeded."""
    def search(r, seed):
        g = np.random.default_rng(seed)
        return max(sharpe(ma_rule(r, int(g.integers(2, 20)), int(g.integers(10, 120)))[1:]) for _ in range(n_trials))
    return search


def trending(seed, n=800):
    g = np.random.default_rng(seed)
    regime = np.repeat(g.choice([-1.0, 1.0], n // 100 + 1), 100)[:n]
    return regime * 0.004 + g.standard_normal(n) * 0.01


def test_sign_flip_keeps_sizes_and_removes_drift():
    r = np.random.default_rng(1).standard_normal(500) * 0.01 + 0.002
    n = sign_flip_null(r, np.random.default_rng(2))
    assert np.allclose(np.sort(np.abs(n)), np.sort(np.abs(r - r.mean())))


def test_period_average_null_reproduces_averaging_autocorrelation():
    r = np.random.default_rng(3).standard_normal(4000) * 0.04
    m = period_average_null(r, np.random.default_rng(4))
    ac = np.corrcoef(m[:-1], m[1:])[0, 1]
    assert 0.18 < ac < 0.32
    assert m.std() == pytest.approx(r.std(), rel=1e-9)


def test_strong_trend_is_significant_and_runs_all_nulls():
    res = search_aware_test(trending(5), random_search(), n_null=19)
    assert res["significant"] and res["p_value"] == pytest.approx(0.05)
    assert res["n_searches"] == 20 and not res["stopped_early"]


def test_early_stop_gives_the_same_verdict_as_the_full_test():
    s = random_search(20)
    for seed in range(6):
        r = np.random.default_rng(100 + seed).standard_normal(600) * 0.01
        full = search_aware_test(r, s, n_null=19, early_stop=False, seed=seed)
        fast = search_aware_test(r, s, n_null=19, early_stop=True, seed=seed)
        assert fast["significant"] == full["significant"]
        assert fast["n_searches"] <= full["n_searches"]
        assert fast["p_value_lower_bound"] <= full["p_value"]


def test_too_few_nulls_is_rejected():
    with pytest.raises(ValueError):
        search_aware_test(np.zeros(100), random_search(), n_null=9, alpha=0.05)


def test_library_test_p_value_formula():
    lib = np.arange(99) / 100.0
    res = library_test(0.985, lib)
    assert res["p_value"] == pytest.approx(1 / 100) and res["significant"]
    assert library_test(0.5, lib)["p_value"] == pytest.approx((1 + 49) / 100)


def test_library_detects_a_strong_trend():
    s = random_search(20)
    lib = build_null_library(s, n_obs=800, n=39, seed=7)
    assert library_test(s(trending(8), 0), lib)["significant"]


def test_optuna_search_wraps_an_objective():
    pytest.importorskip("optuna")
    space = lambda t: {"fast": t.suggest_int("fast", 2, 20), "slow": t.suggest_int("slow", 10, 120)}
    s = optuna_search(lambda r, p: ma_rule(r, p["fast"], p["slow"]), space, n_trials=15, sampler="tpe")
    r = trending(9)
    assert s(r, 0) == s(r, 0)                      # seeded, reproducible
    assert s(r, 0) > 0

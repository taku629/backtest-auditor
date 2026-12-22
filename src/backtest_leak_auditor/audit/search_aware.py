"""Search-aware significance test for a strategy whose parameters were found by an optimizer.

The Deflated Sharpe Ratio (``overfitting.deflated_sharpe``) discounts the best Sharpe by the number of trials as if
the trials were independent. When the parameters come from an adaptive optimizer (Optuna TPE, CMA-ES, ...), the
same number of trials can overstate or understate the discount, so the verdict depends on the optimizer rather
than on the strategy. In simulations with zero-edge markets, DSR > 0.95 happened in 0.2-1.3 % of runs with random
search but 7-18 % with Optuna 5 TPE (8-parameter rules, 400 trials).

This module re-runs *the same search* on null copies of the in-sample returns and compares the real best Sharpe
with the null bests. The test keeps its level whatever the optimizer is, because the optimizer is part of the null.

All Sharpe ratios are per period (daily), not annualised, as in ``overfitting``.
"""
from __future__ import annotations

from typing import Callable, Sequence

import numpy as np

# search(returns, seed) -> best per-period Sharpe found by the whole optimisation on these returns
Search = Callable[[np.ndarray, int], float]
NullMaker = Callable[[np.ndarray, np.random.Generator], np.ndarray]


def sharpe(x) -> float:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return 0.0
    sd = x.std(ddof=1)
    return 0.0 if sd == 0 else float(x.mean() / sd)


def sign_flip_null(returns, rng: np.random.Generator) -> np.ndarray:
    """Demean, then flip the sign of every return at random.

    Keeps the size of every move (so volatility clusters stay where they are) and removes drift and any
    predictability of signs. Use it for returns computed from tradable closing prices.
    """
    r = np.asarray(returns, dtype=float)
    return (r - r.mean()) * rng.choice([-1.0, 1.0], size=len(r))


def period_average_null(returns, rng: np.random.Generator, sub_periods: int = 21) -> np.ndarray:
    """Returns of period averages of a random walk, scaled to the data's volatility.

    For prices that are averages over each period (for example Shiller's monthly S&P prices, which are monthly
    averages of daily closes). Averaging alone makes returns autocorrelated (about 0.25 at lag 1), which trend
    rules pick up as a fake edge; this null keeps that effect so it is not counted as skill.
    """
    r = np.asarray(returns, dtype=float)
    n = len(r)
    walk = np.cumsum(rng.standard_normal((n + 1) * sub_periods)).reshape(n + 1, sub_periods).mean(axis=1)
    x = np.diff(walk)
    return (x - x.mean()) / x.std() * r.std()


def search_aware_test(returns, search: Search, *, n_null: int = 19, null: NullMaker = sign_flip_null,
                      alpha: float = 0.05, early_stop: bool = True, seed: int = 0) -> dict:
    """Re-run ``search`` on ``n_null`` null copies of ``returns`` and compare best Sharpes.

    ``returns`` are the in-sample returns the parameters were tuned on (never the hold-out).
    ``search(r, seed)`` must run the full optimisation on ``r`` (same space, optimizer and trial budget as the
    real run) and return the best per-period Sharpe.

    p = (1 + #{null best >= real best}) / (n_null + 1); significant when p <= alpha. With n_null = 19 and
    alpha = 0.05 the strategy must beat all 19 null searches. With ``early_stop`` the null searches stop as soon as
    p can no longer reach alpha: the verdict is the same as the full test, ``p_value`` is then a lower bound,
    and the cost falls (about 4.5 searches instead of 20 under a zero-edge market in our simulations).
    """
    if 1 / (n_null + 1) > alpha:
        raise ValueError(f"n_null={n_null} can never reach alpha={alpha}; use n_null >= {int(np.ceil(1 / alpha)) - 1}")
    r = np.asarray(returns, dtype=float)
    r = r[np.isfinite(r)]
    rng = np.random.default_rng(seed)
    best = float(search(r, seed))
    nulls: list[float] = []
    exceed = 0
    for k in range(n_null):
        nb = float(search(null(r, rng), seed + 1 + k))
        nulls.append(nb)
        exceed += nb >= best
        if early_stop and (1 + exceed) / (n_null + 1) > alpha:
            break
    complete = len(nulls) == n_null
    p = (1 + exceed) / (n_null + 1)
    return {
        "best_sharpe": best,
        "null_best_sharpes": nulls,
        "p_value": p if complete else None,
        "p_value_lower_bound": p,
        "significant": bool(p <= alpha),
        "alpha": alpha,
        "n_searches": 1 + len(nulls),
        "stopped_early": not complete,
    }


def build_null_library(search: Search, n_obs: int, n: int = 200, *, seed: int = 0,
                       null_returns: Callable[[int, np.random.Generator], np.ndarray] | None = None) -> np.ndarray:
    """Best Sharpes of ``search`` on ``n`` zero-edge return series of length ``n_obs``.

    Build it once per (strategy family, search space, optimizer, trial budget, sample length) and reuse it with
    ``library_test``; each later test then costs one search, like DSR. The default null is i.i.d. Gaussian
    returns; in our simulations a Gaussian library kept a 5.5 % false-alarm rate on GARCH(1,1) returns with
    Student-t shocks. It does not cover data-construction effects such as period-averaged prices.
    """
    rng = np.random.default_rng(seed)
    make = null_returns or (lambda m, g: g.standard_normal(m) * 0.01)
    return np.array([float(search(make(n_obs, rng), seed + 1 + i)) for i in range(n)])


def library_test(best_sharpe: float, library: Sequence[float], alpha: float = 0.05) -> dict:
    """Compare a real best Sharpe with a prebuilt null library (see ``build_null_library``)."""
    lib = np.asarray(library, dtype=float)
    exceed = int((lib >= best_sharpe).sum())
    p = (1 + exceed) / (len(lib) + 1)
    return {"best_sharpe": float(best_sharpe), "p_value": p, "significant": p <= alpha,
            "library_size": int(len(lib)), "library_q95": float(np.quantile(lib, 0.95))}


def optuna_search(strategy: Callable[[np.ndarray, dict], np.ndarray], space: Callable, n_trials: int = 200,
                  sampler: str = "tpe", warmup: int = 1) -> Search:
    """Build a ``search`` from an Optuna objective (Optuna is imported only here).

    ``strategy(returns, params)`` returns per-period strategy returns, using data up to t-1 for the position at t.
    ``space(trial)`` returns the params dict. ``sampler`` is "tpe", "random" or "cmaes".
    """
    import optuna  # optional dependency

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    samplers = {"tpe": optuna.samplers.TPESampler, "random": optuna.samplers.RandomSampler,
                "cmaes": optuna.samplers.CmaEsSampler}

    def search(r: np.ndarray, seed: int) -> float:
        study = optuna.create_study(direction="maximize", sampler=samplers[sampler](seed=seed))
        study.optimize(lambda t: sharpe(strategy(r, space(t))[warmup:]), n_trials=n_trials)
        return float(study.best_value)

    return search

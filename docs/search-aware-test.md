# Search-aware test: when the parameters came from an optimizer

`deflated_sharpe` discounts the best Sharpe by the number of trials as if every trial were independent. That
count does not describe an adaptive optimizer. In zero-edge simulations (8-parameter moving-average rule, 400
trials, 1,000 runs each), DSR > 0.95 happened in:

| Optimizer | False alarms |
|---|---|
| Random search | 0.2 % |
| CMA-ES | 5.3 % |
| Optuna 5 TPE (default) | 10.3 % (8.6-12.3 %) |
| Optuna 5 TPE on S&P monthly returns with random signs | 17.9 % |

With a real but weak edge, the share judged real ranged from 7 % (random search) to 52 % (TPE) while the
out-of-sample Sharpe of the chosen strategy was the same (about 0.6). The verdict followed the optimizer, not the
strategy.

`search_aware_test` puts the optimizer into the null: it re-runs the same search on null copies of the
in-sample returns and asks whether the real best beats them.

```python
from backtest_leak_auditor.audit.search_aware import optuna_search, search_aware_test

def strategy(returns, p):            # position at t uses data up to t-1
    ...
    return strategy_returns

def space(trial):
    return {"fast": trial.suggest_int("fast", 2, 60), "slow": trial.suggest_int("slow", 20, 250)}

search = optuna_search(strategy, space, n_trials=200, sampler="tpe")   # same settings as the real run
res = search_aware_test(in_sample_returns, search)                      # 19 null searches, alpha 5 %
res["significant"], res["p_value"], res["n_searches"]
```

Any optimizer works: `search(returns, seed)` only has to run the whole optimisation and return the best
per-period Sharpe.

## Results in the same simulations

| Test | Searches | False alarms (zero edge) | Detected (weak edge) |
|---|---|---|---|
| DSR, random search (200 trials) | 1 | 0.4 % | 8.6 % |
| Search-aware test, TPE | 20 | 5.0 % (3.5-7.0 %) | 31.2 % |
| Same with early stop | 4.5 / 10.1 on average | same verdicts | same verdicts |
| Null library, TPE | 1 | 4.5 % (3.1-6.5 %) | 35.0 % |

## Choosing the null

- `sign_flip_null` (default): for returns from tradable closing prices. Keeps the size of every move, removes drift
  and sign predictability.
- `period_average_null`: for prices that are period averages, such as Shiller's monthly S&P series (monthly
  averages of daily closes). Averaging alone gives about 0.25 lag-1 autocorrelation, which trend rules read as an
  edge. On the real Shiller data every method called a timing rule real against the sign-flip null (p = 0.01);
  against this null none did (p = 0.06-0.21), while DSR with TPE still gave 0.998 or more.

## Saving compute

- `early_stop=True` (default) stops as soon as p can no longer reach alpha. The verdict is unchanged.
- `build_null_library` + `library_test`: build the null bests once per strategy family, search space, optimizer,
  trial budget and sample length; every later test costs one search. A Gaussian library kept 5.5 % false alarms
  on GARCH(1,1) returns with Student-t shocks. It does not cover data-construction effects such as averaged
  prices; build the library with a matching null for those.

## Limits

- Use only in-sample returns, the same ones the parameters were tuned on.
- `search` must repeat the real search exactly (space, optimizer, trial budget); otherwise the null is wrong.
- Optuna 5's TPE is always multivariate. Results above are for Optuna 5.1; univariate TPE (Optuna 4.9) gave 3.8 %
  false alarms with DSR, so implementation details matter.
- Numbers come from simulations by the author; the code to reproduce them is in the adaptive-search-dsr project.

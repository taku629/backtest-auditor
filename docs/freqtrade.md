# Checking freqtrade strategies

freqtrade strategies are classes with `populate_indicators`, `populate_entry_trend` and `populate_exit_trend`, not
`generate_signals(data)`, and they import freqtrade itself. The full audit cannot run them, but the static rules can
read them: `--static-only` parses each file without importing or running it. Needs version 0.4.0 or later.

```bash
pip install -U backtest-leak-auditor
backtest-leak-auditor --static-only --fail-on warning "user_data/strategies/**/*.py"
```

Full-sample statistics are medium findings, so `--fail-on warning` is what makes the command fail on them.

## What it catches in freqtrade code

These are the look-ahead patterns that show up in `populate_indicators`. Each one makes a candle's indicator depend on
candles that come after it.

| Pattern | Example | Rule |
| --- | --- | --- |
| Normalising with the min / max / mean of the whole dataframe | `(df - df.min()) / (df.max() - df.min())` | `full_sample_statistic` |
| A scikit-learn scaler fitted on the whole dataframe | `MinMaxScaler().fit_transform(x)` | `full_sample_scaler` |
| Shifting by a negative period | `dataframe["close"].shift(-1)` | `negative_shift` |
| Filling gaps from later rows | `.bfill()`, `fillna(method="bfill")`, `interpolate()` | `backward_fill`, `interpolation` |
| Centred rolling windows | `rolling(20, center=True)` | `centered_window` |
| An absolute row inside a `populate_*` function | `dataframe["close"].iloc[-1]` | `absolute_position` |
| Resampling to a longer timeframe with the default start label | `dataframe.resample("1h").last()` | `resample_start_label` |
| A plain merge inside a `populate_*` function | `dataframe.merge(informative, on="date")` | `plain_merge` |

FreqAI targets built in `set_freqai_targets()` (columns starting with `&`) look into the future on purpose. They are
reported as the medium hint `future_label`, not as a critical `negative_shift`, matching freqtrade's note that these
targets can be flagged falsely by its own lookahead analysis.

Together these cover the look-ahead items in freqtrade's own
[common mistakes list](https://www.freqtrade.io/en/stable/strategy-customization/): negative shifts, absolute
`iloc` positions in `populate_*` functions, whole-column statistics, `.resample('1h')` without `label='right'`, and
`.merge()` of a longer timeframe instead of the informative pair helpers. `absolute_position` is checked only inside
`populate_*` functions, because freqtrade says absolute indexing is safe in callbacks. `plain_merge` cannot see the
timeframes, so it is a medium hint: a merge of same-timeframe data is fine.

On [freqtrade-strategies](https://github.com/freqtrade/freqtrade-strategies) it flags all four strategies in the
`user_data/strategies/lookahead_bias/` practice folder, at the code the folder's README points to, and nothing in
the other 64 Python files under `user_data/strategies/`.

## How it relates to `freqtrade lookahead-analysis`

freqtrade ships its own [lookahead analysis](https://www.freqtrade.io/en/2026.8/lookahead-analysis/). It runs a
baseline backtest and then one backtest per signal on your downloaded data, and compares the dataframes. The two
complement each other:

| | `backtest-leak-auditor --static-only` | `freqtrade lookahead-analysis` |
| --- | --- | --- |
| Needs data and a config | No | Yes, historical data for the pairs |
| Runs the strategy | No, it only parses the file | Yes, several backtests |
| Time | About a second for all 68 files under freqtrade-strategies' `user_data/strategies/` | Several backtests, so it grows with pairs and timerange |
| Finds | Known look-ahead patterns in the code, whether or not they trigger a trade | Any bias in signals that actually fired in the backtest |
| Misses | Leaks written in ways no rule knows | Signals that never fired in the tested range |

A practical setup: the static check on every commit, `lookahead-analysis` before trusting a backtest.

## pre-commit

```yaml
# .pre-commit-config.yaml
repos:
  - repo: https://github.com/taku629/backtest-auditor
    rev: main                      # pin a release tag or SHA
    hooks:
      - id: backtest-auditor-static
        files: ^user_data/strategies/.*\.py$
```

The hook uses the `python3` on your PATH, which needs `numpy` and `pandas`.

## GitHub Actions

```yaml
name: look-ahead check
on: [push, pull_request]
jobs:
  audit:
    runs-on: ubuntu-latest
    permissions:
      contents: read
      security-events: write       # lets the action annotate lines in PRs
    steps:
      - uses: actions/checkout@v4
      - uses: taku629/backtest-auditor@main   # pin a release tag or SHA
        with:
          paths: "user_data/strategies/**/*.py"
          fail-on: warning
          extra-args: --static-only
```

## When it flags code that is fine

Static rules see how the code is written, not what it does. If a finding is a false alarm, for example a
normalisation over a window you already cut to past data, please open an issue with the snippet:
https://github.com/taku629/backtest-auditor/issues

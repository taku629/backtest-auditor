# Changelog

All notable changes to this project are listed here. Versions follow [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added
- Static rule `full_sample_zscore` (medium): flags `scipy.stats.zscore(x)`, which standardises every row with the mean
  and std of the whole sample. `axis=1`, reporting and trailing-window forms are not flagged. (#54, #68, thanks @hansliu-dev)
- `full_sample_scaler` now detects scikit-learn `SimpleImputer`, `KNNImputer`, and `IterativeImputer` fitted on unsliced data, while skipping explicitly sliced training windows. (#61, #66, thanks @Sidd-1507)
- backtrader stand-in: `bt.indicators.ATR` (`AverageTrueRange`), Wilder-smoothed true range seeded
  with the mean of the first `period` true ranges (default 14). (#63, #67, thanks @0xDemigod)

### Fixed
- Skip `.interpolate()` warnings for explicit `pad` and `ffill` methods, reporting calls and
  trailing-window callbacks. (#62, #64, thanks @irakozemoise)

## [0.7.0] - 2026-12-31

### Added
- `cheat_on_close` also flags backtesting.py `Backtest(..., trade_on_close=True)` in a module that imports
  `backtesting`, which fills at the close of the same bar whose close produced the signal. `trade_on_close=False`
  and a `Backtest` call without the import are not flagged. (#56, #59, thanks @Saksham576)
- `full_sample_statistic` also catches whole-series NumPy reductions (`mean`, `std`, `var`, `median`, `min`, `max`, `nanmean`,
  `nanstd`, `percentile`, and `quantile`) when NumPy is imported as `np` or `numpy`, while skipping cross-sectional
  (`axis=1`), literal-list, reporting, and trailing-window forms. (#55, #58, thanks @lw-liuwang)
- Static rule `two_sided_filter` (high): flags zero-phase and two-sided filters (`filtfilt`, `sosfiltfilt`,
  `savgol_filter`, `gaussian_filter1d`, `hpfilter`, `bkfilter`, `cffilter`, and `seasonal_decompose` without
  `two_sided=False`), which combine past and future rows at every date. Causal filters (`lfilter`, `sosfilt`,
  `seasonal_decompose(..., two_sided=False)`) and calls inside trailing `.rolling()/.expanding().apply()` lambdas
  are not flagged. (#53)

### Changed
- Updated `action.yml` description for the GitHub Marketplace listing. (#57)
- GitHub Action (`@v0.7.0`) and pre-commit (`rev: v0.7.0`) examples now pin the new release.

## [0.6.0] - 2026-12-30

### Added
- Static rule `cheat_on_close` (medium): flags backtrader `set_coc(True)` and `BackBroker(coc=True)`, which fill
  at the close of the same bar whose close produced the signal. `set_coo(True)` / cheat-on-open is not flagged. (#41, #44, thanks @sarthakshetty94)
- Static rule `forward_asof_merge` (high): flags `merge_asof(direction='forward')` or `'nearest'`, which can
  join a row from after time t onto row t. The default and `direction='backward'` are not flagged. (#40, #42, thanks @arry043)
- `--ignore RULE[,RULE]` switches static rules off for the whole run (repeatable). Unknown ids and `syntax_error`
  are rejected; JSON reports list them under `ignored_rules`, and the text header names them. (#46)
- `notebooks/quickstart.ipynb`: a Colab notebook that installs the package, audits a subtle full-sample z-score leak,
  shows the deterministic fix and runs `--static-only` on a freqtrade-style strategy. Linked from the top of the README. (#47)
- backtrader stand-in: `bt.indicators.WMA` (`WeightedMovingAverage`, `MovingAverageWeighted`), linearly weighted moving
  average over the last `period` bars (default 30). (#34, #50)
- `examples/freqtrade/`: `LeakyStrategy.py` and `CleanStrategy.py` demonstrating `--static-only` checks, wired into
  `.github/workflows/example-audit.yml` and linked from `docs/freqtrade.md`. (#35, #51)

### Changed
- GitHub Action (`@v0.6.0`) and pre-commit (`rev: v0.6.0`) examples now pin the new release.

### Fixed
- Fewer false positives on real strategy code (see `docs/in-the-wild.md`): `full_sample_statistic` skips numbers that are
  only printed, logged, formatted, plotted or used as `date_range` bounds, and statistics inside a lambda that
  `rolling`/`expanding`/`ewm`/`resample` `.apply()` calls on each window; `centered_window` accepts a later literal
  `.shift(k)` that covers the window's reach; `absolute_position` skips `isinstance(x.iloc[-1], ...)`. (#49)

## [0.5.0] - 2026-12-29

### Added
- vectorbt adapter: `from_signals(..., sl_stop=..., tp_stop=...)` with fixed fractions. The position closes on the
  first later close at or beyond the stop, measured from the entry close, using only closes up to that bar.
  Long-only and short-only; trailing and time stops, and stops with `direction='both'` or `short_entries`, still fail
  with a clear "not supported" message. (#7)
- vectorbt stand-in: `vbt.BBANDS.run` (middle / upper / lower) and EMA-based `vbt.MACD.run` (macd / signal / hist),
  each with the `*_crossed_above/below` and `*_above/below` helpers on every output. (#29, thanks @shi1720)
- `examples/vectorbt_stops.py`: an MA crossover with a 5% stop-loss and a 10% take-profit, audited in the test
  suite. (#30, thanks @shi1720)
- `docs/rules.md`: the static rule reference, generated from `--list-rules --format markdown` by
  `scripts/build_rules.py`; a test fails when it is out of date. (#31, thanks @shi1720)
- Static rule `shuffled_split` (medium): flags `train_test_split()` without `shuffle=False`,
  `KFold(shuffle=True)`-style folds and `ShuffleSplit`, which put rows from after the test period into the training
  set of a time-ordered model. Splits by position (`X[:n]`, `X[n:]`) and `TimeSeriesSplit` are not flagged. (#36)
- Static rule `negative_roll` (critical): flags `np.roll(x, -k)` with a negative constant shift, which moves future
  rows into row t like `.shift(-k)`. (#33, #37, thanks @pkray2012)
- Inline suppression: `# leak-audit: ignore[rule_id, ...]` on a line silences those static rules there, and a bare
  `# leak-audit: ignore` silences all of them. Only real comments count (not strings), syntax errors cannot be
  silenced, and the dynamic tests are unaffected. (#39)

### Changed
- GitHub Action (`@v0.5.0`) and pre-commit (`rev: v0.5.0`) examples now pin the new release.

## [0.4.0] - 2026-12-26

### Added
- `audit/search_aware.py`: search-aware significance test for a strategy whose parameters came from an optimizer.
  It re-runs the user's search on null copies of the in-sample returns (sign-flip, or period-average for averaged
  prices), with early stop, a reusable null library and an Optuna helper (Optuna is imported only there).
  The Deflated Sharpe Ratio counts trials as independent, which does not describe adaptive optimizers such as
  Optuna TPE. See `docs/search-aware-test.md`.
- Static rules for freqtrade's "common mistakes" list: `absolute_position` (high: `.iloc[-1]` / `.iat[...]` at an
  absolute row inside `populate_*` functions) and `plain_merge` (medium: `.merge()` inside `populate_*`, where
  `merge_informative_pair()` is the safe helper). `resample_start_label` now also covers intraday rules such as
  `resample('1h')` and `resample('15min')` without `label='right'`. No new findings on freqtrade-strategies.
- `docs/freqtrade.md`: checking freqtrade strategies with `--static-only`, with pre-commit and GitHub Actions setup and a comparison with `freqtrade lookahead-analysis`.
- `--static-only`: run only the static rules. Files are parsed, never imported or run, so any Python file or
  notebook works, including freqtrade strategies and scripts without `generate_signals`. No data is loaded, `--fix`
  is refused, and it also runs on Windows. Notebooks are scanned cell by cell with findings mapped to cells.
- `--list-rules`: print every static AST rule id, severity and one-line description (supports `--format json` and
  `--format markdown`) and exit 0 without requiring paths. (#16)
- pre-commit hook `backtest-auditor-static` for the same mode.
- GitHub Action input `static-only: "true"` for the same mode, with a CI job that checks it flags a freqtrade-style
  strategy without installing freqtrade.

### Changed
- A negative `.shift()` / `.pct_change()` / `.diff()` that builds a supervised-learning label (assigned to `y`,
  `target`, `label` and similar names, a column such as `df["target"]` or FreqAI's `&-...`, or inside a function
  named like `get_y`, `make_labels` or `set_freqai_targets`) is now the medium hint `future_label` instead of a
  critical `negative_shift`. Shifts used for signals stay critical. (#17)
- Pinned the GitHub Action (`@v0.4.0`) and pre-commit (`rev: v0.4.0`) examples in `README.md`, `docs/ci.md`,
  `docs/freqtrade.md` and `.pre-commit-hooks.yaml` to a release tag instead of `main`. (#6)

## [0.3.0] - 2026-12-22

### Added
- Installable package `backtest-leak-auditor` on PyPI, with a `backtest-leak-auditor` command and
  `python -m backtest_leak_auditor`. (`backtest-auditor` is taken on PyPI by an unrelated project.)
- `--version` flag.
- Test workflow (Python 3.10 to 3.13 on Linux, 3.12 on macOS) and a package build check.
- Release workflow that publishes to PyPI with trusted publishing when a GitHub release is published.
- CONTRIBUTING, SECURITY and issue templates.
- `docs/leak-catalog.md`: the 24 LeakBench leak patterns with the line the auditor points at, the tests that
  catch each one and the Quick fix patch, generated by `scripts/build_leak_catalog.py`.
- Static rule `full_sample_scaler`: flags scikit-learn scalers (`MinMaxScaler`, `StandardScaler`, ...) and
  `preprocessing.scale`-style functions fitted on the whole series, which learn their statistics from future rows.
  A fit on an explicit slice such as `X[:500]` or `X.iloc[:250]` is not flagged. With it the auditor flags all four
  strategies in freqtrade-strategies' "spot the lookahead bias" folder at the lines its answer key names (three were
  already caught by `full_sample_statistic`).

### Changed
- The code now lives in `src/backtest_leak_auditor/`. `python audit_cli.py` still works from a checkout, so the
  GitHub Action and the pre-commit hook are unchanged for users.
- The GitHub Action installs only numpy and pandas (plus `openai` when `--fix` is used) instead of the demo app's
  requirements, so it starts faster.
- `pandas` 3 is allowed (the full test suite passes on pandas 3.0).
- The README opens with a quick start for the command, the strategy format and the Action.

### Notes
- The bundled Yahoo Finance sample (`data/real/`) stays in the repository for the demo app and is not
  included in the PyPI package.

## [0.2.0] - 2026-10-30

First public version, built for the Nebius x NVIDIA Global AI Hackathon: deterministic leak tests, static scan,
dynamic leak localisation, Quick fix, PBO, notebook and vectorbt/backtrader adapters, the GitHub Action, the
pre-commit hook and the Streamlit demo.

| Rule | Severity | Description |
|---|---|---|
| `negative_shift` | critical | .shift() with a negative period pulls future rows into row t. |
| `negative_pct_change` | critical | .pct_change() with a negative period pulls future rows into row t. |
| `negative_diff` | critical | .diff() with a negative period pulls future rows into row t. |
| `negative_roll` | critical | np.roll() with a negative shift pulls future rows into row t. |
| `future_bar_index` | critical | Backtrader positive line index (e.g. self.data.close[1], .get(ago=1)) reads future bars. |
| `syntax_error` | critical | File could not be parsed as valid Python. |
| `centered_window` | high | rolling(center=True) averages over future observations. |
| `backward_fill` | high | .bfill() / .backfill() / method='bfill'\|'nearest' copies future values backwards in time. |
| `forward_asof_merge` | high | merge_asof(direction='forward'\|'nearest') can join a row from after time t onto row t. |
| `two_sided_filter` | high | Two-sided / zero-phase filter (filtfilt, savgol_filter, hpfilter, bkfilter, seasonal_decompose) reads future rows. |
| `survivor_universe` | high | dropna(axis=1) keeps only tickers with a complete history (survivorship bias). |
| `absolute_position` | high | Absolute .iloc/.iat row index inside a freqtrade populate_* function reads a fixed candle. |
| `interpolation` | medium | .interpolate() can fill gaps using future values unless method='pad' or 'ffill'. |
| `full_sample_statistic` | medium | Unwindowed .mean()/.std()/.min()/.max()/... over the time axis uses the whole sample. |
| `time_axis_rank` | medium | DataFrame.rank() without axis=1 ranks down the time axis against future values. |
| `time_axis_demean` | medium | X - X.mean() or X.sub(X.mean(), axis=1) normalises rows with a full-sample column statistic. |
| `full_sample_imputation` | medium | fillna(X.mean()/median()) imputes gaps with a statistic of the whole sample. |
| `resample_start_label` | medium | Start-labelled resample (e.g. 'MS', '1h') carries end-of-bin values onto the bin start. |
| `period_transform` | medium | groupby(&lt;period&gt;).transform(...) broadcasts full-period aggregates onto earlier rows. |
| `reversed_time_window` | medium | Order-sensitive window or shift on a newest-first (reversed) time index reads the future. |
| `pooled_quantile` | medium | pd.qcut() / .quantile() / .median() on a stacked panel pools breakpoints across all dates. |
| `full_sample_scaler` | medium | scikit-learn scaler or imputer fitted on an unsliced series learns statistics from future rows. |
| `full_sample_zscore` | medium | scipy.stats.zscore() standardises every row with the mean and std of the whole sample. |
| `plain_merge` | medium | Plain .merge() inside a freqtrade populate_* function may leak unclosed higher-timeframe candles. |
| `future_label` | medium | Negative shift/pct_change/diff building a supervised label (safe only with walk-forward fitting). |
| `cheat_on_close` | medium | Cheat-on-close fills (backtrader set_coc(True) / BackBroker(coc=True), backtesting.py Backtest(trade_on_close=True)) fill at the close that produced the signal. |
| `shuffled_split` | medium | train_test_split without shuffle=False, KFold(shuffle=True) or ShuffleSplit mixes future rows into the training set. |

"""Static AST rules for pandas default-axis / labelling traps (all medium = non-blocking hints)."""
import pytest

from backtest_leak_auditor.audit.ast_scan import LOOKAHEAD_RULE_IDS, scan_code
from backtest_leak_auditor.audit.leak_tests import evaluate_static
from bench.run_bench import load_strategies


def rules(code: str) -> set[str]:
    return {f.rule for f in scan_code(code)}


CASES = [
    # (rule, positive snippet, negative snippet)
    ("time_axis_rank",
     "p = mom.rank(pct=True)",
     "p = mom.rank(axis=1, pct=True)"),
    ("time_axis_rank",
     "p = mom.rank(axis=0, pct=True)",
     "p = mom.T.rank(pct=True).T"),
    ("time_axis_rank",
     "p = mom.rank(ascending=False)",
     "p = mom.rolling(252).rank(pct=True)"),
    ("time_axis_rank",
     "p = mom.rank(method='first')",
     "p = close.iloc[-1].rank()"),
    ("time_axis_demean",
     "d = mom.sub(mom.mean(), axis=1)",
     "d = mom.sub(mom.mean(axis=1), axis=0)"),
    ("time_axis_demean",
     "d = mom.div(mom.std())",
     "d = mom.div(mom.rolling(60).std())"),
    ("time_axis_demean",
     "z = (mom - mom.mean()) / mom.std()",
     "z = (mom - mom.expanding(min_periods=60).mean()) / mom.expanding(min_periods=60).std()"),
    ("time_axis_demean",
     "d = mom - mom.median()",
     "sharpe = book.mean() / book.std()"),
    ("full_sample_imputation",
     "m = mom.fillna(mom.mean())",
     "m = mom.fillna(0.0)"),
    ("full_sample_imputation",
     "m = mom.fillna(mom.median(axis=0))",
     "m = mom.fillna(mom.expanding().mean().shift(1))"),
    ("resample_start_label",
     "m = close.resample('MS').last()",
     "m = close.resample('ME').last()"),
    ("resample_start_label",
     "m = close.resample('QS').max()",
     "m = close.resample('MS').first()"),
    ("resample_start_label",
     "m = close.resample(rule='YS').agg('last')",
     "m = close.resample('MS', label='right', closed='right').last()"),
    ("resample_start_label",
     "m = close.resample('BMS').mean()",
     "m = close.resample('W-FRI').last()"),
    ("period_transform",
     "month = close.index.to_period('M')\nw = w.groupby(month).transform('last')",
     "month = close.index.to_period('M')\nw = w.groupby(month).transform('first')"),
    ("period_transform",
     "w = w.groupby(w.index.month).transform('max')",
     "w = w.groupby(level=0).transform('mean')"),
    ("period_transform",
     "w = w.groupby(pd.Grouper(freq='W')).transform('mean')",
     "month = close.index.to_period('M')\nw = w.groupby(month).cummax()"),
    ("reversed_time_window",
     "r = close.sort_index(ascending=False)\nma = r.rolling(20).mean().sort_index()",
     "r = close.sort_index()\nma = r.rolling(20).mean()"),
    ("reversed_time_window",
     "peak = close.iloc[::-1].cummax().iloc[::-1]",
     "back = close.iloc[::-1].iloc[::-1]\nx = back.rolling(5).mean()"),
    ("reversed_time_window",
     "vol = ret[::-1].expanding(min_periods=60).std()[::-1]",
     "vol = ret.expanding(min_periods=60).std()"),
    ("reversed_time_window",
     "x = close.sort_index(ascending=False).shift(1)",
     "top = scores.sort_values(ascending=False).cumsum()"),
    ("pooled_quantile",
     "long = mom.stack()\nb = pd.qcut(long, 5, labels=False)",
     "long = mom.stack()\nb = long.groupby(level=0).transform(lambda s: pd.qcut(s, 5, labels=False))"),
    ("pooled_quantile",
     "lvl = mom.stack().groupby(level=1).quantile(0.8)",
     "lvl = mom.stack().groupby(level=0).quantile(0.8)"),
    ("pooled_quantile",
     "thr = mom.stack().quantile(0.9)",
     "thr = mom.quantile(0.9, axis=1)"),
]


@pytest.mark.parametrize("rule,pos,neg", CASES, ids=[f"{c[0]}-{i}" for i, c in enumerate(CASES)])
def test_rule_positive_and_negative(rule, pos, neg):
    assert rule in rules(pos), (rule, pos, scan_code(pos))
    assert rule not in rules(neg), (rule, neg, scan_code(neg))


@pytest.mark.parametrize("rule,pos,neg", CASES[:1] + CASES[4:5] + CASES[10:11] + CASES[14:15] + CASES[17:18] + CASES[21:22])
def test_new_rules_are_medium_and_have_fix(rule, pos, neg):
    fs = [f for f in scan_code(pos) if f.rule == rule]
    assert fs and all(f.severity == "medium" and len(f.fix) > 30 for f in fs)
    assert rule in LOOKAHEAD_RULE_IDS
    assert evaluate_static(pos).passed            # hints never block on their own


def test_specific_rule_sits_next_to_generic_full_sample():
    fs = scan_code("z = (mom - mom.mean()) / mom.std()")
    assert {f.rule for f in fs} == {"time_axis_demean", "full_sample_statistic"}
    assert "full_sample_statistic" in rules("vol = ret.std()")
    assert "time_axis_demean" not in rules("vol = ret.std()")


STRATS = {s["id"]: s for s in load_strategies()}


@pytest.mark.parametrize("sid", [k for k, s in STRATS.items() if not s["leaky"]])
def test_clean_bench_strategies_get_no_new_hints(sid):
    new = {f.rule for f in scan_code(STRATS[sid]["code"])} & (LOOKAHEAD_RULE_IDS - {
        "negative_shift", "negative_pct_change", "negative_diff", "centered_window", "backward_fill",
        "interpolation", "full_sample_statistic", "survivor_universe"})
    assert not new, (sid, new)


@pytest.mark.parametrize("sid,rule", [
    ("L07_time_rank_full_history", "time_axis_rank"), ("L17_rank_default_axis", "time_axis_rank"),
    ("L04_fullsample_zscore", "time_axis_demean"), ("L18_sub_mean_axis_trap", "time_axis_demean"),
    ("L19_resample_ms_last", "resample_start_label"), ("L20_groupby_transform_last", "period_transform"),
    ("L08_reverse_cummax", "reversed_time_window"), ("L10_reversed_expanding_vol", "reversed_time_window"),
    ("L22_descending_sort_rolling", "reversed_time_window"), ("L23_fillna_full_mean", "full_sample_imputation"),
    ("L11_groupby_quantile_threshold", "pooled_quantile"), ("L24_pooled_qcut", "pooled_quantile"),
])
def test_leaky_bench_strategies_get_hint(sid, rule):
    assert rule in rules(STRATS[sid]["code"])



SCALER_CASES = [
    ("from sklearn import preprocessing\nsc = preprocessing.MinMaxScaler()\nx = sc.fit_transform(df[['a']])",
     "from sklearn import preprocessing\nsc = preprocessing.MinMaxScaler()\nx = sc.fit_transform(df[['a']][:500])"),
    ("from sklearn.preprocessing import StandardScaler\nz = StandardScaler().fit_transform(X)",
     "from sklearn.preprocessing import StandardScaler\nsc = StandardScaler().fit(X.iloc[:250])\nz = sc.transform(X)"),
    ("from sklearn.preprocessing import minmax_scale\nz = minmax_scale(close)",
     "from sklearn.preprocessing import minmax_scale\nz = minmax_scale(close[:100])"),
    ("from sklearn import preprocessing\nz = preprocessing.scale(close)",
     "z = df.scale(close)"),
    ("from sklearn.preprocessing import RobustScaler\nr = RobustScaler()\nr.fit(X)",
     "model = LinearRegression()\nmodel.fit(X, y)"),
    (
        "from sklearn.impute import SimpleImputer\n"
        "imp = SimpleImputer()\n"
        "X_clean = imp.fit_transform(X)",
        "from sklearn.impute import SimpleImputer\n"
        "imp = SimpleImputer()\n"
        "X_clean = imp.fit_transform(X[:100])"
    ),
    (
        "from sklearn.impute import KNNImputer\n"
        "imp = KNNImputer()\n"
        "imp.fit(X)",
        "from sklearn.impute import KNNImputer\n"
        "imp = KNNImputer()\n"
        "imp.fit(X.iloc[:100])"
    ),
    (
        "from sklearn.experimental import enable_iterative_imputer\n"
        "from sklearn.impute import IterativeImputer\n"
        "imp = IterativeImputer()\n"
        "imp.fit_transform(X)",
        "from sklearn.experimental import enable_iterative_imputer\n"
        "from sklearn.impute import IterativeImputer\n"
        "imp = IterativeImputer()\n"
        "imp.fit_transform(X[:100])"
    ),
]


@pytest.mark.parametrize("pos,neg", SCALER_CASES)
def test_full_sample_scaler(pos, neg):
    assert "full_sample_scaler" in rules(pos)
    assert "full_sample_scaler" not in rules(neg)
    f = next(f for f in scan_code(pos) if f.rule == "full_sample_scaler")
    assert f.severity == "medium" and f.fix
    assert "full_sample_scaler" in LOOKAHEAD_RULE_IDS


def test_freqtrade_style_normalisation():
    """Shape of the freqtrade 'spot the lookahead' quiz strategy that used MinMaxScaler."""
    code = """
from sklearn import preprocessing
def populate_indicators(dataframe):
    x = dataframe[['wt']].values
    min_max_scaler = preprocessing.MinMaxScaler()
    x_scaled = min_max_scaler.fit_transform(x)
    dataframe['wt_n'] = x_scaled
    return dataframe
"""
    hits = [f for f in scan_code(code) if f.rule == "full_sample_scaler"]
    assert [f.line for f in hits] == [6]


LABEL_CASES = [
    "def get_y(data):\n    y = data.Close.pct_change(48).shift(-48)\n    return y",
    "y = close.pct_change().shift(-1)",
    "y_train = ret.shift(-5)",
    'df["target"] = df.close.shift(-5) / df.close - 1',
    "X, labels = feats, ret.shift(-1)",
    "class S:\n    def set_freqai_targets(self, dataframe, metadata, **kw):\n"
    '        dataframe["&-s_close"] = dataframe["close"].shift(-24).rolling(24).mean() / dataframe["close"] - 1\n'
    "        return dataframe",
]
SIGNAL_CASES = [
    "fwd = ret.shift(-1)",
    "mom = (close / close.shift(20) - 1).shift(-1)",
    "signal = close.shift(-1) > close",
    'df["entry"] = df.close.shift(-1) > df.close',
]


@pytest.mark.parametrize("code", LABEL_CASES)
def test_training_label_is_a_medium_hint(code):
    found = {(f.rule, f.severity) for f in scan_code(code)}
    assert ("future_label", "medium") in found
    assert not any(r.startswith("negative_") for r, _ in found)


@pytest.mark.parametrize("code", SIGNAL_CASES)
def test_signals_keep_the_critical_finding(code):
    found = {(f.rule, f.severity) for f in scan_code(code)}
    assert ("negative_shift", "critical") in found and not any(r == "future_label" for r, _ in found)


@pytest.mark.parametrize("code", [
    "import numpy as np\nsignal = np.roll(close, -1) > close",
    "import numpy\nfwd = numpy.roll(ret, shift=-5)",
])
def test_negative_roll_is_critical(code):
    f = next(f for f in scan_code(code) if f.rule == "negative_roll")
    assert f.severity == "critical" and f.line == 2 and f.fix
    assert "negative_roll" in LOOKAHEAD_RULE_IDS


@pytest.mark.parametrize("code", [
    "import numpy as np\nlag = np.roll(close, 1)",
    "import numpy as np\nlag = np.roll(close, shift=n)",
    "import numpy as np\nlag = np.roll(close, -n)",
])
def test_roll_without_negative_constant_is_not_flagged(code):
    assert "negative_roll" not in rules(code)


def test_future_label_counts_as_lookahead_and_has_fix():
    f = next(f for f in scan_code("y = ret.shift(-1)") if f.rule == "future_label")
    assert "future_label" in LOOKAHEAD_RULE_IDS and "walk-forward" in f.fix


def test_static_rules_catalog_matches_scan_code():
    """Every rule id emitted by scan_code() must appear in STATIC_RULES with matching severity, and vice versa."""
    from backtest_leak_auditor.audit.ast_scan import STATIC_RULES

    samples = [
        "x = close.shift(-1)",
        "x = close.pct_change(-1)",
        "x = close.diff(-1)",
        "import numpy as np\nx = np.roll(close, -1)",
        "import backtrader as bt\nclass S(bt.Strategy):\n    def next(self):\n        x = self.data.close[1]\n",
        "def broken(:\n",
        "x = close.rolling(10, center=True).mean()",
        "x = close.bfill()",
        "x = pd.merge_asof(prices, earnings, on='date', direction='forward')",
        "from scipy.signal import filtfilt\nx = filtfilt(b, a, close)",
        "from scipy.stats import zscore\nx = zscore(close)",
        "x = close.dropna(axis=1)",
        "class S:\n    def populate_indicators(self, df, meta):\n        x = df.iloc[-1]\n        y = df.merge(other)\n",
        "x = close.interpolate()",
        "x = close.mean()",
        "from sklearn.preprocessing import StandardScaler\nx = StandardScaler().fit_transform(df)",
        "y = close.shift(-1)",
        "from sklearn.model_selection import train_test_split\na, b = train_test_split(X)",
        "import backtrader as bt\ncerebro = bt.Cerebro()\ncerebro.broker.set_coc(True)",
        *[pos for _, pos, _ in CASES],
    ]
    emitted: dict[str, set[str]] = {}
    for code in samples:
        for f in scan_code(code):
            emitted.setdefault(f.rule, set()).add(f.severity)

    assert set(emitted) == set(STATIC_RULES)
    for rid, meta in STATIC_RULES.items():
        assert meta["severity"] in ("critical", "high", "medium")
        assert meta["description"].strip()
        assert emitted[rid] == {meta["severity"]}
    assert LOOKAHEAD_RULE_IDS == set(STATIC_RULES) - {"syntax_error"}


SPLIT_CASES = [
    ("from sklearn.model_selection import train_test_split\nX_tr, X_te = train_test_split(X, test_size=0.2)",
     "from sklearn.model_selection import train_test_split\nX_tr, X_te = train_test_split(X, test_size=0.2, shuffle=False)"),
    ("from sklearn import model_selection\na, b = model_selection.train_test_split(X, shuffle=True)",
     "from sklearn.model_selection import TimeSeriesSplit\ncv = TimeSeriesSplit(n_splits=5)"),
    ("from sklearn.model_selection import KFold\ncv = KFold(n_splits=5, shuffle=True, random_state=0)",
     "from sklearn.model_selection import KFold\ncv = KFold(n_splits=5)"),
    ("from sklearn.model_selection import ShuffleSplit\ncv = ShuffleSplit(n_splits=3)",
     "split = int(len(X) * 0.8)\nX_tr, X_te = X[:split], X[split:]"),
]


@pytest.mark.parametrize("pos,neg", SPLIT_CASES)
def test_shuffled_split(pos, neg):
    assert "shuffled_split" in rules(pos)
    assert "shuffled_split" not in rules(neg)
    f = next(f for f in scan_code(pos) if f.rule == "shuffled_split")
    assert f.severity == "medium" and f.fix and f.line == 2
    assert "shuffled_split" in LOOKAHEAD_RULE_IDS


@pytest.mark.parametrize("code", [
    "x = close.shift(-1)  # leak-audit: ignore",
    "x = close.shift(-1)  # leak-audit: ignore[negative_shift]",
    "x = close.shift(-1)  # Leak-Audit: Ignore[ centered_window , negative_shift ]",
    "x = close.shift(-1)  # known: the label is shifted back in fit() # leak-audit: ignore",
])
def test_inline_comment_silences_a_finding(code):
    assert scan_code(code) == []


@pytest.mark.parametrize("code", [
    "x = close.shift(-1)  # leak-audit: ignore[centered_window]",   # another rule
    "x = close.shift(-1)\ny = 1  # leak-audit: ignore",               # another line
    "x = close.shift(-1); s = '# leak-audit: ignore'",               # inside a string, not a comment
])
def test_suppression_is_scoped_to_its_rule_line_and_comment(code):
    assert "negative_shift" in rules(code)


def test_suppression_keeps_other_rules_on_the_same_line():
    code = "x = close.rolling(3, center=True).mean().shift(-1)  # leak-audit: ignore[centered_window]"
    assert rules(code) == {"negative_shift"}


def test_syntax_errors_cannot_be_silenced():
    assert rules("def broken(:  # leak-audit: ignore\n") == {"syntax_error"}


@pytest.mark.parametrize("code", [
    "import backtrader as bt\ncerebro = bt.Cerebro()\ncerebro.broker.set_coc(True)",
    "import backtrader as bt\nbroker = bt.brokers.BackBroker(coc=True)",
    "from backtrader.brokers import BackBroker\nbroker = BackBroker(coc=True)",
])
def test_cheat_on_close_is_flagged(code):
    f = next(f for f in scan_code(code) if f.rule == "cheat_on_close")
    assert f.severity == "medium" and f.fix


@pytest.mark.parametrize("code", [
    "from backtesting import Backtest\nbt = Backtest(df, SmaCross, trade_on_close=True)",
    "import backtesting\nbt = backtesting.Backtest(df, SmaCross, trade_on_close=True)",
])
def test_trade_on_close_is_flagged(code):
    f = next(f for f in scan_code(code) if f.rule == "cheat_on_close")
    assert f.severity == "medium" and f.fix


@pytest.mark.parametrize("code", [
    "import backtrader as bt\ncerebro.broker.set_coc(False)",
    "import backtrader as bt\ncerebro.broker.set_coo(True)",
    "import backtrader as bt\nbroker = bt.brokers.BackBroker(cheat_on_open=True)",
    "import backtrader as bt\ncerebro.broker.set_coc(flag)",
    "cerebro.broker.set_coc(True)",
    "from backtesting import Backtest\nbt = Backtest(df, SmaCross, trade_on_close=False)",
    "from backtesting import Backtest\nbt = Backtest(df, SmaCross)",
    "bt = Backtest(df, SmaCross, trade_on_close=True)",
])
def test_cheat_on_close_safe_forms_not_flagged(code):
    assert "cheat_on_close" not in rules(code)


@pytest.mark.parametrize("code", [
    "import pandas as pd\nx = pd.merge_asof(prices, earnings, on='date', direction='forward')",
    "import pandas\nx = pandas.merge_asof(prices, earnings, on='date', direction='nearest')",
    "x = prices.merge_asof(earnings, on='date', direction='forward')",
])
def test_forward_asof_merge_is_high(code):
    f = next(f for f in scan_code(code) if f.rule == "forward_asof_merge")
    assert f.severity == "high" and f.fix
    assert "forward_asof_merge" in LOOKAHEAD_RULE_IDS


@pytest.mark.parametrize("code", [
    "import pandas as pd\nx = pd.merge_asof(prices, earnings, on='date')",
    "import pandas as pd\nx = pd.merge_asof(prices, earnings, on='date', direction='backward')",
    "import pandas as pd\nx = pd.merge_asof(prices, earnings, on='date', direction=how)",
])
def test_backward_or_variable_asof_merge_is_not_flagged(code):
    assert "forward_asof_merge" not in rules(code)


# Precision fixes found by scanning public strategy repositories (docs/in-the-wild.md).
@pytest.mark.parametrize("code", [
    'print(f"mean return {ret.mean():.2%}")',
    'print("sharpe", ret.mean() / ret.std())',
    'log.info("vol %.2f", ret.std())',
    'logger.warning("max drawdown {}".format(dd.min()))',
    'ax.set_ylim(0, s.max() * 1.1)',
    'plt.axhline(ret.mean())',
    'idx = pd.date_range(df["date"].min(), df["date"].max())',
    'hi = high.rolling(22).apply(lambda x: x[:-1].max())',
    'z = close.expanding(20).apply(lambda w: (w[-1] - w.mean()) / w.std())',
])
def test_reporting_and_window_lambdas_are_not_full_sample(code):
    assert "full_sample_statistic" not in rules(code)


@pytest.mark.parametrize("code", [
    "z = (x - x.mean()) / x.std()",
    'sig = df.query(f"close > {close.mean()}")',
    "g = df.groupby('ticker')['close'].apply(lambda s: s / s.max())",
    'print(x)\nz = x / x.max()',
])
def test_full_sample_statistic_still_flagged_outside_reports(code):
    assert "full_sample_statistic" in rules(code)


@pytest.mark.parametrize("code", [
    "import numpy as np\nz = np.mean(close)",
    "import numpy as np\nz = np.mean(close, axis=0)",
    "import numpy\nz = numpy.nanstd(ret, ddof=1)",
    "import numpy as np\nthreshold = np.percentile(ret, 99)",
    "import numpy as np\nthreshold = np.quantile(ret, 0.95, axis=0)",
])
def test_numpy_full_sample_statistics_are_flagged(code):
    assert "full_sample_statistic" in rules(code)


@pytest.mark.parametrize("code", [
    "import numpy as np\nz = np.mean(close, axis=1)",
    "import numpy as np\nz = np.mean([1, 2, 3])",
    "import numpy as np\nprint(np.std(ret))",
    "import numpy as np\nz = close.rolling(20).apply(lambda w: np.mean(w))",
    "import numpy as np\nz = np.percentile(ret, 99, axis=1)",
    "import math\nz = math.mean(close)",
])
def test_numpy_full_sample_statistics_are_skipped_when_safe_or_unrelated(code):
    assert "full_sample_statistic" not in rules(code)


@pytest.mark.parametrize("code", [
    "r = high.rolling(window=5, center=True).apply(f, raw=True).shift(2)",
    "r = high.rolling(4, center=True).max().shift(1)",
    "r = high.rolling(5, center=True).max().shift(3)",
])
def test_centered_window_shifted_past_its_reach_is_safe(code):
    assert "centered_window" not in rules(code)


@pytest.mark.parametrize("code", [
    "r = high.rolling(5, center=True).max()",
    "r = high.rolling(5, center=True).max().shift(1)",
    "r = high.rolling(n, center=True).max().shift(2)",
])
def test_centered_window_still_flagged(code):
    assert "centered_window" in rules(code)


def test_iloc_last_row_inside_a_type_check_is_not_absolute_position():
    code = (
        "class S:\n"
        "    def populate_entry_trend(self, df, metadata):\n"
        "        if isinstance(df['sma'].iloc[-1], float):\n"
        "            df['enter_long'] = df['close'] > df['sma']\n"
        "        last = df['close'].iloc[-1]\n"
        "        return df\n")
    found = [f for f in scan_code(code) if f.rule == "absolute_position"]
    assert [f.line for f in found] == [5]


@pytest.mark.parametrize("code", [
    "from scipy.signal import filtfilt\nsmooth = filtfilt(b, a, close)",
    "import scipy.signal as sig\nsmooth = sig.sosfiltfilt(sos, close)",
    "from scipy.signal import savgol_filter\nsmooth = savgol_filter(close, 11, 2)",
    "from scipy.ndimage import gaussian_filter1d\nsmooth = gaussian_filter1d(close, sigma=3)",
    "import statsmodels.api as sm\ncycle, trend = sm.tsa.filters.hpfilter(close, lamb=1600)",
    "from statsmodels.tsa.filters.bk_filter import bkfilter\ncycle = bkfilter(close)",
    "from statsmodels.tsa.filters.cf_filter import cffilter\ncycle, trend = cffilter(close)",
    "from statsmodels.tsa.seasonal import seasonal_decompose\nres = seasonal_decompose(close, period=12)",
])
def test_two_sided_filters_are_high(code):
    f = next(f for f in scan_code(code) if f.rule == "two_sided_filter")
    assert f.severity == "high" and f.fix
    assert "two_sided_filter" in LOOKAHEAD_RULE_IDS


@pytest.mark.parametrize("code", [
    "from scipy.signal import lfilter\nsmooth = lfilter(b, a, close)",
    "import scipy.signal as sig\nsmooth = sig.sosfilt(sos, close)",
    "from statsmodels.tsa.seasonal import seasonal_decompose\nres = seasonal_decompose(close, period=12, two_sided=False)",
    "from scipy.signal import savgol_filter\nsmooth = close.rolling(30).apply(lambda w: savgol_filter(w, 11, 2)[-1])",
    "plt.plot(hpfilter(close)[1])",
])
def test_causal_filters_and_trailing_window_lambdas_not_flagged(code):
    assert "two_sided_filter" not in rules(code)


@pytest.mark.parametrize("code", [
    "signal = s.interpolate()",
    "signal = s.interpolate(method='linear')",
    "signal = s.interpolate('time')",
    "signal = s.interpolate(method='spline', order=2)",
    "signal = s.interpolate(method=chosen_method)",
    "signal = s.interpolate().rolling(5).mean()",
])
def test_interpolation_can_use_future_values(code):
    assert "interpolation" in rules(code)


@pytest.mark.parametrize("code", [
    "signal = s.interpolate(method='pad')",
    "signal = s.interpolate(method='ffill')",
    "signal = s.interpolate('ffill')",
    "print(s.interpolate())",
    "logger.info(s.interpolate(method='nearest'))",
    "signal = s.rolling(5).apply(lambda w: w.interpolate().iloc[-1])",
    "signal = s.expanding().apply(lambda w: w.interpolate(method='time').iloc[-1])",
])
def test_interpolation_skips_forward_fills_reports_and_trailing_windows(code):
    assert not rules(code) & {"interpolation", "backward_fill"}


@pytest.mark.parametrize("code", [
    "from scipy.stats import zscore\nz = zscore(close)",
    "from scipy.stats import zscore as zs\nz = zs(close, axis=0)",
    "from scipy.stats import zscore\nz = zscore(close, axis=None)",
    "from scipy import stats\nz = stats.zscore(close, nan_policy='omit')",
    "import scipy.stats as st\nz = st.zscore(momentum)",
    "import scipy.stats\nz = scipy.stats.zscore(close, 0)",
    "import scipy as sp\nz = sp.stats.zscore(close)",
])
def test_scipy_zscore_over_the_whole_sample_flagged(code):
    f = next(f for f in scan_code(code) if f.rule == "full_sample_zscore")
    assert f.severity == "medium" and f.line == 2 and "rolling" in f.fix
    assert "full_sample_zscore" in LOOKAHEAD_RULE_IDS


@pytest.mark.parametrize("code", [
    "from scipy.stats import zscore\nz = zscore(close, axis=1)",
    "from scipy.stats import zscore\nz = zscore(close, 1)",
    "from scipy.stats import zscore\nz = close.rolling(20).apply(lambda w: zscore(w)[-1])",
    "from scipy.stats import zscore\nprint(zscore(close))",
    "def zscore(x):\n    return (x - x.rolling(20).mean()) / x.rolling(20).std()\nz = zscore(close)",
    "from mylib import stats\nz = stats.zscore(close)",
])
def test_cross_sectional_windowed_or_other_zscore_not_flagged(code):
    assert "full_sample_zscore" not in rules(code)

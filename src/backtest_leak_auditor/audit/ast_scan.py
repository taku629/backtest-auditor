"""Static AST scan for common look-ahead / leakage red flags.

Static findings are *hints*; the dynamic tests are the proof. Severity is set
so that patterns that are almost always bugs (negative shifts, centred windows,
backward fills) block the loop, while softer smells only warn.
"""
from __future__ import annotations

import ast
import io
import re
import tokenize
from dataclasses import dataclass


@dataclass
class Finding:
    rule: str
    line: int
    snippet: str
    severity: str
    message: str
    fix: str

    def to_dict(self) -> dict:
        return self.__dict__.copy()


# Single source of truth for static AST rules (rule id -> severity + one-line description).
# Every Finding emitted by scan_code() looks up its severity here so --list-rules cannot drift.
STATIC_RULES: dict[str, dict[str, str]] = {
    "negative_shift": {
        "severity": "critical",
        "description": ".shift() with a negative period pulls future rows into row t.",
    },
    "negative_pct_change": {
        "severity": "critical",
        "description": ".pct_change() with a negative period pulls future rows into row t.",
    },
    "negative_diff": {
        "severity": "critical",
        "description": ".diff() with a negative period pulls future rows into row t.",
    },
    "negative_roll": {
        "severity": "critical",
        "description": "np.roll() with a negative shift pulls future rows into row t.",
    },
    "future_bar_index": {
        "severity": "critical",
        "description": "Backtrader positive line index (e.g. self.data.close[1], .get(ago=1)) reads future bars.",
    },
    "syntax_error": {
        "severity": "critical",
        "description": "File could not be parsed as valid Python.",
    },
    "centered_window": {
        "severity": "high",
        "description": "rolling(center=True) averages over future observations.",
    },
    "backward_fill": {
        "severity": "high",
        "description": ".bfill() / .backfill() / method='bfill'|'nearest' copies future values backwards in time.",
    },
    "forward_asof_merge": {
        "severity": "high",
        "description": "merge_asof(direction='forward'|'nearest') can join a row from after time t onto row t.",
    },
    "two_sided_filter": {
        "severity": "high",
        "description": "Two-sided / zero-phase filter (filtfilt, savgol_filter, hpfilter, bkfilter, seasonal_decompose) reads future rows.",
    },
    "survivor_universe": {
        "severity": "high",
        "description": "dropna(axis=1) keeps only tickers with a complete history (survivorship bias).",
    },
    "absolute_position": {
        "severity": "high",
        "description": "Absolute .iloc/.iat row index inside a freqtrade populate_* function reads a fixed candle.",
    },
    "interpolation": {
        "severity": "medium",
        "description": ".interpolate() can fill gaps using future values unless method='pad' or 'ffill'.",
    },
    "full_sample_statistic": {
        "severity": "medium",
        "description": "Unwindowed .mean()/.std()/.min()/.max()/... over the time axis uses the whole sample.",
    },
    "time_axis_rank": {
        "severity": "medium",
        "description": "DataFrame.rank() without axis=1 ranks down the time axis against future values.",
    },
    "time_axis_demean": {
        "severity": "medium",
        "description": "X - X.mean() or X.sub(X.mean(), axis=1) normalises rows with a full-sample column statistic.",
    },
    "full_sample_imputation": {
        "severity": "medium",
        "description": "fillna(X.mean()/median()) imputes gaps with a statistic of the whole sample.",
    },
    "resample_start_label": {
        "severity": "medium",
        "description": "Start-labelled resample (e.g. 'MS', '1h') carries end-of-bin values onto the bin start.",
    },
    "period_transform": {
        "severity": "medium",
        "description": "groupby(<period>).transform(...) broadcasts full-period aggregates onto earlier rows.",
    },
    "reversed_time_window": {
        "severity": "medium",
        "description": "Order-sensitive window or shift on a newest-first (reversed) time index reads the future.",
    },
    "pooled_quantile": {
        "severity": "medium",
        "description": "pd.qcut() / .quantile() / .median() on a stacked panel pools breakpoints across all dates.",
    },
    "full_sample_scaler": {
        "severity": "medium",
        "description": "scikit-learn scaler or imputer fitted on an unsliced series learns statistics from future rows.",
    },
    "full_sample_zscore": {
        "severity": "medium",
        "description": "scipy.stats.zscore() standardises every row with the mean and std of the whole sample.",
    },
    "plain_merge": {
        "severity": "medium",
        "description": "Plain .merge() inside a freqtrade populate_* function may leak unclosed higher-timeframe candles.",
    },
    "future_label": {
        "severity": "medium",
        "description": "Negative shift/pct_change/diff building a supervised label (safe only with walk-forward fitting).",
    },
    "cheat_on_close": {
        "severity": "medium",
        "description": "Cheat-on-close fills (backtrader set_coc(True) / BackBroker(coc=True), backtesting.py Backtest(trade_on_close=True)) fill at the close that produced the signal.",
    },
    "shuffled_split": {
        "severity": "medium",
        "description": "train_test_split without shuffle=False, KFold(shuffle=True) or ShuffleSplit mixes future rows "
                       "into the training set.",
    },
}


def _finding(rule: str, line: int, snippet: str, message: str, fix: str) -> Finding:
    return Finding(rule, line, snippet, STATIC_RULES[rule]["severity"], message, fix)


def _neg_const(node: ast.AST | None) -> bool:
    if node is None:
        return False
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub) and isinstance(node.operand, ast.Constant):
        return isinstance(node.operand.value, (int, float)) and node.operand.value > 0
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value < 0
    return False


def _kw(call: ast.Call, name: str):
    for k in call.keywords:
        if k.arg == name:
            return k.value
    return None


def _is_true(node) -> bool:
    return isinstance(node, ast.Constant) and node.value is True


def _chain_names(node: ast.AST) -> list[str]:
    """Method names along an attribute/call chain, e.g. x.rolling(5).mean() -> [mean, rolling]."""
    names = []
    cur = node
    while True:
        if isinstance(cur, ast.Call):
            cur = cur.func
        elif isinstance(cur, ast.Attribute):
            names.append(cur.attr)
            cur = cur.value
        elif isinstance(cur, ast.Subscript):
            cur = cur.value
        else:
            break
    return names


WINDOW_METHODS = {"rolling", "expanding", "ewm", "groupby", "resample", "cummax", "cummin", "cumsum"}
FULL_SAMPLE_STATS = {"mean", "std", "var", "median", "min", "max", "quantile", "sum", "skew", "kurt"}
NUMPY_FULL_SAMPLE_STATS = {"mean", "std", "var", "median", "min", "max", "nanmean", "nanstd", "percentile", "quantile"}

# Calls whose arguments only report a number (printed, logged, plotted, or bounds of a date index), so a
# full-sample statistic inside them cannot reach a signal.
REPORT_FUNCS = {"print", "date_range", "bdate_range", "period_range", "timedelta_range"}
REPORT_METHODS = {"plot", "hist", "bar", "barh", "scatter", "set_xlim", "set_ylim", "set_xlabel", "set_ylabel",
                  "set_title", "title", "suptitle", "xlim", "ylim", "axhline", "axvline", "text", "annotate",
                  "debug", "info", "warning", "warn", "error", "critical", "exception", "format",
                  "date_range", "bdate_range", "period_range", "timedelta_range"}
ROLLING_APPLY = {"apply", "agg", "aggregate"}
TRAILING_WINDOWS = {"rolling", "expanding", "ewm", "resample"}


def _parents(tree: ast.AST) -> dict[int, ast.AST]:
    return {id(c): p for p in ast.walk(tree) for c in ast.iter_child_nodes(p)}


def _in_report_or_window(node: ast.AST, parents: dict[int, ast.AST]) -> bool:
    """True when `node` only feeds a report (print, logging, an f-string, a plot, the bounds of a date_range) or is
    computed inside a lambda that rolling(...)/expanding(...).apply() calls on each window. Stops at the enclosing
    statement, so `z = x - x.mean()` on the next line is still flagged."""
    child, cur = node, parents.get(id(node))
    while cur is not None and not isinstance(cur, ast.stmt):
        if isinstance(cur, ast.FormattedValue):
            return not _feeds_query(cur, parents)
        if isinstance(cur, ast.Call) and child is not cur.func:
            f = cur.func
            if isinstance(f, ast.Name) and f.id in REPORT_FUNCS:
                return True
            if isinstance(f, ast.Attribute) and f.attr in REPORT_METHODS:
                return True
        if isinstance(cur, ast.Lambda):
            call = parents.get(id(cur))
            if isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute) \
                    and call.func.attr in ROLLING_APPLY \
                    and any(c in TRAILING_WINDOWS for c in _chain_names(call.func.value)):
                return True
        child, cur = cur, parents.get(id(cur))
    return False


def _feeds_query(node: ast.AST, parents: dict[int, ast.AST]) -> bool:
    """True when an f-string value ends up in df.query(...) / df.eval(...), where it filters rows."""
    cur = parents.get(id(node))
    while cur is not None and not isinstance(cur, ast.stmt):
        if isinstance(cur, ast.Call) and isinstance(cur.func, ast.Attribute) and cur.func.attr in ("query", "eval"):
            return True
        cur = parents.get(id(cur))
    return False


def _centered_reach(call: ast.Call) -> int | None:
    """How many rows past t a rolling(w, center=True) window reads: (w - 1) // 2, or None if w is not a literal."""
    w = call.args[0] if call.args else _kw(call, "window")
    if isinstance(w, ast.Constant) and isinstance(w.value, int) and not isinstance(w.value, bool) and w.value > 0:
        return (w.value - 1) // 2
    return None


def _later_shift(call: ast.Call, parents: dict[int, ast.AST]) -> int:
    """Largest literal .shift(k) applied further along the same method chain as `call` (0 if none)."""
    best, cur = 0, parents.get(id(call))
    while isinstance(cur, (ast.Attribute, ast.Call, ast.Subscript)):
        if isinstance(cur, ast.Call) and isinstance(cur.func, ast.Attribute) and cur.func.attr == "shift":
            k = cur.args[0] if cur.args else _kw(cur, "periods")
            if isinstance(k, ast.Constant) and isinstance(k.value, int) and not isinstance(k.value, bool):
                best = max(best, k.value)
        cur = parents.get(id(cur))
    return best


LABEL_NAME = re.compile(r"^(y|y_\w+|\w+_y|targets?|labels?|\w+_(targets?|labels?)|(targets?|labels?)_\w+)$",
                        re.IGNORECASE)
LABEL_FUNC = re.compile(r"(^get_y$|label|target)", re.IGNORECASE)   # get_y, make_labels, set_freqai_targets, ...


def _is_label_target(t: ast.AST) -> bool:
    """y = ..., target = ..., df["label"] = ..., dataframe["&-s_close"] = ... (FreqAI target columns start with &)."""
    if isinstance(t, ast.Name):
        return bool(LABEL_NAME.match(t.id))
    if isinstance(t, ast.Attribute):
        return bool(LABEL_NAME.match(t.attr))
    if isinstance(t, ast.Subscript):
        key = t.slice
        if isinstance(key, ast.Constant) and isinstance(key.value, str):
            return key.value.startswith("&") or bool(LABEL_NAME.match(key.value))
    if isinstance(t, (ast.Tuple, ast.List)):
        return any(_is_label_target(e) for e in t.elts)
    return False


def _label_context_calls(tree: ast.AST) -> set[int]:
    """ids of the calls that build a supervised-learning label: inside a function named like get_y / *label* /
    *target* (FreqAI's set_freqai_targets), or on the right-hand side of an assignment to a label-like name."""
    ids: set[int] = set()
    for n in ast.walk(tree):
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and LABEL_FUNC.search(n.name):
            ids |= {id(c) for c in ast.walk(n) if isinstance(c, ast.Call)}
        elif isinstance(n, (ast.Assign, ast.AnnAssign)) and n.value is not None:
            targets = n.targets if isinstance(n, ast.Assign) else [n.target]
            if any(_is_label_target(t) for t in targets):
                ids |= {id(c) for c in ast.walk(n.value) if isinstance(c, ast.Call)}
    return ids


def scan_code(code: str) -> list[Finding]:
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return [_finding("syntax_error", e.lineno or 0, str(e.text or "").strip(),
                         f"Code does not parse: {e.msg}", "Return valid Python.")]
    lines = code.splitlines()

    def snip(n: ast.AST) -> str:
        ln = getattr(n, "lineno", 0)
        return lines[ln - 1].strip() if 0 < ln <= len(lines) else ""

    out: list[Finding] = []
    label_calls = _label_context_calls(tree)
    numpy_aliases = {
        alias.asname or alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for alias in node.names
        if alias.name == "numpy"
    }
    parents = _parents(tree)
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
            continue
        attr = node.func.attr
        first = node.args[0] if node.args else None

        if attr in ("shift", "pct_change", "diff"):
            periods = first if first is not None else _kw(node, "periods")
            if _neg_const(periods) and id(node) in label_calls:
                out.append(_finding(
                    "future_label", node.lineno, snip(node),
                    f".{attr}() with a negative period builds a training label from future rows. That is how "
                    "supervised targets are made, and it is safe only if the model is fitted on rows whose label "
                    "was already known at the time (walk-forward). Used as a signal, or with a model fitted on the "
                    "whole sample, it is a look-ahead leak.",
                    "Fit only on rows up to t - n before predicting at t (expanding or rolling walk-forward, dropping "
                    "the last n labelled rows before each fit), and never use this column as a signal itself."))
            elif _neg_const(periods):
                out.append(_finding(
                    f"negative_{attr}", node.lineno, snip(node),
                    f".{attr}() with a negative period pulls FUTURE rows into row t.",
                    f"Use a non-negative period (e.g. .{attr}(1)); the engine already trades at t+1."))

        if attr == "roll" and isinstance(node.func.value, ast.Name) and node.func.value.id in ("np", "numpy"):
            shift = node.args[1] if len(node.args) > 1 else _kw(node, "shift")
            if _neg_const(shift):
                out.append(_finding(
                    "negative_roll", node.lineno, snip(node),
                    "np.roll() with a negative shift pulls FUTURE rows into row t.",
                    "Use a lag such as .shift(1), which leaves NaN at the start instead of wrapping rows around."))

        if (
            isinstance(node.func.value, ast.Name)
            and node.func.value.id in numpy_aliases
            and attr in NUMPY_FULL_SAMPLE_STATS
        ):
            axis = _kw(node, "axis")
            axis_is_zero = isinstance(axis, ast.Constant) and axis.value == 0
            axis_is_omitted = axis is None
            data_arg = node.args[0] if node.args else None
            required_args = 2 if attr in {"percentile", "quantile"} else 1
            valid_arity = len(node.args) >= required_args and (
                attr in {"percentile", "quantile"} or len(node.args) == 1
            )
            if (
                data_arg is not None
                and valid_arity
                and (axis_is_omitted or axis_is_zero)
                and not isinstance(data_arg, (ast.List, ast.Tuple, ast.Set))
                and not _in_report_or_window(node, parents)
            ):
                out.append(_finding(
                    "full_sample_statistic", node.lineno, snip(node),
                    f"numpy.{attr}() over the time axis uses the whole sample, including the future.",
                    f"Use a trailing estimate (for example, an expanding or rolling {attr}) "
                    "or a cross-sectional one (axis=1)."))

        reach = _centered_reach(node) if attr == "rolling" and _is_true(_kw(node, "center")) else None
        if attr == "rolling" and _is_true(_kw(node, "center")) and (reach is None or _later_shift(node, parents) < reach):
            out.append(_finding(
                "centered_window", node.lineno, snip(node),
                "rolling(center=True) averages over future observations.",
                "Use a trailing window: rolling(n) without center=True."))

        if attr in ("bfill", "backfill"):
            out.append(_finding(
                "backward_fill", node.lineno, snip(node),
                f".{attr}() copies future values backwards in time.",
                "Use .ffill() (or leave NaN) so row t only sees data up to t."))
        if attr in ("fillna", "reindex", "interpolate"):
            method = _const(_kw(node, "method") or (first if attr == "interpolate" else None))
            if attr == "interpolate" and (method in ("pad", "ffill") or _in_report_or_window(node, parents)):
                continue
            if method in ("bfill", "backfill", "nearest"):
                out.append(_finding(
                    "backward_fill", node.lineno, snip(node),
                    f"{attr}(method='{method}') fills from the future.",
                    "Use method='ffill' or no filling."))
            if attr == "interpolate":
                out.append(_finding(
                    "interpolation", node.lineno, snip(node),
                    "interpolate() uses the next valid value to fill gaps.",
                    "Use ffill() instead of interpolation."))

        if attr == "merge_asof":
            direction = _kw(node, "direction")
            if isinstance(direction, ast.Constant) and direction.value in ("forward", "nearest"):
                out.append(_finding(
                    "forward_asof_merge", node.lineno, snip(node),
                    f"merge_asof(direction='{direction.value}') can pick a row from after time t, so data "
                    "that was not known yet lands on row t.",
                    "Use direction='backward' (the default) so each row only joins data known at its time."))

        if attr == "dropna":
            axis = _kw(node, "axis")
            if axis is None and first is not None:
                axis = first
            if isinstance(axis, ast.Constant) and axis.value in (1, "columns"):
                out.append(_finding(
                    "survivor_universe", node.lineno, snip(node),
                    "dropna(axis=1) keeps only tickers with a complete history, i.e. names that "
                    "survive to the end of the sample (survivorship bias).",
                    "Build a point-in-time universe: eligible = close.notna() on each date."))

        if attr in FULL_SAMPLE_STATS:
            axis = _kw(node, "axis")
            cross_sectional = isinstance(axis, ast.Constant) and axis.value in (1, "columns")
            chain = _chain_names(node.func.value)
            windowed = any(c in WINDOW_METHODS for c in chain)
            if not cross_sectional and not windowed and node.args == [] and attr != "sum" \
                    and not _in_report_or_window(node, parents):
                out.append(_finding(
                    "full_sample_statistic", node.lineno, snip(node),
                    f".{attr}() over the time axis uses the whole sample, including the future.",
                    f"Use a trailing estimate (.rolling(n).{attr}() or .expanding().{attr}()) "
                    f"or a cross-sectional one (axis=1)."))
    out += _pandas_trap_rules(tree, snip)
    out += _scaler_rules(tree, snip)
    out += _split_rules(tree, snip)
    out += _filter_rules(tree, parents, snip)
    out += _zscore_rules(tree, parents, snip)
    out += _freqtrade_rules(tree, snip)
    out += future_bar_rules(tree, snip)
    # The generic full_sample_statistic finding is kept next to the more specific rules on purpose:
    # downstream tools (audit_cli suspect-line mapping) key on it.
    # de-duplicate (same rule on the same line)
    silenced = suppressions(code) if "leak-audit" in code.lower() else {}
    seen, uniq = set(), []
    for f in sorted(out, key=lambda f: (f.line, f.rule)):
        if (f.rule, f.line) not in seen and f.rule not in _IGNORED and not _suppressed(f, silenced):
            seen.add((f.rule, f.line))
            uniq.append(f)
    return uniq


# Rules switched off for the whole run (CLI --ignore); syntax_error can never be switched off.
_IGNORED: frozenset[str] = frozenset()


def set_ignored_rules(rules) -> frozenset[str]:
    """Switch static rules off for every later scan_code() call. Raises ValueError on an unknown id."""
    global _IGNORED
    wanted = {r.strip() for r in rules if r and r.strip()}
    unknown = sorted(r for r in wanted if r not in STATIC_RULES or r == "syntax_error")
    if unknown:
        raise ValueError("unknown or non-ignorable rule id(s): " + ", ".join(unknown)
                         + " (see --list-rules)")
    _IGNORED = frozenset(wanted)
    return _IGNORED


def ignored_rules() -> list[str]:
    return sorted(_IGNORED)


# ``x = close.shift(-1)  # leak-audit: ignore[negative_shift]`` silences that rule on that line;
# a bare ``# leak-audit: ignore`` silences every static rule on the line. Only comments count, not strings.
SUPPRESS_RE = re.compile(r"#\s*leak-audit:\s*ignore(?:\[([A-Za-z0-9_,\s]*)\])?", re.IGNORECASE)


def suppressions(code: str) -> dict[int, set[str] | None]:
    """Line number -> rule ids silenced on that line (None = all rules)."""
    found: dict[int, set[str] | None] = {}
    try:
        tokens = list(tokenize.generate_tokens(io.StringIO(code).readline))
    except (tokenize.TokenError, IndentationError, SyntaxError):
        return found
    for tok in tokens:
        if tok.type != tokenize.COMMENT:
            continue
        m = SUPPRESS_RE.search(tok.string)
        if not m:
            continue
        line = tok.start[0]
        rules = None if m.group(1) is None else {r.strip() for r in m.group(1).split(",") if r.strip()}
        if rules is None or found.get(line, set()) is None:
            found[line] = None
        else:
            found[line] = found.get(line, set()) | rules
    return found


def _suppressed(f: Finding, silenced: dict[int, set[str] | None]) -> bool:
    if f.rule == "syntax_error" or f.line not in silenced:
        return False
    rules = silenced[f.line]
    return rules is None or f.rule in rules


# ----------------------------------------------------------------------------
# pandas default-axis / labelling traps (all "medium": hints for the Auditor, never blocking on their own)
# ----------------------------------------------------------------------------
# Rule ids that can explain a future_perturbation failure (for pointing at source lines).
LOOKAHEAD_RULE_IDS = {r for r in STATIC_RULES if r != "syntax_error"}

ROW_AXIS = (0, "index", "rows")
COL_AXIS = (1, "columns")
REDUCERS = {"mean", "std", "median", "var"}
TIME_WINDOWS = {"rolling", "expanding", "ewm", "groupby", "resample"}
START_ANCHORED = re.compile(r"^\d*(MS|BMS|SMS|(B?(QS|AS|YS))(-[A-Z]{3})?)$")
INTRADAY_RULE = re.compile(r"^\d*(min|T|h|H|s|S)$")   # left-labelled by default, like the start-anchored rules
RESAMPLE_AGGS = {"last", "max", "min", "mean", "median", "sum", "std", "var", "ohlc", "nunique", "count", "prod",
                 "quantile"}
PERIOD_AGGS = {"last", "max", "min", "mean", "median", "sum", "std", "var", "nunique", "count", "prod", "idxmax",
               "idxmin", "quantile", "size", "nth"}
PERIOD_ATTRS = {"to_period", "month", "year", "quarter", "week", "weekofyear", "isocalendar", "dayofyear", "is_month_end"}
ORDER_SENSITIVE = {"rolling", "expanding", "ewm", "cumsum", "cummax", "cummin", "cumprod", "ffill", "pad", "shift",
                   "pct_change", "diff"}


def _const(node):
    return node.value if isinstance(node, ast.Constant) else None


def _axis_of(call: ast.Call, positional: int | None = None):
    """'absent', or the constant axis value (None when it is not a constant)."""
    a = _kw(call, "axis")
    if a is None and positional is not None and len(call.args) > positional:
        a = call.args[positional]
    if a is None:
        return "absent"
    return _const(a)


def _chain_nodes(node: ast.AST) -> list[ast.AST]:
    """Nodes along a call/attribute/subscript chain from outermost to the base expression (inclusive)."""
    out = [node]
    cur = node
    while True:
        if isinstance(cur, ast.Call):
            cur = cur.func
        elif isinstance(cur, ast.Attribute):
            cur = cur.value
        elif isinstance(cur, ast.Subscript):
            cur = cur.value
        else:
            break
        out.append(cur)
    return out


def _base_name(node: ast.AST) -> str | None:
    b = _chain_nodes(node)[-1]
    return b.id if isinstance(b, ast.Name) else None


def _time_reducer(node: ast.AST):
    """X.mean()/std()/median()/var() reduced over the time axis (no axis / axis=0), not windowed. Returns X."""
    if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in REDUCERS):
        return None
    if node.args or _axis_of(node) not in ("absent",) + ROW_AXIS:
        return None
    if any(c in TIME_WINDOWS for c in _chain_names(node.func.value)):
        return None
    return node.func.value


def _is_reversal(n: ast.AST) -> bool:
    if isinstance(n, ast.Subscript) and isinstance(n.slice, ast.Slice):
        st = n.slice.step
        return (n.slice.lower is None and n.slice.upper is None and st is not None and _neg_const(st)
                and ((isinstance(st, ast.UnaryOp) and st.operand.value == 1) or _const(st) == -1))
    if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "sort_index":
        return _const(_kw(n, "ascending")) is False
    return False


def _is_order_reset(n: ast.AST) -> bool:
    return (isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "sort_index"
            and _const(_kw(n, "ascending")) is not False)


def _reversed_parity(expr: ast.AST, reversed_names: set[str]) -> bool:
    """True when expr is a time-reversed frame: odd number of reversals since the last re-sort."""
    flips = 0
    for n in _chain_nodes(expr):
        if _is_order_reset(n):
            return flips % 2 == 1
        if _is_reversal(n):
            flips += 1
    b = _chain_nodes(expr)[-1]
    if isinstance(b, ast.Name) and b.id in reversed_names:
        flips += 1
    return flips % 2 == 1


def _period_key(expr: ast.AST, assigned: dict) -> bool:
    if isinstance(expr, ast.Name) and expr.id in assigned:
        expr = assigned[expr.id]
    for n in ast.walk(expr):
        if isinstance(n, ast.Attribute) and n.attr in PERIOD_ATTRS:
            return True
        if (isinstance(n, ast.Call) and getattr(n.func, "attr", getattr(n.func, "id", None)) == "Grouper"
                and _kw(n, "freq") is not None):
            return True
    return False


def _pandas_trap_rules(tree: ast.AST, snip) -> list[Finding]:
    out: list[Finding] = []
    # one-level name resolution, in source order (good enough for strategy functions)
    assigned: dict[str, ast.AST] = {}
    reversed_names: set[str] = set()
    stacked_names: set[str] = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name):
            assigned[n.targets[0].id] = n.value
    for name, val in assigned.items():
        if _reversed_parity(val, set()):
            reversed_names.add(name)
        if _pooled_panel(val, set()):
            stacked_names.add(name)

    def add(rule, node, message, fix):
        out.append(_finding(rule, node.lineno, snip(node), message, fix))

    for node in ast.walk(tree):
        # X - X.mean(), (X - X.mean()) / X.std()
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Sub, ast.Div)):
            recv = _time_reducer(node.right)
            if recv is not None:
                key = ast.dump(recv)
                # X itself must appear on the left, not only inside another reduction (book.mean() / book.std())
                parents = {id(c): p for p in ast.walk(node.left) for c in ast.iter_child_nodes(p)}
                if any(ast.dump(s) == key and not (isinstance(parents.get(id(s)), ast.Attribute)
                                                    and parents[id(s)].attr in FULL_SAMPLE_STATS)
                       for s in ast.walk(node.left)):
                    add("time_axis_demean", node,
                        f"`{ast.unparse(node.right)}` is a per-column statistic over the WHOLE sample (pandas reduces "
                        "over the time axis by default), so every row is normalised with future data.",
                        "For a cross-sectional normalisation use X.sub(X.mean(axis=1), axis=0).div(X.std(axis=1), axis=0); "
                        "for a per-ticker one use trailing stats: X.rolling(n).mean() / X.expanding(min_periods=n).std().")
        if not (isinstance(node, ast.Call)):
            continue
        fname = node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", None)
        first = node.args[0] if node.args else None

        # DataFrame.rank() over the time axis
        if fname == "rank" and isinstance(node.func, ast.Attribute):
            recv = node.func.value
            ax = _axis_of(node, positional=0)
            transposed = (isinstance(recv, ast.Attribute) and recv.attr == "T") or (
                isinstance(recv, ast.Call) and isinstance(recv.func, ast.Attribute) and recv.func.attr == "transpose")
            windowed = any(c in {"rolling", "expanding", "groupby", "resample"} for c in _chain_names(recv))
            row_select = (isinstance(recv, ast.Subscript) and isinstance(recv.value, ast.Attribute)
                          and recv.value.attr in ("iloc", "loc", "xs") and not isinstance(recv.slice, (ast.Slice, ast.Tuple)))
            if not transposed and not windowed and not row_select and (ax == "absent" or ax in ROW_AXIS):
                add("time_axis_rank", node,
                    ("DataFrame.rank() without axis ranks DOWN each column (axis=0): every value is ranked against "
                     "the ticker's whole history, including the future." if ax == "absent" else
                     "rank(axis=0) ranks each value against the ticker's whole history, including the future."),
                    "Rank across tickers on each date with .rank(axis=1, pct=True); for a time-series percentile use "
                    "a trailing window, e.g. X.rolling(252, min_periods=60).rank(pct=True).")

        # X.sub(X.mean(), axis=1) / X.div(X.std()) : aligns a per-column (time) statistic onto every row
        if fname in ("sub", "subtract", "div", "divide", "truediv") and first is not None:
            recv = _time_reducer(first)
            ax = _axis_of(node, positional=1)
            if recv is not None and (ax == "absent" or ax in COL_AXIS):
                add("time_axis_demean", node,
                    f"`{ast.unparse(first)}` reduces over the time axis (one number per ticker from the WHOLE sample); "
                    f".{fname}(..., axis=1) then applies it to every date, so past rows use future data.",
                    f"Cross-sectional: X.{fname}(X.{first.func.attr}(axis=1), axis=0). Per ticker: use a trailing "
                    f"estimate, X.{fname}(X.expanding(min_periods=n).{first.func.attr}()).")

        # X.fillna(X.mean()) : imputation with a full-sample statistic
        if fname == "fillna" and first is not None and _time_reducer(first) is not None:
            add("full_sample_imputation", node,
                f"fillna({ast.unparse(first)}) imputes every gap with a per-ticker statistic of the WHOLE sample, "
                "including values observed after the gap.",
                "Leave the value NaN (rank/where will skip it), impute cross-sectionally with "
                "X.T.fillna(X.mean(axis=1)).T, or use a trailing estimate (X.fillna(X.expanding().mean().shift(1))).")

        # resample('MS').last(): start-labelled bins carry end-of-period data
        if isinstance(node.func, ast.Attribute):
            inner = node.func.value
            agg_ok = fname in RESAMPLE_AGGS or (fname in ("agg", "aggregate", "apply") and first is not None
                                                and _const(first) in RESAMPLE_AGGS)
            if (agg_ok and isinstance(inner, ast.Call) and isinstance(inner.func, ast.Attribute)
                    and inner.func.attr == "resample"):
                rule_arg = inner.args[0] if inner.args else _kw(inner, "rule")
                rs = _const(rule_arg)
                label = _const(_kw(inner, "label"))
                if isinstance(rs, str) and INTRADAY_RULE.match(rs) and label != "right":
                    add("resample_start_label", node,
                        f"resample('{rs}') labels each bin with its START time, but .{fname}() summarises the whole "
                        "bin; merged back onto shorter candles, the bin's final value is visible from its first candle.",
                        f"Pass label='right' (and closed='right'), e.g. resample('{rs}', label='right'), or shift the "
                        "resampled series one bin before merging it back. In freqtrade, use the informative pair helpers.")
                if isinstance(rs, str) and START_ANCHORED.match(rs) and label != "right":
                    add("resample_start_label", node,
                        f"resample('{rs}') labels each bin with the period START, but .{fname}() summarises the whole "
                        "period; after reindex/ffill the end-of-period value is visible from the first day.",
                        "Use an end-labelled rule (resample('ME'/'BME'/'QE'/'YE'/'W-FRI')), or shift the result one "
                        "bin (.shift(1)) before mapping it back to daily dates, or pass label='right', closed='right'.")

        # groupby(<period key>).transform('last'/'max'/'mean'...)
        if fname == "transform" and isinstance(node.func, ast.Attribute) and first is not None \
                and _const(first) in PERIOD_AGGS:
            g = node.func.value
            if isinstance(g, ast.Call) and isinstance(g.func, ast.Attribute) and g.func.attr == "groupby":
                key = g.args[0] if g.args else _kw(g, "by")
                if key is not None and _period_key(key, assigned):
                    add("period_transform", node,
                        f"groupby(<period>).transform('{_const(first)}') gives EVERY day of the period a value that "
                        "depends on the whole period, including days after it.",
                        "Use transform('first') (the value known on the period's first day), or a causal "
                        "cumulative version (groupby(...).cummax()/cumsum(), expanding()), or shift the period "
                        "aggregate by one period before broadcasting it.")

        # sort_index(ascending=False) / .iloc[::-1] followed by an order-sensitive window
        if fname in ORDER_SENSITIVE and isinstance(node.func, ast.Attribute):
            if _reversed_parity(node.func.value, reversed_names):
                add("reversed_time_window", node,
                    f".{fname}() runs on a newest-first (time-reversed) frame, so each 'trailing' window or "
                    "cumulative value is computed from FUTURE rows.",
                    f"Keep the index ascending (sort_index()) before .{fname}(); trailing windows must end at row t.")

        # pooled quantiles on a stacked panel
        if fname in ("qcut",) and first is not None and _pooled_panel(first, stacked_names):
            add("pooled_quantile", node,
                "pd.qcut on a stacked (date x ticker) panel computes breakpoints from all dates at once, "
                "including the future.",
                "Bucket each date separately: X.rank(axis=1, pct=True), or "
                "stacked.groupby(level=0).transform(lambda s: pd.qcut(s, 5, labels=False)).")
        if fname in ("quantile", "median") and isinstance(node.func, ast.Attribute):
            recv = node.func.value
            if _pooled_panel(recv, stacked_names):
                add("pooled_quantile", node,
                    f".{fname}() on a stacked panel pools observations from every date (and, after "
                    "groupby(ticker), the ticker's full history), so the threshold uses future data.",
                    "Use per-date (cross-sectional) quantiles: X.quantile(q, axis=1) or "
                    "stacked.groupby(level=0).quantile(q); for a per-ticker threshold use "
                    "X.expanding(min_periods=n).quantile(q).shift(1).")
    return out


def _pooled_panel(expr: ast.AST, stacked_names: set[str]) -> bool:
    """expr is a stacked / flattened panel not regrouped by date (groupby(level=0))."""
    nodes = _chain_nodes(expr)
    for n in nodes:
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "groupby":
            lvl = _const(_kw(n, "level"))
            if lvl == 0 or (isinstance(lvl, str) and "date" in lvl.lower()):
                return False
    names = [n.func.attr for n in nodes if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)]
    if any(a in ("stack", "melt", "ravel", "flatten") for a in names):
        return True
    b = nodes[-1]
    return isinstance(b, ast.Name) and b.id in stacked_names


# ----------------------------------------------------------------------------
# backtrader line indexing (audit/adapters.py): line[1] is the NEXT bar
# ----------------------------------------------------------------------------
def _pos_int(node) -> int:
    if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.UAdd) and isinstance(node.operand, ast.Constant):
        return node.operand.value if isinstance(node.operand.value, int) else 0
    return 0


def _rooted_at_self(node) -> bool:
    while isinstance(node, (ast.Attribute, ast.Subscript, ast.Call)):
        node = node.func if isinstance(node, ast.Call) else node.value
    return isinstance(node, ast.Name) and node.id == "self"


def future_bar_rules(tree: ast.Module, snip) -> list[Finding]:
    """In a module importing backtrader: ``self.<line>[k]`` with k > 0, ``.get(ago=k>0)``, ``.date(k>0)``."""
    def imports(root: str) -> bool:
        return any((isinstance(n, ast.Import) and any(a.name.split(".")[0] == root for a in n.names)) or
                   (isinstance(n, ast.ImportFrom) and (n.module or "").split(".")[0] == root)
                   for n in ast.walk(tree))

    uses_bt = imports("backtrader")
    uses_backtesting = imports("backtesting")
    if not uses_bt and not uses_backtesting:
        return []
    out = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", None)
        cheat = uses_bt and ((name == "set_coc" and bool(node.args) and _is_true(node.args[0])) or
                             (name == "BackBroker" and _is_true(_kw(node, "coc"))))
        if cheat:
            out.append(_finding(
                "cheat_on_close", node.lineno, snip(node),
                "backtrader cheat-on-close fills a market order at the close of the same bar whose close "
                "produced the signal; a live system cannot decide with that close and trade at it.",
                "Turn cheat-on-close off (set_coc(False)) so orders fill at the next bar, or use "
                "cheat-on-open with next_open() to trade at the next open."))
        if uses_backtesting and name == "Backtest" and _is_true(_kw(node, "trade_on_close")):
            out.append(_finding(
                "cheat_on_close", node.lineno, snip(node),
                "backtesting.py trade_on_close=True fills a market order at the close of the same bar whose "
                "close produced the signal; a live system cannot decide with that close and trade at it.",
                "Drop trade_on_close (or set it False) so orders fill at the next bar's open."))
    if not uses_bt:
        return out

    for cls in (n for n in ast.walk(tree) if isinstance(n, ast.ClassDef)):
        for node in ast.walk(cls):
            k, what = 0, ""
            if isinstance(node, ast.Subscript) and _rooted_at_self(node.value):
                inner = node.value
                if isinstance(inner, ast.Attribute) and inner.attr in ("datas", "dnames"):
                    continue          # self.datas[1] is the second feed, not the future
                k, what = _pos_int(node.slice), f"[{_pos_int(node.slice)}]"
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and _rooted_at_self(node.func):
                if node.func.attr == "get":
                    k = _pos_int(_kw(node, "ago") or (node.args[0] if node.args else None))
                    what = f".get(ago={k})"
                elif node.func.attr in ("date", "datetime", "time"):
                    k = _pos_int(node.args[0] if node.args else _kw(node, "ago"))
                    what = f".{node.func.attr}({k})"
            if k > 0:
                out.append(_finding(
                    "future_bar_index", node.lineno, snip(node),
                    f"backtrader line index {what} reads {k} bar(s) AHEAD ([0] is the current bar, [-1] the "
                    f"previous one); with preloaded data backtrader returns the future value.",
                    "Use [0] (current bar) or negative indices ([-1], [-2]) only."))
    return out


# ----------------------------------------------------------------------------
# scikit-learn scalers fitted on the whole history
# ----------------------------------------------------------------------------
SCALER_CLASSES = {
    "MinMaxScaler",
    "StandardScaler",
    "RobustScaler",
    "MaxAbsScaler",
    "QuantileTransformer",
    "PowerTransformer",
    "SimpleImputer",
    "KNNImputer",
    "IterativeImputer",
}
SCALE_FUNCS = {"minmax_scale", "scale", "robust_scale", "maxabs_scale", "quantile_transform", "power_transform"}


def _callee_name(call: ast.Call) -> str | None:
    f = call.func
    if isinstance(f, ast.Name):
        return f.id
    if isinstance(f, ast.Attribute):
        return f.attr
    return None


def _module_is_preprocessing(node: ast.AST) -> bool:
    """preprocessing.scale(...) or sklearn.preprocessing.scale(...)."""
    return (isinstance(node, ast.Name) and node.id == "preprocessing") or \
        (isinstance(node, ast.Attribute) and node.attr == "preprocessing")


def _sliced(arg: ast.AST | None) -> bool:
    """x[:n], x.iloc[:n], x.loc[a:b] ... a fit on an explicit window is a training-window fit, not a leak."""
    while isinstance(arg, ast.Attribute):  # x[:n].values
        arg = arg.value
    return isinstance(arg, ast.Subscript) and isinstance(arg.slice, ast.Slice)


def _scaler_rules(tree: ast.AST, snip) -> list[Finding]:
    scalers: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call) \
                and _callee_name(node.value) in SCALER_CLASSES:
            scalers |= {t.id for t in node.targets if isinstance(t, ast.Name)}
    out: list[Finding] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        name = _callee_name(node)
        first = node.args[0] if node.args else None
        if isinstance(node.func, ast.Attribute) and name in ("fit_transform", "fit"):
            recv = node.func.value
            is_scaler = (isinstance(recv, ast.Name) and recv.id in scalers) or \
                (isinstance(recv, ast.Call) and _callee_name(recv) in SCALER_CLASSES)
            if is_scaler and first is not None and not _sliced(first):
                out.append(_finding(
                    "full_sample_scaler", node.lineno, snip(node),
                    f"A scikit-learn scaler or imputer .{name}() on the whole series can learn "
                    f"from future rows too.",
                    "Scale with a trailing window (e.g. (x - x.rolling(n).min()) / "
                    "(x.rolling(n).max() - x.rolling(n).min())), or fit only on a past training slice."))
        elif name in SCALE_FUNCS and first is not None and not _sliced(first) \
                and (isinstance(node.func, ast.Name) or _module_is_preprocessing(node.func.value)):
            out.append(_finding(
                "full_sample_scaler", node.lineno, snip(node),
                f"{name}() rescales using statistics of the whole series, including future rows.",
                "Use a trailing window, or fit a scaler on a past training slice only."))
    return out


# ----------------------------------------------------------------------------
# scikit-learn splits that shuffle the time axis
# ----------------------------------------------------------------------------
SHUFFLING_FOLDS = {"KFold", "StratifiedKFold", "GroupKFold", "RepeatedKFold", "RepeatedStratifiedKFold"}
SHUFFLE_SPLITTERS = {"ShuffleSplit", "StratifiedShuffleSplit", "GroupShuffleSplit"}


def _is_false(node) -> bool:
    return isinstance(node, ast.Constant) and node.value is False


def _split_rules(tree: ast.AST, snip) -> list[Finding]:
    """A random split of time-ordered rows trains on rows that come after the test rows."""
    out: list[Finding] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        name = _callee_name(node)
        if name == "train_test_split":
            shuffle = _kw(node, "shuffle")
            if shuffle is None or not _is_false(shuffle):
                out.append(_finding(
                    "shuffled_split", node.lineno, snip(node),
                    "train_test_split() shuffles by default, so on time-ordered rows the model trains on data "
                    "from after the test period.",
                    "Pass shuffle=False (the test set is then the last rows), or use "
                    "sklearn.model_selection.TimeSeriesSplit."))
        elif name in SHUFFLING_FOLDS and _is_true(_kw(node, "shuffle")):
            out.append(_finding(
                "shuffled_split", node.lineno, snip(node),
                f"{name}(shuffle=True) puts later rows into the training folds of earlier test rows.",
                "Use sklearn.model_selection.TimeSeriesSplit (optionally with gap=) for time-ordered data."))
        elif name in SHUFFLE_SPLITTERS:
            out.append(_finding(
                "shuffled_split", node.lineno, snip(node),
                f"{name}() draws random train/test rows, so the model trains on data from after the test rows.",
                "Use sklearn.model_selection.TimeSeriesSplit for time-ordered data."))
    return out


# ----------------------------------------------------------------------------
# Two-sided / zero-phase signal and econometric filters
# ----------------------------------------------------------------------------
ZERO_PHASE_FILTERS = {"filtfilt", "sosfiltfilt"}
ECONOMETRIC_TWO_SIDED_FILTERS = {"hpfilter", "bkfilter", "cffilter"}
CENTERED_SMOOTHERS = {"savgol_filter", "gaussian_filter1d"}
TWO_SIDED_FILTERS = ZERO_PHASE_FILTERS | ECONOMETRIC_TWO_SIDED_FILTERS | CENTERED_SMOOTHERS


def _filter_rules(tree: ast.AST, parents: dict[int, ast.AST], snip) -> list[Finding]:
    """Zero-phase and two-sided filters combine past and future observations at every row t."""
    out: list[Finding] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or _in_report_or_window(node, parents):
            continue
        name = _callee_name(node)
        if name in ZERO_PHASE_FILTERS:
            out.append(_finding(
                "two_sided_filter", node.lineno, snip(node),
                f"{name}() runs forward and backward across the series, leaking future rows into row t.",
                "Use a causal one-sided filter (scipy.signal.lfilter or sosfilt) instead of zero-phase filtering."))
        elif name in ECONOMETRIC_TWO_SIDED_FILTERS:
            out.append(_finding(
                "two_sided_filter", node.lineno, snip(node),
                f"{name}() is a two-sided filter computed over the full sample, leaking future observations into row t.",
                "Compute a one-sided expanding-window filter up to t only, or use a trailing EMA / rolling trend."))
        elif name in CENTERED_SMOOTHERS:
            out.append(_finding(
                "two_sided_filter", node.lineno, snip(node),
                f"{name}() applies a symmetric centred window that uses observations after row t.",
                "Use a causal trailing filter (.rolling(n) / .ewm(span=n)) or run it inside .rolling(n).apply(...) taking the last element."))
        elif name == "seasonal_decompose" and not _is_false(_kw(node, "two_sided")):
            out.append(_finding(
                "two_sided_filter", node.lineno, snip(node),
                "seasonal_decompose() uses a two-sided centred moving average by default, reading future observations.",
                "Pass two_sided=False so seasonal_decompose() uses a trailing moving average."))
    return out


# ----------------------------------------------------------------------------
# scipy.stats.zscore over the whole sample
# ----------------------------------------------------------------------------
def _scipy_zscore_names(tree: ast.AST) -> set[str]:
    """Dotted names that mean scipy.stats.zscore in this module, e.g. {"zscore"} or {"st.zscore"}."""
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name == "scipy.stats" and a.asname:
                    names.add(f"{a.asname}.zscore")
                elif a.name.split(".")[0] == "scipy" and not a.asname:
                    names.add("scipy.stats.zscore")
                elif a.name == "scipy":
                    names.add(f"{a.asname}.stats.zscore")
        elif isinstance(node, ast.ImportFrom) and not node.level:
            for a in node.names:
                if node.module == "scipy.stats" and a.name == "zscore":
                    names.add(a.asname or a.name)
                elif node.module == "scipy" and a.name == "stats":
                    names.add(f"{a.asname or a.name}.zscore")
    return names


def _zscore_rules(tree: ast.AST, parents: dict[int, ast.AST], snip) -> list[Finding]:
    """zscore(x) is (x - x.mean()) / x.std() with the mean and std of all rows, later ones included."""
    names = _scipy_zscore_names(tree)
    out: list[Finding] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or ast.unparse(node.func) not in names:
            continue
        axis = node.args[1] if len(node.args) > 1 else _kw(node, "axis")
        # axis=None pools all rows and columns; any other axis than 0 may be cross-sectional
        over_time = axis is None or (isinstance(axis, ast.Constant) and axis.value in (0, None))
        if over_time and not _in_report_or_window(node, parents):
            out.append(_finding(
                "full_sample_zscore", node.lineno, snip(node),
                "scipy.stats.zscore() standardises every row with the mean and std of the whole sample, "
                "including the future.",
                "Use a trailing z-score, e.g. (x - x.rolling(n).mean()) / x.rolling(n).std(), or a "
                "cross-sectional one (axis=1)."))
    return out


# ----------------------------------------------------------------------------
# freqtrade populate_* functions (the "Common mistakes" list in freqtrade's strategy docs)
# ----------------------------------------------------------------------------
def _int_const(node: ast.AST | None) -> bool:
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        node = node.operand
    return isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool)


def _freqtrade_rules(tree: ast.AST, snip) -> list[Finding]:
    """Inside populate_indicators / populate_entry_trend / ... the whole backtest dataframe is passed at once, so an
    absolute row (iloc[-1]) or a plain merge of a longer timeframe reads candles that are not closed yet."""
    out: list[Finding] = []
    for fn in ast.walk(tree):
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)) or not fn.name.startswith("populate_"):
            continue
        type_checks = {id(c.args[0]) for c in ast.walk(fn) if isinstance(c, ast.Call) and c.args
                       and isinstance(c.func, ast.Name) and c.func.id in ("isinstance", "type")}
        for node in ast.walk(fn):
            if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Attribute) \
                    and node.value.attr in ("iloc", "iat") and id(node) not in type_checks:
                idx = node.slice
                first = idx.elts[0] if isinstance(idx, ast.Tuple) and idx.elts else idx
                if _int_const(first):
                    out.append(_finding(
                        "absolute_position", node.lineno, snip(node),
                        f"`{ast.unparse(node)}` in {fn.name}() reads one absolute row of the whole backtest "
                        "dataframe (e.g. the last candle) and applies it to every candle.",
                        "Use a column operation that only looks back (.shift(n) with n >= 0, .rolling(n)); absolute "
                        "iloc indexing is only safe in callbacks such as custom_stoploss."))
            if isinstance(node, ast.Call):
                f = node.func
                is_merge = (isinstance(f, ast.Attribute) and f.attr == "merge") or \
                           (isinstance(f, ast.Name) and f.id == "merge")
                if is_merge:
                    out.append(_finding(
                        "plain_merge", node.lineno, snip(node),
                        f"A plain merge in {fn.name}(): if it joins a longer timeframe onto shorter candles, each "
                        "candle sees the longer candle's final values before that candle has closed.",
                        "Use freqtrade's merge_informative_pair() (or @informative), which shifts the informative "
                        "candles so only closed ones are used."))
    return out

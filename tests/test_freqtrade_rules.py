"""freqtrade's "Common mistakes when developing strategies" list, as static rules."""
import pytest

from backtest_leak_auditor.audit.ast_scan import LOOKAHEAD_RULE_IDS, scan_code


def rules(code: str) -> set[str]:
    return {f.rule for f in scan_code(code)}


def populate(body: str, name: str = "populate_indicators") -> str:
    return f"class S:\n    def {name}(self, dataframe, metadata):\n        {body}\n        return dataframe\n"


@pytest.mark.parametrize("body,rule", [
    ('dataframe["shifted"] = dataframe["close"].shift(-1)', "negative_shift"),
    ('dataframe["last"] = dataframe["close"].iloc[-1]', "absolute_position"),
    ('dataframe["first"] = dataframe.iloc[0, 3]', "absolute_position"),
    ('dataframe["v"] = dataframe["close"].iat[-1]', "absolute_position"),
    ('dataframe["mean_volume"] = dataframe["volume"].mean()', "full_sample_statistic"),
    ('dataframe["h"] = dataframe.resample("1h").last()', "resample_start_label"),
    ('dataframe = dataframe.merge(inf, on="date", how="left")', "plain_merge"),
    ('dataframe = pd.merge(dataframe, inf, on="date")', "plain_merge"),
])
def test_common_mistakes_are_flagged(body, rule):
    assert rule in rules(populate(body))


@pytest.mark.parametrize("body", [
    'dataframe["mean_volume"] = dataframe["volume"].rolling(30).mean()',
    'dataframe["h"] = dataframe.resample("1h", label="right").last()',
    'dataframe = merge_informative_pair(dataframe, inf, self.timeframe, "1h", ffill=True)',
    'recent = dataframe.iloc[-30:]',
    'dataframe["prev"] = dataframe["close"].shift(1)',
])
def test_recommended_forms_pass(body):
    assert not rules(populate(body)) & {"absolute_position", "plain_merge", "resample_start_label",
                                         "full_sample_statistic", "negative_shift"}


def test_absolute_position_only_inside_populate_functions():
    code = ("class S:\n    def custom_stoploss(self, pair, trade, current_time, current_rate, current_profit, **kw):\n"
            "        df, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)\n"
            "        return df.iloc[-1]['atr']\n")
    assert "absolute_position" not in rules(code)
    assert "absolute_position" in rules(populate('x = dataframe["close"].iloc[-1]', "populate_entry_trend"))


def test_severity_and_lookahead_ids():
    f = next(f for f in scan_code(populate('x = dataframe["close"].iloc[-1]')) if f.rule == "absolute_position")
    assert f.severity == "high" and f.line == 3 and f.fix
    m = next(f for f in scan_code(populate('d = dataframe.merge(inf)')) if f.rule == "plain_merge")
    assert m.severity == "medium" and "merge_informative_pair" in m.fix
    assert {"absolute_position", "plain_merge"} <= LOOKAHEAD_RULE_IDS

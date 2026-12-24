"""--static-only: AST rules on any Python file or notebook, without running the code."""
from __future__ import annotations

import json
import sys

from backtest_leak_auditor import audit_cli

# Shaped like a freqtrade strategy: no generate_signals, imports the framework, normalises over the whole frame.
FREQTRADE_LIKE = '''from freqtrade.strategy import IStrategy
from sklearn import preprocessing


class MyStrategy(IStrategy):
    def populate_indicators(self, dataframe, metadata):
        x = dataframe[["rsi"]].values
        scaler = preprocessing.MinMaxScaler()
        dataframe["rsi_n"] = scaler.fit_transform(x)
        dataframe["mom_n"] = (dataframe["mom"] - dataframe["mom"].min()) / (dataframe["mom"].max() - dataframe["mom"].min())
        return dataframe
'''

# Would leave a marker file and exit if it were ever imported or run.
SIDE_EFFECT = '''import pathlib, sys
pathlib.Path(__file__).with_suffix(".ran").write_text("ran")
sys.exit(3)
future = close.shift(-1)
'''


def _write(tmp_path, name, code):
    p = tmp_path / name
    p.write_text(code, encoding="utf-8")
    return p


def test_finds_freqtrade_style_leaks_without_generate_signals(tmp_path, capsys):
    p = _write(tmp_path, "strategy.py", FREQTRADE_LIKE)
    assert audit_cli.main([str(p), "--static-only", "--format", "json"]) == 0      # medium only: passes at 'high'
    f = json.loads(capsys.readouterr().out)["files"][0]
    rules = {(x["rule"], x["line"]) for x in f["static_findings"]}
    assert ("full_sample_scaler", 9) in rules
    assert ("full_sample_statistic", 10) in rules
    assert f["tests"][0]["evidence"]["mode"] == "static-only"
    assert audit_cli.main([str(p), "--static-only", "--fail-on", "warning", "--format", "json"]) == 1


def test_critical_finding_fails_by_default_and_code_never_runs(tmp_path, capsys):
    p = _write(tmp_path, "script.py", SIDE_EFFECT)
    assert audit_cli.main([str(p), "--static-only"]) == 1
    out = capsys.readouterr().out
    assert "negative_shift" in out and "script.py:4" in out
    assert not p.with_suffix(".ran").exists()


def test_clean_file_passes(tmp_path, capsys):
    p = _write(tmp_path, "clean.py", "z = (x - x.rolling(20).mean()) / x.rolling(20).std()\n")
    assert audit_cli.main([str(p), "--static-only", "--fail-on", "warning"]) == 0
    assert "No red flags" in capsys.readouterr().out


def test_notebook_lines_map_to_cells(tmp_path, capsys):
    nb = {"cells": [{"cell_type": "markdown", "source": ["# notes"]},
                    {"cell_type": "code", "source": ["%matplotlib inline\n", "import pandas as pd"]},
                    {"cell_type": "code", "source": ["signal = df.close.shift(-5)\n"]}],
          "metadata": {}, "nbformat": 4, "nbformat_minor": 5}
    p = _write(tmp_path, "research.ipynb", json.dumps(nb))
    assert audit_cli.main([str(p), "--static-only", "--format", "json"]) == 1
    f = json.loads(capsys.readouterr().out)["files"][0]
    hit = next(x for x in f["static_findings"] if x["rule"] == "negative_shift")
    assert (hit["cell"], hit["cell_line"]) == (3, 1)


def test_syntax_error_is_reported(tmp_path, capsys):
    p = _write(tmp_path, "broken.py", "def f(:\n")
    assert audit_cli.main([str(p), "--static-only"]) == 1
    assert "syntax_error" in capsys.readouterr().out


def test_fix_needs_dynamic_audit(tmp_path, capsys):
    p = _write(tmp_path, "s.py", "x = 1\n")
    assert audit_cli.main([str(p), "--static-only", "--fix"]) == 2
    assert "--static-only" in capsys.readouterr().err


def test_static_only_runs_on_windows(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sys, "platform", "win32")
    p = _write(tmp_path, "s.py", "x = close.shift(-1)\n")
    assert audit_cli.main([str(p), "--static-only"]) == 1
    assert "negative_shift" in capsys.readouterr().out

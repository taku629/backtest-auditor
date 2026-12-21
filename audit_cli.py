#!/usr/bin/env python3
"""Run the audit from a checkout without installing the package.

Kept at the repository root so the GitHub Action, the pre-commit hook and ``python audit_cli.py`` keep working.
After ``pip install backtest-leak-auditor`` use the ``backtest-leak-auditor`` command instead.
"""
import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from backtest_leak_auditor.audit_cli import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())

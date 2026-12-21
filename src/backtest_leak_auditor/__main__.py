"""``python -m backtest_leak_auditor strategies/*.py`` runs the deterministic audit (same as ``backtest-leak-auditor``)."""
import sys

from backtest_leak_auditor.audit_cli import main

if __name__ == "__main__":
    sys.exit(main())

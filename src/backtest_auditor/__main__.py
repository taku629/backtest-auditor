"""``python -m backtest_auditor strategies/*.py`` runs the deterministic audit (same as ``backtest-auditor``)."""
import sys

from backtest_auditor.audit_cli import main

if __name__ == "__main__":
    sys.exit(main())

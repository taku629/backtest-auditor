# Changelog

All notable changes to this project are listed here. Versions follow [Semantic Versioning](https://semver.org/).

## [0.3.0] - Unreleased

### Added
- Installable package `backtest-auditor` with a `backtest-auditor` command and `python -m backtest_auditor`.
- `--version` flag.
- Test workflow (Python 3.10 to 3.13 on Linux, 3.12 on macOS) and a package build check.
- Release workflow that publishes to PyPI with trusted publishing when a GitHub release is published.
- CONTRIBUTING, SECURITY and issue templates.

### Changed
- The code now lives in `src/backtest_auditor/`. `python audit_cli.py` still works from a checkout, so the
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

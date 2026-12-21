# Contributing

Thanks for helping. Bug reports with a strategy that is misjudged are the most useful contribution: a false
alarm on clean code, or a leak the audit misses.

## Set up

```bash
git clone https://github.com/taku629/backtest-auditor
cd backtest-auditor
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"          # add ,app for the Streamlit demo and its tests
pytest                           # fully offline, no API key needed
```

The sandbox uses POSIX process limits, so development works on Linux and macOS (use WSL on Windows).

## Reporting a misjudged strategy

Open an issue with the "Wrong audit result" template and include:

- the smallest `generate_signals(data)` file that shows the problem,
- the command you ran and its full output,
- what you expected and why (for a false alarm: why every value at row t only uses rows up to t).

## Pull requests

- Keep each pull request to one change and add a test for it under `tests/`.
- A new leak pattern belongs in `bench/strategies/` as a labelled case (leaky `Lxx_` or clean `Cxx_`) plus,
  if the static scan should catch it, a rule in `src/backtest_leak_auditor/audit/ast_scan.py`.
- The deterministic audit must never depend on an LLM or on the network.
- Run `pytest` before you push. CI runs the same suite on Python 3.10 to 3.13.

## Releasing (maintainers)

1. Update `__version__` in `src/backtest_leak_auditor/__init__.py` and the CHANGELOG.
2. Publish a GitHub release with a `vX.Y.Z` tag. The release workflow builds and uploads to PyPI.

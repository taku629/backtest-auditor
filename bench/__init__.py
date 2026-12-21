"""LeakBench: a labelled benchmark of leaky vs clean backtest strategies."""

import os as _os
import sys as _sys

_SRC = _os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), "src")
if _SRC not in _sys.path:
    _sys.path.insert(0, _SRC)  # `python -m bench.run_bench` from a checkout, without installing

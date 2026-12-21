"""Headless run: python cli.py "buy top-decile 20-day momentum, rebalance weekly" [--live] [--out trace.json]"""
from __future__ import annotations

import argparse
import os
import sys

_SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)  # run from a checkout without installing

from backtest_leak_auditor.agents.llm import make_llm
from backtest_leak_auditor.agents.loop import run_audit_loop
from backtest_leak_auditor.data import generate_panel


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Backtest Auditor (headless)")
    ap.add_argument("hypothesis", nargs="?", default="Buy stocks whose 20-day momentum is in the top decile, "
                                                     "equal weight, rebalance weekly.")
    ap.add_argument("--live", action="store_true", help="call Nebius Token Factory (needs NEBIUS_API_KEY)")
    ap.add_argument("--max-iters", type=int, default=4)
    ap.add_argument("--cost-bps", type=float, default=10.0)
    ap.add_argument("--out", default="")
    ap.add_argument("--report", default="", help="write a self-contained audit report (.html or .md)")
    ap.add_argument("--code", default="", help="path to a .py file with generate_signals(data) to audit first")
    a = ap.parse_args(argv)

    def show(e):
        t = e["type"]
        if t == "coder_done":
            who = ("user code" if e.get("user_code") else "Quick fix, no LLM" if e.get("quick_fix")
                   else (e.get("call") or {}).get("model", "?"))
            print(f"[{e['iteration'] + 1}] coder  ({who}) -> {len(e['code'].splitlines())} lines")
        elif t == "tests_done":
            fails = [f"{x['name']}({x['severity']})" for x in e["tests"] if not x["passed"]]
            print(f"[{e['iteration'] + 1}] audit  sharpe={e['metrics']['sharpe']:.2f} "
                  f"{'CLEAN' if e['clean'] else 'FAIL: ' + ', '.join(fails)}")
        elif t == "auditor_done":
            print(f"[{e['iteration'] + 1}] auditor({e['call']['model']}) -> fix instructions")
        elif t == "error":
            print(f"[{e['iteration'] + 1}] sandbox error: {e['error'][:200]}")

    trace = run_audit_loop(a.hypothesis, generate_panel(), make_llm(mock=not a.live), max_iters=a.max_iters,
                           cost_bps=a.cost_bps, on_event=show,
                           initial_code=open(a.code).read() if a.code else None)
    print(f"\nFinal: {trace.final_status}\n{trace.summary}")
    if a.out:
        with open(a.out, "w") as f:
            f.write(trace.to_json(indent=1))
        print(f"trace written to {a.out}")
    if a.report:
        from backtest_leak_auditor.audit.report import report_from_trace
        fmt = "md" if a.report.lower().endswith((".md", ".markdown")) else "html"
        with open(a.report, "w", encoding="utf-8") as f:
            f.write(report_from_trace(trace.to_dict(), fmt))
        print(f"audit report written to {a.report}")
    return 0 if trace.final_status == "clean" else 1


if __name__ == "__main__":
    sys.exit(main())

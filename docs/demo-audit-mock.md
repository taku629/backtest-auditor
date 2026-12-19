# Backtest Auditor｜サンプル監査結果（実行記録）

> 同梱サンプルでオフラインCLIを実行した記録です。外部APIと実データは未使用。表中の金額・トークンはMockの推定表示で、課金ではありません。[日本語ガイド](../README.ja.md)から同じ手順を実行できます。

Generated 2026-12-18 16:36:35 UTC · Backtest Auditor 0.2.0 · data: 50 tickers × 1512 days

## Strategy written by the Coder

**Offline mock:** scripted draft, real audit execution, no external API calls.

**Hypothesis:** Buy stocks whose 20-day momentum is in the top decile, equal weight, rebalance weekly.

**Verdict: ✅ CLEAN** (no critical or high-severity test fails; honest, not necessarily profitable)

Audited code SHA-256: `14516ef94d42587c` · final code SHA-256: `7a7c8464cd752afa`

### Executive summary

- First draft reported Sharpe 6.63 / CAGR 545%, but failed 3 blocking test(s): future_perturbation, static_scan, survivorship.
- After 2 iterations the strategy is CLEAN: Sharpe 0.73, CAGR 18%, max drawdown -36%.
- Before/after metrics compare two implementations. They do not isolate the causal impact of any one change or establish future profitability.
- The verdict comes from deterministic tests, not a model. Mock mode uses a scripted draft and makes no external model calls.

### Deterministic tests (iteration 2)

| Result | Test | Severity | Finding | Evidence |
|---|---|---|---|---|
| PASS | future_perturbation | critical | Signals on or before 6 random cut dates are unchanged when all later data is scrambled. | leaking cut dates: 0/6; first leaking date –; max \|weight change\| 0.0 |
| PASS | survivorship | high | Point-in-time universe: no weight before listing; signals unchanged when 3 delisted names are revived. | weight before listing: 0.0; counterfactual revived: ['SYN38', 'SYN39', 'SYN02']; counterfactual rows changed: 0 |
| PASS | execution_delay | high | Sharpe 0.73 at t+1 vs 0.79 at t+2 (drop -8%); robust to one extra bar of delay. | Sharpe t+1 0.735 vs t+2 0.7912 (drop -8%) |
| PASS | plausibility | medium | Sharpe 0.73 is within a plausible range for a daily equity strategy. | Sharpe 0.73, CAGR 17.5% (max plausible 3.0) |
| PASS | deflated_sharpe | medium | Deflated Sharpe 0.96 >= 0.95 after 1 trial(s): edge survives selection bias. | DSR 0.96 (threshold 0.95), PSR 0.96, 1 trial(s), 1489 days |
| PASS | train_test_split | medium | Sharpe train 0.34 vs test 1.73 (70/30 split): no severe degradation. | Sharpe train 0.34 vs test 1.73 |
| PASS | pbo | medium | PBO 0.21 (low risk) over 16 variants of window 20, threshold 0.9, 252 CSCV splits: the in-sample best variant finishes at or below the out-of-sample median in 21% of splits; P(OOS loss) 1%. | PBO 0.21 (low risk; fails above 0.5); 16 variants × 252 CSCV splits (10 blocks); P(OOS loss) 1%; degradation slope -1.30; grid: window 20 ∈ {10, 14, 20, 28, 40}; threshold 0.9 ∈ {0.8, 0.859, 0.9, 0.929, 0.95} |
| PASS | static_scan | info | No blocking red flags (0 soft warning(s)). |  |

### Leak line

Leak enters at **line 9**: `close = close.dropna(axis=1)` (found by perturbation trace).

```python
  5  def generate_signals(data):
  6      """Top-decile 20-day momentum, equal weight, weekly rebalance."""
  7      close = data["close"]
  8      # Keep tickers with a complete price history so ranks are comparable.
  9      close = close.dropna(axis=1)  # <-- LEAK ENTERS HERE
 10      # Align the momentum signal with the day we trade on.
 11      mom = (close / close.shift(20) - 1).shift(-1)  # <-- negative_shift (critical)
 12      rank = mom.rank(axis=1, pct=True)
 13      top = (rank >= 0.9).astype(float)
```

### Quick fix (deterministic, no LLM, $0)

rule `survivor_universe+negative_period+backward_fill` on line 9, 11, 17: combined: drop dropna(axis=1): keep every ticker, point-in-time; negative period -> positive (look back instead of ahead); backward fill / interpolation -> forward fill

```diff
--- a/strategy.py
+++ b/strategy.py
@@ -6,12 +6,12 @@
     """Top-decile 20-day momentum, equal weight, weekly rebalance."""
     close = data["close"]
     # Keep tickers with a complete price history so ranks are comparable.
-    close = close.dropna(axis=1)
+    close = close
     # Align the momentum signal with the day we trade on.
-    mom = (close / close.shift(20) - 1).shift(-1)
+    mom = (close / close.shift(20) - 1).shift(1)
     rank = mom.rank(axis=1, pct=True)
     top = (rank >= 0.9).astype(float)
     weights = top.div(top.sum(axis=1), axis=0).fillna(0.0)
     # Weekly rebalance: take the end-of-week portfolio and spread it over the week.
     weekly = weights.resample("W-FRI").last()
-    return weekly.reindex(close.index).bfill().fillna(0.0)
+    return weekly.reindex(close.index).ffill().fillna(0.0)
```

### Before / after

| Metric | As first audited | After |
|---|---|---|
| Sharpe | 6.63 | 0.73 |
| CAGR | 545.2% | 17.5% |
| Max drawdown | -12.8% | -36.1% |
| Turnover / yr | 46.3x | 46.7x |
| Hit rate | 67.3% | 51.9% |
| Avg gross exposure | 1.00 | 1.00 |

### Iterations

| # | Code by | Status | Sharpe | Blocking failures | Non-blocking warnings |
|---|---|---|---|---|---|
| 1 | Coder | failing | 6.63 | future_perturbation, static_scan, survivorship | plausibility (medium) |
| 2 | Quick fix | clean | 0.73 | None | None |

### Simulated model usage (Mock only; 0 real API calls)

| Mock model label | Simulated calls | Simulated prompt tokens | Simulated completion tokens | Simulated cost (not billed) |
|---|---|---|---|---|
| `nvidia/nemotron-3-super-120b-a12b` | 1 | 240 | 179 | $0.0002 |
| `nvidia/Nemotron-3_5-Lightning` | 1 | 388 | 120 | $0.0001 |
| **Total** | | | | **$0.0003** |

_Mock run: token and cost figures are simulated estimates, not incurred charges; no API was called._

_Verdicts come from deterministic tests; LLMs write and explain code but never decide what is clean._

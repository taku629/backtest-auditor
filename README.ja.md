# Backtest Auditor

[English README](README.md)

**先読みバイアス（look-ahead bias）、生存者バイアス（survivorship bias）、過剰適合（overfitting）を、実運用で損失を出す前に取引戦略コードから検出します。**
決定的なテストのみで動作し、LLM も API キーも不要です。CLI コマンド、GitHub Action、pre-commit フックとして利用できます。

PyPI 上のパッケージ名は `backtest-leak-auditor` です（`backtest-auditor` は別プロジェクトが使用しています）。

## クイックスタート

```bash
pip install backtest-leak-auditor
backtest-leak-auditor my_strategy.py         # exit 1 and the offending lines when the strategy reads the future
```

戦略ファイルは `generate_signals(data)` を定義した Python ファイルです。`data` は DataFrame の辞書（`data["close"]`, `data["open"]`, ... 行が日付・列が銘柄）で、関数は同じ形状の目標ウェイト（DataFrame）を返します。

```python
def generate_signals(data):
    close = data["close"]
    mom = close / close.shift(20) - 1                     # uses only rows up to t
    top = mom.rank(axis=1, pct=True) >= 0.9               # rank across tickers, never along time
    weights = top.astype(float)
    return weights.div(weights.sum(axis=1), axis=0).fillna(0.0)
```

Backtest Auditor は上場廃止銘柄と IPO を含むシード固定の合成パネル（または `--data csv:prices.csv` で指定した任意の CSV）上で戦略をサンドボックス実行し、未来データの撹乱・上場廃止銘柄の復活・約定遅延を行います。過去のシグナルが 1 箇所でも変化した場合、その戦略は当時知り得なかった未来情報を参照していると判定され、原因行がレポートに表示されます。
vectorbt スクリプト、backtrader 戦略、`strategy(close)` 形式の関数、Jupyter Notebook（`.ipynb`）は自動検出されます。freqtrade 戦略や研究用スクリプトなど上記以外のコードは、コードを実行せずに解析する `--static-only` モードで検査できます（[Static-only モード](#static-only-モード) および [freqtrade ガイド](docs/freqtrade.md) を参照）。

```bash
backtest-leak-auditor "strategies/**/*.py" --fail-on high        # CI gate
backtest-leak-auditor examples/vectorbt_clean.py --data csv:examples/prices_sample.csv
backtest-leak-auditor strategy.py --format sarif --out audit.sarif
backtest-leak-auditor strategy.py --fix --no-llm                 # deterministic patch of the leak line, shown as a diff
backtest-leak-auditor strategy.py --report audit.html            # self-contained report
backtest-leak-auditor --list-rules                               # print every static rule id, severity and description
```

GitHub Action での最小構成：

```yaml
- uses: taku629/backtest-auditor@v0.4.0   # pin a release tag or commit SHA
  with:
    paths: "strategies/**/*.py"
    fail-on: high
```

検出できる 24 種類のリークパターン（指摘箇所と修正例）は [リークカタログ（英語）](docs/leak-catalog.md) にまとめています。

GitHub Action と pre-commit フックの詳細は [`docs/ci.md`](docs/ci.md) を参照してください。サンドボックスは POSIX のプロセス制限を利用するため、フル監査は Linux / macOS で動作します（Windows では WSL を利用するか、サンドボックス不要な `--static-only` モードを使用してください）。

---

## Static-only モード

`--static-only` を付けると AST ベースの静的ルールのみを実行します。ファイルを構文解析するだけで import も実行もしないため、`generate_signals` を持たないコードや、サンドボックスで許可されないライブラリを import するコード（freqtrade 戦略、研究スクリプト、Jupyter Notebook など）にもそのまま使えます。価格データも不要で、Windows でもネイティブに動作します。

```bash
backtest-leak-auditor --static-only --fail-on warning "user_data/strategies/**/*.py"
backtest-leak-auditor --static-only research.ipynb          # findings point at "cell 6, line 11"
```

[freqtrade-strategies](https://github.com/freqtrade/freqtrade-strategies) に対して実行すると、`user_data/strategies/lookahead_bias/` 内の練習用戦略 4 本すべて（全期間 `.min()` / `.max()` による正規化や、DataFrame 全体に fit した `MinMaxScaler`）を検出し、他の 64 ファイルでは誤検知 0 件でした。全期間統計量のルールは `medium` 判定のため、CI で落とす場合は `--fail-on warning` を指定してください。

freqtrade での運用方法（検出内容、pre-commit / GitHub Actions 設定、`freqtrade lookahead-analysis` との使い分け）は [`docs/freqtrade.md`](docs/freqtrade.md) に記載しています。

静的ルールはコードの「書き方」を見るため、動的テストで見つかるリークを見逃したり、問題ないコードを警告したりする場合があります。なお、`.shift(-n)` で作成した学習ラベル（`y`, `target`, `label` などへの代入、または `get_y` / FreqAI の `set_freqai_targets` 関数内での生成）は致命的リーク（`critical`）ではなく `medium` の `future_label` ヒントとして報告されます（ラベルが確定済みの行だけで学習している場合に限り問題ありません）。`generate_signals` 形式の戦略には、動的テストを含むフル監査の利用を推奨します。

---

## GitHub Action・CI での利用

リポジトリをクローンしてインストールせずに使う場合も、`python audit_cli.py` で同じ引数を受け付けます。

```bash
backtest-leak-auditor "strategies/**/*.py"              # exit 1 on look-ahead / survivorship; points at the lines
backtest-leak-auditor strategy.py --format sarif --out audit.sarif     # GitHub code scanning annotations
backtest-leak-auditor strategy.py --fix                 # Quick fix diff (no LLM); falls back to Nemotron with NEBIUS_API_KEY
backtest-leak-auditor strategy.py --fix --write --no-llm     # write the deterministic patch to strategy.fixed.py
backtest-leak-auditor strategy.py --report audit.html        # self-contained HTML (or .md) audit report
```

- **GitHub Action**: `uses: taku629/backtest-auditor@v0.4.0` に `paths:` を指定すると、PR 上で該当行へのアノテーション表示と SARIF アップロードを行います。
- **pre-commit フック**: `.pre-commit-hooks.yaml` に `backtest-auditor`（フル監査）と `backtest-auditor-static`（静的解析のみ）の 2 つを用意しています。

詳細な設定例と出力フォーマットは [`docs/ci.md`](docs/ci.md) を参照してください。

---

## 制限事項

- 合成データは検証用のテストベンチであり、実市場のパフォーマンスを主張するものではありません。実データでの検証には `--data csv:...` を使用してください。
- 未来撹乱（future-perturbation）テストは未来行へのあらゆる依存を検出します。意図的な利用とバグの区別はできませんが、バックテストに未来データの正当な用途はありません。
- 約定遅延・Deflated Sharpe Ratio（DSR）・妥当性チェック（Plausibility）のしきい値はヒューリスティックであり、コード上で調整可能です。
- vectorbt / backtrader アダプターは本体のライブラリではなく軽量なスタブ実装です。以下は未対応です（サイレントに無視せず、明示的な「未対応」エラーで停止します）：
  - **backtrader**: ブローカーの現金・評価額、Sizer、Analyzer、Observer、Limit / Stop / Bracket 注文、`cancel`、1 戦略内での複数データフィード（1 銘柄ずつ独立して再生するため、`next()` 内のペア取引やクロスセクション計算は表現不可）、カスタム `bt.Indicator` クラス、対応一覧外のインジケーター
  - **vectorbt**: ストップ注文（`sl_stop`, `tp_stop`）、カスタムサイジング、`from_orders` / `from_order_func`、パラメータスイープ（ウィンドウ長のリスト指定）
  - また `start()`, `stop()`, `notify_trade()` は呼び出されません。Cerebro 設定や vectorbt 側の手数料・現金設定は無視され、監査エンジン独自の次バー約定・コストモデルと等ウェイト変換が適用されるため、元ライブラリと損益指標は一致しません（リーク検出自体はこの変換に依存しません）。
- Jupyter Notebook のフル監査には `generate_signals` を定義したセルが必要です（`--static-only` は任意の Notebook を検査可能）。戦略フォーマットアダプターは `.py` ファイルと貼り付けコードに適用されます。
- import 文の直後に空行なしで最初の文が続くモジュールレベルの vectorbt スクリプトは、ラッパー挿入時に 1 行ずれるため、動的ローカライズと Quick fix が自動的に無効化されます。

---

## 詳細ドキュメント（英語）

アーキテクチャ、LeakBench ベンチマーク、動的リーク特定、Quick fix、PBO（Probability of Backtest Overfitting）、最適化器対応の統計検定などの詳細は英語版ドキュメントを参照してください：

- [English README](README.md)
- [Leak catalog (`docs/leak-catalog.md`)](docs/leak-catalog.md)
- [CI / Action / pre-commit guide (`docs/ci.md`)](docs/ci.md)
- [freqtrade guide (`docs/freqtrade.md`)](docs/freqtrade.md)
- [Search-aware test (`docs/search-aware-test.md`)](docs/search-aware-test.md)

## ライセンス

MIT

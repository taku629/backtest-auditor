# レビュー用の動作確認

- [30秒の操作動画](media/backtest-mock-30s.mp4)は、開発版をローカルのブラウザで実際に操作して収録したものです。最後の画面を保持して30秒に整理しています。外部API・音声は使っていません。クラウドでの所要時間を示す映像ではありません。
- [スマートフォン幅の入力画面](media/backtest-mobile-input.jpg)と[結果画面](media/backtest-mobile-verdict.jpg)。タッチ有効のChromium、390×844 CSS pxで実行・結果表示・HTMLダウンロードを確認しました。ビューポートとページ全体の横幅は開始時・終了時ともに390pxで、ページのエラーはありませんでした。実機またはSafariでの検証ではありません。
- 収録は開発版です。既存Render公開版では匿名のPCブラウザでデフォルトのMock監査とHTMLダウンロードを確認しましたが、この文書と同じ版かは未確認です。応募レビューには[収録動画](media/backtest-mock-30s.mp4)と[実行済みレポート](demo-audit-mock.md)を使ってください。

## 再現方法

クリーンなチェックアウトを使い、Python 3.12.16 / NumPy 2.5.5 / pandas 2.3.3 / Streamlit 1.68.0 / pytest 9.2.0で確認しました。環境変数から実APIキーを外してMockを使用。擬似クライアントを構築するテストだけが環境のSOCKS設定に依存しないよう、今回のオフライン実行プロセスでは継承したプロキシ変数も除きました。

```bash
python -m pip install -r requirements.txt
USE_MOCK=1 BACKTEST_ENABLE_LIVE_UI=0 BACKTEST_ENABLE_USER_CODE=0 python -m pytest -q
python -m bench.run_bench --no-llm --no-write
python cli.py --report audit-mock.md
```

- **LeakBench（ネットワーク不要）:** 合成パネルはseed 51、50銘柄×1,512営業日。全39例をローカルで再実行し、漏れあり24例を検出、漏れなし15例は全例通過。公開記録と39例の分類は一致しました。重大な検査名は38例で一致。L23は両方とも未来データ摂動に失敗しましたが、公開記録のsurvivorshipは今回の実行では追加で失敗しませんでした。同じ生成用seedを使っていても、すべての内訳が一致したとは言えません。差の原因は未確定です。過去のLLM比較やキャッシュ済み実験を新規APIで再実行した結果ではありません。
- **Mockの操作例:** 3件の重大な警告を検出し、ルールによるコード修正後に0件（2回の反復）。[実行記録](demo-audit-mock.md)の指標は合成データでの値で、実運用を保証しません。
- **Live:** [Nebiusのモデル紹介](https://dev.nebius.com/cookbook/agent-cost-benchmark)で設定に対応する3モデルの公式資料を確認しました。推論は[従量課金](https://nebius.com/models/nvidia/nemotron-3-super-120b-a12b)。現在のプロジェクトで無料に利用できる認証情報・枠は確認できず、実APIの正常性は未検証です。外部推論の実行、請求、デプロイはしていません。

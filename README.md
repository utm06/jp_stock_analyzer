# Stock Analyzer

日本株データを対象に、ETL と可視化、AI 分析を 1 つの Streamlit アプリで扱うサンプルです。

- データ取得: `yfinance`
- 変換: `pandas`
- 保存: `Parquet`, `DuckDB`
- UI: `Streamlit`
- AI 分析: `Anthropic Claude API`

## 機能

- 日経225ベースの銘柄リストから対象銘柄を選択
- `yfinance` から価格データを取得して ETL を実行
- DuckDB / Parquet に保存
- ローソク足、出来高、比較チャート、相関ヒートマップを表示
- サイドバーに入力した Anthropic API キーで AI 分析を実行

## セットアップ

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

## 使い方

1. サイドバーでセクターを絞り込みます。
2. 分析したい銘柄を選択します。
3. 期間を選びます。
4. 必要なら Anthropic API キーをサイドバーに入力します。
5. `ETL を実行` を押してデータを取り込みます。
6. メイン画面でチャートやテーブルを確認します。
7. AI 分析欄で質問を入力します。

## API キー

`.env` は使っていません。Anthropic API キーは Streamlit のサイドバー入力欄から、このセッション中だけ利用します。

## ディレクトリ構成

```text
data_analyzer/
├── app.py
├── README.md
├── requirements.txt
├── .gitignore
├── .codexignore
├── analysis/
│   ├── __init__.py
│   └── ai_analysis.py
├── etl/
│   ├── __init__.py
│   ├── extract.py
│   ├── transform.py
│   └── load.py
├── data/
│   ├── nikkei225.csv
│   └── raw/
└── db/
    └── stocks.duckdb
```

## ETL の流れ

### Extract

- `yfinance` から OHLCV を取得

### Transform

- 欠損や異常値を整形
- 移動平均や RSI などの指標を追加

### Load

- `data/raw/*.parquet` に保存
- `db/stocks.duckdb` に保存

## AI 分析

AI 分析では、選択銘柄の価格データと指標データを DuckDB から取得し、質問文と合わせて Claude に渡します。

公開 API は次です。

- `analysis.analyze`
- `analysis.follow_up`
- `analysis.AnalysisRequest`
- `analysis.AnalysisResult`

## 依存ライブラリ

- `streamlit`
- `yfinance`
- `pandas`
- `polars`
- `plotly`
- `duckdb`
- `anthropic`
- `numpy`
- `pyarrow`

## Git Push 手順

ソースコード修正後に Git へ反映する手順です。

```powershell
git status
git add .
git commit -m "Update app and documentation"
git push origin <branch-name>
```

補足:

- `<branch-name>` は現在作業しているブランチ名に置き換えてください。
- 変更ファイルが増えた場合は `git add` の対象を適宜追加してください。

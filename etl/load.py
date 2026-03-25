"""
etl/load.py
===========
Load フェーズ: 加工済みデータを Parquet と DuckDB に保存する

責務:
  - Parquet ファイルへの書き込み（データレイク層）
  - DuckDB へのテーブル作成と INSERT（DWH層）
  - 冪等性の保証（同じデータを2回実行しても重複しない）

Snowflake / AWS Glue の無料代替:
  - Parquet  → S3 データレイクの代替
  - DuckDB   → Snowflake / Redshift の代替（ローカル・サーバーレス）
"""

import logging
from pathlib import Path

import pandas as pd
import duckdb

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# パス設定
# ─────────────────────────────────────────────

BASE_DIR = Path(__file__).parent.parent  # プロジェクトルート
RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
DB_PATH = BASE_DIR / "db" / "stocks.duckdb"


# ─────────────────────────────────────────────
# Parquet 保存（データレイク層）
# ─────────────────────────────────────────────


def save_to_parquet(
    frames: dict[str, pd.DataFrame],
    directory: Path = RAW_DIR,
) -> dict[str, Path]:
    """
    銘柄ごとに Parquet ファイルとして保存する。

    ファイル名: {ティッカー}.parquet
    例: data/raw/7203.T.parquet

    Returns
    -------
    dict[str, Path]: ticker → 保存先パスの辞書
    """
    directory.mkdir(parents=True, exist_ok=True)
    saved_paths: dict[str, Path] = {}

    for ticker, df in frames.items():
        # ティッカー名のスラッシュなどをアンダースコアに置換（ファイル名安全化）
        safe_name = ticker.replace("/", "_").replace("\\", "_")
        path = directory / f"{safe_name}.parquet"

        df_to_save = df.reset_index()  # Date インデックスをカラムに戻す
        df_to_save.to_parquet(path, index=False, engine="pyarrow", compression="snappy")

        saved_paths[ticker] = path
        logger.info(f"[LOAD] Parquet 保存: {path} ({len(df)} 行)")

    return saved_paths


def load_from_parquet(ticker: str, directory: Path = RAW_DIR) -> pd.DataFrame:
    """
    Parquet ファイルから1銘柄のデータを読み込む。

    Parameters
    ----------
    ticker    : ティッカーコード
    directory : Parquet ファイルが置かれたディレクトリ

    Returns
    -------
    pd.DataFrame (Date を DatetimeIndex に設定済み)
    """
    safe_name = ticker.replace("/", "_").replace("\\", "_")
    path = directory / f"{safe_name}.parquet"

    if not path.exists():
        raise FileNotFoundError(f"Parquet ファイルが見つかりません: {path}")

    df = pd.read_parquet(path, engine="pyarrow")

    if "Date" in df.columns:
        df["Date"] = pd.to_datetime(df["Date"])
        df = df.set_index("Date").sort_index()

    return df


# ─────────────────────────────────────────────
# DuckDB 保存（DWH層）
# ─────────────────────────────────────────────

DDL_PRICES = """
CREATE TABLE IF NOT EXISTS prices (
    date        DATE        NOT NULL,
    ticker      VARCHAR     NOT NULL,
    open        DOUBLE,
    high        DOUBLE,
    low         DOUBLE,
    close       DOUBLE,
    volume      BIGINT,
    PRIMARY KEY (date, ticker)
)
"""

DDL_INDICATORS = """
CREATE TABLE IF NOT EXISTS indicators (
    date          DATE    NOT NULL,
    ticker        VARCHAR NOT NULL,
    ma5           DOUBLE,
    ma25          DOUBLE,
    ma75          DOUBLE,
    rsi           DOUBLE,
    bb_upper      DOUBLE,
    bb_mid        DOUBLE,
    bb_lower      DOUBLE,
    macd          DOUBLE,
    macd_signal   DOUBLE,
    macd_hist     DOUBLE,
    daily_return  DOUBLE,
    weekly_return DOUBLE,
    monthly_return DOUBLE,
    cum_return    DOUBLE,
    log_return    DOUBLE,
    PRIMARY KEY (date, ticker)
)
"""


def get_connection(db_path: Path = DB_PATH) -> duckdb.DuckDBPyConnection:
    """DuckDB への接続を返す。DB ファイルが存在しない場合は自動作成。"""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    return duckdb.connect(str(db_path))


def init_schema(conn: duckdb.DuckDBPyConnection) -> None:
    """テーブルが存在しない場合に作成する（冪等）。"""
    conn.execute(DDL_PRICES)
    conn.execute(DDL_INDICATORS)
    conn.commit()
    logger.info("[LOAD] DuckDB スキーマを確認・作成しました")


def upsert_prices(
    frames: dict[str, pd.DataFrame],
    conn: duckdb.DuckDBPyConnection,
) -> int:
    """
    prices テーブルに OHLCV データを UPSERT する。

    DuckDB には MERGE 文がないため、INSERT OR REPLACE パターンを使用。
    同じ (date, ticker) のレコードが存在すれば上書きされる。

    Returns
    -------
    int: 処理した合計行数
    """
    total = 0

    for ticker, df in frames.items():
        df_insert = df.reset_index().rename(columns={"Date": "date"})
        df_insert["ticker"] = ticker

        # DuckDB に DataFrame を直接渡せる（最大の強み）
        conn.execute(
            """
            INSERT OR REPLACE INTO prices
                (date, ticker, open, high, low, close, volume)
            SELECT
                CAST(date AS DATE),
                ticker,
                "Open", "High", "Low", "Close",
                CAST("Volume" AS BIGINT)
            FROM df_insert
        """
        )

        total += len(df_insert)
        logger.info(f"[LOAD] prices UPSERT: {ticker} {len(df_insert)} 行")

    conn.commit()
    return total


def upsert_indicators(
    frames: dict[str, pd.DataFrame],
    conn: duckdb.DuckDBPyConnection,
) -> int:
    """
    indicators テーブルにテクニカル指標を UPSERT する。

    Returns
    -------
    int: 処理した合計行数
    """
    total = 0

    indicator_cols = [
        "MA5",
        "MA25",
        "MA75",
        "RSI",
        "BB_upper",
        "BB_mid",
        "BB_lower",
        "MACD",
        "MACD_signal",
        "MACD_hist",
        "daily_return",
        "weekly_return",
        "monthly_return",
        "cum_return",
        "log_return",
    ]

    for ticker, df in frames.items():
        df_insert = df.reset_index().rename(columns={"Date": "date"})
        df_insert["ticker"] = ticker

        # 存在しない列は NULL で補完
        for col in indicator_cols:
            if col not in df_insert.columns:
                df_insert[col] = None

        conn.execute(
            f"""
            INSERT OR REPLACE INTO indicators
            SELECT
                CAST(date AS DATE) AS date,
                ticker,
                MA5,  MA25,  MA75,
                RSI,
                BB_upper, BB_mid, BB_lower,
                MACD, MACD_signal, MACD_hist,
                daily_return, weekly_return, monthly_return,
                cum_return, log_return
            FROM df_insert
        """
        )

        total += len(df_insert)
        logger.info(f"[LOAD] indicators UPSERT: {ticker} {len(df_insert)} 行")

    conn.commit()
    return total


# ─────────────────────────────────────────────
# DuckDB クエリユーティリティ
# ─────────────────────────────────────────────


def query_prices(
    tickers: list[str],
    start: str | None = None,
    end: str | None = None,
    conn: duckdb.DuckDBPyConnection | None = None,
) -> pd.DataFrame:
    """
    prices テーブルを SQL で照会する。
    Snowflake の SELECT クエリと同等の使い方ができる。

    Parameters
    ----------
    tickers : 銘柄コードのリスト
    start   : 開始日 "YYYY-MM-DD"（省略可）
    end     : 終了日 "YYYY-MM-DD"（省略可）
    conn    : DuckDB 接続（省略時は新規接続）
    """
    close_conn = conn is None
    if conn is None:
        conn = get_connection()

    placeholders = ", ".join(f"'{t}'" for t in tickers)
    where_clauses = [f"ticker IN ({placeholders})"]
    if start:
        where_clauses.append(f"date >= '{start}'")
    if end:
        where_clauses.append(f"date <= '{end}'")

    sql = f"""
        SELECT date, ticker, open, high, low, close, volume
        FROM prices
        WHERE {' AND '.join(where_clauses)}
        ORDER BY ticker, date
    """
    df = conn.execute(sql).df()

    if close_conn:
        conn.close()

    return df


def query_indicators(
    tickers: list[str],
    conn: duckdb.DuckDBPyConnection | None = None,
) -> pd.DataFrame:
    """indicators テーブルを照会する。"""
    close_conn = conn is None
    if conn is None:
        conn = get_connection()

    placeholders = ", ".join(f"'{t}'" for t in tickers)
    sql = f"""
        SELECT *
        FROM indicators
        WHERE ticker IN ({placeholders})
        ORDER BY ticker, date
    """
    df = conn.execute(sql).df()

    if close_conn:
        conn.close()

    return df


# ─────────────────────────────────────────────
# パイプライン（全 Load をまとめて実行）
# ─────────────────────────────────────────────


def load(
    transformed_frames: dict[str, pd.DataFrame],
    save_parquet: bool = True,
    save_duckdb: bool = True,
) -> dict:
    """
    Transform フェーズの出力を受け取り、Parquet と DuckDB に保存する。

    Parameters
    ----------
    transformed_frames : transform.transform() の戻り値
    save_parquet       : Parquet 保存を行うか
    save_duckdb        : DuckDB 保存を行うか

    Returns
    -------
    dict: 保存結果のサマリー
    """
    result = {
        "parquet_paths": {},
        "duckdb_prices_rows": 0,
        "duckdb_indicators_rows": 0,
    }

    # ── Parquet ──
    if save_parquet:
        result["parquet_paths"] = save_to_parquet(transformed_frames, RAW_DIR)

    # ── DuckDB ──
    if save_duckdb:
        conn = get_connection()
        try:
            init_schema(conn)
            result["duckdb_prices_rows"] = upsert_prices(transformed_frames, conn)
            result["duckdb_indicators_rows"] = upsert_indicators(
                transformed_frames, conn
            )
        finally:
            conn.close()

    logger.info(f"[LOAD] 完了: {result}")
    return result

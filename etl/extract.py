"""
etl/extract.py
==============
Extract フェーズ: yfinance から日本株データを取得する

責務:
  - yfinance API の呼び出し
  - 生データ（DataFrame）を返す
  - エラー・リトライのハンドリング

このモジュールはデータ取得のみ行い、加工は行わない。
"""

import time
import logging
from datetime import datetime, date
from typing import Optional

import pandas as pd
import yfinance as yf

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# 定数
# ─────────────────────────────────────────────

# yfinance で使える interval の選択肢
VALID_INTERVALS = ["1d", "1wk", "1mo"]

# リトライ設定
MAX_RETRIES = 3
RETRY_WAIT_SEC = 2.0


# ─────────────────────────────────────────────
# メイン関数
# ─────────────────────────────────────────────


def extract_prices(
    tickers: list[str],
    start: date | str,
    end: date | str,
    interval: str = "1d",
) -> dict[str, pd.DataFrame]:
    """
    複数の日本株ティッカーの OHLCV データを取得する。

    Parameters
    ----------
    tickers  : 銘柄コードのリスト。例: ["7203.T", "6758.T"]
    start    : 取得開始日。例: "2023-01-01" or date(2023, 1, 1)
    end      : 取得終了日。例: "2024-12-31" or date(2024, 12, 31)
    interval : データ粒度。"1d" | "1wk" | "1mo"

    Returns
    -------
    dict[str, pd.DataFrame]
        キー: ティッカーコード
        値 : DatetimeIndex の DataFrame (列: Open, High, Low, Close, Volume)
    """
    if interval not in VALID_INTERVALS:
        raise ValueError(
            f"interval は {VALID_INTERVALS} のいずれかを指定してください。"
        )

    if not tickers:
        raise ValueError("tickers が空です。")

    start_str = str(start)
    end_str = str(end)

    logger.info(
        f"[EXTRACT] 開始: {tickers}, {start_str} → {end_str}, interval={interval}"
    )

    # 複数銘柄を一括取得（yfinance の group_by で銘柄ごとに整理）
    raw = _download_with_retry(tickers, start_str, end_str, interval)

    # 銘柄ごとに分割して返す
    result: dict[str, pd.DataFrame] = {}
    for ticker in tickers:
        df = _extract_single(raw, ticker, tickers)
        if df is not None and not df.empty:
            result[ticker] = df
            logger.info(f"[EXTRACT] {ticker}: {len(df)} 行取得")
        else:
            logger.warning(
                f"[EXTRACT] {ticker}: データなし（上場廃止・コード誤り の可能性）"
            )

    logger.info(f"[EXTRACT] 完了: {len(result)}/{len(tickers)} 銘柄取得成功")
    return result


def extract_info(ticker: str) -> dict:
    """
    単一銘柄の企業情報を取得する。

    Parameters
    ----------
    ticker : 銘柄コード。例: "7203.T"

    Returns
    -------
    dict
        企業名・セクター・時価総額などの情報
    """
    logger.info(f"[EXTRACT] 企業情報取得: {ticker}")
    t = yf.Ticker(ticker)

    info = t.info
    # 必要なフィールドだけ抜き出す（info は非常に大きい辞書なので絞る）
    keys = [
        "longName",
        "shortName",
        "sector",
        "industry",
        "marketCap",
        "trailingPE",
        "forwardPE",
        "dividendYield",
        "fiftyTwoWeekHigh",
        "fiftyTwoWeekLow",
        "currency",
        "exchange",
    ]
    return {k: info.get(k) for k in keys}


# ─────────────────────────────────────────────
# 内部ヘルパー
# ─────────────────────────────────────────────


def _download_with_retry(
    tickers: list[str],
    start: str,
    end: str,
    interval: str,
) -> pd.DataFrame:
    """リトライ付きで yfinance.download() を実行する。"""
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            df = yf.download(
                tickers=tickers,
                start=start,
                end=end,
                interval=interval,
                group_by="ticker",  # 複数銘柄時に (ticker, OHLCV) の MultiIndex になる
                auto_adjust=True,  # 株式分割・配当を自動調整済みの価格を使用
                progress=False,  # ログを tqdm で出さない
                threads=True,  # 並列ダウンロード
            )
            return df
        except Exception as e:
            logger.warning(f"[EXTRACT] リトライ {attempt}/{MAX_RETRIES}: {e}")
            if attempt < MAX_RETRIES:
                time.sleep(RETRY_WAIT_SEC)
            else:
                raise RuntimeError(f"yfinance のダウンロードに失敗しました: {e}") from e


def _extract_single(
    raw: pd.DataFrame,
    ticker: str,
    all_tickers: list[str],
) -> Optional[pd.DataFrame]:
    """
    yfinance.download の結果から1銘柄分を取り出す。

    yfinance は銘柄数によって DataFrame の構造が変わる:
      - 1銘柄のとき : カラムが "Open", "High" ... のフラット構造
      - 複数銘柄時  : カラムが (ticker, "Open"), (ticker, "High") ... の MultiIndex
    """
    if raw is None or raw.empty:
        return None

    try:
        if len(all_tickers) == 1:
            # 1銘柄: そのまま使用
            df = raw[["Open", "High", "Low", "Close", "Volume"]].copy()
        else:
            # 複数銘柄: MultiIndex から1銘柄を切り出す
            df = raw[ticker][["Open", "High", "Low", "Close", "Volume"]].copy()
    except KeyError:
        return None

    # 型を明示的に設定
    df.index = pd.to_datetime(df.index)
    df.index.name = "Date"
    for col in ["Open", "High", "Low", "Close"]:
        df[col] = df[col].astype(float)
    df["Volume"] = df["Volume"].astype("Int64")  # 欠損を許容する nullable int

    return df

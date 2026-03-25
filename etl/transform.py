"""
etl/transform.py
================
Transform フェーズ: データ品質チェック → テクニカル指標算出 → 正規化

責務:
  - 欠損値・重複・型のチェックと修正
  - 移動平均・RSI・ボリンジャーバンドなどの指標算出
  - 騰落率・正規化リターンの計算

このモジュールは純粋なロジック（副作用なし）。
同じ入力を与えれば常に同じ出力が返る。
"""

import logging
from typing import Optional

import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# データ品質チェック
# ─────────────────────────────────────────────


class DataQualityReport:
    """データ品質チェックの結果をまとめるクラス"""

    def __init__(self, ticker: str):
        self.ticker = ticker
        self.original_rows = 0
        self.final_rows = 0
        self.missing_before: dict[str, int] = {}
        self.missing_after: dict[str, int] = {}
        self.duplicates = 0
        self.outliers: dict[str, int] = {}
        self.issues: list[str] = []

    def summary(self) -> str:
        lines = [
            f"[{self.ticker}] 品質レポート",
            f"  行数: {self.original_rows} → {self.final_rows}",
            f"  欠損(処理前): {self.missing_before}",
            f"  欠損(処理後): {self.missing_after}",
            f"  重複行: {self.duplicates}",
            f"  外れ値: {self.outliers}",
        ]
        if self.issues:
            lines.append(f"  警告: {'; '.join(self.issues)}")
        return "\n".join(lines)


def check_and_clean(
    df: pd.DataFrame,
    ticker: str,
    outlier_sigma: float = 5.0,
) -> tuple[pd.DataFrame, DataQualityReport]:
    """
    データ品質チェックと基本的なクリーニングを行う。

    処理内容:
      1. 重複行の除去
      2. 欠損値の処理（前日終値で前方補完 → 残りは削除）
      3. 外れ値の検出（ログ出力のみ・削除はしない）
      4. 型の検証

    Parameters
    ----------
    df           : extract フェーズで取得した生データ
    ticker       : ティッカーコード（ログ用）
    outlier_sigma: 外れ値判定の閾値（標準偏差の何倍か）

    Returns
    -------
    (cleaned_df, report)
    """
    report = DataQualityReport(ticker)
    report.original_rows = len(df)

    df = df.copy()

    # ── 1. 重複行 ──
    dup_count = df.index.duplicated().sum()
    if dup_count > 0:
        report.duplicates = int(dup_count)
        report.issues.append(f"重複インデックス {dup_count} 行を除去")
        df = df[~df.index.duplicated(keep="last")]

    # ── 2. 欠損値 ──
    report.missing_before = df.isnull().sum().to_dict()

    # 価格の欠損: 前日値で前方補完（取引停止日など）
    price_cols = ["Open", "High", "Low", "Close"]
    df[price_cols] = df[price_cols].ffill()

    # 出来高の欠損: 0 で補完（取引なし）
    df["Volume"] = df["Volume"].fillna(0)

    # それでも残る欠損は行ごと削除
    before_drop = len(df)
    df = df.dropna(subset=price_cols)
    dropped = before_drop - len(df)
    if dropped > 0:
        report.issues.append(f"欠損により {dropped} 行を削除")

    report.missing_after = df.isnull().sum().to_dict()

    # ── 3. 外れ値検出（削除はせず記録のみ） ──
    for col in price_cols:
        log_ret = np.log(df[col] / df[col].shift(1)).dropna()
        mean, std = log_ret.mean(), log_ret.std()
        outliers = (abs(log_ret - mean) > outlier_sigma * std).sum()
        if outliers > 0:
            report.outliers[col] = int(outliers)
            report.issues.append(f"{col} に外れ値 {outliers} 件（±{outlier_sigma}σ超）")

    # ── 4. 基本バリデーション ──
    invalid_high_low = (df["High"] < df["Low"]).sum()
    if invalid_high_low > 0:
        report.issues.append(f"High < Low の異常行: {invalid_high_low} 件")

    negative_price = (df[price_cols] <= 0).any(axis=1).sum()
    if negative_price > 0:
        report.issues.append(f"ゼロ以下の価格: {negative_price} 件")

    # インデックスをソート（時系列順を保証）
    df = df.sort_index()

    report.final_rows = len(df)
    logger.info(report.summary())

    return df, report


# ─────────────────────────────────────────────
# テクニカル指標算出
# ─────────────────────────────────────────────


def add_moving_averages(
    df: pd.DataFrame,
    windows: list[int] = [5, 25, 75],
) -> pd.DataFrame:
    """
    単純移動平均（SMA）を追加する。

    Parameters
    ----------
    windows: 期間のリスト（営業日ベース）
    """
    df = df.copy()
    for w in windows:
        df[f"MA{w}"] = df["Close"].rolling(window=w, min_periods=w).mean()
    return df


def add_rsi(df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    """
    RSI（相対力指数）を算出する。

    計算式:
        RS  = 直近 period 日の平均上昇幅 / 平均下落幅
        RSI = 100 - (100 / (1 + RS))
    """
    df = df.copy()
    delta = df["Close"].diff()

    gain = delta.clip(lower=0)
    loss = (-delta).clip(lower=0)

    # Wilder の平滑移動平均（EMA の特殊ケース）
    avg_gain = gain.ewm(com=period - 1, min_periods=period).mean()
    avg_loss = loss.ewm(com=period - 1, min_periods=period).mean()

    rs = avg_gain / avg_loss.replace(0, float("nan"))
    df["RSI"] = (100 - (100 / (1 + rs))).round(2)
    return df


def add_bollinger_bands(
    df: pd.DataFrame,
    window: int = 20,
    num_std: float = 2.0,
) -> pd.DataFrame:
    """
    ボリンジャーバンド（上限・中線・下限）を算出する。

    BB_upper = MA(window) + num_std × σ
    BB_mid   = MA(window)
    BB_lower = MA(window) - num_std × σ
    """
    df = df.copy()
    rolling = df["Close"].rolling(window=window, min_periods=window)
    df["BB_mid"] = rolling.mean()
    df["BB_upper"] = df["BB_mid"] + num_std * rolling.std()
    df["BB_lower"] = df["BB_mid"] - num_std * rolling.std()
    return df


def add_macd(
    df: pd.DataFrame,
    fast: int = 12,
    slow: int = 26,
    signal: int = 9,
) -> pd.DataFrame:
    """
    MACD（移動平均収束拡散法）を算出する。

    MACD       = EMA(fast) - EMA(slow)
    MACD Signal = EMA(MACD, signal)
    MACD Hist  = MACD - Signal
    """
    df = df.copy()
    ema_fast = df["Close"].ewm(span=fast, adjust=False).mean()
    ema_slow = df["Close"].ewm(span=slow, adjust=False).mean()
    df["MACD"] = (ema_fast - ema_slow).round(2)
    df["MACD_signal"] = df["MACD"].ewm(span=signal, adjust=False).mean().round(2)
    df["MACD_hist"] = (df["MACD"] - df["MACD_signal"]).round(2)
    return df


def add_returns(df: pd.DataFrame) -> pd.DataFrame:
    """
    各種リターンを算出する。

    daily_return  : 前日比騰落率（%）
    weekly_return : 5営業日前比（%）
    monthly_return: 21営業日前比（%）
    cum_return    : 期間先頭からの累積騰落率（%）
    log_return    : 対数リターン（統計分析用）
    """
    df = df.copy()
    close = df["Close"]

    df["daily_return"] = close.pct_change(1) * 100
    df["weekly_return"] = close.pct_change(5) * 100
    df["monthly_return"] = close.pct_change(21) * 100
    df["cum_return"] = (close / close.iloc[0] - 1) * 100
    df["log_return"] = np.log(close / close.shift(1))

    # 小数点以下4桁で丸める
    for col in [
        "daily_return",
        "weekly_return",
        "monthly_return",
        "cum_return",
        "log_return",
    ]:
        df[col] = df[col].round(4)

    return df


# ─────────────────────────────────────────────
# パイプライン（全 Transform をまとめて実行）
# ─────────────────────────────────────────────


def transform(
    raw_frames: dict[str, pd.DataFrame],
    ma_windows: list[int] = [5, 25, 75],
    rsi_period: int = 14,
    bb_window: int = 20,
) -> tuple[dict[str, pd.DataFrame], list[DataQualityReport]]:
    """
    Extract フェーズで取得した全銘柄のデータに Transform を適用する。

    Parameters
    ----------
    raw_frames : extract.extract_prices() の戻り値
    ma_windows : 移動平均の期間リスト
    rsi_period : RSI の計算期間
    bb_window  : ボリンジャーバンドの期間

    Returns
    -------
    (transformed_frames, quality_reports)
        transformed_frames : 指標を付与した DataFrame の辞書
        quality_reports    : 銘柄ごとの品質レポートリスト
    """
    transformed: dict[str, pd.DataFrame] = {}
    reports: list[DataQualityReport] = []

    for ticker, df in raw_frames.items():
        logger.info(f"[TRANSFORM] 処理開始: {ticker}")

        # 1. 品質チェック・クリーニング
        df, report = check_and_clean(df, ticker)
        reports.append(report)

        if df.empty:
            logger.warning(
                f"[TRANSFORM] {ticker}: クリーニング後にデータなし → スキップ"
            )
            continue

        # 2. テクニカル指標
        df = add_moving_averages(df, windows=ma_windows)
        df = add_rsi(df, period=rsi_period)
        df = add_bollinger_bands(df, window=bb_window)
        df = add_macd(df)

        # 3. リターン
        df = add_returns(df)

        # 4. ティッカーカラムを追加（複数銘柄を結合するとき便利）
        df["ticker"] = ticker

        transformed[ticker] = df
        logger.info(
            f"[TRANSFORM] {ticker}: 完了 ({len(df)} 行, {len(df.columns)} カラム)"
        )

    return transformed, reports

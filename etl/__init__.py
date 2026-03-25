"""
etl/__init__.py
===============
ETL パイプラインのエントリーポイント。

Streamlit の「ETL 実行」ボタンから呼び出す関数を公開する。
"""

import logging
from datetime import date
from typing import Generator

from .extract import extract_prices, extract_info
from .transform import transform
from .load import load

logger = logging.getLogger(__name__)


def run_pipeline(
    tickers: list[str],
    start: date | str,
    end: date | str,
    interval: str = "1d",
) -> Generator[tuple[str, str], None, dict]:
    """
    ETL パイプラインを実行し、各ステップのログを yield する。

    Streamlit 側では st.empty() と組み合わせてリアルタイムログ表示に使う。

    Usage (Streamlit):
        for level, msg in run_pipeline(tickers, start, end):
            log_placeholder.markdown(msg)

    Yields
    ------
    tuple[str, str]: (level, message)
        level: "info" | "ok" | "warn" | "error"

    Returns (via StopIteration.value)
    -------
    dict: パイプライン実行結果のサマリー
    """
    result = {}

    try:
        # ── Extract ──
        yield "info", f"[EXTRACT] yfinance から取得開始: {tickers}"
        yield "info", f"[EXTRACT] 期間: {start} → {end} / interval={interval}"

        raw_frames = extract_prices(tickers, start, end, interval)

        if not raw_frames:
            yield "error", "[EXTRACT] データが取得できませんでした。銘柄コードを確認してください。"
            return result

        for ticker, df in raw_frames.items():
            yield "ok", f"[EXTRACT] {ticker}: {len(df)} 行取得"

        # ── Transform ──
        yield "info", "[TRANSFORM] データ品質チェック中..."
        transformed_frames, quality_reports = transform(raw_frames)

        for report in quality_reports:
            if report.issues:
                for issue in report.issues:
                    yield "warn", f"[TRANSFORM] {report.ticker}: {issue}"
            else:
                yield "ok", f"[TRANSFORM] {report.ticker}: 品質チェック OK"

        yield "ok", "[TRANSFORM] テクニカル指標算出完了（MA / RSI / BB / MACD）"
        yield "ok", "[TRANSFORM] 騰落率・累積リターン算出完了"

        # ── Load ──
        yield "info", "[LOAD] Parquet ファイルに書き込み中..."
        yield "info", "[LOAD] DuckDB にデータを投入中..."

        result = load(transformed_frames)

        for ticker, path in result["parquet_paths"].items():
            yield "ok", f"[LOAD] {path.name} 保存完了"

        yield "ok", f"[LOAD] DuckDB prices: {result['duckdb_prices_rows']} 行"
        yield "ok", f"[LOAD] DuckDB indicators: {result['duckdb_indicators_rows']} 行"
        yield "ok", "✓ ETL パイプライン正常終了"

        result["transformed_frames"] = transformed_frames
        result["quality_reports"] = quality_reports

    except Exception as e:
        logger.exception("[ETL] 予期しないエラー")
        yield "error", f"[ETL] エラー: {e}"

    return result


__all__ = [
    "run_pipeline",
    "extract_prices",
    "extract_info",
    "transform",
    "load",
]

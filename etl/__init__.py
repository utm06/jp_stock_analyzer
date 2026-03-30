"""
ETL pipeline entry point.

Streamlit UI から使いやすいように、進捗ログを yield しながら
extract -> transform -> load を順に実行します。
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
    """Run the ETL pipeline and yield progress logs."""
    result = {}

    try:
        yield "info", f"[EXTRACT] yfinance から取得開始: {tickers}"
        yield "info", f"[EXTRACT] 期間: {start} - {end} / interval={interval}"

        raw_frames = extract_prices(tickers, start, end, interval)

        if not raw_frames:
            yield "error", "[EXTRACT] データを取得できませんでした。銘柄コードを確認してください。"
            return result

        for ticker, df in raw_frames.items():
            yield "ok", f"[EXTRACT] {ticker}: {len(df)} 行取得"

        yield "info", "[TRANSFORM] データ変換を実行中..."
        transformed_frames, quality_reports = transform(raw_frames)

        for report in quality_reports:
            if report.issues:
                for issue in report.issues:
                    yield "warn", f"[TRANSFORM] {report.ticker}: {issue}"
            else:
                yield "ok", f"[TRANSFORM] {report.ticker}: 品質チェック OK"

        yield "ok", "[TRANSFORM] テクニカル指標の計算が完了しました"
        yield "ok", "[TRANSFORM] リターン指標の計算が完了しました"

        yield "info", "[LOAD] Parquet に保存中..."
        yield "info", "[LOAD] DuckDB に保存中..."

        result = load(transformed_frames)

        for ticker, path in result["parquet_paths"].items():
            yield "ok", f"[LOAD] {path.name} を保存しました"

        yield "ok", f"[LOAD] DuckDB prices: {result['duckdb_prices_rows']} 行"
        yield "ok", f"[LOAD] DuckDB indicators: {result['duckdb_indicators_rows']} 行"
        yield "ok", "[ETL] パイプラインが完了しました"

        result["transformed_frames"] = transformed_frames
        result["quality_reports"] = quality_reports

    except Exception as e:
        logger.exception("[ETL] Unexpected error")
        yield "error", f"[ETL] エラー: {e}"

    return result


__all__ = [
    "run_pipeline",
    "extract_prices",
    "extract_info",
    "transform",
    "load",
]

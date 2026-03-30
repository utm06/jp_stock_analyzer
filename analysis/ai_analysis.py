from dataclasses import dataclass, field
from typing import Optional

import anthropic
import pandas as pd

from etl.load import get_connection, query_indicators, query_prices

MODEL = "claude-sonnet-4-20250514"
MAX_TOKENS = 1500
SYSTEM_PROMPT = """あなたは日本株分析アシスタントです。
与えられたデータと質問だけを使って、簡潔で実務的に回答してください。
不明な点は推測しすぎず、必要なら不足情報を明示してください。"""


@dataclass
class ClarificationQuestion:
    """Additional question shown to the user before running analysis."""

    question: str
    options: list[str]
    key: str


@dataclass
class AnalysisRequest:
    """Request payload for AI analysis."""

    user_query: str
    tickers: list[str]
    clarifications: dict[str, str] = field(default_factory=dict)
    chat_history: list[dict] = field(default_factory=list)
    api_key: Optional[str] = None


@dataclass
class AnalysisResult:
    """Result returned to the Streamlit app."""

    answer: str
    needs_clarification: bool = False
    clarification_questions: list[ClarificationQuestion] = field(default_factory=list)


def check_clarification_needed(
    user_query: str,
    tickers: list[str],
    existing_clarifications: dict[str, str],
) -> list[ClarificationQuestion]:
    """Return clarification questions when analysis cannot proceed safely."""
    if tickers:
        return []
    return [
        ClarificationQuestion(
            question="分析対象の銘柄が選択されていません。どの銘柄を分析しますか。",
            options=["サイドバーで銘柄を選ぶ"],
            key="ticker_selection",
        )
    ]


def build_data_context(tickers: list[str]) -> str:
    """Build a compact summary from DuckDB price and indicator tables."""
    if not tickers:
        return "対象銘柄が未選択です。"

    try:
        conn = get_connection()
        prices_df = query_prices(tickers, conn=conn)
        indicators_df = query_indicators(tickers, conn=conn)
        conn.close()
    except Exception as exc:
        return f"データ取得に失敗しました: {exc}"

    if prices_df.empty:
        return "価格データがありません。先に ETL を実行してください。"

    sections: list[str] = []
    for ticker in tickers:
        p = prices_df[prices_df["ticker"] == ticker].copy()
        i = indicators_df[indicators_df["ticker"] == ticker].copy()
        if p.empty:
            continue

        p = p.sort_values("date")
        latest = p.iloc[-1]
        prev_close = p["close"].iloc[-2] if len(p) > 1 else latest["close"]
        close_1m = p["close"].iloc[-22] if len(p) >= 22 else p["close"].iloc[0]
        ret_1d = (latest["close"] / prev_close - 1) * 100
        ret_1m = (latest["close"] / close_1m - 1) * 100
        avg_vol_5d = int(p["volume"].tail(5).mean())

        lines = [
            f"[{ticker}]",
            f"latest_close: {latest['close']:.2f}",
            f"daily_return_pct: {ret_1d:+.2f}",
            f"one_month_return_pct: {ret_1m:+.2f}",
            f"avg_volume_5d: {avg_vol_5d}",
        ]

        if not i.empty:
            i = i.sort_values("date")
            latest_i = i.iloc[-1]
            for col in ["ma5", "ma25", "ma75", "rsi", "macd", "macd_signal"]:
                if col in latest_i.index and pd.notna(latest_i[col]):
                    lines.append(f"{col}: {latest_i[col]}")

        sections.append("\n".join(lines))

    return "\n\n".join(sections) if sections else "対象銘柄のデータが見つかりません。"


def build_user_message(
    user_query: str,
    tickers: list[str],
    clarifications: dict[str, str],
    data_context: str,
) -> str:
    """Build the prompt passed to Claude."""
    parts = [
        f"[Tickers]\n{', '.join(tickers) if tickers else 'None'}",
        f"[Data]\n{data_context}",
    ]
    if clarifications:
        clarif_text = "\n".join(f"- {k}: {v}" for k, v in clarifications.items())
        parts.append(f"[Clarifications]\n{clarif_text}")
    parts.append(f"[User Question]\n{user_query}")
    return "\n\n".join(parts)


def call_claude(messages: list[dict], api_key: Optional[str] = None) -> str:
    """Call Claude and return plain text."""
    key = (api_key or "").strip()
    if not key:
        raise ValueError(
            "Anthropic API キーが未入力です。\n"
            "Streamlit のサイドバーに API キーを入力してください。"
        )

    client = anthropic.Anthropic(api_key=key)
    response = client.messages.create(
        model=MODEL,
        max_tokens=MAX_TOKENS,
        system=SYSTEM_PROMPT,
        messages=messages,
    )
    return response.content[0].text


def analyze(request: AnalysisRequest) -> AnalysisResult:
    """Run the first-turn analysis."""
    pending = check_clarification_needed(
        request.user_query,
        request.tickers,
        request.clarifications,
    )
    if pending:
        return AnalysisResult(answer="", needs_clarification=True, clarification_questions=pending)

    data_context = build_data_context(request.tickers)
    user_message = build_user_message(
        request.user_query,
        request.tickers,
        request.clarifications,
        data_context,
    )
    messages = request.chat_history + [{"role": "user", "content": user_message}]
    answer = call_claude(messages, api_key=request.api_key)

    request.chat_history.append({"role": "user", "content": user_message})
    request.chat_history.append({"role": "assistant", "content": answer})
    return AnalysisResult(answer=answer)



def follow_up(follow_up_query: str, request: AnalysisRequest) -> AnalysisResult:
    """Run a follow-up question against existing chat history."""
    messages = request.chat_history + [{"role": "user", "content": follow_up_query}]
    answer = call_claude(messages, api_key=request.api_key)

    request.chat_history.append({"role": "user", "content": follow_up_query})
    request.chat_history.append({"role": "assistant", "content": answer})
    return AnalysisResult(answer=answer)

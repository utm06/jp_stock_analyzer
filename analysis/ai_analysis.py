"""
analysis/ai_analysis.py
========================
自然言語の問い合わせを受け取り、DuckDB のデータを文脈として
Claude API に投げて回答を返すモジュール。

主な機能:
  1. 質問の情報充足チェック → 不足なら追加質問の選択肢を返す
  2. DuckDB から関連データを自動抽出してプロンプトに埋め込む
  3. システムプロンプト + データ文脈 + ユーザー質問を組み合わせて送信
  4. 会話履歴を保持してフォローアップ質問にも対応

AIが関わるのはこのモジュールだけ。ETL は完全にロジック。
"""

import os
from dataclasses import dataclass, field
from typing import Optional

import anthropic
import pandas as pd
from dotenv import load_dotenv

from etl.load import get_connection, query_prices, query_indicators

load_dotenv()


# ─────────────────────────────────────────────
# 設定
# ─────────────────────────────────────────────

MODEL = "claude-sonnet-4-20250514"
MAX_TOKENS = 1500

# システムプロンプト（ベースプロンプト）
SYSTEM_PROMPT = """あなたは日本株の投資分析アシスタントです。
ユーザーから提供された株価データ・テクニカル指標をもとに、客観的な分析を行います。

【分析の原則】
- 提供されたデータの事実に基づいて分析する
- 過去のデータから読み取れるトレンドや傾向を説明する
- 点数や比較を求められた場合は、必ず根拠とともに示す
- 将来の株価予測は断定せず「可能性」「傾向」として表現する

【回答フォーマット】
- 日本語で回答する
- 銘柄を比較する場合は表形式やスコアを活用して見やすくする
- 専門用語は使うが、根拠も必ず添える
- 末尾に「※本分析は教育・デモ目的であり、投資助言ではありません」を付ける

【免責】
投資の最終判断はユーザー自身が行うものとし、
分析結果による損益についての責任は負いません。"""


# ─────────────────────────────────────────────
# データクラス
# ─────────────────────────────────────────────


@dataclass
class ClarificationQuestion:
    """追加質問とその選択肢"""

    question: str
    options: list[str]
    key: str  # session_state のキーとして使用


@dataclass
class AnalysisRequest:
    """分析リクエストの状態を管理"""

    user_query: str
    tickers: list[str]
    clarifications: dict[str, str] = field(default_factory=dict)
    chat_history: list[dict] = field(default_factory=list)


@dataclass
class AnalysisResult:
    """分析結果"""

    answer: str
    needs_clarification: bool = False
    clarification_questions: list[ClarificationQuestion] = field(default_factory=list)


# ─────────────────────────────────────────────
# 情報充足チェック
# ─────────────────────────────────────────────


def check_clarification_needed(
    user_query: str,
    tickers: list[str],
    existing_clarifications: dict[str, str],
) -> list[ClarificationQuestion]:
    """
    ユーザーの質問に不足情報がないかチェックし、
    追加質問が必要な場合はその選択肢リストを返す。

    Returns
    -------
    list[ClarificationQuestion]: 空リストなら追加質問不要
    """
    questions = []
    query_lower = user_query.lower()

    # ── 投資期間が不明確な場合 ──
    has_period = any(
        kw in user_query
        for kw in [
            "年",
            "ヶ月",
            "ヵ月",
            "month",
            "year",
            "短期",
            "中期",
            "長期",
            "半年",
            "四半期",
            "週",
            "日",
        ]
    )
    if not has_period and "period" not in existing_clarifications:
        questions.append(
            ClarificationQuestion(
                question="投資・分析の対象期間を教えてください",
                options=[
                    "短期（3ヶ月以内）",
                    "中期（6ヶ月〜1年）",
                    "長期（3年以上）",
                    "期間は問わない",
                ],
                key="period",
            )
        )

    # ── リスク許容度が不明確な場合（比較・推奨系の質問） ──
    is_recommendation = any(
        kw in user_query
        for kw in [
            "おすすめ",
            "お勧め",
            "どれ",
            "選ぶ",
            "買う",
            "利益",
            "おすすめ",
            "最も",
            "一番",
            "ベスト",
            "良い",
            "いい",
        ]
    )
    if is_recommendation and "risk" not in existing_clarifications:
        questions.append(
            ClarificationQuestion(
                question="リスク許容度を教えてください",
                options=[
                    "低リスク重視（安定性優先）",
                    "中程度（バランス型）",
                    "高リスク許容（リターン重視）",
                ],
                key="risk",
            )
        )

    # ── 分析の観点が不明確な場合 ──
    has_perspective = any(
        kw in user_query
        for kw in [
            "テクニカル",
            "ファンダメンタル",
            "トレンド",
            "出来高",
            "割安",
            "割高",
            "成長",
            "配当",
            "モメンタム",
        ]
    )
    is_broad_question = any(
        kw in user_query
        for kw in [
            "分析",
            "評価",
            "どう思",
            "どうですか",
            "教えて",
        ]
    )
    if (
        is_broad_question
        and not has_perspective
        and "perspective" not in existing_clarifications
    ):
        questions.append(
            ClarificationQuestion(
                question="どの観点で分析しますか？",
                options=[
                    "テクニカル分析（チャート・指標）",
                    "トレンド・モメンタム",
                    "ボラティリティ・リスク",
                    "総合的に分析",
                ],
                key="perspective",
            )
        )

    return questions


# ─────────────────────────────────────────────
# DuckDB からデータを取得してテキスト化
# ─────────────────────────────────────────────


def build_data_context(tickers: list[str]) -> str:
    """
    DuckDB から関連データを取得し、Claude に渡すテキスト文脈を生成する。

    プロンプトに埋め込む形式に整形する。
    """
    try:
        conn = get_connection()

        # 直近60日の価格データを取得
        prices_df = query_prices(tickers, conn=conn)
        indicators_df = query_indicators(tickers, conn=conn)
        conn.close()

        if prices_df.empty:
            return "（データなし：先にETLを実行してください）"

        sections = []

        for ticker in tickers:
            p = prices_df[prices_df["ticker"] == ticker].copy()
            i = (
                indicators_df[indicators_df["ticker"] == ticker].copy()
                if not indicators_df.empty
                else pd.DataFrame()
            )

            if p.empty:
                continue

            p = p.sort_values("date")
            latest_price = p["close"].iloc[-1]
            prev_price = p["close"].iloc[-2] if len(p) > 1 else latest_price
            price_1m_ago = p["close"].iloc[-22] if len(p) >= 22 else p["close"].iloc[0]
            price_3m_ago = p["close"].iloc[-66] if len(p) >= 66 else p["close"].iloc[0]
            high_52w = p["close"].tail(252).max()
            low_52w = p["close"].tail(252).min()
            avg_vol_5d = int(p["volume"].tail(5).mean())

            ret_1d = (latest_price / prev_price - 1) * 100
            ret_1m = (latest_price / price_1m_ago - 1) * 100
            ret_3m = (latest_price / price_3m_ago - 1) * 100

            block = f"""
■ {ticker}
  現在株価     : {latest_price:,.0f}円
  前日比       : {ret_1d:+.2f}%
  1ヶ月騰落率  : {ret_1m:+.2f}%
  3ヶ月騰落率  : {ret_3m:+.2f}%
  52週高値     : {high_52w:,.0f}円
  52週安値     : {low_52w:,.0f}円
  出来高(5日均): {avg_vol_5d:,}株"""

            if not i.empty:
                i = i.sort_values("date")
                latest_i = i.iloc[-1]
                ma5 = latest_i.get("ma5", None)
                ma25 = latest_i.get("ma25", None)
                ma75 = latest_i.get("ma75", None)
                rsi = latest_i.get("rsi", None)
                bb_u = latest_i.get("bb_upper", None)
                bb_l = latest_i.get("bb_lower", None)
                macd = latest_i.get("macd", None)
                macd_s = latest_i.get("macd_signal", None)

                def fmt(v, decimals=0):
                    if v is None or (isinstance(v, float) and pd.isna(v)):
                        return "N/A"
                    return f"{v:,.{decimals}f}"

                block += f"""
  MA5          : {fmt(ma5)}円
  MA25         : {fmt(ma25)}円
  MA75         : {fmt(ma75)}円
  RSI(14)      : {fmt(rsi, 1)}
  BB上限        : {fmt(bb_u)}円
  BB下限        : {fmt(bb_l)}円
  MACD         : {fmt(macd, 2)} / Signal: {fmt(macd_s, 2)}"""

            sections.append(block)

        return (
            "\n".join(sections)
            if sections
            else "（対象銘柄のデータが見つかりませんでした）"
        )

    except Exception as e:
        return f"（データ取得エラー: {e}）"


# ─────────────────────────────────────────────
# プロンプト構築
# ─────────────────────────────────────────────


def build_user_message(
    user_query: str,
    tickers: list[str],
    clarifications: dict[str, str],
    data_context: str,
) -> str:
    """
    ユーザーメッセージを構築する。

    構造:
      [対象銘柄]
      [データ文脈]
      [補足情報（追加質問の回答）]
      [ユーザーの質問]
    """
    parts = []

    # 対象銘柄
    parts.append(f"【対象銘柄】\n{', '.join(tickers)}")

    # データ文脈
    parts.append(f"【株価・指標データ（DuckDBより取得）】\n{data_context}")

    # 追加質問への回答
    if clarifications:
        clarif_text = "\n".join(f"- {k}: {v}" for k, v in clarifications.items())
        parts.append(f"【補足情報】\n{clarif_text}")

    # ユーザーの質問
    parts.append(f"【質問】\n{user_query}")

    return "\n\n".join(parts)


# ─────────────────────────────────────────────
# Claude API 呼び出し
# ─────────────────────────────────────────────


def call_claude(
    messages: list[dict],
    api_key: Optional[str] = None,
) -> str:
    """
    Claude API を呼び出して回答を返す。

    Parameters
    ----------
    messages  : [{"role": "user"|"assistant", "content": str}, ...] の会話履歴
    api_key   : Anthropic API キー（省略時は .env から取得）
    """
    key = api_key or os.getenv("ANTHROPIC_API_KEY")
    if not key:
        raise ValueError(
            "APIキーが設定されていません。\n"
            ".env ファイルに ANTHROPIC_API_KEY=sk-ant-... を追記してください。"
        )

    client = anthropic.Anthropic(api_key=key)

    response = client.messages.create(
        model=MODEL,
        max_tokens=MAX_TOKENS,
        system=SYSTEM_PROMPT,
        messages=messages,
    )
    return response.content[0].text


# ─────────────────────────────────────────────
# メインエントリーポイント
# ─────────────────────────────────────────────


def analyze(request: AnalysisRequest) -> AnalysisResult:
    """
    ユーザーの問い合わせを受け取り、分析結果を返す。

    処理フロー:
      1. 追加質問が必要かチェック → 必要なら選択肢を返す
      2. DuckDB からデータを取得
      3. プロンプトを構築して Claude に送信
      4. 結果を返す（会話履歴も更新）

    Parameters
    ----------
    request : AnalysisRequest
        user_query        : ユーザーの質問文
        tickers           : 対象銘柄リスト
        clarifications    : 追加質問への回答辞書
        chat_history      : これまでの会話履歴

    Returns
    -------
    AnalysisResult
        needs_clarification=True の場合は clarification_questions に選択肢が入る
        needs_clarification=False の場合は answer に回答テキストが入る
    """
    # ── 1. 追加質問チェック ──
    pending = check_clarification_needed(
        request.user_query,
        request.tickers,
        request.clarifications,
    )
    if pending:
        return AnalysisResult(
            answer="",
            needs_clarification=True,
            clarification_questions=pending,
        )

    # ── 2. データ取得 ──
    data_context = build_data_context(request.tickers)

    # ── 3. プロンプト構築 ──
    user_message = build_user_message(
        request.user_query,
        request.tickers,
        request.clarifications,
        data_context,
    )

    # 会話履歴に追加
    messages = request.chat_history + [{"role": "user", "content": user_message}]

    # ── 4. Claude API 呼び出し ──
    answer = call_claude(messages)

    # 履歴を更新（次のフォローアップ用）
    request.chat_history.append({"role": "user", "content": user_message})
    request.chat_history.append({"role": "assistant", "content": answer})

    return AnalysisResult(answer=answer, needs_clarification=False)


def follow_up(
    follow_up_query: str,
    request: AnalysisRequest,
) -> AnalysisResult:
    """
    追加質問（フォローアップ）を送る。
    会話履歴を引き継いで送信するため、前回の文脈を踏まえた回答が得られる。
    """
    messages = request.chat_history + [{"role": "user", "content": follow_up_query}]
    answer = call_claude(messages)

    request.chat_history.append({"role": "user", "content": follow_up_query})
    request.chat_history.append({"role": "assistant", "content": answer})

    return AnalysisResult(answer=answer, needs_clarification=False)

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime, timedelta
import time
import sys
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# etl / analysis パッケージをインポートパスに追加
sys.path.insert(0, str(Path(__file__).parent))
from etl import run_pipeline
from etl.load import query_prices
from analysis import analyze, follow_up, AnalysisRequest

# ─────────────────────────────────────────────
# Page config
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="JP Stock Analyzer",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
# Custom CSS
# ─────────────────────────────────────────────
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=DM+Mono:wght@400;500&family=Noto+Sans+JP:wght@300;400;500&display=swap');

/* ── Global reset ── */
html, body, [class*="css"] {
    font-family: 'Noto Sans JP', sans-serif;
    color: #e8e6e0;
}
.stApp {
    background: #0d0f14;
}

/* ── Sidebar ── */
section[data-testid="stSidebar"] {
    background: #111318;
    border-right: 1px solid #1e2029;
}
section[data-testid="stSidebar"] .stSelectbox label,
section[data-testid="stSidebar"] .stMultiSelect label,
section[data-testid="stSidebar"] .stDateInput label,
section[data-testid="stSidebar"] .stRadio label {
    font-family: 'DM Mono', monospace;
    font-size: 0.7rem;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: #5a6070;
}

/* ── ETL status badge ── */
.etl-badge {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    background: #161920;
    border: 1px solid #1e2029;
    border-radius: 4px;
    padding: 4px 10px;
    font-family: 'DM Mono', monospace;
    font-size: 0.72rem;
    color: #5a6070;
    letter-spacing: 0.05em;
}
.etl-dot {
    width: 6px; height: 6px;
    border-radius: 50%;
    background: #2e333d;
}
.etl-badge.running .etl-dot { background: #f59e0b; animation: pulse 1s infinite; }
.etl-badge.done .etl-dot    { background: #10b981; }
.etl-badge.error .etl-dot   { background: #ef4444; }
@keyframes pulse { 0%,100%{opacity:1} 50%{opacity:.4} }

/* ── Metric cards ── */
.metric-grid {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 12px;
    margin-bottom: 24px;
}
.metric-card {
    background: #111318;
    border: 1px solid #1e2029;
    border-radius: 8px;
    padding: 18px 20px;
    position: relative;
    overflow: hidden;
}
.metric-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 2px;
}
.metric-card.green::before  { background: #10b981; }
.metric-card.red::before    { background: #ef4444; }
.metric-card.amber::before  { background: #f59e0b; }
.metric-card.blue::before   { background: #3b82f6; }
.metric-label {
    font-family: 'DM Mono', monospace;
    font-size: 0.65rem;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: #5a6070;
    margin-bottom: 6px;
}
.metric-value {
    font-family: 'Syne', sans-serif;
    font-size: 1.6rem;
    font-weight: 700;
    color: #e8e6e0;
    line-height: 1;
}
.metric-sub {
    font-family: 'DM Mono', monospace;
    font-size: 0.72rem;
    margin-top: 4px;
}
.metric-sub.pos { color: #10b981; }
.metric-sub.neg { color: #ef4444; }

/* ── Section headers ── */
.section-header {
    display: flex;
    align-items: center;
    gap: 10px;
    margin: 28px 0 16px;
    padding-bottom: 10px;
    border-bottom: 1px solid #1e2029;
}
.section-title {
    font-family: 'Syne', sans-serif;
    font-size: 0.85rem;
    font-weight: 600;
    letter-spacing: 0.15em;
    text-transform: uppercase;
    color: #9ca3af;
}
.section-tag {
    font-family: 'DM Mono', monospace;
    font-size: 0.65rem;
    background: #1e2029;
    color: #5a6070;
    padding: 2px 7px;
    border-radius: 3px;
    letter-spacing: 0.05em;
}

/* ── AI analysis box ── */
.ai-box {
    background: #0f1117;
    border: 1px solid #1e2029;
    border-left: 3px solid #6366f1;
    border-radius: 6px;
    padding: 20px 24px;
    font-size: 0.88rem;
    line-height: 1.8;
    color: #c9c7c0;
    white-space: pre-wrap;
}
.ai-header {
    font-family: 'DM Mono', monospace;
    font-size: 0.65rem;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: #6366f1;
    margin-bottom: 12px;
}

/* ── Pipeline log ── */
.log-box {
    background: #080a0e;
    border: 1px solid #1e2029;
    border-radius: 6px;
    padding: 14px 16px;
    font-family: 'DM Mono', monospace;
    font-size: 0.72rem;
    color: #4b5563;
    line-height: 1.9;
    max-height: 180px;
    overflow-y: auto;
}
.log-ok   { color: #10b981; }
.log-info { color: #3b82f6; }
.log-warn { color: #f59e0b; }

/* ── Plotly container tweaks ── */
.js-plotly-plot .plotly .modebar { background: transparent !important; }

/* ── Hide Streamlit chrome ── */
#MainMenu, footer, header { visibility: hidden; }
div[data-testid="stToolbar"] { display: none; }
</style>
""",
    unsafe_allow_html=True,
)

# ─────────────────────────────────────────────
# Session state init
# ─────────────────────────────────────────────
if "etl_status" not in st.session_state:
    st.session_state.etl_status = "idle"
if "etl_logs" not in st.session_state:
    st.session_state.etl_logs = []
if "df_price" not in st.session_state:
    st.session_state.df_price = None
# AI 分析用 session state
if "ai_request" not in st.session_state:
    st.session_state.ai_request = None  # AnalysisRequest オブジェクト
if "ai_chat_history" not in st.session_state:
    st.session_state.ai_chat_history = []  # 表示用チャット履歴 [{role, content}]
if "ai_pending_clarifications" not in st.session_state:
    st.session_state.ai_pending_clarifications = []  # 未回答の追加質問リスト
if "ai_clarifications" not in st.session_state:
    st.session_state.ai_clarifications = {}  # 追加質問への回答
if "ai_user_query" not in st.session_state:
    st.session_state.ai_user_query = ""  # 入力中のユーザー質問""


# ─────────────────────────────────────────────
# Dummy data generator (ETL未実装時のデモ用)
# ─────────────────────────────────────────────
def generate_dummy_price(ticker: str, days: int = 365) -> pd.DataFrame:
    np.random.seed(hash(ticker) % 999)
    dates = pd.date_range(end=datetime.today(), periods=days, freq="B")
    base = 3000 + np.random.randint(-1000, 2000)
    returns = np.random.normal(0.0003, 0.015, days)
    prices = base * np.cumprod(1 + returns)
    high = prices * (1 + abs(np.random.normal(0, 0.008, days)))
    low = prices * (1 - abs(np.random.normal(0, 0.008, days)))
    open_ = np.roll(prices, 1)
    open_[0] = prices[0]
    vol = np.random.randint(500_000, 5_000_000, days)
    return pd.DataFrame(
        {
            "Date": dates,
            "Open": open_,
            "High": high,
            "Low": low,
            "Close": prices,
            "Volume": vol,
        }
    ).set_index("Date")


# ─────────────────────────────────────────────
# ETL 実行（本番）
# ─────────────────────────────────────────────
def run_etl_real(tickers: list, start: str, end: str):
    """run_pipeline を呼び出してリアルタイムログを表示する。"""
    logs = []
    log_placeholder = st.empty()

    def render_logs():
        html = "<div class='log-box'>"
        for k, m in logs:
            cls = {
                "ok": "log-ok",
                "info": "log-info",
                "warn": "log-warn",
                "error": "log-warn",
            }.get(k, "")
            html += f"<div class='{cls}'>{m}</div>"
        html += "</div>"
        log_placeholder.markdown(html, unsafe_allow_html=True)

    pipeline = run_pipeline(tickers, start, end)
    result = {}
    try:
        while True:
            level, msg = next(pipeline)
            logs.append((level, msg))
            render_logs()
    except StopIteration as e:
        result = e.value or {}

    st.session_state.etl_logs = logs

    if result.get("transformed_frames"):
        st.session_state.df_price = result["transformed_frames"]
        st.session_state.etl_status = "done"
    else:
        st.session_state.etl_status = "error"

    return log_placeholder


# ─────────────────────────────────────────────
# Chart builders
# ─────────────────────────────────────────────
CHART_THEME = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="DM Mono, monospace", color="#5a6070", size=11),
    xaxis=dict(gridcolor="#1a1d26", linecolor="#1e2029", showgrid=True, zeroline=False),
    yaxis=dict(gridcolor="#1a1d26", linecolor="#1e2029", showgrid=True, zeroline=False),
    margin=dict(l=0, r=0, t=20, b=0),
    legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color="#9ca3af")),
)


def make_candlestick(df: pd.DataFrame, ticker: str) -> go.Figure:
    # 移動平均
    df = df.copy()
    df["MA5"] = df["Close"].rolling(5).mean()
    df["MA25"] = df["Close"].rolling(25).mean()
    df["MA75"] = df["Close"].rolling(75).mean()

    fig = go.Figure()
    fig.add_trace(
        go.Candlestick(
            x=df.index,
            open=df["Open"],
            high=df["High"],
            low=df["Low"],
            close=df["Close"],
            increasing_line_color="#10b981",
            decreasing_line_color="#ef4444",
            increasing_fillcolor="#10b981",
            decreasing_fillcolor="#ef4444",
            name=ticker,
            line_width=1,
        )
    )
    for col, clr, w in [
        ("MA5", "#f59e0b", 1),
        ("MA25", "#3b82f6", 1.5),
        ("MA75", "#a78bfa", 1.5),
    ]:
        fig.add_trace(
            go.Scatter(
                x=df.index,
                y=df[col],
                name=col,
                line=dict(color=clr, width=w, dash="solid"),
                opacity=0.8,
            )
        )
    fig.update_layout(
        **CHART_THEME,
        height=400,
        hovermode="x unified",
        xaxis_rangeslider_visible=False,
    )
    return fig


def make_volume_bar(df: pd.DataFrame) -> go.Figure:
    colors = [
        "#10b981" if c >= o else "#ef4444" for c, o in zip(df["Close"], df["Open"])
    ]
    fig = go.Figure(
        go.Bar(
            x=df.index,
            y=df["Volume"],
            marker_color=colors,
            marker_line_width=0,
            name="出来高",
            opacity=0.7,
        )
    )
    theme_vol = {**CHART_THEME, "yaxis": {**CHART_THEME["yaxis"], "tickformat": ".2s"}}
    fig.update_layout(**theme_vol, height=120)
    return fig


def make_comparison(frames: dict) -> go.Figure:
    fig = go.Figure()
    palette = ["#10b981", "#3b82f6", "#f59e0b", "#a78bfa", "#ef4444", "#fb7185"]
    for i, (ticker, df) in enumerate(frames.items()):
        norm = df["Close"] / df["Close"].iloc[0] * 100
        fig.add_trace(
            go.Scatter(
                x=df.index,
                y=norm,
                name=ticker,
                line=dict(color=palette[i % len(palette)], width=2),
            )
        )
    fig.update_layout(
        **CHART_THEME,
        height=320,
        hovermode="x unified",
        yaxis_title="基準値 (初日=100)",
    )
    return fig


def make_correlation_heatmap(frames: dict) -> go.Figure:
    closes = pd.DataFrame({t: f["Close"] for t, f in frames.items()})
    corr = closes.pct_change().corr()
    fig = go.Figure(
        go.Heatmap(
            z=corr.values,
            x=corr.columns,
            y=corr.index,
            colorscale=[[0, "#ef4444"], [0.5, "#1e2029"], [1, "#10b981"]],
            zmin=-1,
            zmax=1,
            text=corr.round(2).values,
            texttemplate="%{text}",
            hovertemplate="%{x} vs %{y}: %{z:.3f}<extra></extra>",
        )
    )
    theme_hm = {
        **CHART_THEME,
        "xaxis": {**CHART_THEME["xaxis"], "side": "bottom"},
        "margin": dict(l=0, r=0, t=10, b=0),
    }
    fig.update_layout(**theme_hm, height=300)
    return fig


# ─────────────────────────────────────────────
# AI 分析セッションのリセット
# ─────────────────────────────────────────────
def reset_ai_session():
    st.session_state.ai_request = None
    st.session_state.ai_chat_history = []
    st.session_state.ai_pending_clarifications = []
    st.session_state.ai_clarifications = {}
    st.session_state.ai_user_query = ""


# ─────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown(
        """
    <div style="padding: 20px 0 24px;">
        <div style="font-family:'Syne',sans-serif;font-size:1.3rem;font-weight:800;
                    color:#e8e6e0;letter-spacing:0.05em;">JP STOCK</div>
        <div style="font-family:'DM Mono',monospace;font-size:0.65rem;
                    letter-spacing:0.2em;color:#3b82f6;margin-top:2px;">ANALYZER</div>
    </div>
    """,
        unsafe_allow_html=True,
    )

    st.markdown("---")

    # ── 日経225銘柄リストをCSVから読み込む ──
    @st.cache_data
    def load_nikkei225():
        csv_path = Path(__file__).parent / "data" / "nikkei225.csv"
        df = pd.read_csv(csv_path, dtype=str)
        df["label"] = df["name"] + "  (" + df["code"] + ")"
        return df

    nk_df = load_nikkei225()

    # セクターフィルター
    sectors = ["すべて"] + sorted(nk_df["sector"].unique().tolist())
    selected_sector = st.selectbox("セクターで絞り込み", sectors, index=0)

    filtered_df = (
        nk_df
        if selected_sector == "すべて"
        else nk_df[nk_df["sector"] == selected_sector]
    )

    # デフォルト選択（トヨタ・ソニー・キーエンス）
    default_codes = {"7203.T", "6758.T", "6861.T"}
    default_labels = filtered_df[filtered_df["code"].isin(default_codes)][
        "label"
    ].tolist()

    selected_labels = st.multiselect(
        "銘柄を選択（名前・コードで検索可）",
        options=filtered_df["label"].tolist(),
        default=[l for l in default_labels if l in filtered_df["label"].tolist()],
        placeholder="銘柄名またはコードを入力...",
    )

    # label → code に変換
    label_to_code = dict(zip(nk_df["label"], nk_df["code"]))
    selected_tickers = [label_to_code[l] for l in selected_labels if l in label_to_code]

    # 選択中の銘柄数を表示
    if selected_tickers:
        st.markdown(
            f'<div class="etl-badge done"><span class="etl-dot"></span>'
            f" {len(selected_tickers)} 銘柄選択中</div>",
            unsafe_allow_html=True,
        )

    st.markdown("---")

    # 期間
    period_label = st.radio(
        "取得期間", ["3ヶ月", "6ヶ月", "1年", "3年"], index=2, horizontal=True
    )
    period_days = {"3ヶ月": 90, "6ヶ月": 180, "1年": 365, "3年": 1095}[period_label]
    end_date = datetime.today()
    start_date = end_date - timedelta(days=period_days)

    st.markdown("---")

    # APIキー
    import os

    env_key = os.getenv("ANTHROPIC_API_KEY", "")
    if env_key:
        st.markdown(
            '<div class="etl-badge done"><span class="etl-dot"></span> APIキー: .env から取得済み</div>',
            unsafe_allow_html=True,
        )
    else:
        st.warning(".env に ANTHROPIC_API_KEY が未設定です")

    st.markdown("---")

    # ETL実行ボタン
    etl_disabled = len(selected_tickers) == 0
    if st.button(
        "▶ ETL 実行", use_container_width=True, disabled=etl_disabled, type="primary"
    ):
        st.session_state.etl_status = "running"
        st.session_state.etl_logs = []

    # ETL status badge
    badge_map = {
        "idle": ("idle", "待機中"),
        "running": ("running", "実行中"),
        "done": ("done", "完了"),
        "error": ("error", "エラー"),
    }
    cls, label = badge_map[st.session_state.etl_status]
    st.markdown(
        f"""
    <div style="margin-top:10px;">
        <div class="etl-badge {cls}">
            <span class="etl-dot"></span> STATUS: {label}
        </div>
    </div>
    """,
        unsafe_allow_html=True,
    )

# ─────────────────────────────────────────────
# Main area
# ─────────────────────────────────────────────

# ── Header ──
st.markdown(
    """
<div style="display:flex;align-items:flex-end;justify-content:space-between;
            padding:8px 0 20px;border-bottom:1px solid #1e2029;margin-bottom:24px;">
    <div>
        <div style="font-family:'Syne',sans-serif;font-size:1.8rem;font-weight:800;
                    color:#e8e6e0;letter-spacing:-0.01em;">日本株 分析ダッシュボード</div>
        <div style="font-family:'DM Mono',monospace;font-size:0.7rem;
                    color:#5a6070;margin-top:4px;letter-spacing:0.05em;">
            yfinance → pandas/polars → DuckDB → AI Analysis
        </div>
    </div>
</div>
""",
    unsafe_allow_html=True,
)

# ── ETL 実行 ──
if st.session_state.etl_status == "running":
    st.markdown(
        """
    <div class="section-header">
        <span class="section-title">ETL パイプライン</span>
        <span class="section-tag">実行中</span>
    </div>
    """,
        unsafe_allow_html=True,
    )
    run_etl_real(
        selected_tickers, start_date.strftime("%Y-%m-%d"), end_date.strftime("%Y-%m-%d")
    )
    st.rerun()

# ── データがある場合のみ表示 ──
if st.session_state.df_price is None:
    # 初回：案内
    st.markdown(
        """
    <div style="margin-top:60px;text-align:center;">
        <div style="font-family:'DM Mono',monospace;font-size:0.7rem;
                    letter-spacing:0.15em;color:#2e333d;text-transform:uppercase;
                    margin-bottom:16px;">Ready to analyze</div>
        <div style="font-size:2.5rem;margin-bottom:12px;">📊</div>
        <div style="font-family:'Syne',sans-serif;font-size:1.1rem;
                    color:#4b5563;font-weight:600;">
            左サイドバーで銘柄を選択し、<br>「ETL 実行」ボタンを押してください
        </div>
        <div style="margin-top:16px;font-family:'DM Mono',monospace;
                    font-size:0.72rem;color:#2e333d;line-height:2;">
            Extract → yfinance からデータ取得<br>
            Transform → pandas で指標算出<br>
            Load → DuckDB / Parquet に保存
        </div>
    </div>
    """,
        unsafe_allow_html=True,
    )
    st.stop()

frames = st.session_state.df_price
primary_ticker = selected_tickers[0] if selected_tickers else list(frames.keys())[0]
df_primary = frames.get(primary_ticker, list(frames.values())[0])

# ── ETL ログ (折りたたみ) ──
if st.session_state.etl_logs:
    with st.expander("ETL パイプライン ログ", expanded=False):
        html = "<div class='log-box'>"
        for k, m in st.session_state.etl_logs:
            cls = {"ok": "log-ok", "info": "log-info", "warn": "log-warn"}.get(k, "")
            html += f"<div class='{cls}'>{m}</div>"
        html += "</div>"
        st.markdown(html, unsafe_allow_html=True)

# ── メトリクスカード ──
close = df_primary["Close"]
latest = close.iloc[-1]
prev = close.iloc[-2]
d_abs = latest - prev
d_pct = d_abs / prev * 100
ret_1m = (latest / close.iloc[-22] - 1) * 100 if len(close) >= 22 else 0
vol_avg = int(df_primary["Volume"].iloc[-5:].mean())

cards = [
    (
        "現在株価",
        f"¥{latest:,.0f}",
        f"{d_abs:+.0f}円 ({d_pct:+.2f}%)",
        "green" if d_abs >= 0 else "red",
        "pos" if d_abs >= 0 else "neg",
    ),
    (
        "前日比",
        f"{d_pct:+.2f}%",
        f"前日終値: ¥{prev:,.0f}",
        "green" if d_abs >= 0 else "red",
        "",
    ),
    (
        "1ヶ月騰落率",
        f"{ret_1m:+.2f}%",
        "直近22営業日",
        "green" if ret_1m >= 0 else "red",
        "",
    ),
    ("平均出来高(5日)", f"{vol_avg/1e6:.2f}M", "直近5営業日平均", "amber", ""),
]

cols = st.columns(4)
for col, (label, value, sub, color, sub_cls) in zip(cols, cards):
    with col:
        st.markdown(
            f"""
        <div class="metric-card {color}">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-sub {sub_cls}">{sub}</div>
        </div>
        """,
            unsafe_allow_html=True,
        )

# ── ローソク足チャート ──
st.markdown(
    f"""
<div class="section-header">
    <span class="section-title">ローソク足チャート</span>
    <span class="section-tag">{primary_ticker}</span>
    <span class="section-tag">MA5 / MA25 / MA75</span>
</div>
""",
    unsafe_allow_html=True,
)

st.plotly_chart(
    make_candlestick(df_primary, primary_ticker),
    use_container_width=True,
    config={"displayModeBar": False},
)

st.markdown(
    """
<div class="section-header" style="margin-top:4px;">
    <span class="section-title">出来高</span>
</div>
""",
    unsafe_allow_html=True,
)
st.plotly_chart(
    make_volume_bar(df_primary),
    use_container_width=True,
    config={"displayModeBar": False},
)

# ── 銘柄比較（複数選択時） ──
if len(frames) > 1:
    st.markdown(
        """
    <div class="section-header">
        <span class="section-title">銘柄比較</span>
        <span class="section-tag">基準日=100</span>
    </div>
    """,
        unsafe_allow_html=True,
    )
    col_a, col_b = st.columns([3, 2])
    with col_a:
        st.plotly_chart(
            make_comparison(frames),
            use_container_width=True,
            config={"displayModeBar": False},
        )
    with col_b:
        st.markdown(
            """
        <div class="section-header" style="margin-top:0;">
            <span class="section-title">相関ヒートマップ</span>
        </div>
        """,
            unsafe_allow_html=True,
        )
        st.plotly_chart(
            make_correlation_heatmap(frames),
            use_container_width=True,
            config={"displayModeBar": False},
        )

# ── AI 分析（自然言語チャット） ──
st.markdown(
    """
<div class="section-header">
    <span class="section-title">AI 分析</span>
    <span class="section-tag">Claude API</span>
    <span class="section-tag">自然言語で質問</span>
</div>
""",
    unsafe_allow_html=True,
)

import os

api_key_available = bool(os.getenv("ANTHROPIC_API_KEY"))

if not api_key_available:
    st.markdown(
        """
    <div style="font-family:'DM Mono',monospace;font-size:0.72rem;
                color:#f59e0b;padding:8px 0;">
        .env ファイルに ANTHROPIC_API_KEY を設定すると AI 分析が有効になります
    </div>
    """,
        unsafe_allow_html=True,
    )
else:
    # ── チャット履歴の表示 ──
    for msg in st.session_state.ai_chat_history:
        role = msg["role"]
        content_text = msg["content"]
        if role == "user":
            st.markdown(
                f"""
            <div style="background:#161920;border:1px solid #1e2029;border-radius:6px;
                        padding:12px 16px;margin-bottom:8px;">
                <div style="font-family:'DM Mono',monospace;font-size:0.65rem;
                            color:#5a6070;margin-bottom:6px;">あなた</div>
                <div style="font-size:0.88rem;color:#c9c7c0;">{content_text}</div>
            </div>""",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"""
            <div class="ai-box" style="margin-bottom:8px;">
                <div class="ai-header">▎ Claude</div>
                {content_text}
            </div>""",
                unsafe_allow_html=True,
            )

    # ── 追加質問（選択肢ボタン）の表示 ──
    if st.session_state.ai_pending_clarifications:
        for cq in st.session_state.ai_pending_clarifications:
            st.markdown(
                f"""
            <div style="background:#0f1117;border:1px solid #1e2029;border-left:3px solid #f59e0b;
                        border-radius:6px;padding:14px 18px;margin-bottom:10px;">
                <div style="font-family:'DM Mono',monospace;font-size:0.65rem;
                            color:#f59e0b;margin-bottom:8px;">▎ 追加情報が必要です</div>
                <div style="font-size:0.88rem;color:#c9c7c0;margin-bottom:10px;">{cq.question}</div>
            </div>""",
                unsafe_allow_html=True,
            )

            cols = st.columns(len(cq.options))
            for col, opt in zip(cols, cq.options):
                with col:
                    if st.button(
                        opt, key=f"clarif_{cq.key}_{opt}", use_container_width=True
                    ):
                        st.session_state.ai_clarifications[cq.key] = opt
                        st.session_state.ai_pending_clarifications = []
                        # 追加質問回答後に分析を再実行
                        req = st.session_state.ai_request
                        req.clarifications = st.session_state.ai_clarifications
                        with st.spinner("Claude が分析中..."):
                            result = analyze(req)
                        if result.needs_clarification:
                            st.session_state.ai_pending_clarifications = (
                                result.clarification_questions
                            )
                        else:
                            st.session_state.ai_chat_history.append(
                                {"role": "assistant", "content": result.answer}
                            )
                        st.rerun()

    # ── 質問入力フォーム ──
    st.markdown("<div style='margin-top:16px;'>", unsafe_allow_html=True)

    # session_state でテキストを管理することで
    # ボタンの disabled 判定を確実に行う
    if "ai_input_text" not in st.session_state:
        st.session_state.ai_input_text = ""

    user_input = st.text_area(
        "質問を入力してください",
        placeholder="例：選択した銘柄のうち、3年後に売却する際に最も利益が出る銘柄が知りたいです。点数をつけてください。",
        height=90,
        key="ai_input_area",
        label_visibility="collapsed",
    )
    # text_area の現在値を都度同期
    st.session_state.ai_input_text = user_input

    btn_col1, btn_col2, _ = st.columns([1, 1, 3])
    with btn_col1:
        # disabled を使わず常に表示し、空のときは押しても何もしない
        send_btn = st.button("送信", use_container_width=True, type="primary")
    with btn_col2:
        if st.button("会話をリセット", use_container_width=True):
            reset_ai_session()
            st.session_state.ai_input_text = ""
            st.rerun()

    if send_btn:
        query = st.session_state.ai_input_text.strip()
        if not query:
            st.warning("質問を入力してください。")
        else:
            # フォローアップ（会話継続）か新規質問かを判断
            if st.session_state.ai_request and st.session_state.ai_chat_history:
                # フォローアップ
                st.session_state.ai_chat_history.append(
                    {"role": "user", "content": query}
                )
                with st.spinner("Claude が推論中... しばらくお待ちください"):
                    result = follow_up(query, st.session_state.ai_request)
                st.session_state.ai_chat_history.append(
                    {"role": "assistant", "content": result.answer}
                )
            else:
                # 新規質問
                st.session_state.ai_chat_history.append(
                    {"role": "user", "content": query}
                )
                req = AnalysisRequest(
                    user_query=query,
                    tickers=selected_tickers,
                    clarifications=st.session_state.ai_clarifications,
                    chat_history=[],
                )
                st.session_state.ai_request = req
                with st.spinner("Claude が推論中... しばらくお待ちください"):
                    result = analyze(req)
                if result.needs_clarification:
                    st.session_state.ai_pending_clarifications = (
                        result.clarification_questions
                    )
                else:
                    st.session_state.ai_chat_history.append(
                        {"role": "assistant", "content": result.answer}
                    )
            st.session_state.ai_input_text = ""
            st.rerun()

# ── Data table ──
st.markdown(
    """
<div class="section-header">
    <span class="section-title">生データ（加工済み）</span>
    <span class="section-tag">DuckDB クエリ結果</span>
</div>
""",
    unsafe_allow_html=True,
)

df_show = df_primary.copy()
df_show["MA5"] = df_show["Close"].rolling(5).mean()
df_show["MA25"] = df_show["Close"].rolling(25).mean()
df_show["Return"] = df_show["Close"].pct_change() * 100

st.dataframe(
    df_show[["Open", "High", "Low", "Close", "Volume", "MA5", "MA25", "Return"]]
    .tail(30)
    .iloc[::-1]
    .round(2),
    use_container_width=True,
    height=280,
)

# ── Footer ──
st.markdown(
    """
<div style="margin-top:48px;padding-top:16px;border-top:1px solid #1e2029;
            font-family:'DM Mono',monospace;font-size:0.65rem;color:#2e333d;
            letter-spacing:0.08em;text-align:center;">
    JP STOCK ANALYZER — Portfolio Project &nbsp;|&nbsp;
    yfinance · pandas · DuckDB · Streamlit · Claude API
</div>
""",
    unsafe_allow_html=True,
)

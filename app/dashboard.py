"""
======================================================================
Real-Time Stock Market Predictive Analytics Platform  v3.0
======================================================================
"""

import html
import sys
from datetime import datetime, timedelta
from pathlib import Path
import warnings

_SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from stock_analytics.agent import analyze_stock_with_agent
from stock_analytics.analytics import (
    evaluate_classical_backtest,
    forecast_time_series,
    parse_yfinance_news_item,
    score_news_sentiment,
    simulate_monte_carlo_gbm,
    simulate_portfolio_strategies,
)
from stock_analytics.data_store import get_market_data
from stock_analytics.features import compute_indicators
from stock_analytics.modeling import compute_drift_report, load_experiments, run_ml_forecast

warnings.filterwarnings("ignore")

try:
    import yfinance as yf
    HAS_YFINANCE = True
except ImportError:
    HAS_YFINANCE = False

try:
    from prophet import Prophet
    HAS_PROPHET = True
except ImportError:
    HAS_PROPHET = False


# ======================================================================
# PAGE CONFIGURATION & STYLING HELPERS
# ======================================================================
st.set_page_config(
    page_title="Stock Market Predictive Analytics",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)


def load_css() -> None:
    css_path = Path(__file__).parent / "styles.css"
    if css_path.exists():
        with open(css_path, encoding="utf-8") as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)


def style_plotly_fig(fig: go.Figure, height: int | None = None) -> go.Figure:
    """Apply consistent transparent glassmorphism styling to Plotly charts."""
    layout_kwargs: dict = {
        "template": "plotly_dark",
        "paper_bgcolor": "rgba(0,0,0,0)",
        "plot_bgcolor": "rgba(15, 23, 42, 0.38)",
        "font": {"family": "Inter, sans-serif", "color": "#E2E8F0"},
        "xaxis": {"gridcolor": "rgba(148, 163, 184, 0.08)", "zerolinecolor": "rgba(148, 163, 184, 0.15)"},
        "yaxis": {"gridcolor": "rgba(148, 163, 184, 0.08)", "zerolinecolor": "rgba(148, 163, 184, 0.15)"},
    }
    if height is not None:
        layout_kwargs["height"] = height
    fig.update_layout(**layout_kwargs)
    return fig


def show_guide(enabled: bool, title: str, text: str) -> None:
    """Render a plain-English helper card when Beginner Guide Mode is enabled."""
    if not enabled:
        return
    st.markdown(
        f'<div class="guide-banner"><strong>💡 {html.escape(title)}:</strong> {html.escape(text)}</div>',
        unsafe_allow_html=True,
    )


load_css()


# ======================================================================
# CACHED DATA LOADERS
# ======================================================================
@st.cache_data(show_spinner=False, ttl=600)
def load_market_data(ticker_symbol: str = "AAPL", period: str = "2y"):
    """Load validated OHLCV via stock_analytics.data_store and compute indicators."""
    raw_df, source_name, is_live = get_market_data(
        symbol=ticker_symbol,
        period=period,
        prefer_live=(ticker_symbol.upper() != "LOCAL"),
    )
    df = compute_indicators(raw_df)
    return df, is_live, source_name


@st.cache_data(show_spinner=False, ttl=600)
def load_comparison_data(tickers: tuple, period: str = "1y"):
    """Load close price data for multiple tickers for multi-asset comparison."""
    result = {}
    if not HAS_YFINANCE:
        return result
    for t in tickers:
        try:
            ticker = yf.Ticker(t)
            data = ticker.history(period=period, auto_adjust=True)
            if not data.empty:
                data = data.reset_index()
                data["Date"] = pd.to_datetime(data["Date"]).dt.tz_localize(None)
                result[t] = data[["Date", "Close", "Volume"]].copy()
        except Exception:
            pass
    return result


@st.cache_data(show_spinner=False, ttl=1800)
def load_fundamentals(ticker_symbol: str):
    """Load fundamental metrics and news for a ticker via yfinance."""
    if not HAS_YFINANCE:
        return {}, []
    try:
        t = yf.Ticker(ticker_symbol)
        info = t.info or {}
        news = t.news or []
        return info, news
    except Exception:
        return {}, []


# ======================================================================
# SIDEBAR CONTROLS
# ======================================================================
st.sidebar.markdown("## 🎛️ Workspace Controls")

preset_tickers = ["AAPL", "MSFT", "NVDA", "TSLA", "GOOGL", "AMZN", "SPY", "QQQ", "BTC-USD", "LOCAL"]
selected_ticker = st.sidebar.selectbox(
    "1. Choose Asset",
    options=preset_tickers,
    index=0,
    help="Pick a popular stock/ETF/crypto or select LOCAL for the bundled offline dataset.",
)

if selected_ticker == "LOCAL":
    custom_ticker = ""
else:
    custom_ticker = (
        st.sidebar.text_input(
            "Or Enter Any Ticker",
            value="",
            placeholder="e.g. AMD, META, NFLX",
            help="Type any Yahoo Finance symbol to override the dropdown.",
        )
        .strip()
        .upper()
    )

active_symbol = custom_ticker if custom_ticker else selected_ticker

with st.spinner(f"📡 Loading market data for {active_symbol}..."):
    df_full, is_live_data, data_source = load_market_data(active_symbol)

min_date = df_full["Date"].min().date()
max_date = df_full["Date"].max().date()

# Keep date-picker state synchronized cleanly across symbol changes and quick buttons
if (
    "sel_start" not in st.session_state
    or st.session_state.get("last_symbol") != active_symbol
):
    st.session_state.sel_start = min_date
    st.session_state.sel_end = max_date
    st.session_state.last_symbol = active_symbol
else:
    st.session_state.sel_start = max(min_date, min(st.session_state.sel_start, max_date))
    st.session_state.sel_end = max(min_date, min(st.session_state.sel_end, max_date))

st.sidebar.markdown("---")
st.sidebar.markdown("**2. Timeframe**")

tf_cols = st.sidebar.columns(3)
tf_map = {"1M": 30, "3M": 90, "6M": 180, "1Y": 365, "5Y": 1825, "All": None}
for i, (tf_label, days) in enumerate(tf_map.items()):
    col = tf_cols[i % 3]
    if col.button(tf_label, use_container_width=True, key=f"btn_tf_{tf_label}"):
        st.session_state.sel_end = max_date
        st.session_state.sel_start = (
            min_date if days is None else max(min_date, max_date - timedelta(days=days))
        )

sel_start = st.sidebar.date_input("Start Date", min_value=min_date, max_value=max_date, key="sel_start")
sel_end = st.sidebar.date_input("End Date", min_value=min_date, max_value=max_date, key="sel_end")

st.sidebar.markdown("---")
st.sidebar.markdown("**3. Chart & UX Preferences**")
beginner_mode = st.sidebar.toggle(
    "Plain-English Guide Mode",
    value=True,
    help="Shows short, beginner-friendly explanations inside each section.",
)
chart_type = st.sidebar.radio("Price Chart Style", ["Candlestick", "Line"], index=0, horizontal=True)
show_ma = st.sidebar.checkbox("Moving Averages (SMA 20/50/200)", value=True)
show_bb = st.sidebar.checkbox("Bollinger Bands (20d ±2σ)", value=True)
show_fib = st.sidebar.checkbox("Fibonacci Retracement Levels", value=False)

st.sidebar.markdown("---")
st.sidebar.markdown("**4. Smart Alerts**")

alert_price_enabled = False
alert_rsi_enabled = False
with st.sidebar.expander("💰 Price Threshold Alert"):
    alert_price_enabled = st.checkbox("Enable Price Alert", key="price_alert_on")
    if alert_price_enabled:
        alert_price_target = st.number_input(
            "Target Price ($)", value=float(df_full["Close"].iloc[-1]), step=1.0, key="price_target"
        )
        alert_price_dir = st.radio(
            "Trigger when price is", ["Above target", "Below target"], key="price_dir"
        )

with st.sidebar.expander("📉 RSI Momentum Alert"):
    alert_rsi_enabled = st.checkbox("Enable RSI Alert", key="rsi_alert_on")
    if alert_rsi_enabled:
        alert_rsi_low = st.slider("Oversold (<)", 15, 45, 30, key="rsi_low_sl")
        alert_rsi_high = st.slider("Overbought (>)", 55, 85, 70, key="rsi_high_sl")

st.sidebar.markdown("---")
st.sidebar.caption(f"**Source:** {data_source}")
st.sidebar.caption(f"**History:** {len(df_full):,} trading days ({min_date} → {max_date})")

# Filter DataFrame by selected date range
mask = (df_full["Date"].dt.date >= sel_start) & (df_full["Date"].dt.date <= sel_end)
df = df_full.loc[mask].reset_index(drop=True)

if df.empty:
    st.warning("⚠️ No trading days fall inside the selected date range. Please widen Start/End Date.")
    st.stop()


# ======================================================================
# LIVE TICKER HEADER BANNER & ALERTS
# ======================================================================
curr_price = float(df["Close"].iloc[-1])
prev_price = float(df["Close"].iloc[-2]) if len(df) > 1 else curr_price
day_change = curr_price - prev_price
day_pct = (day_change / prev_price * 100) if prev_price else 0.0
last_date_str = df["Date"].iloc[-1].strftime("%b %d, %Y")

bull_bear_class = "bull" if day_change >= 0 else "bear"
arrow = "▲" if day_change >= 0 else "▼"
status_class = "active" if is_live_data else "offline"
status_text = "LIVE MARKET FEED" if is_live_data else "OFFLINE / CACHED DATA"

st.markdown(
    f"""
    <div class="ticker-banner">
        <div class="ticker-left-group">
            <div class="ticker-symbol-badge">{html.escape(active_symbol)}</div>
            <div class="ticker-title-box">
                <h1>Stock Market Predictive Analytics</h1>
                <p>Interactive Charts · Technical Signals · Walk-Forward ML &amp; TreeSHAP · Risk &amp; AI Analyst</p>
            </div>
        </div>
        <div class="ticker-right-metrics">
            <div class="ticker-price-large">${curr_price:,.2f}</div>
            <div class="ticker-change-pill {bull_bear_class}">
                {arrow} ${abs(day_change):,.2f} ({day_pct:+.2f}%)
            </div>
            <div style="font-size: 0.8rem; color: #94A3B8; margin-top: 6px;">
                <span class="live-status-dot {status_class}"></span>{status_text} · Updated {last_date_str}
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

if alert_price_enabled:
    if alert_price_dir == "Above target" and curr_price >= alert_price_target:
        st.success(
            f"🔔 **Price Alert Triggered:** {active_symbol} is at **${curr_price:,.2f}** "
            f"(above target **${alert_price_target:,.2f}**)."
        )
    elif alert_price_dir == "Below target" and curr_price <= alert_price_target:
        st.error(
            f"🔔 **Price Alert Triggered:** {active_symbol} is at **${curr_price:,.2f}** "
            f"(below target **${alert_price_target:,.2f}**)."
        )

if alert_rsi_enabled:
    rsi_live = float(df["RSI"].dropna().iloc[-1]) if "RSI" in df.columns and not df["RSI"].dropna().empty else 50.0
    if rsi_live < alert_rsi_low:
        st.warning(f"📉 **RSI Oversold Alert:** RSI is **{rsi_live:.1f}** (below {alert_rsi_low}).")
    elif rsi_live > alert_rsi_high:
        st.warning(f"📈 **RSI Overbought Alert:** RSI is **{rsi_live:.1f}** (above {alert_rsi_high}).")


# ======================================================================
# KPI SUMMARY ROW
# ======================================================================
period_high = float(df["High"].max())
period_low = float(df["Low"].min())
avg_vol = int(df["Volume"].mean())
period_ret = (df["Close"].iloc[-1] / df["Close"].iloc[0] - 1) * 100
max_dd = float(df["Drawdown"].min())

ann_ret = float(df["Daily_Return"].mean() * 252)
ann_vol = float(df["Daily_Return"].std() * np.sqrt(252))
rf_rate = 0.04
sharpe = (ann_ret - rf_rate) / ann_vol if ann_vol > 0 else 0.0

k1, k2, k3, k4, k5, k6 = st.columns(6)
k1.metric("Current Price", f"${curr_price:,.2f}", f"{day_pct:+.2f}%", help="Most recent closing price and 1-day change.")
k2.metric("Period High", f"${period_high:,.2f}", help="Highest intraday price reached in the selected date window.")
k3.metric("Period Low", f"${period_low:,.2f}", help="Lowest intraday price reached in the selected date window.")
k4.metric("Avg Daily Volume", f"{avg_vol:,}", help="Average number of shares traded per day.")
k5.metric("Period Return", f"{period_ret:+.2f}%", help="Total percentage gain or loss from start date to end date.")
k6.metric("Max Drawdown", f"{max_dd:.2f}%", help="Worst peak-to-trough drop during the selected timeframe.")


# ======================================================================
# 6 CLEAN TOP-LEVEL WORKSPACES (Sub-tabs keep navigation clutter-free)
# ======================================================================
(
    ws_overview,
    ws_technicals,
    ws_forecast,
    ws_portfolio_risk,
    ws_compare_news,
    ws_analyst_data,
) = st.tabs([
    "📊 Overview",
    "📈 Technicals",
    "🤖 Forecasting & ML",
    "💼 Portfolio & Risk",
    "🔄 Compare & News",
    "💬 AI Analyst & Data",
])


# ──────────────────────────────────────────────────────────────────────
# 1. OVERVIEW
# ──────────────────────────────────────────────────────────────────────
with ws_overview:
    show_guide(
        beginner_mode,
        "How to read this page",
        "The main chart shows daily prices (green = closed higher, red = closed lower). "
        "Moving Averages smooth out noise to reveal the overall trend, while Golden/Death Cross triangles mark major trend shifts.",
    )

    st.subheader(f"{active_symbol} — Price Action & Trend Overlays")

    fig_price = go.Figure()
    if chart_type == "Candlestick":
        fig_price.add_trace(go.Candlestick(
            x=df["Date"], open=df["Open"], high=df["High"], low=df["Low"], close=df["Close"],
            name="OHLC", increasing_line_color="#10B981", decreasing_line_color="#EF4444",
        ))
    else:
        fig_price.add_trace(go.Scatter(
            x=df["Date"], y=df["Close"], name="Close Price",
            line=dict(color="#00D4FF", width=2.5),
            fill="tozeroy", fillcolor="rgba(0,212,255,0.07)",
        ))

    if show_ma:
        if "MA20" in df.columns:
            fig_price.add_trace(go.Scatter(x=df["Date"], y=df["MA20"], name="SMA 20", line=dict(color="#FBBF24", width=1.5, dash="dash")))
        if "MA50" in df.columns:
            fig_price.add_trace(go.Scatter(x=df["Date"], y=df["MA50"], name="SMA 50", line=dict(color="#F472B6", width=1.5, dash="dot")))
        if "MA200" in df.columns:
            fig_price.add_trace(go.Scatter(x=df["Date"], y=df["MA200"], name="SMA 200", line=dict(color="#A78BFA", width=1.6)))
        if "MA50" in df.columns and "MA200" in df.columns:
            ma_diff = df["MA50"] - df["MA200"]
            golden = df[(ma_diff > 0) & (ma_diff.shift(1) <= 0)]
            death = df[(ma_diff < 0) & (ma_diff.shift(1) >= 0)]
            if not golden.empty:
                fig_price.add_trace(go.Scatter(
                    x=golden["Date"], y=golden["MA50"], mode="markers", name="Golden Cross",
                    marker=dict(symbol="triangle-up", size=11, color="#10B981", line=dict(width=1, color="#FFFFFF")),
                ))
            if not death.empty:
                fig_price.add_trace(go.Scatter(
                    x=death["Date"], y=death["MA50"], mode="markers", name="Death Cross",
                    marker=dict(symbol="triangle-down", size=11, color="#EF4444", line=dict(width=1, color="#FFFFFF")),
                ))

    if show_bb and "BB_Upper" in df.columns:
        fig_price.add_trace(go.Scatter(x=df["Date"], y=df["BB_Upper"], name="BB Upper", line=dict(color="#60A5FA", width=1, dash="dot")))
        fig_price.add_trace(go.Scatter(x=df["Date"], y=df["BB_Lower"], name="BB Lower", line=dict(color="#60A5FA", width=1, dash="dot"), fill="tonexty", fillcolor="rgba(96,165,250,0.06)"))

    if show_fib:
        fib_high = df["High"].max()
        fib_low = df["Low"].min()
        fib_specs = [
            (0.0, "#EF4444", "0.0% (Low)"),
            (0.236, "#F97316", "23.6%"),
            (0.382, "#FBBF24", "38.2%"),
            (0.500, "#10B981", "50.0%"),
            (0.618, "#3B82F6", "61.8%"),
            (0.786, "#8B5CF6", "78.6%"),
            (1.0, "#EF4444", "100% (High)"),
        ]
        for lvl, col, label in fib_specs:
            price_level = fib_high - lvl * (fib_high - fib_low)
            fig_price.add_hline(
                y=price_level, line_dash="dot", line_color=col, line_width=1,
                annotation_text=f"Fib {label}: ${price_level:.2f}",
                annotation_position="right",
                annotation_font_size=10,
                annotation_font_color=col,
            )

    style_plotly_fig(fig_price, height=500)
    fig_price.update_layout(
        margin=dict(t=30, l=10, r=120 if show_fib else 15, b=10),
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        yaxis_title="Price ($)",
        xaxis_rangeslider_visible=False,
    )
    st.plotly_chart(fig_price, use_container_width=True, key="overview_main_chart")

    col_v, col_r = st.columns(2)
    with col_v:
        st.subheader("Daily Trading Volume")
        colors_v = np.where(df["Daily_Return"] >= 0, "#10B981", "#EF4444")
        fig_vol = go.Figure(go.Bar(x=df["Date"], y=df["Volume"], marker_color=colors_v, name="Volume"))
        style_plotly_fig(fig_vol, height=310)
        fig_vol.update_layout(margin=dict(t=10, l=10, r=10, b=10), yaxis_title="Shares Traded")
        st.plotly_chart(fig_vol, use_container_width=True, key="overview_volume_chart")

    with col_r:
        st.subheader("Daily Return Distribution")
        returns_clean = df["Daily_Return"].dropna() * 100
        fig_hist = px.histogram(returns_clean, nbins=50, color_discrete_sequence=["#00D4FF"], labels={"value": "Daily Return (%)"})
        fig_hist.add_vline(x=0, line_dash="dash", line_color="#FFFFFF")
        style_plotly_fig(fig_hist, height=310)
        fig_hist.update_layout(margin=dict(t=10, l=10, r=10, b=10), showlegend=False, yaxis_title="Trading Days")
        st.plotly_chart(fig_hist, use_container_width=True, key="overview_hist_chart")

    st.subheader("Cumulative Return vs. Drawdown")
    fig_cum = make_subplots(
        rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.07,
        subplot_titles=("Cumulative Return (%)", "Drawdown From Peak (%)"),
    )
    fig_cum.add_trace(go.Scatter(
        x=df["Date"], y=df["Cumulative_Return"], name="Cum. Return",
        line=dict(color="#00D4FF", width=2), fill="tozeroy", fillcolor="rgba(0,212,255,0.08)",
    ), row=1, col=1)
    fig_cum.add_trace(go.Scatter(
        x=df["Date"], y=df["Drawdown"], name="Drawdown",
        line=dict(color="#EF4444", width=1.5), fill="tozeroy", fillcolor="rgba(239,68,68,0.16)",
    ), row=2, col=1)
    fig_cum.add_hline(y=0, line_dash="dot", line_color="rgba(255,255,255,0.28)", row=2, col=1)
    style_plotly_fig(fig_cum, height=370)
    fig_cum.update_layout(margin=dict(t=30, l=10, r=10, b=10), showlegend=False)
    st.plotly_chart(fig_cum, use_container_width=True, key="overview_cum_chart")

    up_days = int((df["Daily_Return"] > 0).sum())
    down_days = int((df["Daily_Return"] < 0).sum())
    total_days = up_days + down_days
    win_rate = (up_days / total_days * 100) if total_days > 0 else 0.0
    best_row = df.loc[df["Daily_Return"].idxmax()]
    worst_row = df.loc[df["Daily_Return"].idxmin()]

    st.info(
        f"📋 **Period Summary ({active_symbol}):**\n"
        f"- Over **{len(df)} trading days**, {active_symbol} returned **{period_ret:+.2f}%** "
        f"(closed green on **{win_rate:.1f}%** of days: **{up_days}** up vs **{down_days}** down).\n"
        f"- Best single day: **{best_row['Date'].strftime('%b %d, %Y')}** (**+{best_row['Daily_Return']*100:.2f}%**) · "
        f"Worst single day: **{worst_row['Date'].strftime('%b %d, %Y')}** (**{worst_row['Daily_Return']*100:.2f}%**).\n"
        f"- Annualized Sharpe Ratio: **{sharpe:.2f}** | Maximum Drawdown: **{max_dd:.2f}%**"
    )


# ──────────────────────────────────────────────────────────────────────
# 2. TECHNICALS
# ──────────────────────────────────────────────────────────────────────
with ws_technicals:
    show_guide(
        beginner_mode,
        "Technical Indicators Made Simple",
        "Momentum indicators (RSI, Stochastic, Williams %R) measure whether a stock rose too fast (overbought) or fell too fast (oversold). "
        "MACD tracks trend shifts, and OBV checks if trading volume supports the price move.",
    )

    st.subheader("Technical Consensus Signal Matrix")

    rsi_latest = float(df["RSI"].dropna().iloc[-1]) if not df["RSI"].dropna().empty else 50.0
    macd_latest = float(df["MACD"].dropna().iloc[-1]) if not df["MACD"].dropna().empty else 0.0
    macd_sig_latest = float(df["MACD_Signal"].dropna().iloc[-1]) if not df["MACD_Signal"].dropna().empty else 0.0
    ma20_latest = float(df["MA20"].dropna().iloc[-1]) if not df["MA20"].dropna().empty else curr_price
    ma50_latest = float(df["MA50"].dropna().iloc[-1]) if not df["MA50"].dropna().empty else curr_price
    wr_latest = float(df["Williams_R"].dropna().iloc[-1]) if not df["Williams_R"].dropna().empty else -50.0

    score = 0.0
    reasons = []
    if rsi_latest < 30:
        score += 2
        reasons.append(f"RSI is {rsi_latest:.1f} (<30 oversold) — potential bullish bounce")
    elif rsi_latest > 70:
        score -= 2
        reasons.append(f"RSI is {rsi_latest:.1f} (>70 overbought) — stretched upward")
    elif rsi_latest > 50:
        score += 1
        reasons.append(f"RSI is {rsi_latest:.1f} (>50) — positive momentum")
    else:
        score -= 1
        reasons.append(f"RSI is {rsi_latest:.1f} (<50) — soft momentum")

    if macd_latest > macd_sig_latest:
        score += 1.5
        reasons.append("MACD is above its Signal line — upward momentum")
    else:
        score -= 1.5
        reasons.append("MACD is below its Signal line — downward momentum")

    if curr_price > ma20_latest > ma50_latest:
        score += 2
        reasons.append("Price > SMA20 > SMA50 — bullish trend alignment")
    elif curr_price < ma20_latest < ma50_latest:
        score -= 2
        reasons.append("Price < SMA20 < SMA50 — bearish trend alignment")

    if wr_latest < -80:
        score += 1
        reasons.append(f"Williams %R is {wr_latest:.1f} (<-80 oversold)")
    elif wr_latest > -20:
        score -= 1
        reasons.append(f"Williams %R is {wr_latest:.1f} (>-20 overbought)")
    else:
        reasons.append(f"Williams %R is {wr_latest:.1f} (neutral zone)")

    if score >= 3:
        signal_title, signal_css = "STRONG BUY", "signal-strong-buy"
    elif score >= 1:
        signal_title, signal_css = "BUY", "signal-buy"
    elif score > -1:
        signal_title, signal_css = "NEUTRAL / HOLD", "signal-neutral"
    elif score > -3:
        signal_title, signal_css = "SELL", "signal-sell"
    else:
        signal_title, signal_css = "STRONG SELL", "signal-strong-sell"

    reasons_html = "".join(f"<li>{html.escape(r)}</li>" for r in reasons)
    st.markdown(
        f"""
        <div class="signal-card">
            <div>
                <div style="font-size:0.85rem;color:#94A3B8;text-transform:uppercase;font-weight:700;letter-spacing:0.6px;">
                    Automated Multi-Factor Consensus (Score: {score:+.1f})
                </div>
                <ul style="margin:8px 0 0 0;padding-left:18px;color:#E2E8F0;font-size:0.9rem;line-height:1.55;">
                    {reasons_html}
                </ul>
            </div>
            <div><div class="signal-badge {signal_css}">{signal_title}</div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    fig_tech = make_subplots(
        rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.045,
        subplot_titles=("RSI (14-Day)", "MACD (12, 26, 9)", "Stochastic Oscillator (%K, %D)", "Williams %R (14-Day)"),
    )
    fig_tech.add_trace(go.Scatter(x=df["Date"], y=df["RSI"], name="RSI", line=dict(color="#A78BFA", width=1.8)), row=1, col=1)
    fig_tech.add_hline(y=70, line_dash="dash", line_color="#EF4444", row=1, col=1)
    fig_tech.add_hline(y=30, line_dash="dash", line_color="#10B981", row=1, col=1)

    fig_tech.add_trace(go.Scatter(x=df["Date"], y=df["MACD"], name="MACD", line=dict(color="#00D4FF", width=1.6)), row=2, col=1)
    fig_tech.add_trace(go.Scatter(x=df["Date"], y=df["MACD_Signal"], name="Signal", line=dict(color="#FBBF24", width=1.6)), row=2, col=1)
    macd_colors = np.where(df["MACD_Hist"] >= 0, "#10B981", "#EF4444")
    fig_tech.add_trace(go.Bar(x=df["Date"], y=df["MACD_Hist"], name="Histogram", marker_color=macd_colors), row=2, col=1)

    if "Stoch_K" in df.columns:
        fig_tech.add_trace(go.Scatter(x=df["Date"], y=df["Stoch_K"], name="%K", line=dict(color="#60A5FA", width=1.5)), row=3, col=1)
        fig_tech.add_trace(go.Scatter(x=df["Date"], y=df["Stoch_D"], name="%D", line=dict(color="#F472B6", width=1.5, dash="dot")), row=3, col=1)
        fig_tech.add_hline(y=80, line_dash="dash", line_color="#EF4444", row=3, col=1)
        fig_tech.add_hline(y=20, line_dash="dash", line_color="#10B981", row=3, col=1)

    if "Williams_R" in df.columns:
        fig_tech.add_trace(go.Scatter(x=df["Date"], y=df["Williams_R"], name="Williams %R", line=dict(color="#F97316", width=1.5)), row=4, col=1)
        fig_tech.add_hline(y=-20, line_dash="dash", line_color="#EF4444", annotation_text="Overbought -20", row=4, col=1)
        fig_tech.add_hline(y=-80, line_dash="dash", line_color="#10B981", annotation_text="Oversold -80", row=4, col=1)

    style_plotly_fig(fig_tech, height=820)
    fig_tech.update_layout(margin=dict(t=30, l=10, r=10, b=10), showlegend=False)
    st.plotly_chart(fig_tech, use_container_width=True, key="tech_subplots")

    if "OBV" in df.columns:
        st.subheader("On-Balance Volume (OBV)")
        fig_obv = make_subplots(
            rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.06,
            subplot_titles=("Close Price", "Cumulative Volume Flow (OBV)"),
        )
        fig_obv.add_trace(go.Scatter(x=df["Date"], y=df["Close"], name="Close", line=dict(color="#00D4FF", width=1.8)), row=1, col=1)
        obv_diff_colors = np.where(df["OBV"].diff() >= 0, "#10B981", "#EF4444")
        fig_obv.add_trace(go.Bar(x=df["Date"], y=df["OBV"], name="OBV", marker_color=obv_diff_colors), row=2, col=1)
        style_plotly_fig(fig_obv, height=380)
        fig_obv.update_layout(margin=dict(t=30, l=10, r=10, b=10), showlegend=False)
        st.plotly_chart(fig_obv, use_container_width=True, key="obv_chart")


# ──────────────────────────────────────────────────────────────────────
# 3. FORECASTING & ML LAB
# ──────────────────────────────────────────────────────────────────────
with ws_forecast:
    sub_fc, sub_ml = st.tabs([
        "📈 Time-Series Forecast & Holdout Check",
        "🧠 Walk-Forward ML, TreeSHAP & Drift Monitor",
    ])

    with sub_fc:
        show_guide(
            beginner_mode,
            "About Forecasting & Holdout Validation",
            "Pick a forecast horizon (in trading days) and model. Below the main chart, we hide the last 30 days from the model and test "
            "how accurately it would have predicted them (RMSE, MAE, MAPE) so you can judge reliability before trusting future targets.",
        )

        col_fc1, col_fc2 = st.columns([1, 3])
        with col_fc1:
            st.markdown("**Forecast Settings**")
            forecast_days = st.slider("Horizon (Trading Days)", min_value=7, max_value=180, value=30, step=7)
            ci_level = st.selectbox("Confidence Band", options=[0.80, 0.90, 0.95], index=1)
            model_choice = st.radio(
                "Forecasting Engine",
                ["Facebook Prophet (or Ensemble)", "Holt-Winters Exponential", "Polynomial Trend Line"],
            )

        with col_fc2:
            ds_series = df_full["Date"]
            y_series = df_full["Close"]
            prophet_cls = Prophet if HAS_PROPHET else None

            fc_result = forecast_time_series(
                dates=ds_series,
                close_series=y_series,
                horizon_days=forecast_days,
                ci_level=ci_level,
                model_choice=model_choice,
                prophet_cls=prophet_cls,
            )
            future_dates = fc_result.dates
            yhat_vals = fc_result.yhat
            yhat_lower = fc_result.yhat_lower
            yhat_upper = fc_result.yhat_upper
            use_prophet_model = fc_result.model_used == "Facebook Prophet"
            prophet_model = fc_result.prophet_model
            prophet_forecast = fc_result.prophet_forecast

            st.caption(f"Running **{fc_result.model_used}** on business-day schedule")

            hist_cutoff = ds_series.iloc[-1] - timedelta(days=180)
            hist_recent = df_full[df_full["Date"] >= hist_cutoff]

            fig_fc = go.Figure()
            fig_fc.add_trace(go.Scatter(x=hist_recent["Date"], y=hist_recent["Close"], name="Historical Close", line=dict(color="#00D4FF", width=2.5)))
            fig_fc.add_trace(go.Scatter(x=future_dates, y=yhat_vals, name=f"{fc_result.model_used} ({forecast_days}B)", line=dict(color="#FBBF24", width=2.5, dash="dash")))
            fig_fc.add_trace(go.Scatter(
                x=future_dates + future_dates[::-1],
                y=np.concatenate([yhat_upper, yhat_lower[::-1]]),
                fill="toself", fillcolor="rgba(251,191,36,0.14)", line=dict(color="rgba(0,0,0,0)"),
                name=f"{int(ci_level*100)}% Confidence Band",
            ))
            fig_fc.add_vline(x=ds_series.iloc[-1], line_dash="dot", line_color="#FFFFFF", annotation_text="Latest")
            style_plotly_fig(fig_fc, height=450)
            fig_fc.update_layout(
                margin=dict(t=20, l=10, r=10, b=10),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
                xaxis_title="Date", yaxis_title="Price ($)",
            )
            st.plotly_chart(fig_fc, use_container_width=True, key="forecast_main_chart")

            target_price = float(yhat_vals[-1])
            fc_pct = (target_price - curr_price) / curr_price * 100
            f1, f2, f3, f4 = st.columns(4)
            f1.metric("Projected Target", f"${target_price:,.2f}", f"{fc_pct:+.2f}%")
            f2.metric("Upper Bound", f"${np.max(yhat_upper):,.2f}")
            f3.metric("Lower Bound", f"${np.min(yhat_lower):,.2f}")
            f4.metric("Avg Uncertainty", f"±${(np.mean(yhat_upper - yhat_lower)/2):,.2f}")

            bt_eval = evaluate_classical_backtest(
                dates=ds_series,
                close_series=y_series,
                holdout_days=min(30, max(10, len(y_series) // 10)),
                ci_level=ci_level,
                model_choice=model_choice,
                prophet_cls=prophet_cls,
            )
            if bt_eval is not None:
                st.markdown(f"#### Holdout Validation (Last {len(bt_eval.actual)} Trading Days)")
                b1, b2, b3, b4 = st.columns(4)
                b1.metric("Holdout RMSE", f"${bt_eval.rmse:,.2f}")
                b2.metric("Holdout MAE", f"${bt_eval.mae:,.2f}")
                b3.metric("Holdout MAPE", f"{bt_eval.mape_pct:.2f}%")
                b4.metric("Directional Acc.", f"{bt_eval.directional_accuracy_pct:.1f}%")

                fig_bt = go.Figure()
                fig_bt.add_trace(go.Scatter(x=bt_eval.holdout_dates, y=bt_eval.actual, name="Actual Close", line=dict(color="#00D4FF", width=2)))
                fig_bt.add_trace(go.Scatter(x=bt_eval.holdout_dates, y=bt_eval.predicted, name=f"Predicted ({bt_eval.model_used})", line=dict(color="#10B981", width=2, dash="dash")))
                style_plotly_fig(fig_bt, height=250)
                fig_bt.update_layout(margin=dict(t=15, l=10, r=10, b=10), yaxis_title="Price ($)")
                st.plotly_chart(fig_bt, use_container_width=True, key="forecast_holdout_chart")

            df_fc_display = pd.DataFrame({
                "Date": [d.strftime("%Y-%m-%d") for d in future_dates],
                "Predicted Price ($)": np.round(yhat_vals, 2),
                "Lower Bound ($)": np.round(yhat_lower, 2),
                "Upper Bound ($)": np.round(yhat_upper, 2),
            })
            with st.expander("📋 View & Download Forecast Table"):
                st.dataframe(df_fc_display, use_container_width=True, hide_index=True)
                st.download_button(
                    "📥 Download Forecast CSV",
                    data=df_fc_display.to_csv(index=False).encode("utf-8"),
                    file_name=f"{active_symbol}_forecast_{forecast_days}d.csv",
                    mime="text/csv",
                )

        if use_prophet_model and prophet_model is not None and prophet_forecast is not None:
            st.subheader("Prophet Seasonality Decomposition")
            sc1, sc2 = st.columns(2)
            with sc1:
                if "weekly" in prophet_forecast.columns:
                    fc_wk = prophet_forecast.copy()
                    fc_wk["weekday"] = pd.to_datetime(fc_wk["ds"]).dt.day_name()
                    day_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
                    weekly_avg = fc_wk.groupby("weekday")["weekly"].mean().reindex([d for d in day_order if d in fc_wk["weekday"].values])
                    wk_colors = ["#10B981" if v >= 0 else "#EF4444" for v in weekly_avg.values]
                    fig_wk = go.Figure(go.Bar(x=weekly_avg.index, y=weekly_avg.values, marker_color=wk_colors))
                    style_plotly_fig(fig_wk, height=290)
                    fig_wk.update_layout(title="Weekly Seasonality Effect", yaxis_title="Effect ($)")
                    st.plotly_chart(fig_wk, use_container_width=True, key="prophet_weekly")
            with sc2:
                if "yearly" in prophet_forecast.columns:
                    fc_yr = prophet_forecast.copy()
                    fc_yr["month"] = pd.to_datetime(fc_yr["ds"]).dt.month
                    fc_yr["month_name"] = pd.to_datetime(fc_yr["ds"]).dt.strftime("%b")
                    month_avg = fc_yr.groupby(["month", "month_name"])["yearly"].mean().reset_index().sort_values("month")
                    yr_colors = ["#10B981" if v >= 0 else "#EF4444" for v in month_avg["yearly"].values]
                    fig_yr = go.Figure(go.Bar(x=month_avg["month_name"], y=month_avg["yearly"].values, marker_color=yr_colors))
                    style_plotly_fig(fig_yr, height=290)
                    fig_yr.update_layout(title="Yearly Seasonality Effect", yaxis_title="Effect ($)")
                    st.plotly_chart(fig_yr, use_container_width=True, key="prophet_yearly")

    with sub_ml:
        show_guide(
            beginner_mode,
            "Walk-Forward ML, TreeSHAP & Drift Monitor",
            "We benchmark Naive Persistence vs. Ridge Regression vs. XGBoost across 5 chronological time folds (zero future data leakage). "
            "TreeSHAP shows which indicators pushed the latest prediction up or down, and KS-test drift checks if recent market behavior has shifted.",
        )

        ml_col1, ml_col2, ml_col3 = st.columns([1, 1, 1])
        ml_horizon = ml_col1.slider("ML Horizon (Days)", min_value=5, max_value=60, value=14, step=1, key="ml_lab_horizon")
        ml_ci = ml_col2.selectbox("ML Confidence Band", options=[0.80, 0.90, 0.95], index=1, key="ml_lab_ci")
        ml_col3.markdown("<div style='height:26px'></div>", unsafe_allow_html=True)
        run_ml_btn = ml_col3.button("🚀 Run Walk-Forward Benchmark", use_container_width=True, key="run_ml_lab_btn")

        cache_key = f"ml_lab_{active_symbol}_{ml_horizon}_{ml_ci}_{len(df_full)}"
        if run_ml_btn:
            with st.spinner("Running 5-fold TimeSeriesSplit benchmark & TreeSHAP..."):
                st.session_state[cache_key] = run_ml_forecast(
                    symbol=active_symbol,
                    raw_df=df_full[["Date", "Open", "High", "Low", "Close", "Volume"]],
                    horizon_days=ml_horizon,
                    confidence_level=ml_ci,
                )

        ml_res = st.session_state.get(cache_key)
        if ml_res is None:
            st.info("Click **🚀 Run Walk-Forward Benchmark** above to train Naive, Ridge, and XGBoost across 5 chronological folds and compute TreeSHAP explanations.")
        else:
            best_bm = ml_res.benchmarks[0]
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Walk-Forward Winner", ml_res.best_model)
            m2.metric("Target Price", f"${ml_res.predicted_target_price:,.2f}", f"{ml_res.expected_return_pct:+.2f}%")
            m3.metric("Mean CV RMSE", f"${best_bm.mean_rmse:,.2f}")
            m4.metric("Directional Acc.", f"{best_bm.mean_directional_accuracy_pct:.1f}%")

            st.markdown("### Walk-Forward Model Leaderboard")
            lb_df = pd.DataFrame([
                {
                    "Model": b.model_name,
                    "Mean RMSE ($)": b.mean_rmse,
                    "Mean MAE ($)": b.mean_mae,
                    "Mean MAPE (%)": b.mean_mape_pct,
                    "Directional Accuracy (%)": b.mean_directional_accuracy_pct,
                }
                for b in ml_res.benchmarks
            ])
            st.dataframe(lb_df, use_container_width=True, hide_index=True)

            c_fc_ml, c_shap = st.columns([1.25, 1.0])
            with c_fc_ml:
                fc_pts = pd.DataFrame([p.model_dump() for p in ml_res.forecasts])
                fig_ml_fc = go.Figure()
                hist_tail = df_full.tail(120)
                fig_ml_fc.add_trace(go.Scatter(x=hist_tail["Date"], y=hist_tail["Close"], name="Historical Close", line=dict(color="#00D4FF", width=2)))
                fig_ml_fc.add_trace(go.Scatter(x=fc_pts["date"], y=fc_pts["predicted_price"], name=f"{ml_res.best_model}", line=dict(color="#10B981", width=2.5, dash="dash")))
                fig_ml_fc.add_trace(go.Scatter(
                    x=list(fc_pts["date"]) + list(fc_pts["date"])[::-1],
                    y=list(fc_pts["upper_bound"]) + list(fc_pts["lower_bound"])[::-1],
                    fill="toself", fillcolor="rgba(16,185,129,0.14)", line=dict(color="rgba(0,0,0,0)"),
                    name=f"{int(ml_ci*100)}% Empirical Band",
                ))
                style_plotly_fig(fig_ml_fc, height=370)
                fig_ml_fc.update_layout(title=f"ML Horizon Forecast ({ml_horizon}D)", margin=dict(t=40, l=10, r=10, b=10))
                st.plotly_chart(fig_ml_fc, use_container_width=True, key="ml_lab_fc_chart")

            with c_shap:
                drv_df = pd.DataFrame([d.model_dump() for d in ml_res.top_shap_drivers]).iloc[::-1]
                drv_colors = ["#10B981" if v >= 0 else "#EF4444" for v in drv_df["shap_impact"]]
                fig_shap = go.Figure(go.Bar(
                    x=drv_df["shap_impact"],
                    y=drv_df["feature"],
                    orientation="h",
                    marker_color=drv_colors,
                    text=[f"{v:+.4f}" for v in drv_df["shap_impact"]],
                    textposition="auto",
                ))
                style_plotly_fig(fig_shap, height=370)
                fig_shap.update_layout(title="Latest Prediction TreeSHAP Drivers", xaxis_title="SHAP Return Contribution", margin=dict(t=40, l=10, r=10, b=10))
                st.plotly_chart(fig_shap, use_container_width=True, key="ml_lab_shap_chart")

        st.markdown("### Feature Drift Monitor (KS-Test: Recent 60d vs. Baseline)")
        drift_rep = compute_drift_report(active_symbol, df_full[["Date", "Open", "High", "Low", "Close", "Volume"]])
        d1, d2, d3 = st.columns(3)
        d1.metric("Drift Status", drift_rep.status.upper())
        d2.metric("Shifted Features", f"{drift_rep.drifted_feature_count} / {drift_rep.total_features_checked}")
        d3.metric("Drift Share", f"{drift_rep.drift_share * 100:.1f}%")

        with st.expander("📋 Detailed KS-Test Drift Table & SQLite Experiment Registry"):
            st.dataframe(pd.DataFrame([f.model_dump() for f in drift_rep.features]), use_container_width=True, hide_index=True)
            exp_df = load_experiments(limit=15)
            if not exp_df.empty:
                st.markdown("**Recent Logged Experiment Runs**")
                st.dataframe(exp_df, use_container_width=True, hide_index=True)


# ──────────────────────────────────────────────────────────────────────
# 4. PORTFOLIO & RISK
# ──────────────────────────────────────────────────────────────────────
with ws_portfolio_risk:
    sub_port, sub_risk = st.tabs([
        "💼 Portfolio Backtester (Buy & Hold vs. DCA)",
        "🛡️ Risk Analytics & Monte Carlo Simulator",
    ])

    with sub_port:
        show_guide(
            beginner_mode,
            "Buy & Hold vs. Dollar-Cost Averaging (DCA)",
            "Buy & Hold puts all your money in on day 1. DCA invests a smaller amount every month so you buy more shares when prices dip and fewer when prices spike.",
        )

        c_in1, c_in2, c_in3 = st.columns(3)
        initial_cap = c_in1.number_input("Initial Investment ($)", value=10000, step=1000, min_value=100)
        monthly_dca = c_in2.number_input("Monthly DCA Contribution ($)", value=500, step=100, min_value=0)
        start_sim_date = c_in3.date_input("Simulation Start Date", value=min_date, min_value=min_date, max_value=max_date)

        sim_df = df_full[df_full["Date"].dt.date >= start_sim_date].reset_index(drop=True).copy()
        if len(sim_df) < 5:
            st.warning("⚠️ Please choose an earlier simulation start date (at least 5 trading days).")
        else:
            sim_df, port_metrics = simulate_portfolio_strategies(
                sim_df,
                initial_cap=float(initial_cap),
                monthly_dca=float(monthly_dca),
                rf_rate=rf_rate,
            )
            show_spy_bench = st.checkbox("Overlay S&P 500 (SPY) Buy & Hold Benchmark", value=False)

            st.caption(f"Simulated across **{len(sim_df):,} trading days** with **{int(port_metrics['dca_contributions'])} monthly DCA buys**.")

            p1, p2, p3, p4 = st.columns(4)
            p1.metric("Buy & Hold Final", f"${port_metrics['bh_final']:,.2f}", f"{port_metrics['bh_roi']:+.2f}% ROI")
            p2.metric("Buy & Hold Net P&L", f"${port_metrics['bh_pnl']:,.2f}")
            p3.metric("DCA Final Value", f"${port_metrics['dca_final']:,.2f}", f"{port_metrics['dca_roi']:+.2f}% ROI")
            p4.metric("DCA Total Invested", f"${port_metrics['dca_total_invested']:,.2f}")

            p5, p6, p7, p8 = st.columns(4)
            p5.metric("Buy & Hold CAGR", f"{port_metrics['bh_cagr']:.2f}%", help="Compound Annual Growth Rate.")
            p6.metric("Buy & Hold Sharpe", f"{port_metrics['bh_sharpe']:.2f}", help="Return earned per unit of risk (>1.0 is strong).")
            p7.metric("DCA CAGR", f"{port_metrics['dca_cagr']:.2f}%")
            p8.metric("DCA Sharpe", f"{port_metrics['dca_sharpe']:.2f}")

            p9, p10 = st.columns(2)
            p9.metric("Buy & Hold Max Drawdown", f"{port_metrics['bh_max_dd']:.2f}%")
            p10.metric("DCA Max Drawdown", f"{port_metrics['dca_max_dd']:.2f}%")

            fig_port = go.Figure()
            fig_port.add_trace(go.Scatter(x=sim_df["Date"], y=sim_df["Buy_Hold_Value"], name=f"{active_symbol} Buy & Hold", line=dict(color="#00D4FF", width=2.2)))
            fig_port.add_trace(go.Scatter(x=sim_df["Date"], y=sim_df["DCA_Value"], name=f"{active_symbol} DCA", line=dict(color="#10B981", width=2.2)))

            if show_spy_bench and active_symbol.upper() != "SPY":
                spy_df, _, _ = load_market_data("SPY")
                spy_slice = spy_df[spy_df["Date"].dt.date >= start_sim_date].reset_index(drop=True)
                if len(spy_slice) >= 5:
                    spy_bh = spy_slice["Close"] * (initial_cap / spy_slice["Close"].iloc[0])
                    fig_port.add_trace(go.Scatter(
                        x=spy_slice["Date"], y=spy_bh, name="SPY Benchmark",
                        line=dict(color="#FBBF24", width=1.8, dash="dot"),
                    ))

            style_plotly_fig(fig_port, height=400)
            fig_port.update_layout(margin=dict(t=20, l=10, r=10, b=10), yaxis_title="Portfolio Value ($)")
            st.plotly_chart(fig_port, use_container_width=True, key="portfolio_chart")

            st.subheader("Strategy Drawdown Comparison")
            fig_pdd = go.Figure()
            fig_pdd.add_trace(go.Scatter(x=sim_df["Date"], y=sim_df["Buy_Hold_Drawdown"], name="Buy & Hold DD", line=dict(color="#00D4FF", width=1.5), fill="tozeroy", fillcolor="rgba(0,212,255,0.08)"))
            fig_pdd.add_trace(go.Scatter(x=sim_df["Date"], y=sim_df["DCA_Drawdown"], name="DCA DD", line=dict(color="#10B981", width=1.5), fill="tozeroy", fillcolor="rgba(16,185,129,0.08)"))
            style_plotly_fig(fig_pdd, height=280)
            fig_pdd.update_layout(margin=dict(t=10, l=10, r=10, b=10), yaxis_title="Drawdown (%)")
            st.plotly_chart(fig_pdd, use_container_width=True, key="portfolio_dd_chart")

    with sub_risk:
        show_guide(
            beginner_mode,
            "Understanding Risk & Monte Carlo Simulation",
            "Value at Risk (VaR 95%) estimates the worst expected 1-day drop in 95% of normal trading days. "
            "Monte Carlo simulates hundreds of random future price paths based on historical drift and volatility to map bull, median, and bear outcomes.",
        )

        returns_vec = df["Daily_Return"].dropna()
        var_95 = float(np.percentile(returns_vec, 5) * 100)
        var_99 = float(np.percentile(returns_vec, 1) * 100)

        r1, r2, r3, r4 = st.columns(4)
        r1.metric("Value at Risk (95%)", f"{var_95:.2f}%", help="Expected 1-day loss exceeded only 5% of days.")
        r2.metric("Value at Risk (99%)", f"{var_99:.2f}%", help="Expected 1-day loss exceeded only 1% of days.")
        r3.metric("Annualized Volatility", f"{ann_vol*100:.2f}%")
        r4.metric("Max Drawdown", f"{max_dd:.2f}%")

        vol_series = df["Volatility"].dropna()
        if not vol_series.empty:
            v33, v66 = vol_series.quantile(0.33), vol_series.quantile(0.66)
            cur_vol = float(vol_series.iloc[-1])
            if cur_vol <= v33:
                regime_label, regime_desc = "🟢 Low Volatility Regime", "Calm market conditions relative to history."
            elif cur_vol <= v66:
                regime_label, regime_desc = "🟡 Medium Volatility Regime", "Normal day-to-day market fluctuations."
            else:
                regime_label, regime_desc = "🔴 High Volatility Regime", "Elevated turbulence — wider price swings expected."
            st.info(f"**Current Regime:** {regime_label} (20d Ann. Vol: **{cur_vol:.1f}%**) — {regime_desc}")

        st.subheader("Rolling Volatility & 90-Day Sharpe Ratio")
        fig_vs = make_subplots(
            rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.07,
            subplot_titles=("Annualized Volatility (20-Day Rolling, %)", "Rolling Sharpe Ratio (90-Day)"),
        )
        fig_vs.add_trace(go.Scatter(
            x=df["Date"], y=df["Volatility"], name="Volatility",
            line=dict(color="#F97316", width=1.6), fill="tozeroy", fillcolor="rgba(249,115,22,0.12)",
        ), row=1, col=1)
        if "Rolling_Sharpe" in df.columns:
            rs_colors = np.where(df["Rolling_Sharpe"] >= 0, "#10B981", "#EF4444")
            fig_vs.add_trace(go.Bar(x=df["Date"], y=df["Rolling_Sharpe"], name="Rolling Sharpe", marker_color=rs_colors), row=2, col=1)
            fig_vs.add_hline(y=1, line_dash="dash", line_color="#FBBF24", annotation_text="Strong (>=1.0)", row=2, col=1)
            fig_vs.add_hline(y=0, line_dash="dot", line_color="rgba(255,255,255,0.28)", row=2, col=1)
        style_plotly_fig(fig_vs, height=430)
        fig_vs.update_layout(margin=dict(t=30, l=10, r=10, b=10), showlegend=False)
        st.plotly_chart(fig_vs, use_container_width=True, key="vol_sharpe_chart")

        st.subheader("Monte Carlo Price Path Simulation (Geometric Brownian Motion)")
        mc_cols1, mc_cols2 = st.columns([1, 3])
        with mc_cols1:
            num_sims = st.slider("Simulated Paths", min_value=50, max_value=500, value=200, step=50)
            sim_horizon = st.slider("Horizon (Trading Days)", min_value=30, max_value=252, value=90, step=30)
            fixed_seed = st.checkbox("Reproducible Seed (42)", value=True)

        with mc_cols2:
            mc_dates, sim_matrix = simulate_monte_carlo_gbm(
                curr_price=curr_price,
                daily_returns=returns_vec,
                last_date=df["Date"].iloc[-1],
                num_sims=num_sims,
                sim_horizon=sim_horizon,
                seed=42 if fixed_seed else None,
            )
            p5_mc = np.percentile(sim_matrix, 5, axis=1)
            p50_mc = np.percentile(sim_matrix, 50, axis=1)
            p95_mc = np.percentile(sim_matrix, 95, axis=1)

            fig_mc = go.Figure()
            for s in range(min(50, num_sims)):
                fig_mc.add_trace(go.Scatter(x=mc_dates, y=sim_matrix[:, s], line=dict(color="rgba(0,212,255,0.08)", width=1), showlegend=False))
            fig_mc.add_trace(go.Scatter(x=mc_dates, y=p95_mc, name="95th Percentile (Bull)", line=dict(color="#10B981", width=2.5)))
            fig_mc.add_trace(go.Scatter(x=mc_dates, y=p50_mc, name="50th Percentile (Median)", line=dict(color="#FBBF24", width=2.5)))
            fig_mc.add_trace(go.Scatter(x=mc_dates, y=p5_mc, name="5th Percentile (Bear)", line=dict(color="#EF4444", width=2.5)))
            style_plotly_fig(fig_mc, height=420)
            fig_mc.update_layout(
                margin=dict(t=25, l=10, r=10, b=10),
                yaxis_title="Price ($)",
                title=f"{num_sims} Simulated Paths ({sim_horizon} Trading Days)",
            )
            st.plotly_chart(fig_mc, use_container_width=True, key="monte_carlo_chart")

            mc_end = sim_matrix[-1, :]
            mc1, mc2, mc3, mc4 = st.columns(4)
            mc1.metric("MC Median Price", f"${np.median(mc_end):,.2f}")
            mc2.metric("Bull Case (95th)", f"${np.percentile(mc_end, 95):,.2f}")
            mc3.metric("Bear Case (5th)", f"${np.percentile(mc_end, 5):,.2f}")
            mc4.metric("Prob. Finish Higher", f"{(mc_end > curr_price).mean()*100:.1f}%")


# ──────────────────────────────────────────────────────────────────────
# 5. COMPARE & NEWS
# ──────────────────────────────────────────────────────────────────────
with ws_compare_news:
    sub_cmp, sub_fund = st.tabs([
        "🔄 Multi-Asset Comparison",
        "📰 Fundamentals & News Sentiment",
    ])

    with sub_cmp:
        show_guide(
            beginner_mode,
            "Comparing Assets Fairly",
            "Every selected asset starts normalized at 100 so you can compare percentage growth side-by-side regardless of share price.",
        )

        if not HAS_YFINANCE:
            st.info("💡 Multi-asset comparison requires `yfinance` and an internet connection.")
        else:
            compare_tickers_input = st.multiselect(
                "Select 2–5 assets to compare",
                options=["AAPL", "MSFT", "NVDA", "TSLA", "GOOGL", "AMZN", "SPY", "QQQ", "BTC-USD", "META", "AMD", "NFLX", "JPM", "V", "GLD"],
                default=["AAPL", "MSFT", "NVDA", "SPY"],
            )
            compare_period = st.select_slider("Comparison Window", options=["3mo", "6mo", "1y", "2y", "5y"], value="1y")

            if len(compare_tickers_input) < 2:
                st.warning("⚠️ Select at least 2 tickers to compare.")
            else:
                with st.spinner("Fetching multi-asset comparison data..."):
                    compare_data = load_comparison_data(tuple(compare_tickers_input), compare_period)

                if not compare_data:
                    st.info("Could not reach live Yahoo Finance right now. Check your network connection or try again shortly.")
                else:
                    PALETTE = ["#00D4FF", "#10B981", "#FBBF24", "#F472B6", "#A78BFA", "#F97316", "#60A5FA"]
                    fig_norm = go.Figure()
                    returns_summary = {}

                    for idx, (ticker, cdf) in enumerate(compare_data.items()):
                        if cdf.empty:
                            continue
                        base = cdf["Close"].iloc[0]
                        normalized = (cdf["Close"] / base) * 100
                        dr_t = cdf["Close"].pct_change().dropna()
                        ann_ret_t = dr_t.mean() * 252 * 100
                        ann_vol_t = dr_t.std() * np.sqrt(252) * 100
                        total_ret = normalized.iloc[-1] - 100
                        max_dd_t = ((cdf["Close"] - cdf["Close"].cummax()) / cdf["Close"].cummax() * 100).min()
                        sharpe_t = (ann_ret_t / 100 - rf_rate) / (ann_vol_t / 100) if ann_vol_t > 0 else 0

                        returns_summary[ticker] = {
                            "Total Return (%)": round(total_ret, 2),
                            "Ann. Return (%)": round(ann_ret_t, 2),
                            "Ann. Volatility (%)": round(ann_vol_t, 2),
                            "Sharpe Ratio": round(sharpe_t, 2),
                            "Max Drawdown (%)": round(max_dd_t, 2),
                        }
                        fig_norm.add_trace(go.Scatter(x=cdf["Date"], y=normalized, name=ticker, line=dict(color=PALETTE[idx % len(PALETTE)], width=2.2)))

                    fig_norm.add_hline(y=100, line_dash="dot", line_color="rgba(255,255,255,0.3)", annotation_text="Base 100")
                    style_plotly_fig(fig_norm, height=410)
                    fig_norm.update_layout(
                        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
                        yaxis_title="Indexed Price (Base = 100)",
                        title="Normalized Performance Comparison",
                    )
                    st.plotly_chart(fig_norm, use_container_width=True, key="compare_norm_chart")

                    st.dataframe(pd.DataFrame(returns_summary).T, use_container_width=True)

                    close_df = pd.DataFrame()
                    for t, cdf in compare_data.items():
                        if not cdf.empty:
                            s = cdf.set_index("Date")["Close"].rename(t)
                            close_df = s.to_frame() if close_df.empty else close_df.join(s, how="outer")

                    col_corr_c, col_scat = st.columns(2)
                    with col_corr_c:
                        if not close_df.empty and close_df.shape[1] >= 2:
                            corr_m = close_df.pct_change().corr()
                            fig_corr_c = px.imshow(corr_m, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1, title="Return Correlation Matrix")
                            style_plotly_fig(fig_corr_c, height=360)
                            st.plotly_chart(fig_corr_c, use_container_width=True, key="compare_corr_chart")

                    with col_scat:
                        if returns_summary:
                            fig_scat = go.Figure()
                            for idx2, (t, v) in enumerate(returns_summary.items()):
                                fig_scat.add_trace(go.Scatter(
                                    x=[v["Ann. Volatility (%)"]],
                                    y=[v["Ann. Return (%)"]],
                                    mode="markers+text",
                                    text=[t], textposition="top center",
                                    marker=dict(size=18, color=PALETTE[idx2 % len(PALETTE)], line=dict(width=1.5, color="#FFFFFF")),
                                    name=t,
                                ))
                            fig_scat.add_hline(y=0, line_dash="dot", line_color="rgba(255,255,255,0.3)")
                            style_plotly_fig(fig_scat, height=360)
                            fig_scat.update_layout(title="Risk vs. Return Profile", showlegend=False, xaxis_title="Annualized Volatility (%)", yaxis_title="Annualized Return (%)")
                            st.plotly_chart(fig_scat, use_container_width=True, key="compare_scatter_chart")

    with sub_fund:
        st.subheader(f"Fundamentals, Analyst Targets & News — {active_symbol}")
        if not HAS_YFINANCE or active_symbol == "LOCAL":
            st.info("💡 Select a live stock ticker (e.g. `AAPL`, `MSFT`, `NVDA`) to view fundamentals and recent news.")
        else:
            with st.spinner(f"Loading fundamentals for {active_symbol}..."):
                fund_info, fund_news = load_fundamentals(active_symbol)

            if fund_info:
                long_name = fund_info.get("longName", active_symbol)
                sector = fund_info.get("sector", "N/A")
                industry = fund_info.get("industry", "N/A")
                country = fund_info.get("country", "N/A")
                st.markdown(f"**{long_name}** &nbsp;·&nbsp; Sector: **{sector}** &nbsp;·&nbsp; Industry: **{industry}** &nbsp;·&nbsp; {country}")

                m1, m2, m3, m4, m5, m6 = st.columns(6)
                mc = fund_info.get("marketCap", 0) or 0
                m1.metric("Market Cap", f"${mc/1e12:.2f}T" if mc > 1e12 else (f"${mc/1e9:.1f}B" if mc > 1e9 else "N/A"))
                pe = fund_info.get("trailingPE")
                m2.metric("P/E (TTM)", f"{pe:.1f}" if isinstance(pe, (int, float)) else "N/A")
                fpe = fund_info.get("forwardPE")
                m3.metric("Forward P/E", f"{fpe:.1f}" if isinstance(fpe, (int, float)) else "N/A")
                eps = fund_info.get("trailingEps")
                m4.metric("EPS (TTM)", f"${eps:.2f}" if isinstance(eps, (int, float)) else "N/A")
                beta = fund_info.get("beta")
                m5.metric("Beta", f"{beta:.2f}" if isinstance(beta, (int, float)) else "N/A")
                dy = fund_info.get("dividendYield")
                m6.metric("Div Yield", f"{dy*100:.2f}%" if isinstance(dy, (int, float)) else "N/A")

                target_mean = fund_info.get("targetMeanPrice")
                target_high = fund_info.get("targetHighPrice")
                target_low = fund_info.get("targetLowPrice")
                recommendation = str(fund_info.get("recommendationKey", "N/A")).upper().replace("_", " ")
                num_analysts = fund_info.get("numberOfAnalystOpinions", "N/A")

                at1, at2, at3, at4, at5 = st.columns(5)
                at1.metric("Analyst Rating", recommendation)
                at2.metric("# Analysts", num_analysts)
                at3.metric("Target High", f"${target_high:.2f}" if isinstance(target_high, (int, float)) else "N/A")
                upside_str = f"{(target_mean/curr_price - 1)*100:+.1f}% upside" if isinstance(target_mean, (int, float)) else ""
                at4.metric("Target Mean", f"${target_mean:.2f}" if isinstance(target_mean, (int, float)) else "N/A", upside_str)
                at5.metric("Target Low", f"${target_low:.2f}" if isinstance(target_low, (int, float)) else "N/A")

                if all(isinstance(v, (int, float)) for v in [target_low, target_mean, target_high]):
                    fig_gauge = go.Figure(go.Indicator(
                        mode="gauge+number+delta",
                        value=curr_price,
                        delta={"reference": target_mean, "increasing": {"color": "#10B981"}, "decreasing": {"color": "#EF4444"}},
                        gauge={
                            "axis": {"range": [target_low * 0.9, target_high * 1.08]},
                            "bar": {"color": "#00D4FF"},
                            "steps": [
                                {"range": [target_low * 0.9, target_low], "color": "rgba(239,68,68,0.28)"},
                                {"range": [target_low, target_mean], "color": "rgba(16,185,129,0.14)"},
                                {"range": [target_mean, target_high], "color": "rgba(16,185,129,0.24)"},
                            ],
                            "threshold": {"line": {"color": "#FBBF24", "width": 3}, "thickness": 0.75, "value": target_mean},
                        },
                        title={"text": "Current Price vs. Analyst Target Range", "font": {"color": "#F8FAFC", "size": 14}},
                        number={"prefix": "$", "font": {"color": "#F8FAFC"}},
                    ))
                    style_plotly_fig(fig_gauge, height=290)
                    fig_gauge.update_layout(margin=dict(t=45, l=20, r=20, b=10))
                    st.plotly_chart(fig_gauge, use_container_width=True, key="analyst_gauge")
            else:
                st.info(f"Fundamental metrics are not available for **{active_symbol}** right now.")

            st.subheader("Latest News & Sentiment")
            if fund_news:
                all_scores = []
                for article in fund_news[:10]:
                    parsed = parse_yfinance_news_item(article)
                    sent_label, s_score, s_color = score_news_sentiment(parsed["title"])
                    all_scores.append(s_score)
                    st.markdown(
                        f"""
                        <div class="news-card">
                            <a href="{html.escape(parsed['link'])}" target="_blank">{html.escape(parsed['title'])}</a>
                            <div class="news-meta">
                                <span style="color:{s_color};font-weight:700;">{sent_label}</span>
                                &nbsp;·&nbsp; {html.escape(parsed['publisher'])}
                                &nbsp;·&nbsp; {html.escape(parsed['date_str'])}
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                avg_sent = float(np.mean(all_scores))
                overall_sent = "🟢 Bullish" if avg_sent > 0.4 else ("🔴 Bearish" if avg_sent < -0.4 else "⚪ Neutral")
                sent_counts = {
                    "Positive": sum(1 for s in all_scores if s > 0),
                    "Neutral": sum(1 for s in all_scores if s == 0),
                    "Negative": sum(1 for s in all_scores if s < 0),
                }
                fig_sent = go.Figure(go.Bar(
                    x=list(sent_counts.keys()), y=list(sent_counts.values()),
                    marker_color=["#10B981", "#94A3B8", "#EF4444"],
                    text=list(sent_counts.values()), textposition="outside",
                ))
                style_plotly_fig(fig_sent, height=260)
                fig_sent.update_layout(title=f"Headline Sentiment ({overall_sent}, avg={avg_sent:+.2f})", yaxis_title="Articles")
                st.plotly_chart(fig_sent, use_container_width=True, key="sentiment_chart")
            else:
                st.info(f"No recent news articles returned for **{active_symbol}**.")


# ──────────────────────────────────────────────────────────────────────
# 6. AI ANALYST & DATA EXPLORER
# ──────────────────────────────────────────────────────────────────────
with ws_analyst_data:
    sub_ai, sub_data = st.tabs([
        "💬 Grounded AI Financial Analyst",
        "📄 Data Explorer & Export Hub",
    ])

    with sub_ai:
        show_guide(
            beginner_mode,
            "How the Grounded AI Analyst Works",
            "Unlike generic chatbots that guess numbers, this analyst runs 4 live Python tools (Technicals, Walk-Forward ML + TreeSHAP, Risk VaR, and KS Drift) "
            "and cites only verified metrics from those tools with full execution traces.",
        )

        preset_q = st.selectbox(
            "Choose a Question",
            [
                "What is the short-term outlook, key ML drivers, and risk profile?",
                "Should I be cautious about volatility or feature drift right now?",
                "Summarize the bull vs bear case backed by TreeSHAP and technicals.",
            ],
            key="ai_preset_q",
        )
        user_q = st.text_input("Or Ask Your Own Question", value=preset_q, key="ai_custom_q")

        if st.button("🔍 Generate Grounded Analysis", type="primary", key="run_ai_analyst_btn"):
            with st.spinner("Running quantitative tools and verifying metric citations..."):
                st.session_state["ai_analyst_result"] = analyze_stock_with_agent(
                    symbol=active_symbol,
                    question=user_q,
                    horizon_days=14,
                    raw_df=df_full[["Date", "Open", "High", "Low", "Close", "Volume"]],
                    prefer_live_data=False,
                )

        agent_res = st.session_state.get("ai_analyst_result")
        if agent_res and agent_res.symbol == active_symbol.upper():
            st.info(f"**Mode:** `{agent_res.mode}` &nbsp;·&nbsp; **Total Tool Latency:** `{agent_res.total_latency_ms:.1f} ms`")
            st.markdown(f"#### Executive Summary\n{agent_res.executive_summary}")

            col_b, col_r = st.columns(2)
            with col_b:
                bull_items = "".join(f"<li>{html.escape(item)}</li>" for item in agent_res.bull_case)
                st.markdown(
                    f'<div class="thesis-card bull"><h4>🟢 Bull Case</h4><ul>{bull_items}</ul></div>',
                    unsafe_allow_html=True,
                )
            with col_r:
                bear_items = "".join(f"<li>{html.escape(item)}</li>" for item in agent_res.bear_case)
                st.markdown(
                    f'<div class="thesis-card bear"><h4>🔴 Bear Case</h4><ul>{bear_items}</ul></div>',
                    unsafe_allow_html=True,
                )

            st.markdown(f"#### 🛡️ Risk Assessment\n{agent_res.risk_assessment}")
            with st.expander("📌 Cited Metrics & Auditable Tool Traces"):
                st.json(agent_res.cited_metrics)
                st.dataframe(pd.DataFrame([t.model_dump() for t in agent_res.tool_traces]), use_container_width=True, hide_index=True)

    with sub_data:
        st.subheader("Feature Correlation Heatmap & Dataset Export")
        corr_vars = [c for c in ["Close", "Volume", "MA20", "MA50", "RSI", "MACD", "Volatility", "Drawdown", "OBV", "Williams_R"] if c in df.columns]
        fig_corr = px.imshow(df[corr_vars].corr(), text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1, title="Feature Correlation Matrix")
        style_plotly_fig(fig_corr, height=440)
        fig_corr.update_layout(margin=dict(t=35, l=10, r=10, b=10))
        st.plotly_chart(fig_corr, use_container_width=True, key="corr_heatmap")

        st.markdown("### Summary Statistics")
        display_cols = [c for c in ["Close", "Open", "High", "Low", "Volume", "Daily_Return", "Volatility", "RSI", "ATR", "Williams_R"] if c in df.columns]
        st.dataframe(df[display_cols].describe().T, use_container_width=True)

        st.markdown("### Filtered OHLCV + Indicator Table")
        st.dataframe(df, use_container_width=True, height=340, hide_index=True)

        d_col1, d_col2 = st.columns(2)
        d_col1.download_button(
            "📥 Download Filtered CSV",
            data=df.to_csv(index=False).encode("utf-8"),
            file_name=f"{active_symbol}_data_filtered.csv",
            mime="text/csv",
            use_container_width=True,
        )
        d_col2.download_button(
            "📥 Download JSON Export",
            data=df.to_json(orient="records", date_format="iso").encode("utf-8"),
            file_name=f"{active_symbol}_data_filtered.json",
            mime="application/json",
            use_container_width=True,
        )


# ======================================================================
# FOOTER
# ======================================================================
st.divider()
st.caption(
    "🚀 Built with Streamlit · XGBoost · scikit-learn · FastAPI · Plotly · SciPy  |  "
    "Real-Time Stock Market Predictive Analytics Platform v3.0"
)

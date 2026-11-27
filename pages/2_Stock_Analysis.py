import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from finance_ai.stocks import (
    PERIOD_DAYS,
    StockPredictor,
    add_indicators,
    load_price_history,
    monte_carlo_forecast,
    trend_signals,
)
from finance_ai.ui import PALETTE, STANCE_COLORS, disclaimer, page_setup

page_setup(
    "Stock Analysis & Prediction",
    "📈",
    "Analyse historical prices, read market trends from technical indicators and see what a machine-learning "
    "model can (and cannot) predict.",
)

with st.sidebar:
    st.header("Settings")
    ticker = st.text_input(
        "Ticker symbol", "AAPL", help="Any Yahoo Finance symbol, e.g. MSFT, TSLA, RELIANCE.NS"
    ).upper()
    period = st.selectbox("History", list(PERIOD_DAYS), index=2)
    use_live = st.toggle("Live data (Yahoo Finance)", value=True)
    threshold = st.slider(
        "Model buy threshold",
        0.40,
        0.70,
        0.50,
        0.01,
        help="Backtest goes long when P(up) is at least this value, otherwise holds cash.",
    )
    horizon = st.slider("Forecast horizon (trading days)", 5, 120, 30)


@st.cache_data(ttl=3600, show_spinner="Loading prices...")
def get_prices(ticker: str, period: str, use_live: bool):
    return load_price_history(ticker, period, use_live)


@st.cache_data(show_spinner="Training and backtesting the model...")
def get_report(ticker: str, period: str, use_live: bool, threshold: float):
    prices, _ = get_prices(ticker, period, use_live)
    return StockPredictor(threshold=threshold).fit_evaluate(prices)


prices, source = get_prices(ticker, period, use_live)
if source == "synthetic":
    st.warning(
        f"Live prices for **{ticker}** were unavailable (offline, blocked or unknown symbol), so this page uses "
        f"a **synthetic price series** seeded from the ticker name. Everything below still works the same way.",
        icon="🧪",
    )

ind = add_indicators(prices)
last, prev = ind.iloc[-1], ind.iloc[-2]
c1, c2, c3, c4 = st.columns(4)
c1.metric(f"{ticker} close", f"{last['Close']:,.2f}", f"{last['Close'] / prev['Close'] - 1:+.2%}")
c2.metric("RSI (14)", f"{last['RSI_14']:.0f}")
c3.metric("20-day volatility (ann.)", f"{last['Volatility_20']:.0%}")
period_ret = ind["Close"].iloc[-1] / ind["Close"].iloc[0] - 1
c4.metric(f"Return over {period}", f"{period_ret:+.1%}")

chart_tab, signal_tab, model_tab, forecast_tab = st.tabs(
    ["Chart", "Trend signals", "ML prediction", "Price range forecast"]
)

with chart_tab:
    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        row_heights=[0.6, 0.2, 0.2],
        vertical_spacing=0.03,
        subplot_titles=("Price, moving averages & Bollinger Bands", "RSI (14)", "MACD"),
    )
    fig.add_candlestick(
        x=ind.index, open=ind["Open"], high=ind["High"], low=ind["Low"], close=ind["Close"], name="Price", row=1, col=1
    )
    for col, color in [("SMA_20", "#f59e0b"), ("SMA_50", "#2563eb"), ("SMA_200", "#7c3aed")]:
        fig.add_scatter(
            x=ind.index, y=ind[col], name=col.replace("_", " "), line=dict(width=1.5, color=color), row=1, col=1
        )
    fig.add_scatter(
        x=ind.index,
        y=ind["BB_Upper"],
        name="Bollinger upper",
        line=dict(width=1, dash="dot", color="#94a3b8"),
        row=1,
        col=1,
    )
    fig.add_scatter(
        x=ind.index,
        y=ind["BB_Lower"],
        name="Bollinger lower",
        line=dict(width=1, dash="dot", color="#94a3b8"),
        fill="tonexty",
        fillcolor="rgba(148,163,184,0.08)",
        row=1,
        col=1,
    )
    fig.add_scatter(x=ind.index, y=ind["RSI_14"], name="RSI", line=dict(color=PALETTE["primary"]), row=2, col=1)
    for level in (30, 70):
        fig.add_hline(y=level, line=dict(dash="dash", color="#94a3b8", width=1), row=2, col=1)
    fig.add_bar(
        x=ind.index,
        y=ind["MACD_Hist"],
        name="MACD histogram",
        marker_color=[PALETTE["positive"] if v >= 0 else PALETTE["negative"] for v in ind["MACD_Hist"].fillna(0)],
        row=3,
        col=1,
    )
    fig.add_scatter(x=ind.index, y=ind["MACD"], name="MACD", line=dict(color="#0f172a", width=1.2), row=3, col=1)
    fig.add_scatter(
        x=ind.index, y=ind["MACD_Signal"], name="Signal", line=dict(color="#f59e0b", width=1.2), row=3, col=1
    )
    fig.update_layout(
        height=820, xaxis_rangeslider_visible=False, legend=dict(orientation="h", y=-0.06), margin=dict(t=40, b=20)
    )
    st.plotly_chart(fig)

with signal_tab:
    signals = trend_signals(prices)
    score = sum({"bullish": 1, "bearish": -1}.get(s.stance, 0) for s in signals)
    overall = "Bullish" if score >= 2 else "Bearish" if score <= -2 else "Mixed"
    st.markdown(f"### Overall technical picture: **{overall}** ({score:+d})")
    st.caption("A tally of the signals below - a description of the recent trend, not a forecast or a recommendation.")
    for s in signals:
        color = STANCE_COLORS[s.stance]
        st.markdown(
            f"<div style='border-left:4px solid {color};padding:6px 12px;margin:6px 0'>"
            f"<b>{s.name}</b> <span style='color:{color};font-size:0.85em'>({s.stance})</span><br>{s.detail}</div>",
            unsafe_allow_html=True,
        )

with model_tab:
    try:
        report = get_report(ticker, period, use_live, threshold)
    except ValueError as e:
        st.error(str(e))
        st.stop()
    m = report.metrics
    p_up = report.next_day_up_probability
    st.markdown(
        f"#### Model's estimate for the next trading day after {report.as_of:%d %b %Y}: "
        f"**{p_up:.0%} chance of closing higher**"
    )
    st.progress(p_up)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Test accuracy", f"{m['accuracy']:.1%}", f"{m['accuracy'] - m['baseline_accuracy']:+.1%} vs baseline")
    c2.metric(
        "Walk-forward CV accuracy",
        f"{m['cv_accuracy_mean']:.1%}",
        f"± {m['cv_accuracy_std']:.1%}",
        delta_color="off",
        delta_arrow="off",
    )
    c3.metric("ROC AUC", f"{m['roc_auc']:.3f}", help="0.5 = no better than chance")
    c4.metric("Precision on 'up' calls", f"{m['precision']:.1%}")
    if m["accuracy"] - m["baseline_accuracy"] < 0.02:
        st.info(
            "The model is not meaningfully beating the naive baseline (always predicting the more common "
            "direction). That is the usual, honest result for next-day price direction: daily moves are "
            "mostly noise. Treat the probability above as a weak signal at best.",
            icon="📉",
        )

    bt = report.backtest
    fig = go.Figure()
    fig.add_scatter(
        x=bt.index, y=bt["strategy"], name="Model strategy (long/cash)", line=dict(color=PALETTE["primary"], width=2.5)
    )
    fig.add_scatter(x=bt.index, y=bt["buy_and_hold"], name="Buy & hold", line=dict(color="#94a3b8", width=2))
    fig.update_layout(
        title=f"Backtest on the last {m['test_days']} trading days (out-of-sample, 5 bps per trade)",
        yaxis_title="Growth of 1",
        height=400,
        legend=dict(orientation="h", y=-0.2),
    )
    st.plotly_chart(fig)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "Strategy return", f"{m['strategy_return']:+.1%}", f"{m['strategy_return'] - m['buy_hold_return']:+.1%} vs B&H"
    )
    c2.metric(
        "Sharpe ratio",
        f"{m['strategy_sharpe']:.2f}",
        f"B&H {m['buy_hold_sharpe']:.2f}",
        delta_color="off",
        delta_arrow="off",
    )
    c3.metric(
        "Max drawdown",
        f"{m['strategy_max_drawdown']:.1%}",
        f"B&H {m['buy_hold_max_drawdown']:.1%}",
        delta_color="off",
        delta_arrow="off",
    )
    c4.metric("Time in market", f"{m['time_in_market']:.0%}")

    imp = report.feature_importance.sort_values()
    fig = go.Figure(go.Bar(x=imp.values, y=imp.index, orientation="h", marker_color=PALETTE["primary"]))
    fig.update_layout(title="What the model pays attention to (feature importance)", height=420)
    st.plotly_chart(fig)

with forecast_tab:
    fc = monte_carlo_forecast(prices, days=horizon)
    hist = prices["Close"].iloc[-120:]
    fig = go.Figure()
    fig.add_scatter(x=hist.index, y=hist, name="History", line=dict(color="#0f172a"))
    fig.add_scatter(x=fc.index, y=fc["p95"], line=dict(width=0), showlegend=False, hoverinfo="skip")
    fig.add_scatter(
        x=fc.index, y=fc["p5"], name="90% range", fill="tonexty", fillcolor="rgba(37,99,235,0.12)", line=dict(width=0)
    )
    fig.add_scatter(x=fc.index, y=fc["p75"], line=dict(width=0), showlegend=False, hoverinfo="skip")
    fig.add_scatter(
        x=fc.index, y=fc["p25"], name="50% range", fill="tonexty", fillcolor="rgba(37,99,235,0.25)", line=dict(width=0)
    )
    fig.add_scatter(x=fc.index, y=fc["p50"], name="Median path", line=dict(color=PALETTE["primary"], dash="dash"))
    fig.update_layout(
        title=f"Monte Carlo range for the next {horizon} trading days (2,000 simulated paths)",
        height=460,
        legend=dict(orientation="h", y=-0.15),
    )
    st.plotly_chart(fig)
    end = fc.iloc[-1]
    st.markdown(
        f"Based on the last year's daily returns, the price in {horizon} trading days falls between "
        f"**{end['p5']:,.2f}** and **{end['p95']:,.2f}** in 90% of simulations (median {end['p50']:,.2f}). "
        f"This shows the *spread of plausible outcomes* if the recent volatility persists - not a target."
    )

disclaimer("Past performance does not predict future returns.")

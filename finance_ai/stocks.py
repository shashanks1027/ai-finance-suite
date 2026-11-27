"""Project 2 - AI-Based Stock Market Analysis and Prediction.

* ``load_price_history`` - live daily prices from Yahoo Finance (via yfinance),
  falling back to a deterministic synthetic series when offline.
* ``add_indicators`` / ``trend_signals`` - SMA/EMA, MACD, RSI, Bollinger Bands,
  ATR and volatility, plus plain-language trend insights.
* ``StockPredictor`` - a random forest that estimates the probability that the
  next trading day closes higher, evaluated with walk-forward validation and a
  long/flat backtest against buy-and-hold.
* ``monte_carlo_forecast`` - a price fan chart from simulated return paths.

Educational use only: short-horizon price direction is close to a coin flip,
and the evaluation is built to show that honestly rather than hide it.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, roc_auc_score
from sklearn.model_selection import TimeSeriesSplit

from .synthetic import generate_stock_prices

PERIOD_DAYS = {"6mo": 126, "1y": 252, "2y": 504, "5y": 1260}
TRADING_DAYS = 252


def load_price_history(ticker: str, period: str = "2y", use_live: bool = True) -> tuple[pd.DataFrame, str]:
    """Return (OHLCV frame indexed by date, source) where source is "yahoo" or "synthetic".

    Set the environment variable FINANCE_SUITE_OFFLINE=1 to never touch the network.
    """
    ticker = ticker.strip().upper() or "DEMO"
    if use_live and not os.environ.get("FINANCE_SUITE_OFFLINE"):
        try:
            import yfinance as yf

            logging.getLogger("yfinance").setLevel(logging.CRITICAL)
            df = yf.download(ticker, period=period, auto_adjust=True, progress=False, timeout=10)
            if df is not None and not df.empty:
                if isinstance(df.columns, pd.MultiIndex):
                    df.columns = df.columns.get_level_values(0)
                df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
                if len(df) >= 60:
                    df.index = pd.DatetimeIndex(df.index).tz_localize(None)
                    df.index.name = "Date"
                    return df, "yahoo"
        except Exception:  # network blocked, unknown ticker, rate limit...
            pass
    return generate_stock_prices(ticker, PERIOD_DAYS.get(period, 504)), "synthetic"


# ---------------------------------------------------------------------------
# Technical indicators
# ---------------------------------------------------------------------------


def rsi(close: pd.Series, window: int = 14) -> pd.Series:
    """Wilder's Relative Strength Index."""
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / window, adjust=False, min_periods=window).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / window, adjust=False, min_periods=window).mean()
    rs = gain / loss.replace(0, np.nan)
    return (100 - 100 / (1 + rs)).fillna(100.0).where(gain.notna())


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    close = out["Close"]
    out["Return"] = close.pct_change()
    for w in (20, 50, 200):
        out[f"SMA_{w}"] = close.rolling(w).mean()
    out["EMA_12"] = close.ewm(span=12, adjust=False).mean()
    out["EMA_26"] = close.ewm(span=26, adjust=False).mean()
    out["MACD"] = out["EMA_12"] - out["EMA_26"]
    out["MACD_Signal"] = out["MACD"].ewm(span=9, adjust=False).mean()
    out["MACD_Hist"] = out["MACD"] - out["MACD_Signal"]
    out["RSI_14"] = rsi(close)
    std20 = close.rolling(20).std()
    out["BB_Upper"] = out["SMA_20"] + 2 * std20
    out["BB_Lower"] = out["SMA_20"] - 2 * std20
    out["BB_PctB"] = (close - out["BB_Lower"]) / (out["BB_Upper"] - out["BB_Lower"])
    prev_close = close.shift(1)
    true_range = pd.concat(
        [out["High"] - out["Low"], (out["High"] - prev_close).abs(), (out["Low"] - prev_close).abs()], axis=1
    ).max(axis=1)
    out["ATR_14"] = true_range.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    out["Volatility_20"] = out["Return"].rolling(20).std() * np.sqrt(TRADING_DAYS)
    return out


@dataclass
class Signal:
    name: str
    stance: str  # "bullish" | "bearish" | "neutral"
    detail: str


def trend_signals(df: pd.DataFrame) -> list[Signal]:
    """Plain-language reading of the latest indicator values."""
    ind = add_indicators(df)
    last = ind.iloc[-1]
    signals: list[Signal] = []
    close = last["Close"]

    if pd.notna(last["SMA_50"]) and pd.notna(last["SMA_200"]):
        golden = last["SMA_50"] > last["SMA_200"]
        recent_cross = (np.sign(ind["SMA_50"] - ind["SMA_200"]).diff().iloc[-20:] != 0).any()
        name = ("Golden cross" if golden else "Death cross") + (" (last 20 days)" if recent_cross else "")
        signals.append(
            Signal(
                name,
                "bullish" if golden else "bearish",
                f"50-day average {last['SMA_50']:,.2f} is {'above' if golden else 'below'} the "
                f"200-day average {last['SMA_200']:,.2f} - a long-term "
                f"{'up' if golden else 'down'}trend.",
            )
        )
    if pd.notna(last["SMA_50"]):
        above = close > last["SMA_50"]
        signals.append(
            Signal(
                "Price vs 50-day average",
                "bullish" if above else "bearish",
                f"Close {close:,.2f} is {abs(close / last['SMA_50'] - 1):.1%} "
                f"{'above' if above else 'below'} its 50-day average.",
            )
        )
    r = last["RSI_14"]
    if pd.notna(r):
        if r >= 70:
            signals.append(Signal("RSI overbought", "bearish", f"RSI is {r:.0f} (>= 70): the rally may be stretched."))
        elif r <= 30:
            signals.append(Signal("RSI oversold", "bullish", f"RSI is {r:.0f} (<= 30): selling may be overdone."))
        else:
            signals.append(Signal("RSI neutral", "neutral", f"RSI is {r:.0f}, between 30 and 70."))
    hist = ind["MACD_Hist"].iloc[-2:]
    if hist.notna().all():
        if hist.iloc[-2] <= 0 < hist.iloc[-1]:
            signals.append(Signal("MACD bullish crossover", "bullish", "MACD just crossed above its signal line."))
        elif hist.iloc[-2] >= 0 > hist.iloc[-1]:
            signals.append(Signal("MACD bearish crossover", "bearish", "MACD just crossed below its signal line."))
        else:
            stance = "bullish" if hist.iloc[-1] > 0 else "bearish"
            signals.append(
                Signal(
                    "MACD momentum", stance, f"MACD is {'above' if stance == 'bullish' else 'below'} its signal line."
                )
            )
    pctb = last["BB_PctB"]
    if pd.notna(pctb) and (pctb > 1 or pctb < 0):
        signals.append(
            Signal(
                "Outside Bollinger Bands",
                "bearish" if pctb > 1 else "bullish",
                f"Price closed {'above the upper' if pctb > 1 else 'below the lower'} band - "
                f"often followed by mean reversion.",
            )
        )
    vol = last["Volatility_20"]
    if pd.notna(vol):
        hist_vol = ind["Volatility_20"].median()
        level = "high" if vol > hist_vol * 1.3 else "low" if vol < hist_vol * 0.7 else "normal"
        signals.append(
            Signal(
                f"Volatility {level}",
                "neutral",
                f"20-day annualised volatility is {vol:.0%} (typical for this stock: {hist_vol:.0%}).",
            )
        )
    window = ind["Close"].iloc[-TRADING_DAYS:]
    signals.append(
        Signal(
            "52-week range",
            "neutral",
            f"Price is {close / window.max() - 1:.1%} from the 52-week high ({window.max():,.2f}) and "
            f"{close / window.min() - 1:+.1%} from the low ({window.min():,.2f}).",
        )
    )
    return signals


# ---------------------------------------------------------------------------
# Machine learning
# ---------------------------------------------------------------------------

FEATURES = [
    "ret_1",
    "ret_2",
    "ret_5",
    "ret_10",
    "ret_20",
    "rsi",
    "macd_hist",
    "dist_sma20",
    "dist_sma50",
    "bb_pctb",
    "volatility",
    "atr",
    "volume_z",
]
FEATURE_LABELS = {
    "ret_1": "1-day return",
    "ret_2": "2-day return",
    "ret_5": "5-day return",
    "ret_10": "10-day return",
    "ret_20": "20-day return",
    "rsi": "RSI (14)",
    "macd_hist": "MACD histogram",
    "dist_sma20": "Distance from SMA 20",
    "dist_sma50": "Distance from SMA 50",
    "bb_pctb": "Bollinger %B",
    "volatility": "20-day volatility",
    "atr": "ATR / price",
    "volume_z": "Volume z-score",
}


def build_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Scale-free features for each day and the next day's return (the target)."""
    ind = add_indicators(df)
    close = ind["Close"]
    x = pd.DataFrame(index=ind.index)
    for n in (1, 2, 5, 10, 20):
        x[f"ret_{n}"] = close.pct_change(n)
    x["rsi"] = ind["RSI_14"] / 100
    x["macd_hist"] = ind["MACD_Hist"] / close
    x["dist_sma20"] = close / ind["SMA_20"] - 1
    x["dist_sma50"] = close / ind["SMA_50"] - 1
    x["bb_pctb"] = ind["BB_PctB"]
    x["volatility"] = ind["Volatility_20"]
    x["atr"] = ind["ATR_14"] / close
    vol = ind["Volume"].astype(float)
    x["volume_z"] = (vol - vol.rolling(20).mean()) / vol.rolling(20).std()
    next_return = close.pct_change().shift(-1)
    return x[FEATURES], next_return


def _drawdown(equity: pd.Series) -> float:
    return float((equity / equity.cummax() - 1).min())


@dataclass
class PredictionReport:
    metrics: dict
    backtest: pd.DataFrame
    feature_importance: pd.Series
    next_day_up_probability: float
    as_of: pd.Timestamp
    cv_scores: list[float] = field(default_factory=list)


class StockPredictor:
    """Next-day direction classifier with walk-forward evaluation."""

    def __init__(self, n_estimators: int = 300, threshold: float = 0.5, cost_bps: float = 5.0, random_state: int = 42):
        self.threshold = threshold
        self.cost = cost_bps / 10_000
        self.model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=5,
            min_samples_leaf=20,
            max_features="sqrt",
            n_jobs=-1,
            random_state=random_state,
        )

    def fit_evaluate(self, prices: pd.DataFrame, test_size: float = 0.25) -> PredictionReport:
        x, next_ret = build_features(prices)
        usable = x.notna().all(axis=1)
        labelled = usable & next_ret.notna()
        xl, rl = x[labelled], next_ret[labelled]
        yl = (rl > 0).astype(int)
        if len(xl) < 120:
            raise ValueError("Need at least ~1 year of daily prices to train and evaluate the model.")

        # Walk-forward cross-validation: always train on the past, test on the future.
        cv_scores = []
        for tr, te in TimeSeriesSplit(n_splits=5).split(xl):
            self.model.fit(xl.iloc[tr], yl.iloc[tr])
            cv_scores.append(float(accuracy_score(yl.iloc[te], self.model.predict(xl.iloc[te]))))

        split = int(len(xl) * (1 - test_size))
        x_tr, x_te, y_tr, y_te = xl.iloc[:split], xl.iloc[split:], yl.iloc[:split], yl.iloc[split:]
        r_te = rl.iloc[split:]
        self.model.fit(x_tr, y_tr)
        proba = self.model.predict_proba(x_te)[:, 1]
        pred = (proba >= self.threshold).astype(int)

        # Long when the model expects an up day, otherwise in cash; pay costs on each switch.
        position = pd.Series(pred, index=x_te.index)
        trades = position.diff().abs().fillna(position.iloc[0])
        strat_ret = position * r_te - trades * self.cost
        bt = pd.DataFrame(
            {
                "strategy": (1 + strat_ret).cumprod(),
                "buy_and_hold": (1 + r_te).cumprod(),
                "position": position,
                "up_probability": proba,
            }
        )

        def sharpe(r: pd.Series) -> float:
            return float(r.mean() / r.std() * np.sqrt(TRADING_DAYS)) if r.std() > 0 else 0.0

        metrics = {
            "test_days": len(y_te),
            "accuracy": float(accuracy_score(y_te, pred)),
            "baseline_accuracy": float(max(y_te.mean(), 1 - y_te.mean())),  # always guess the majority
            "precision": float(precision_score(y_te, pred, zero_division=0)),
            "roc_auc": float(roc_auc_score(y_te, proba)) if y_te.nunique() > 1 else float("nan"),
            "cv_accuracy_mean": float(np.mean(cv_scores)),
            "cv_accuracy_std": float(np.std(cv_scores)),
            "strategy_return": float(bt["strategy"].iloc[-1] - 1),
            "buy_hold_return": float(bt["buy_and_hold"].iloc[-1] - 1),
            "strategy_sharpe": sharpe(strat_ret),
            "buy_hold_sharpe": sharpe(r_te),
            "strategy_max_drawdown": _drawdown(bt["strategy"]),
            "buy_hold_max_drawdown": _drawdown(bt["buy_and_hold"]),
            "time_in_market": float(position.mean()),
        }

        # Refit on all labelled history, then score the most recent day (whose outcome is unknown).
        self.model.fit(xl, yl)
        latest = x[usable].iloc[[-1]]
        importance = pd.Series(self.model.feature_importances_, index=FEATURES).rename(FEATURE_LABELS)
        return PredictionReport(
            metrics=metrics,
            backtest=bt,
            feature_importance=importance.sort_values(ascending=False),
            next_day_up_probability=float(self.model.predict_proba(latest)[0, 1]),
            as_of=latest.index[0],
            cv_scores=cv_scores,
        )


def monte_carlo_forecast(
    prices: pd.DataFrame, days: int = 30, n_paths: int = 2000, lookback: int = TRADING_DAYS, seed: int = 0
) -> pd.DataFrame:
    """Percentile bands of simulated future prices (bootstrapped daily log returns)."""
    log_ret = np.log(prices["Close"]).diff().dropna().iloc[-lookback:].to_numpy()
    rng = np.random.default_rng(seed)
    sims = rng.choice(log_ret, size=(n_paths, days), replace=True)
    paths = prices["Close"].iloc[-1] * np.exp(np.cumsum(sims, axis=1))
    index = pd.bdate_range(prices.index[-1] + pd.Timedelta(days=1), periods=days, name="Date")
    pct = np.percentile(paths, [5, 25, 50, 75, 95], axis=0)
    return pd.DataFrame(pct.T, index=index, columns=["p5", "p25", "p50", "p75", "p95"])

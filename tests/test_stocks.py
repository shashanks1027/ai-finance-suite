import numpy as np
import pandas as pd
import pytest

from finance_ai.stocks import (
    FEATURES,
    StockPredictor,
    add_indicators,
    build_features,
    load_price_history,
    monte_carlo_forecast,
    rsi,
    trend_signals,
)
from finance_ai.synthetic import generate_stock_prices


@pytest.fixture(scope="module")
def prices():
    return generate_stock_prices("TEST", days=504)


def test_synthetic_prices_are_deterministic_and_valid(prices):
    again = generate_stock_prices("TEST", days=504)
    assert np.allclose(prices["Close"], again["Close"])
    assert (prices["High"] >= prices[["Open", "Close"]].max(axis=1) - 1e-9).all()
    assert (prices["Low"] <= prices[["Open", "Close"]].min(axis=1) + 1e-9).all()


def test_offline_fallback():
    df, source = load_price_history("ANYTHING", "1y", use_live=False)
    assert source == "synthetic" and len(df) == 252


def test_rsi_extremes():
    up = pd.Series(np.arange(1, 60, dtype=float))
    assert rsi(up).iloc[-1] == pytest.approx(100)
    down = pd.Series(np.arange(60, 1, -1, dtype=float))
    assert rsi(down).iloc[-1] == pytest.approx(0)


def test_indicators(prices):
    ind = add_indicators(prices)
    assert ind["SMA_20"].iloc[-1] == pytest.approx(prices["Close"].iloc[-20:].mean())
    valid = ind["RSI_14"].dropna()
    assert valid.between(0, 100).all()
    assert (ind["BB_Upper"].dropna() >= ind["BB_Lower"].dropna()).all()


def test_features_have_no_lookahead(prices):
    x, next_ret = build_features(prices)
    assert list(x.columns) == FEATURES
    # target is the *next* day's return
    assert next_ret.iloc[10] == pytest.approx(prices["Close"].iloc[11] / prices["Close"].iloc[10] - 1)
    # changing a future price must not change today's features
    future = prices.copy()
    future.iloc[-1, future.columns.get_loc("Close")] *= 2
    x2, _ = build_features(future)
    pd.testing.assert_frame_equal(x.iloc[:-1], x2.iloc[:-1])


def test_predictor_report(prices):
    report = StockPredictor(n_estimators=50).fit_evaluate(prices)
    m = report.metrics
    assert 0 <= m["accuracy"] <= 1 and 0.5 <= m["baseline_accuracy"] <= 1
    assert len(report.cv_scores) == 5
    assert 0 <= report.next_day_up_probability <= 1
    assert report.backtest["strategy"].notna().all()
    assert report.feature_importance.sum() == pytest.approx(1.0)


def test_trend_signals(prices):
    signals = trend_signals(prices)
    assert signals and all(s.stance in {"bullish", "bearish", "neutral"} for s in signals)


def test_monte_carlo_bands_are_ordered(prices):
    fc = monte_carlo_forecast(prices, days=20, n_paths=500)
    assert len(fc) == 20
    assert (fc["p5"] <= fc["p25"]).all() and (fc["p25"] <= fc["p50"]).all() and (fc["p75"] <= fc["p95"]).all()

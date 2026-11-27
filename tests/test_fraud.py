import pandas as pd
import pytest

from finance_ai.fraud import FEATURES, FraudDetector, engineer_features, explain, haversine_km, time_split
from finance_ai.synthetic import generate_fraud_dataset


@pytest.fixture(scope="module")
def data():
    raw = generate_fraud_dataset(n_users=150, days=60, seed=3)
    feats = engineer_features(raw)
    train, test = time_split(feats)
    return raw, FraudDetector().fit(train), test


def test_haversine():
    assert haversine_km(0, 0, 0, 0) == pytest.approx(0)
    assert haversine_km(40.7128, -74.0060, 51.5074, -0.1278) == pytest.approx(5570, rel=0.01)  # NYC-London


def test_features_use_only_past_transactions():
    tx = pd.DataFrame(
        {
            "user_id": [1, 1, 1],
            "amount": [10.0, 20.0, 300.0],
            "merchant_category": ["grocery"] * 3,
            "channel": ["in_store"] * 3,
            "lat": [40.0, 40.0, 40.0],
            "lon": [-74.0, -74.0, -74.0],
            "timestamp": pd.to_datetime(["2026-01-01 10:00", "2026-01-01 10:30", "2026-01-02 12:00"]),
        }
    )
    f = engineer_features(tx)
    assert f.loc[2, "amount_ratio"] == pytest.approx(300 / 15)  # mean of the two earlier amounts
    assert f.loc[1, "tx_count_1h"] == 1 and f.loc[2, "tx_count_1h"] == 0
    assert f.loc[1, "hours_since_prev"] == pytest.approx(0.5)
    assert f["history_len"].tolist() == [0, 1, 2]


def test_detector_quality(data):
    _, detector, test = data
    ev = detector.evaluate(test, threshold=0.4)
    assert ev.roc_auc > 0.9
    assert ev.pr_auc > 0.6
    assert ev.confusion.sum() == len(test)


def test_anomaly_score_separates_fraud(data):
    _, detector, test = data
    scored = detector.score(test)
    assert (
        scored.loc[scored["is_fraud"] == 1, "anomaly_score"].mean()
        > scored.loc[scored["is_fraud"] == 0, "anomaly_score"].mean()
    )


def test_score_new_transaction_and_explain(data):
    raw, detector, _ = data
    hist = raw[(raw["user_id"] == 7) & (raw["is_fraud"] == 0)]
    base = dict(
        user_id=7,
        timestamp=hist["timestamp"].max() + pd.Timedelta(days=1),
        channel="in_store",
        lat=hist["lat"].median(),
        lon=hist["lon"].median(),
    )
    normal = detector.score_new_transaction(
        hist, {**base, "amount": hist["amount"].median(), "merchant_category": hist["merchant_category"].mode()[0]}
    )
    risky = detector.score_new_transaction(
        hist,
        {
            **base,
            "timestamp": base["timestamp"].normalize() + pd.Timedelta(hours=3),
            "amount": hist["amount"].mean() * 15,
            "merchant_category": "jewelry",
            "channel": "online",
            "lat": base["lat"] + 10,
            "lon": base["lon"] + 10,
        },
    )
    assert risky["fraud_probability"] > normal["fraud_probability"]
    reasons = " ".join(explain(risky))
    assert "average" in reasons and "km" in reasons and "jewelry" in reasons


def test_feature_list_is_complete(data):
    _, _, test = data
    assert set(FEATURES) <= set(test.columns)

"""Project 3 - AI-Powered Fraud Detection.

Each transaction is compared with its cardholder's own history (behavioural
features computed only from *earlier* transactions, so there is no look-ahead
leakage). Two models score it:

* a supervised random forest trained on labelled fraud (probability of fraud);
* an unsupervised Isolation Forest fitted on legitimate behaviour (anomaly
  score), which can catch patterns the labels never showed.

``explain`` turns the features into human-readable reasons for each alert.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

from .synthetic import HIGH_RISK_CATEGORIES

FEATURES = [
    "log_amount",
    "amount_zscore",
    "amount_ratio",
    "hour",
    "is_night",
    "is_online",
    "high_risk_category",
    "new_category",
    "km_from_home",
    "km_from_prev",
    "speed_kmh",
    "hours_since_prev",
    "tx_count_1h",
    "amount_sum_1h",
    "history_len",
]
FEATURE_LABELS = {
    "log_amount": "Amount (log)",
    "amount_zscore": "Amount vs user's usual (z-score)",
    "amount_ratio": "Amount / user's average",
    "hour": "Hour of day",
    "is_night": "Night-time (00-05h)",
    "is_online": "Online / card-not-present",
    "high_risk_category": "High-risk merchant category",
    "new_category": "First purchase in this category",
    "km_from_home": "Distance from home (km)",
    "km_from_prev": "Distance from previous transaction (km)",
    "speed_kmh": "Implied travel speed (km/h)",
    "hours_since_prev": "Hours since previous transaction",
    "tx_count_1h": "Transactions in the last hour",
    "amount_sum_1h": "Amount spent in the last hour",
    "history_len": "Prior transactions on the card",
}
RAW_COLUMNS = ["user_id", "timestamp", "amount", "merchant_category", "channel", "lat", "lon"]


def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = (np.radians(np.asarray(v, dtype=float)) for v in (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))


def engineer_features(transactions: pd.DataFrame) -> pd.DataFrame:
    """Add behavioural features; each row only uses that card's earlier transactions."""
    missing = set(RAW_COLUMNS) - set(transactions.columns)
    if missing:
        raise ValueError(f"Missing column(s): {', '.join(sorted(missing))}")
    d = transactions.copy()
    d["timestamp"] = pd.to_datetime(d["timestamp"])
    d = d.sort_values(["user_id", "timestamp"], kind="stable").reset_index(drop=True)
    g = d.groupby("user_id", sort=True)

    prior_mean = g["amount"].transform(lambda s: s.expanding().mean().shift(1))
    prior_std = g["amount"].transform(lambda s: s.expanding().std().shift(1))
    prior_mean = prior_mean.fillna(d["amount"].median())
    prior_std = prior_std.fillna(d["amount"].std()).clip(lower=1.0)
    d["log_amount"] = np.log1p(d["amount"])
    d["amount_zscore"] = (d["amount"] - prior_mean) / prior_std
    d["amount_ratio"] = d["amount"] / prior_mean.clip(lower=1.0)

    d["hour"] = d["timestamp"].dt.hour + d["timestamp"].dt.minute / 60
    d["is_night"] = (d["timestamp"].dt.hour < 5).astype(int)
    d["is_online"] = (d["channel"].astype(str).str.lower() == "online").astype(int)
    d["high_risk_category"] = d["merchant_category"].isin(HIGH_RISK_CATEGORIES).astype(int)
    d["history_len"] = g.cumcount()
    d["new_category"] = ((d.groupby(["user_id", "merchant_category"]).cumcount() == 0) & (d["history_len"] > 0)).astype(
        int
    )

    # "Home" = median location of the card's earlier transactions.
    home_lat = g["lat"].transform(lambda s: s.expanding().median().shift(1))
    home_lon = g["lon"].transform(lambda s: s.expanding().median().shift(1))
    d["km_from_home"] = haversine_km(d["lat"], d["lon"], home_lat.fillna(d["lat"]), home_lon.fillna(d["lon"]))
    prev_lat, prev_lon = g["lat"].shift(1), g["lon"].shift(1)
    d["km_from_prev"] = haversine_km(d["lat"], d["lon"], prev_lat.fillna(d["lat"]), prev_lon.fillna(d["lon"]))
    hours = (d["timestamp"] - g["timestamp"].shift(1)).dt.total_seconds() / 3600
    d["hours_since_prev"] = hours.fillna(24 * 30).clip(upper=24 * 30)
    d["speed_kmh"] = d["km_from_prev"] / d["hours_since_prev"].clip(lower=1 / 60)

    rolled = d.set_index("timestamp").groupby("user_id", sort=True)["amount"].rolling("1h")
    d["tx_count_1h"] = rolled.count().to_numpy() - 1  # earlier transactions in the past hour
    d["amount_sum_1h"] = rolled.sum().to_numpy() - d["amount"].to_numpy()
    return d


def time_split(features: pd.DataFrame, test_fraction: float = 0.3) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Train on the earlier period, test on the later one - like a model in production."""
    cutoff = features["timestamp"].quantile(1 - test_fraction)
    return features[features["timestamp"] < cutoff], features[features["timestamp"] >= cutoff]


@dataclass
class FraudEvaluation:
    threshold: float
    precision: float
    recall: float
    f1: float
    roc_auc: float
    pr_auc: float
    confusion: np.ndarray  # [[tn, fp], [fn, tp]]
    fraud_amount_caught: float
    fraud_amount_total: float
    pr_curve: pd.DataFrame
    best_f1_threshold: float


class FraudDetector:
    def __init__(self, threshold: float = 0.5, random_state: int = 42):
        self.threshold = threshold
        self.classifier = RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=random_state,
        )
        self.isolation = IsolationForest(n_estimators=200, random_state=random_state)
        self._iso_range = (0.0, 1.0)

    def fit(self, features: pd.DataFrame) -> FraudDetector:
        x, y = features[FEATURES], features["is_fraud"].astype(int)
        self.classifier.fit(x, y)
        legit = x[y == 0]
        self.isolation.fit(legit)
        raw = -self.isolation.score_samples(legit)
        self._iso_range = (float(np.percentile(raw, 1)), float(np.percentile(raw, 99.9)))
        return self

    def fraud_probability(self, features: pd.DataFrame) -> np.ndarray:
        return self.classifier.predict_proba(features[FEATURES])[:, 1]

    def anomaly_score(self, features: pd.DataFrame) -> np.ndarray:
        """0 = typical behaviour, 1 = as unusual as the rarest legitimate activity (can exceed 1)."""
        lo, hi = self._iso_range
        return (-self.isolation.score_samples(features[FEATURES]) - lo) / max(hi - lo, 1e-9)

    def score(self, features: pd.DataFrame) -> pd.DataFrame:
        out = features.copy()
        out["fraud_probability"] = self.fraud_probability(features)
        out["anomaly_score"] = self.anomaly_score(features)
        out["flagged"] = out["fraud_probability"] >= self.threshold
        return out

    def feature_importance(self) -> pd.Series:
        imp = pd.Series(self.classifier.feature_importances_, index=FEATURES).rename(FEATURE_LABELS)
        return imp.sort_values(ascending=False)

    def evaluate(self, features: pd.DataFrame, threshold: float | None = None) -> FraudEvaluation:
        t = self.threshold if threshold is None else threshold
        y = features["is_fraud"].astype(int).to_numpy()
        p = self.fraud_probability(features)
        pred = (p >= t).astype(int)
        precision, recall, thresholds = precision_recall_curve(y, p)
        f1s = 2 * precision[:-1] * recall[:-1] / np.clip(precision[:-1] + recall[:-1], 1e-9, None)
        amounts = features["amount"].to_numpy()
        return FraudEvaluation(
            threshold=t,
            precision=float(precision_score(y, pred, zero_division=0)),
            recall=float(recall_score(y, pred, zero_division=0)),
            f1=float(f1_score(y, pred, zero_division=0)),
            roc_auc=float(roc_auc_score(y, p)),
            pr_auc=float(average_precision_score(y, p)),
            confusion=confusion_matrix(y, pred, labels=[0, 1]),
            fraud_amount_caught=float(amounts[(y == 1) & (pred == 1)].sum()),
            fraud_amount_total=float(amounts[y == 1].sum()),
            pr_curve=pd.DataFrame({"precision": precision[:-1], "recall": recall[:-1], "threshold": thresholds}),
            best_f1_threshold=float(thresholds[int(np.argmax(f1s))]) if len(thresholds) else 0.5,
        )

    def score_new_transaction(self, history: pd.DataFrame, transaction: dict) -> pd.Series:
        """Score one incoming transaction in the context of that card's history."""
        user_hist = history[history["user_id"] == transaction["user_id"]][RAW_COLUMNS]
        new = pd.DataFrame([{c: transaction[c] for c in RAW_COLUMNS}])
        new["_new"] = True
        combined = pd.concat([user_hist.assign(_new=False), new], ignore_index=True)
        feats = engineer_features(combined)
        row = feats[feats["_new"].astype(bool)]
        return self.score(row).iloc[0]


def explain(row: pd.Series) -> list[str]:
    """Human-readable reasons a transaction looks risky."""
    reasons = []
    if row["amount_ratio"] >= 3:
        reasons.append(f"Amount is {row['amount_ratio']:.1f}x this card's average")
    if row["is_night"]:
        reasons.append(f"Made at {int(row['hour']):02d}:{int(row['hour'] % 1 * 60):02d}, an unusual hour")
    if row["km_from_home"] >= 300:
        reasons.append(f"{row['km_from_home']:,.0f} km from the cardholder's usual area")
    if row["speed_kmh"] >= 900 and row["km_from_prev"] >= 300:
        reasons.append(
            f"Impossible travel: {row['km_from_prev']:,.0f} km from the previous purchase "
            f"{row['hours_since_prev'] * 60:,.0f} min earlier"
        )
    if row["tx_count_1h"] >= 2:
        reasons.append(f"{int(row['tx_count_1h'])} other transactions in the past hour (velocity)")
    if row["high_risk_category"]:
        reasons.append(f"High-risk merchant category ({row['merchant_category']})")
    if row["new_category"]:
        reasons.append("First purchase in this category on this card")
    if row["is_online"] and row["amount_ratio"] >= 3:
        reasons.append("Large card-not-present (online) payment")
    return reasons or ["No single strong red flag - the score comes from a combination of features"]

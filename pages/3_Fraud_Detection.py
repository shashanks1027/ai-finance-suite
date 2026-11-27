import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from finance_ai.fraud import RAW_COLUMNS, FraudDetector, engineer_features, explain, haversine_km, time_split
from finance_ai.synthetic import FRAUD_CATEGORIES, generate_fraud_dataset
from finance_ai.ui import PALETTE, disclaimer, money, page_setup

page_setup(
    "Fraud Detection",
    "🛡️",
    "Score card transactions for fraud by comparing each one with the cardholder's normal behaviour.",
)

with st.sidebar:
    st.header("Training data")
    n_users = st.slider("Cardholders", 100, 600, 300, 50)
    days = st.slider("Days of history", 30, 180, 90, 15)
    fraud_rate = st.slider("Fraud rate", 0.005, 0.05, 0.015, 0.005, format="%.3f")


@st.cache_resource(show_spinner="Generating transactions and training models...")
def train(n_users: int, days: int, fraud_rate: float):
    raw = generate_fraud_dataset(n_users=n_users, days=days, fraud_rate=fraud_rate)
    feats = engineer_features(raw)
    train_df, test_df = time_split(feats)
    detector = FraudDetector().fit(train_df)
    return raw, detector, test_df


raw, detector, test_df = train(n_users, days, fraud_rate)
default_t = round(detector.evaluate(test_df).best_f1_threshold, 2)
with st.sidebar:
    st.header("Alerting")
    threshold = st.slider(
        "Alert threshold (fraud probability)",
        0.05,
        0.95,
        float(min(max(default_t, 0.05), 0.95)),
        0.01,
        help="Lower = catch more fraud but review more false alarms. Starts at the best-F1 value.",
    )
detector.threshold = threshold
ev = detector.evaluate(test_df, threshold)

st.caption(
    f"{len(raw):,} transactions from {n_users} cardholders · trained on the first 70% of the period, "
    f"evaluated on the most recent 30% ({len(test_df):,} transactions, {int(test_df['is_fraud'].sum())} frauds)."
)
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Recall (fraud caught)", f"{ev.recall:.1%}")
c2.metric("Precision (alerts that are fraud)", f"{ev.precision:.1%}")
c3.metric("F1 score", f"{ev.f1:.3f}")
c4.metric("PR-AUC", f"{ev.pr_auc:.3f}", help="Area under the precision-recall curve - the key metric for rare events")
c5.metric(
    "Fraud value caught",
    f"{ev.fraud_amount_caught / max(ev.fraud_amount_total, 1):.0%}",
    money(ev.fraud_amount_caught),
    delta_color="off",
    delta_arrow="off",
)

perf_tab, alerts_tab, check_tab, upload_tab = st.tabs(
    ["Model performance", "Alerts", "Check a transaction", "Score your CSV"]
)

with perf_tab:
    c1, c2 = st.columns(2)
    with c1:
        (tn, fp), (fn, tp) = ev.confusion
        z = [[tn, fp], [fn, tp]]
        fig = go.Figure(
            go.Heatmap(
                z=z,
                x=["Predicted legit", "Predicted fraud"],
                y=["Actual legit", "Actual fraud"],
                text=[[f"{v:,}" for v in row] for row in z],
                texttemplate="%{text}",
                colorscale="Blues",
                showscale=False,
            )
        )
        fig.update_layout(
            title=f"Confusion matrix at threshold {threshold:.2f}", height=360, yaxis_autorange="reversed"
        )
        st.plotly_chart(fig)
    with c2:
        fig = px.line(ev.pr_curve, x="recall", y="precision", title="Precision-recall trade-off")
        fig.add_scatter(
            x=[ev.recall],
            y=[ev.precision],
            mode="markers",
            marker=dict(size=12, color=PALETTE["negative"]),
            name="Current threshold",
        )
        fig.update_layout(height=360, xaxis_range=[0, 1.02], yaxis_range=[0, 1.05])
        st.plotly_chart(fig)
    imp = detector.feature_importance().sort_values()
    fig = go.Figure(go.Bar(x=imp.values, y=imp.index, orientation="h", marker_color=PALETTE["primary"]))
    fig.update_layout(title="Which behavioural signals matter most", height=480)
    st.plotly_chart(fig)
    scored = detector.score(test_df)
    st.markdown("**Detection rate by fraud pattern**")
    by_type = (
        scored[scored["is_fraud"] == 1].groupby("fraud_type").agg(cases=("flagged", "size"), caught=("flagged", "mean"))
    )
    st.dataframe(by_type.assign(caught=by_type["caught"].map("{:.0%}".format)))
    st.caption(
        "The Isolation Forest anomaly score is trained on legitimate behaviour only, so it can flag new fraud "
        "patterns the labels never showed. It appears next to each alert."
    )

with alerts_tab:
    alerts = scored[scored["flagged"]].sort_values("fraud_probability", ascending=False)
    st.markdown(
        f"**{len(alerts)} alerts** in the evaluation period - "
        f"{int(alerts['is_fraud'].sum())} confirmed fraud, {int((alerts['is_fraud'] == 0).sum())} false alarms."
    )
    view = alerts.head(200).copy()
    view["reasons"] = view.apply(lambda r: "; ".join(explain(r)), axis=1)
    view["actual"] = view["is_fraud"].map({1: "fraud", 0: "legit"})
    st.dataframe(
        view[
            [
                "transaction_id",
                "timestamp",
                "user_id",
                "amount",
                "merchant_category",
                "channel",
                "fraud_probability",
                "anomaly_score",
                "actual",
                "reasons",
            ]
        ],
        hide_index=True,
        column_config={
            "fraud_probability": st.column_config.ProgressColumn(
                "Fraud prob.", min_value=0, max_value=1, format="%.2f"
            ),
            "anomaly_score": st.column_config.NumberColumn("Anomaly", format="%.2f"),
            "amount": st.column_config.NumberColumn("Amount", format="%.2f"),
            "reasons": st.column_config.TextColumn("Why it was flagged", width="large"),
        },
        height=520,
    )

with check_tab:
    st.markdown("Simulate a new transaction on an existing card and see how the models react.")
    user_id = st.selectbox("Cardholder", sorted(raw["user_id"].unique()), index=5)
    hist = raw[(raw["user_id"] == user_id) & (raw["is_fraud"] == 0)]
    home_lat, home_lon = hist["lat"].median(), hist["lon"].median()
    st.caption(
        f"Card history: {len(hist)} transactions · average amount {money(hist['amount'].mean(), 2)} · "
        f"usual categories: {', '.join(hist['merchant_category'].value_counts().index[:3])}"
    )
    with st.form("check"):
        c1, c2, c3 = st.columns(3)
        amount = c1.number_input("Amount", 1.0, 100_000.0, float(round(hist["amount"].mean() * 6, 2)))
        category = c2.selectbox("Merchant category", FRAUD_CATEGORIES, index=FRAUD_CATEGORIES.index("electronics"))
        channel = c3.selectbox("Channel", ["online", "in_store"])
        c4, c5, c6 = st.columns(3)
        hour = c4.slider("Hour of day", 0, 23, 3)
        km_away = c5.slider("Distance from home (km)", 0, 4000, 1500, 50)
        mins_since = c6.slider("Minutes since previous transaction", 1, 1440, 30)
        submitted = st.form_submit_button("Score transaction", type="primary")
    if submitted:
        history_ts = pd.to_datetime(hist["timestamp"])
        ts = history_ts.max().normalize() + pd.Timedelta(days=1, hours=hour)
        # Shift the whole history so its last transaction lands `mins_since` minutes before this one.
        shift = ts - pd.Timedelta(minutes=mins_since) - history_ts.max()
        hist_ctx = hist.assign(timestamp=history_ts + shift)
        offset = km_away / 111 / 1.414  # degrees north-east of home, ~km_away km
        tx = dict(
            user_id=user_id,
            timestamp=ts,
            amount=amount,
            merchant_category=category,
            channel=channel,
            lat=home_lat + offset,
            lon=home_lon + offset,
        )
        result = detector.score_new_transaction(hist_ctx, tx)
        prob = result["fraud_probability"]
        if prob >= threshold:
            show, verdict = st.error, "**Block** and verify with the customer"
        elif prob >= threshold / 2:
            show, verdict = st.warning, "**Allow**, but monitor the card"
        else:
            show, verdict = st.success, "**Approve** - looks like normal behaviour"
        show(f"Decision: {verdict}")
        c1, c2 = st.columns(2)
        c1.metric("Fraud probability", f"{prob:.1%}")
        c2.metric(
            "Anomaly score",
            f"{result['anomaly_score']:.2f}",
            help="~0 typical; >1 rarer than almost all legit activity",
        )
        st.markdown("**Reasons**")
        for reason in explain(result):
            st.markdown(f"- {reason}")
        st.caption(f"Computed distance from home: {haversine_km(home_lat, home_lon, tx['lat'], tx['lon']):,.0f} km")

with upload_tab:
    st.markdown(
        "Score your own transactions with the trained model. Required columns: "
        + ", ".join(f"`{c}`" for c in RAW_COLUMNS)
        + " (`channel` = online / in_store)."
    )
    sample = raw[RAW_COLUMNS].head(50)
    st.download_button("Download a sample file", sample.to_csv(index=False), "card_transactions_sample.csv")
    upload = st.file_uploader("Transactions CSV", type="csv")
    if upload:
        try:
            df = pd.read_csv(upload)
            out = detector.score(engineer_features(df))
            out["reasons"] = out.apply(lambda r: "; ".join(explain(r)) if r["flagged"] else "", axis=1)
            st.success(f"Scored {len(out):,} transactions - {int(out['flagged'].sum())} flagged.")
            st.dataframe(
                out[RAW_COLUMNS + ["fraud_probability", "anomaly_score", "flagged", "reasons"]].sort_values(
                    "fraud_probability", ascending=False
                ),
                hide_index=True,
            )
            st.download_button("Download scored file", out.to_csv(index=False), "scored_transactions.csv")
        except ValueError as e:
            st.error(str(e))

disclaimer()

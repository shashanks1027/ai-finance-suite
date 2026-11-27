import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from finance_ai.personal_finance import SpendingAnalyzer, TransactionCategorizer, prepare_transactions
from finance_ai.synthetic import generate_personal_transactions
from finance_ai.ui import PALETTE, cur, disclaimer, money, page_setup

page_setup(
    "Personal Finance Manager",
    "💰",
    "Track income and expenses, auto-categorise transactions, analyse spending patterns and get "
    "personalised savings recommendations.",
)


@st.cache_resource(show_spinner="Training the transaction categoriser...")
def get_categorizer() -> TransactionCategorizer:
    return TransactionCategorizer.pretrained()


categorizer = get_categorizer()

with st.sidebar:
    st.header("Data")
    source = st.radio("Transactions", ["Sample data", "Upload CSV"])
    if source == "Sample data":
        months = st.slider("Months of history", 3, 12, 6)
        income = st.number_input("Monthly salary", 1000, 1_000_000, 5000, step=500)
        seed = st.number_input("Random seed", 0, 9999, 42)
    else:
        upload = st.file_uploader("Bank statement (CSV)", type="csv")
        st.caption("Columns: `date`, `description`, `amount` (negative = expense), optional `type`, `category`.")
        template = pd.DataFrame(
            {
                "date": ["2026-10-01", "2026-10-02", "2026-10-03"],
                "description": ["Salary credit ACME Corp", "UPI/Swiggy food order", "Shell Gas Station #22"],
                "amount": [5000, -23.5, -41.2],
            }
        )
        st.download_button("Download template", template.to_csv(index=False), "statement_template.csv")

if source == "Sample data":
    raw = generate_personal_transactions(months=months, monthly_income=float(income), seed=int(seed))
    signed = raw.assign(amount=raw["amount"].where(raw["type"] == "income", -raw["amount"]))
    statement = signed[["date", "description", "amount"]]  # drop labels: let the model categorise
else:
    if not upload:
        st.info("Upload a CSV to begin, or switch to sample data in the sidebar.")
        st.stop()
    statement = pd.read_csv(upload)

try:
    tx = prepare_transactions(statement, categorizer)
except ValueError as e:
    st.error(str(e))
    st.stop()
if tx.empty:
    st.warning("No valid transactions found.")
    st.stop()

analyzer = SpendingAnalyzer(tx)
summary = analyzer.monthly_summary()
health = analyzer.health_score()
st.session_state["finance_context"] = analyzer.context_summary()  # shared with the chatbot page

# --- KPIs -------------------------------------------------------------------
k1, k2, k3, k4 = st.columns(4)
k1.metric("Avg monthly income", money(summary["income"].mean()))
k2.metric("Avg monthly expenses", money(summary["expenses"].mean()))
k3.metric(
    "Avg savings rate", f"{health['savings_rate']:.0%}", delta=f"{health['savings_rate'] - 0.20:+.0%} vs 20% goal"
)
k4.metric(
    "Financial health score", f"{health['score']}/100", delta=health["label"], delta_color="off", delta_arrow="off"
)

overview, categories, insights, data_tab = st.tabs(["Overview", "Categories", "Insights & advice", "Transactions"])

with overview:
    plot = summary.copy()
    plot.index = plot.index.astype(str)
    fig = go.Figure()
    fig.add_bar(x=plot.index, y=plot["income"], name="Income", marker_color=PALETTE["positive"])
    fig.add_bar(x=plot.index, y=plot["expenses"], name="Expenses", marker_color=PALETTE["negative"])
    fig.add_scatter(
        x=plot.index,
        y=plot["savings_rate"] * 100,
        name="Savings rate (%)",
        yaxis="y2",
        mode="lines+markers",
        line=dict(color=PALETTE["primary"], width=3),
    )
    fig.update_layout(
        barmode="group",
        title="Income vs expenses by month",
        height=420,
        yaxis=dict(title="Amount"),
        yaxis2=dict(
            title="Savings rate", overlaying="y", side="right", rangemode="tozero", ticksuffix="%", showgrid=False
        ),
        legend=dict(orientation="h", y=-0.15),
    )
    st.plotly_chart(fig)

    split = analyzer.budget_rule_split()
    if not split.empty:
        fig = go.Figure()
        fig.add_bar(x=split["bucket"], y=split["actual_share"] * 100, name="You", marker_color=PALETTE["primary"])
        fig.add_bar(x=split["bucket"], y=split["target_share"] * 100, name="50/30/20 guideline", marker_color="#cbd5e1")
        fig.update_layout(
            barmode="group", title="Where your income goes vs the 50/30/20 rule", yaxis_title="% of income", height=360
        )
        st.plotly_chart(fig)

with categories:
    breakdown = analyzer.category_breakdown().reset_index()
    c1, c2 = st.columns([1, 1])
    with c1:
        fig = px.pie(breakdown, names="category", values="total", hole=0.5, title="Share of spending")
        fig.update_traces(textposition="inside", textinfo="percent+label")
        st.plotly_chart(fig)
    with c2:
        st.markdown("**Monthly average by category**")
        st.dataframe(
            breakdown.assign(
                monthly_avg=breakdown["monthly_avg"].map(money), share=breakdown["share"].map("{:.1%}".format)
            )[["category", "monthly_avg", "share", "transactions"]],
            hide_index=True,
        )
    trend = analyzer.category_by_month()
    trend.index = trend.index.astype(str)
    fig = px.area(trend, title="Spending by category over time", labels={"value": "Amount", "index": "Month"})
    fig.update_layout(height=420, xaxis_title="Month")
    st.plotly_chart(fig)

    st.markdown("**Next-month forecast**")
    fc = analyzer.forecast_next_month()
    st.caption(
        f"Projected total spending next month: **{money(fc['forecast'].sum())}** "
        f"(last month: {money(fc['last_month'].sum())}). One-off spikes are excluded."
    )
    st.dataframe(
        fc.assign(
            **{c: fc[c].map(money) for c in ["last_month", "forecast"]},
            trend_per_month=fc["trend_per_month"].map(lambda v: f"{money(v)}/mo"),
        ).rename(columns={"trend_per_month": "trend"}),
        hide_index=True,
    )

with insights:
    st.subheader("Personalised recommendations")
    icons = {"high": "🔴", "medium": "🟠", "low": "🟢"}
    for rec in analyzer.recommendations(currency=cur()):
        with st.container(border=True):
            head = f"{icons[rec.priority]} **{rec.title}**"
            if rec.monthly_savings > 1:
                head += f"  ·  potential saving **{money(rec.monthly_savings)}/month**"
            st.markdown(head)
            st.write(rec.detail)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Unusual transactions**")
        unusual = analyzer.unusual_transactions()
        if unusual.empty:
            st.success("Nothing unusual - every charge is in line with its category.")
        else:
            st.dataframe(
                unusual.assign(
                    date=unusual["date"].dt.date,
                    amount=unusual["amount"].map(money),
                    times_typical=unusual["times_typical"].map("{:.1f}x".format),
                ),
                hide_index=True,
            )
    with c2:
        st.markdown("**Recurring payments & subscriptions**")
        rec = analyzer.recurring_payments()
        if rec.empty:
            st.info("No recurring payments detected.")
        else:
            st.dataframe(rec.assign(typical_amount=rec["typical_amount"].map(lambda v: money(v, 2))), hide_index=True)

with data_tab:
    auto = tx["auto_categorized"].mean()
    acc = categorizer.holdout_accuracy
    st.caption(
        f"{auto:.0%} of transactions were categorised by the NLP model "
        f"(hold-out accuracy on the labelled corpus: {acc:.1%}). Low-confidence rows are marked *Other*."
    )
    view = tx.drop(columns=["auto_categorized"]).copy()
    view["date"] = view["date"].dt.date
    st.dataframe(view, hide_index=True, height=420)
    st.download_button("Download categorised transactions", tx.to_csv(index=False), "categorised_transactions.csv")

    with st.expander("Try the categoriser"):
        text = st.text_input("Transaction description", "POS STARBUCKS #2231 SEATTLE")
        if text:
            res = categorizer.predict_with_confidence([text]).iloc[0]
            st.write(f"**{res['category']}** (confidence {res['confidence']:.0%})")

disclaimer()

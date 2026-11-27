import plotly.graph_objects as go
import streamlit as st

from finance_ai.loan import APPROVE_PD, DECLINE_PD, train_default_models
from finance_ai.synthetic import LOAN_PURPOSES
from finance_ai.ui import PALETTE, disclaimer, money, page_setup

page_setup(
    "Loan Eligibility & Credit Risk",
    "🏦",
    "Assess an applicant's loan eligibility and estimate credit risk from income, credit history and existing debts.",
)


@st.cache_resource(show_spinner="Training credit risk models...")
def get_models():
    return train_default_models()


models, metrics = get_models()

with st.sidebar:
    st.header("Model")
    model_name = st.radio(
        "Risk model",
        ["logistic", "gbm"],
        format_func={"logistic": "Logistic scorecard (explainable)", "gbm": "Gradient boosting"}.get,
    )
    st.caption(f"Hold-out ROC AUC: logistic {metrics['logistic']['roc_auc']:.3f} · GBM {metrics['gbm']['roc_auc']:.3f}")

assess_tab, model_tab = st.tabs(["Assess an applicant", "Model performance"])

with assess_tab:
    with st.form("applicant"):
        st.markdown("##### Applicant")
        c1, c2, c3, c4 = st.columns(4)
        age = c1.number_input("Age", 18, 80, 34)
        annual_income = c2.number_input("Annual income", 0, 10_000_000, 62_000, step=1000)
        employment_type = c3.selectbox(
            "Employment",
            ["salaried", "self_employed", "contract"],
            format_func=lambda s: s.replace("_", "-").capitalize(),
        )
        employment_years = c4.number_input("Years employed", 0.0, 50.0, 5.0, step=0.5)
        st.markdown("##### Credit history")
        c1, c2, c3, c4, c5 = st.columns(5)
        credit_score = c1.slider("Credit score", 300, 850, 705)
        credit_history_years = c2.number_input("Credit history (years)", 0.0, 60.0, 7.0, step=0.5)
        num_credit_lines = c3.number_input("Open credit lines", 0, 40, 4)
        credit_utilization = c4.slider("Credit utilisation", 0.0, 1.0, 0.30, 0.01, format="%.2f")
        late_payments_2y = c5.number_input("Late payments (2 yrs)", 0, 30, 0)
        st.markdown("##### Debts & requested loan")
        c1, c2, c3, c4, c5 = st.columns(5)
        existing_monthly_debt = c1.number_input("Existing monthly debt payments", 0, 1_000_000, 650, step=50)
        loan_amount = c2.number_input("Loan amount", 500, 10_000_000, 20_000, step=500)
        loan_term_months = c3.selectbox("Term (months)", [12, 24, 36, 48, 60], index=2)
        home_ownership = c4.selectbox("Home", ["rent", "mortgage", "own"])
        purpose = c5.selectbox("Purpose", LOAN_PURPOSES, format_func=lambda s: s.replace("_", " ").capitalize())
        st.form_submit_button("Assess application", type="primary")

    applicant = dict(
        age=age,
        annual_income=float(annual_income),
        employment_type=employment_type,
        employment_years=employment_years,
        credit_score=credit_score,
        credit_history_years=credit_history_years,
        num_credit_lines=num_credit_lines,
        credit_utilization=credit_utilization,
        late_payments_2y=late_payments_2y,
        existing_monthly_debt=float(existing_monthly_debt),
        loan_amount=float(loan_amount),
        loan_term_months=loan_term_months,
        home_ownership=home_ownership,
        purpose=purpose,
    )
    if annual_income <= 0:
        st.error("Annual income must be greater than zero.")
        st.stop()

    result = models[model_name].assess(applicant)
    style = {"Approved": ("success", "✅"), "Manual review": ("warning", "🔍"), "Declined": ("error", "❌")}
    kind, icon = style[result.decision]
    getattr(st, kind)(f"**{result.decision}** - risk grade **{result.grade}**", icon=icon)

    left, right = st.columns([1, 1.4])
    with left:
        pd_pct = result.probability_of_default * 100
        gauge = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=pd_pct,
                number={"suffix": "%", "valueformat": ".1f"},
                title={"text": "Probability of default"},
                gauge={
                    "axis": {"range": [0, 60]},
                    "bar": {"color": "#0f172a"},
                    "steps": [
                        {"range": [0, APPROVE_PD * 100], "color": "#bbf7d0"},
                        {"range": [APPROVE_PD * 100, DECLINE_PD * 100], "color": "#fde68a"},
                        {"range": [DECLINE_PD * 100, 60], "color": "#fecaca"},
                    ],
                },
            )
        )
        gauge.update_layout(height=300, margin=dict(t=60, b=10, l=30, r=30))
        st.plotly_chart(gauge)
    with right:
        c1, c2 = st.columns(2)
        c1.metric("Monthly payment (EMI)", money(result.monthly_payment))
        c2.metric(
            "Debt-to-income with loan", f"{result.dti:.0%}", help="All monthly debt payments / gross monthly income"
        )
        c1.metric(
            "Offered rate",
            f"{result.offered_rate:.2f}%" if result.offered_rate else "-",
            help="Indicative rate for the credit score plus a premium for the estimated default risk",
        )
        c2.metric(
            "Max affordable loan",
            money(result.max_affordable_loan),
            help="Largest amount keeping DTI at or below 40% and default risk below the decline limit",
        )
        st.markdown("**Why**")
        for reason in result.reasons:
            st.markdown(f"- {reason}")

    factors = result.factors
    if factors is not None and len(factors):
        top = factors.head(10).iloc[::-1]
        fig = go.Figure(
            go.Bar(
                x=top["contribution"],
                y=top["factor"],
                orientation="h",
                marker_color=[PALETTE["negative"] if v > 0 else PALETTE["positive"] for v in top["contribution"]],
            )
        )
        fig.update_layout(
            title="Factors behind this score (red raises risk, green lowers it)",
            xaxis_title="Contribution to log-odds of default",
            height=420,
        )
        st.plotly_chart(fig)
    elif model_name == "gbm":
        st.caption("Per-applicant factor breakdown is available for the logistic scorecard model.")

with model_tab:
    st.markdown("Both models were trained on 4,500 synthetic applications and tested on 1,500 held out.")
    cols = st.columns(2)
    for col, name, label in [(cols[0], "logistic", "Logistic scorecard"), (cols[1], "gbm", "Gradient boosting")]:
        m = metrics[name]
        with col.container(border=True):
            st.markdown(f"**{label}**")
            a, b, c = st.columns(3)
            a.metric("ROC AUC", f"{m['roc_auc']:.3f}")
            b.metric("Gini", f"{m['gini']:.3f}")
            c.metric("KS", f"{m['ks']:.3f}")
            st.caption(f"Brier score {m['brier']:.3f} · test default rate {m['default_rate']:.1%}")
    fig = go.Figure()
    for name, color in [("logistic", PALETTE["primary"]), ("gbm", PALETTE["warning"])]:
        roc = metrics[name]["roc_curve"]
        fig.add_scatter(
            x=roc["fpr"], y=roc["tpr"], name=f"{name} (AUC {metrics[name]['roc_auc']:.3f})", line=dict(color=color)
        )
    fig.add_scatter(x=[0, 1], y=[0, 1], name="Random", line=dict(dash="dash", color="#94a3b8"))
    fig.update_layout(
        title="ROC curves", xaxis_title="False positive rate", yaxis_title="True positive rate", height=420
    )
    st.plotly_chart(fig)
    st.markdown(
        "**Decision policy.** Hard rules first (credit score ≥ 550, DTI ≤ 50%, age at maturity ≤ 70, "
        "income ≥ 12,000), then the model: "
        f"default risk < {APPROVE_PD:.0%} → approve, {APPROVE_PD:.0%}-{DECLINE_PD:.0%} → manual review, "
        f"≥ {DECLINE_PD:.0%} → decline. Grades: A < 5%, B < 10%, C < 18%, D < 25%, E ≥ 25%."
    )

disclaimer("Real credit decisions must follow fair-lending law and be validated on real outcomes.")

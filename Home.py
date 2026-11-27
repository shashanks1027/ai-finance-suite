"""AI Finance Suite - home page.  Run with:  streamlit run Home.py"""

import streamlit as st

from finance_ai.chatbot import CLAUDE_MODEL, claude_available
from finance_ai.ui import disclaimer, page_setup

page_setup(
    "AI Finance Suite",
    "💹",
    "Five AI-powered finance applications in one app - pick a module below or from the sidebar.",
)

MODULES = [
    (
        "pages/1_Personal_Finance.py",
        "💰",
        "Personal Finance Manager",
        (
            "Upload a bank statement or use sample data. An NLP model categorises every transaction; the analyser "
            "finds spending patterns, unusual charges and subscriptions, forecasts next month and gives quantified "
            "savings recommendations."
        ),
        "TF-IDF + logistic regression · robust z-scores · trend forecasting",
    ),
    (
        "pages/2_Stock_Analysis.py",
        "📈",
        "Stock Analysis & Prediction",
        (
            "Live or offline price history with SMA/EMA, MACD, RSI and Bollinger Bands, plain-language trend signals, "
            "a next-day direction model evaluated walk-forward and backtested against buy-and-hold, and a Monte Carlo "
            "price range."
        ),
        "Random forest · TimeSeriesSplit · backtesting · Monte Carlo",
    ),
    (
        "pages/3_Fraud_Detection.py",
        "🛡️",
        "Fraud Detection",
        (
            "Behavioural features compare each card transaction with the cardholder's own history (amount, time, "
            "location, velocity). A supervised classifier and an unsupervised anomaly detector score it, with "
            "plain-English reasons for every alert."
        ),
        "Random forest · Isolation Forest · precision/recall tuning",
    ),
    (
        "pages/4_Loan_Risk.py",
        "🏦",
        "Loan Eligibility & Credit Risk",
        (
            "Enter an applicant's income, credit history and debts to get a probability of default, risk grade, "
            "decision, risk-based rate, maximum affordable loan and the factors driving the result."
        ),
        "Logistic scorecard vs gradient boosting · AUC / Gini / KS",
    ),
    (
        "pages/5_Finance_Chatbot.py",
        "🤖",
        "Financial Chatbot",
        (
            "Ask about budgeting, savings, loans, investing and planning. Uses Claude when an API key is configured, "
            "and an offline NLP engine (intent detection, calculators, semantic search) otherwise."
        ),
        "Claude API (streaming) · TF-IDF retrieval · intent parsing",
    ),
]

cols = st.columns(2)
for i, (path, icon, title, desc, tech) in enumerate(MODULES):
    with cols[i % 2].container(border=True):
        st.subheader(f"{icon} {title}")
        st.write(desc)
        st.caption(tech)
        st.page_link(path, label=f"Open {title}", icon="➡️")

st.divider()
left, right = st.columns(2)
with left:
    st.markdown("#### How the suite works")
    st.markdown(
        "- **Runs offline out of the box.** Each module ships a reproducible synthetic dataset with a known "
        "ground truth, so models train in seconds with no downloads.\n"
        "- **Bring your own data.** Upload a bank statement CSV (Personal Finance) or card transactions "
        "(Fraud Detection); the stock page pulls live prices from Yahoo Finance when the network allows.\n"
        "- **Honest evaluation.** Time-based splits for time-series problems, hold-out metrics everywhere, "
        "and baselines shown next to model scores."
    )
with right:
    st.markdown("#### Chatbot engine")
    if claude_available():
        st.success(f"Claude credentials found - the chatbot uses **{CLAUDE_MODEL}**.", icon="✅")
    else:
        st.warning(
            "No Anthropic API key found - the chatbot runs in **offline mode**. Set `ANTHROPIC_API_KEY` "
            "and restart to enable Claude.",
            icon="🔌",
        )

disclaimer()

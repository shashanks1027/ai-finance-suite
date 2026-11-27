# 💹 AI Finance Suite

Five AI-powered finance applications in one Streamlit app, each built as its own tested Python module:

| # | Project | What it does | Core techniques |
|---|---------|--------------|-----------------|
| 1 | **[Personal Finance Manager](finance_ai/personal_finance.py)** | Tracks income and expenses, auto-categorises bank transactions, analyses spending patterns and gives personalised, quantified savings recommendations | TF-IDF (word + char n-grams) + logistic regression, robust z-score anomalies, recurring-payment detection, trend forecasting |
| 2 | **[Stock Analysis & Prediction](finance_ai/stocks.py)** | Analyses historical prices, identifies trends with technical indicators and estimates next-day direction, with an honest backtest | SMA/EMA, MACD, RSI, Bollinger Bands, ATR · random forest · walk-forward CV · Monte Carlo simulation |
| 3 | **[Fraud Detection](finance_ai/fraud.py)** | Flags potentially fraudulent card transactions from unusual behaviour and explains every alert | Leak-free behavioural features (amount vs history, location, velocity, impossible travel) · random forest + Isolation Forest |
| 4 | **[Loan Eligibility & Credit Risk](finance_ai/loan.py)** | Assesses eligibility from income, credit history and debts; estimates probability of default, grade, rate and maximum affordable loan | Logistic scorecard vs gradient boosting · DTI / EMI · policy rules · per-applicant factor contributions |
| 5 | **[Financial Chatbot](finance_ai/chatbot.py)** | Answers questions about budgeting, savings, loans, investing and planning | Claude API (streaming) when a key is set; offline NLP otherwise: intent parsing, financial calculators, TF-IDF semantic search |

![Home](docs/screenshots/home.png)

## Quick start

Requires Python 3.10+.

```bash
git clone <your-repo-url> ai-finance-suite
cd ai-finance-suite
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run Home.py
```

Open http://localhost:8501. Everything works **offline out of the box**: each module ships a reproducible synthetic dataset with known ground truth, and models train in a few seconds at startup.

### Enable Claude for the chatbot (optional)

```bash
export ANTHROPIC_API_KEY=sk-ant-...   # Windows PowerShell: $env:ANTHROPIC_API_KEY="sk-ant-..."
streamlit run Home.py
```

Or put `ANTHROPIC_API_KEY = "sk-ant-..."` in `.streamlit/secrets.toml` (this file is git-ignored, and it's also how Streamlit Community Cloud passes secrets). The chatbot then streams answers from `claude-opus-5-5`. If you opt in, it can also use your spending summary from the Personal Finance page. Without a key, or if a request fails, it falls back to the offline engine. See [`.env.example`](.env.example) for the other settings.

## The modules

### 1 · Personal Finance Manager
![Personal finance](docs/screenshots/personal-finance.png)

- **Data:** sample statements or your own CSV with `date, description, amount` (negative = expense). `type` and `category` columns are optional.
- **Categorisation:** raw bank lines (`POS STARBUCKS #2231 SEATTLE`, `UPI/Swiggy food order`) are cleaned and classified into 11 categories. Word and character n-grams help it generalise to merchants it has never seen (`Pizza Hut delivery` → Dining). Low-confidence predictions become *Other*.
- **Analysis:** monthly income, expenses and savings rate · category breakdown and trends · 50/30/20 comparison · unusual charges (robust z-score against each category's median) · subscriptions (same merchant, stable amount, 3+ months) · next-month forecast (EWMA level + damped trend; one-off spikes excluded) · 0–100 financial health score.
- **Recommendations:** ranked by priority, each with a concrete amount ("Dining was $438 last month, 76% above your average of $248; returning to it saves $190/month").

### 2 · Stock Analysis & Prediction
![Stock analysis](docs/screenshots/stock-analysis.png)

- Live daily prices from Yahoo Finance via `yfinance` (any symbol, e.g. `AAPL`, `RELIANCE.NS`). If they can't be fetched, it falls back to a deterministic synthetic series and says so on the page.
- Candlesticks with moving averages, Bollinger Bands, RSI and MACD, plus plain-language signals (golden/death cross, overbought/oversold, MACD crossovers, volatility regime, 52-week range).
- **Prediction:** a random forest estimates P(next day closes higher) from 13 scale-free features. It is evaluated with 5-fold walk-forward CV and a chronological hold-out, compared with the always-guess-the-majority baseline, and backtested as a long/cash strategy (5 bps per trade) against buy-and-hold, reporting Sharpe ratio and max drawdown.
- **Monte Carlo:** 2,000 bootstrapped return paths give 50% and 90% price ranges.
- On purpose, the page shows when the model does **not** beat the baseline, which is the usual result for next-day direction.

### 3 · Fraud Detection
![Fraud detection](docs/screenshots/fraud-detection.png)

- Each transaction is compared with **that card's earlier history only** (no look-ahead): amount ratio and z-score, hour, distance from home, distance and implied speed since the previous purchase, transactions and spend in the last hour, first purchase in a category, high-risk merchant, online channel.
- A **random forest** (class-balanced) gives a fraud probability. An **Isolation Forest** fitted only on legitimate behaviour gives an anomaly score that can catch new patterns.
- Train on the first 70% of the period, test on the last 30%. The page shows the confusion matrix, precision-recall curve, detection rate per fraud pattern, an adjustable alert threshold, an alert queue with plain-English reasons, a *check a transaction* simulator and batch CSV scoring.

### 4 · Loan Eligibility & Credit Risk
![Loan risk](docs/screenshots/loan-risk.png)

- Inputs: age, income, employment, credit score and history, utilisation, late payments, existing debt payments, loan amount, term, home ownership and purpose.
- Output: **probability of default**, grade A–E, decision (*Approved / Manual review / Declined*), EMI, debt-to-income, risk-based rate, **maximum affordable loan** (DTI ≤ 40% and PD below the decline limit, found by bisection), and the factors pushing risk up or down.
- Policy knock-outs run before the model: credit score < 550, DTI > 50%, age at maturity > 70, income < 12,000.

### 5 · Financial Chatbot
![Chatbot](docs/screenshots/chatbot.png)

- **Claude mode:** streamed, multi-turn answers with a financial-education system prompt. It uses prompt caching for the growing conversation, and server-side refusal fallbacks.
- **Offline mode:** calculators for EMI, SIP / compound growth, lump-sum growth, time to a savings goal and 50/30/20 budgets. They understand `5 lakh`, `50k`, `1.2 million`, `%`, `years` and `months`. Everything else goes to semantic search over a 24-topic knowledge base.

## Results on the bundled data

Measured on held-out data with the app's default settings:

| Module | Metric | Result |
|---|---|---|
| Transaction categoriser | Hold-out accuracy (labelled corpus) | ~100% *(synthetic text; real statements will be lower, so check the confidence column)* |
| Stock direction model | ROC AUC / accuracy vs baseline | ≈ 0.52 / about the same as the baseline (as expected for next-day moves) |
| Fraud detector | Precision / recall / PR-AUC at the best-F1 threshold | ≈ 97% / 82% / 0.93 |
| Loan risk (logistic) | ROC AUC / Gini / KS | ≈ 0.85 / 0.70 / 0.53 |
| Loan risk (GBM) | ROC AUC | ≈ 0.84 |

These numbers describe synthetic data generated with known rules, and show the pipelines work end to end. Real-world performance has to be measured on real data.

## Project structure

```
ai-finance-suite/
├── Home.py                    # Streamlit entry point (landing page)
├── pages/                     # one page per project
│   ├── 1_Personal_Finance.py
│   ├── 2_Stock_Analysis.py
│   ├── 3_Fraud_Detection.py
│   ├── 4_Loan_Risk.py
│   └── 5_Finance_Chatbot.py
├── finance_ai/                # UI-independent library code
│   ├── synthetic.py           # reproducible datasets for every module
│   ├── personal_finance.py
│   ├── stocks.py
│   ├── fraud.py
│   ├── loan.py
│   ├── chatbot.py
│   └── ui.py                  # shared Streamlit helpers
├── tests/                     # pytest suite (unit tests + headless page tests)
├── docs/screenshots/
└── .github/workflows/ci.yml   # lint + tests on Python 3.11–3.13
```

The `finance_ai` package has no Streamlit dependency, apart from `ui.py`, so you can use the models from a notebook or script:

```python
from finance_ai.loan import train_default_models

models, metrics = train_default_models()
print(models["logistic"].assess({
    "age": 34, "annual_income": 62000, "employment_type": "salaried", "employment_years": 5,
    "credit_score": 705, "credit_history_years": 7, "num_credit_lines": 4, "credit_utilization": 0.3,
    "late_payments_2y": 0, "existing_monthly_debt": 650, "loan_amount": 20000,
    "loan_term_months": 36, "home_ownership": "rent", "purpose": "debt_consolidation",
}).decision)
```

## Development

```bash
pip install -r requirements-dev.txt
pytest                 # 61 tests: models, calculators, and every page run headlessly
ruff check . && ruff format --check .
```

Set `FINANCE_SUITE_OFFLINE=1` to stop the stock page from calling Yahoo Finance (CI does this).

## Deploying

The app runs as-is on [Streamlit Community Cloud](https://streamlit.io/cloud): point it at this repo, use `Home.py` as the main file, and add `ANTHROPIC_API_KEY` under the app's secrets if you want Claude.

## Disclaimer

This is an educational project. The models are trained on synthetic data unless you supply your own, and nothing in it is financial, investment, credit or legal advice. Real credit decisions also have to comply with fair-lending regulation.

## License

[MIT](LICENSE)

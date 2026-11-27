"""Reproducible synthetic datasets.

Every module in the suite can run fully offline: these generators produce
realistic-looking data with a known ground truth, and the tests use them too.
Real data (CSV uploads, live market prices) can be swapped in anywhere.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Personal finance transactions
# ---------------------------------------------------------------------------

MERCHANTS: dict[str, list[str]] = {
    "Groceries": [
        "Walmart Grocery",
        "Whole Foods Market",
        "Trader Joe's",
        "BigBasket order",
        "Kroger",
        "Costco Wholesale",
        "Farmers Market",
        "Aldi Supermarket",
    ],
    "Dining": [
        "Starbucks Coffee",
        "McDonald's",
        "Domino's Pizza",
        "Chipotle Mexican Grill",
        "Swiggy food order",
        "Zomato order",
        "Subway Sandwiches",
        "Burger King",
    ],
    "Transport": [
        "Uber trip",
        "Lyft ride",
        "Shell Gas Station",
        "Chevron fuel",
        "Metro card recharge",
        "Ola cabs",
        "City parking garage",
        "Indian Oil petrol pump",
    ],
    "Shopping": [
        "Amazon.com purchase",
        "Flipkart order",
        "Target store",
        "Nike online store",
        "IKEA furniture",
        "Best Buy electronics",
        "Zara clothing",
        "H&M fashion",
    ],
    "Utilities": [
        "Electricity bill payment",
        "Water utility bill",
        "Comcast internet",
        "Verizon wireless bill",
        "Gas utility bill",
        "Jio mobile recharge",
        "Airtel broadband",
    ],
    "Rent": ["Monthly apartment rent", "Rent payment to landlord", "Housing society maintenance"],
    "Entertainment": [
        "Netflix subscription",
        "Spotify premium",
        "AMC movie tickets",
        "Steam games purchase",
        "Disney+ subscription",
        "Concert tickets",
        "BookMyShow tickets",
    ],
    "Health": [
        "CVS Pharmacy",
        "Apollo pharmacy",
        "Gym membership fee",
        "Dental clinic visit",
        "Doctor consultation fee",
        "Walgreens",
        "Health insurance premium",
    ],
    "Travel": [
        "Delta Air Lines ticket",
        "Marriott hotel stay",
        "Airbnb booking",
        "Booking.com reservation",
        "IndiGo flight",
        "Expedia travel",
        "Amtrak train ticket",
    ],
    "Education": [
        "Coursera course",
        "Udemy course purchase",
        "University tuition fee",
        "Bookstore textbooks",
        "Kindle ebook",
        "Online certification exam fee",
    ],
    "Income": [
        "Salary credit from employer",
        "Freelance project payment",
        "Interest credited",
        "Dividend received",
        "Tax refund",
        "Payroll direct deposit",
    ],
}

# Generic words per category so the categorizer generalises beyond known merchants.
GENERIC_TERMS: dict[str, list[str]] = {
    "Groceries": ["supermarket", "grocery store", "fresh mart", "organic foods", "provision store", "hypermarket"],
    "Dining": [
        "restaurant",
        "cafe",
        "pizza place",
        "burger joint",
        "bakery",
        "bar and grill",
        "food delivery",
        "diner",
    ],
    "Transport": ["taxi", "cab ride", "fuel station", "petrol", "toll plaza", "bus pass", "car wash", "parking"],
    "Shopping": [
        "online store",
        "department store",
        "clothing",
        "electronics store",
        "shoes",
        "mall purchase",
        "home decor",
    ],
    "Utilities": [
        "electric bill",
        "water bill",
        "internet bill",
        "phone bill",
        "broadband",
        "mobile postpaid",
        "gas bill",
    ],
    "Rent": ["rent", "lease payment", "landlord", "apartment rent", "house rent", "property management"],
    "Entertainment": [
        "movie",
        "cinema",
        "streaming subscription",
        "music subscription",
        "video games",
        "theme park",
        "concert",
    ],
    "Health": ["pharmacy", "hospital", "clinic", "medical store", "physiotherapy", "lab test", "fitness center"],
    "Travel": ["airline", "flight booking", "hotel", "resort", "travel agency", "holiday package", "train ticket"],
    "Education": ["tuition", "course fee", "school fee", "books", "online learning", "exam registration", "workshop"],
    "Income": ["salary", "payroll", "refund", "interest", "dividend", "bonus credit", "reimbursement"],
}

CITIES = ["NEW YORK", "SEATTLE", "AUSTIN", "MUMBAI", "BENGALURU", "DELHI", "CHICAGO", "LONDON"]

# category: (average transactions per month, (min, max) amount, monthly growth rate)
SPENDING_PROFILE: dict[str, tuple[float, tuple[float, float], float]] = {
    "Groceries": (8, (25, 140), 0.00),
    "Dining": (10, (8, 55), 0.06),  # creeping lifestyle inflation, so there is something to find
    "Transport": (9, (5, 45), 0.00),
    "Shopping": (4, (20, 220), 0.02),
    "Utilities": (4, (35, 120), 0.00),
    "Entertainment": (3, (10, 70), 0.00),
    "Health": (1.5, (20, 150), 0.00),
    "Travel": (0.4, (150, 900), 0.00),
    "Education": (0.4, (15, 300), 0.00),
}

# (category, description, amount, day of month)
FIXED_MONTHLY: list[tuple[str, str, float, int]] = [
    ("Rent", "Monthly apartment rent", 1500.00, 1),
    ("Entertainment", "Netflix subscription", 15.49, 5),
    ("Entertainment", "Spotify premium", 10.99, 12),
    ("Health", "Gym membership fee", 45.00, 3),
    ("Utilities", "Comcast internet", 69.99, 18),
]


def _noisy_description(rng: np.random.Generator, text: str) -> str:
    """Make a merchant name look like a raw bank-statement line."""
    prefix = rng.choice(["", "", "", "POS ", "ONLINE ", "UPI/", "DEBIT CARD ", "ACH "])
    suffix = rng.choice(
        ["", "", f" #{rng.integers(1000, 9999)}", f" TXN{rng.integers(100000, 999999)}", f" {rng.choice(CITIES)}"]
    )
    out = f"{prefix}{text}{suffix}"
    r = rng.random()
    if r < 0.3:
        out = out.upper()
    elif r < 0.4:
        out = out.lower()
    return out


def _last_complete_month() -> pd.Period:
    return (pd.Timestamp.today().normalize().replace(day=1) - pd.Timedelta(days=1)).to_period("M")


def generate_personal_transactions(
    months: int = 6,
    monthly_income: float = 5000.0,
    seed: int = 42,
    end_month: str | pd.Period | None = None,
) -> pd.DataFrame:
    """Generate a household's bank transactions for ``months`` complete months.

    Returns columns: date, description, amount (always positive), type
    ("income" / "expense") and category (the ground-truth label).
    """
    rng = np.random.default_rng(seed)
    end = pd.Period(end_month, "M") if end_month is not None else _last_complete_month()
    periods = pd.period_range(end=end, periods=months, freq="M")
    scale = monthly_income / 5000.0  # spending scales with income
    rows: list[dict] = []

    def add(date, desc, amount, typ, cat):
        rows.append(
            {"date": date, "description": desc, "amount": round(float(amount), 2), "type": typ, "category": cat}
        )

    for i, period in enumerate(periods):
        start = period.start_time
        n_days = period.days_in_month

        add(start, _noisy_description(rng, "Salary credit from employer"), monthly_income, "income", "Income")
        if rng.random() < 0.35:
            day = int(rng.integers(5, n_days))
            add(
                start + pd.Timedelta(days=day),
                _noisy_description(rng, "Freelance project payment"),
                rng.uniform(200, 900) * scale,
                "income",
                "Income",
            )

        for cat, desc, amount, dom in FIXED_MONTHLY:
            amt = amount * (scale if cat == "Rent" else 1.0)
            add(start + pd.Timedelta(days=min(dom, n_days) - 1), _noisy_description(rng, desc), amt, "expense", cat)

        for cat, (rate, (lo, hi), growth) in SPENDING_PROFILE.items():
            lam = rate * (1.8 if cat == "Shopping" and period.month in (11, 12) else 1.0)
            for _ in range(rng.poisson(lam)):
                merchants = [m for m in MERCHANTS[cat] if m not in {d for _, d, _, _ in FIXED_MONTHLY}]
                desc = _noisy_description(rng, str(rng.choice(merchants)))
                amount = rng.uniform(lo, hi) * scale * (1 + growth) ** i
                add(start + pd.Timedelta(days=int(rng.integers(0, n_days))), desc, amount, "expense", cat)

    # One unusually large purchase so anomaly detection has something to report.
    spike_period = periods[int(rng.integers(0, len(periods)))]
    add(
        spike_period.start_time + pd.Timedelta(days=20),
        _noisy_description(rng, "Best Buy electronics"),
        1350.0 * scale,
        "expense",
        "Shopping",
    )

    df = pd.DataFrame(rows).sort_values("date", kind="stable").reset_index(drop=True)
    df["date"] = pd.to_datetime(df["date"])
    return df


def generate_categorization_training_data(n_per_category: int = 160, seed: int = 7) -> pd.DataFrame:
    """Labelled description -> category pairs used to train the categorizer."""
    rng = np.random.default_rng(seed)
    rows = []
    for cat, merchants in MERCHANTS.items():
        vocab = merchants + GENERIC_TERMS[cat]
        for _ in range(n_per_category):
            base = str(rng.choice(vocab))
            if base in GENERIC_TERMS[cat] and rng.random() < 0.5:
                base = f"{base} {rng.choice(CITIES).title()}"
            rows.append({"description": _noisy_description(rng, base), "category": cat})
    return pd.DataFrame(rows).sample(frac=1.0, random_state=seed).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Stock prices
# ---------------------------------------------------------------------------


def generate_stock_prices(
    ticker: str = "DEMO", days: int = 504, seed: int | None = None, start_price: float | None = None
) -> pd.DataFrame:
    """Geometric Brownian motion with drift regimes and volatility clustering.

    Seeded from the ticker name, so the same ticker always yields the same series.
    """
    if seed is None:
        seed = sum(ord(c) * (i + 1) for i, c in enumerate(ticker.upper())) % (2**32)
    rng = np.random.default_rng(seed)
    price = start_price if start_price is not None else float(rng.uniform(40, 400))

    drift_choices = np.array([0.0012, 0.0004, -0.0008])  # bull / sideways / bear (daily)
    regime = int(rng.integers(0, 3))
    sigma = 0.015
    closes, vols = [], []
    for t in range(days):
        if t % int(rng.integers(60, 160)) == 0:
            regime = int(rng.choice(3, p=[0.45, 0.35, 0.20]))
        shock = rng.standard_normal()
        # GARCH(1,1)-style volatility clustering
        sigma = np.sqrt(0.000004 + 0.08 * (sigma * shock) ** 2 + 0.90 * sigma**2)
        sigma = float(np.clip(sigma, 0.006, 0.06))
        ret = drift_choices[regime] - 0.5 * sigma**2 + sigma * shock
        price *= float(np.exp(ret))
        closes.append(price)
        vols.append(sigma)

    closes_arr = np.array(closes)
    vols_arr = np.array(vols)
    opens = np.concatenate([[closes_arr[0]], closes_arr[:-1]]) * (1 + rng.normal(0, 0.002, days))
    highs = np.maximum(opens, closes_arr) * (1 + np.abs(rng.normal(0, vols_arr / 2)))
    lows = np.minimum(opens, closes_arr) * (1 - np.abs(rng.normal(0, vols_arr / 2)))
    volume = rng.lognormal(mean=15, sigma=0.3, size=days) * (1 + 25 * vols_arr)

    index = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=days, name="Date")
    return pd.DataFrame(
        {"Open": opens, "High": highs, "Low": lows, "Close": closes_arr, "Volume": volume.round()},
        index=index,
    )


# ---------------------------------------------------------------------------
# Card transactions with fraud
# ---------------------------------------------------------------------------

FRAUD_CATEGORIES = [
    "grocery",
    "restaurant",
    "gas",
    "retail",
    "electronics",
    "travel",
    "entertainment",
    "health",
    "jewelry",
    "gift_cards",
    "online_services",
]
HIGH_RISK_CATEGORIES = {"electronics", "jewelry", "gift_cards"}


def generate_fraud_dataset(
    n_users: int = 300, days: int = 90, fraud_rate: float = 0.015, seed: int = 42
) -> pd.DataFrame:
    """Card transactions for ``n_users`` cardholders with injected fraud.

    Three fraud patterns are injected: card testing (bursts of tiny online
    charges followed by a large one), account takeover (large night-time
    purchases far from home in high-risk categories) and stolen cards used
    in person far from home.
    """
    rng = np.random.default_rng(seed)
    start = pd.Timestamp("2026-01-01")
    legit_frames = []
    profiles = {}

    for uid in range(n_users):
        p = {
            "home_lat": rng.uniform(25, 48),
            "home_lon": rng.uniform(-122, -71),
            "avg_amount": float(np.exp(rng.normal(3.6, 0.5))),
            "tx_per_day": rng.uniform(0.5, 3.0),
            "favourites": rng.choice(
                [c for c in FRAUD_CATEGORIES if c not in HIGH_RISK_CATEGORIES], size=3, replace=False
            ),
            "online_pref": rng.uniform(0.1, 0.5),
            "hour_center": rng.uniform(10, 19),
        }
        profiles[uid] = p
        n = max(5, rng.poisson(p["tx_per_day"] * days))
        day = rng.integers(0, days, n)
        hour = np.clip(rng.normal(p["hour_center"], 3.0, n), 6, 23.9)
        night_owl = rng.random(n) < 0.02  # legitimate late-night purchases
        hour = np.where(night_owl, rng.uniform(0, 5, n), hour)
        ts = start + pd.to_timedelta(day, unit="D") + pd.to_timedelta(hour, unit="h")
        amount = np.exp(rng.normal(np.log(p["avg_amount"]), 0.6, n))
        big_ticket = rng.random(n) < 0.02  # occasional legitimate large purchases
        amount = np.where(big_ticket, amount * rng.uniform(4, 12, n), amount)
        use_fav = rng.random(n) < 0.85
        cats = np.where(use_fav, rng.choice(p["favourites"], n), rng.choice(FRAUD_CATEGORIES, n))
        travelling = rng.random(n) < 0.04
        lat = p["home_lat"] + rng.normal(0, 0.05, n) + travelling * rng.normal(0, 3, n)
        lon = p["home_lon"] + rng.normal(0, 0.05, n) + travelling * rng.normal(0, 3, n)
        channel = np.where(rng.random(n) < p["online_pref"], "online", "in_store")
        legit_frames.append(
            pd.DataFrame(
                {
                    "user_id": uid,
                    "timestamp": ts,
                    "amount": amount,
                    "merchant_category": cats,
                    "channel": channel,
                    "lat": lat,
                    "lon": lon,
                    "is_fraud": 0,
                    "fraud_type": "none",
                }
            )
        )

    legit = pd.concat(legit_frames, ignore_index=True)
    n_fraud_target = int(len(legit) * fraud_rate / (1 - fraud_rate))
    fraud_rows: list[dict] = []
    while len(fraud_rows) < n_fraud_target:
        uid = int(rng.integers(0, n_users))
        p = profiles[uid]
        # leave the first two weeks clean so each user has some history
        t0 = start + pd.Timedelta(days=float(rng.uniform(14, days)))
        kind = rng.choice(["card_testing", "account_takeover", "stolen_card"], p=[0.3, 0.4, 0.3])
        # Fraud is not always far away: online merchants geolocate poorly and stolen cards get used locally.
        if rng.random() < 0.55:
            lat, lon = rng.uniform(25, 48), rng.uniform(-122, -71)
        else:
            lat, lon = p["home_lat"] + rng.normal(0, 0.08), p["home_lon"] + rng.normal(0, 0.08)

        def row(ts, amount, category, channel, uid=uid, lat=lat, lon=lon, kind=kind):
            fraud_rows.append(
                {
                    "user_id": uid,
                    "timestamp": ts,
                    "amount": amount,
                    "merchant_category": category,
                    "channel": channel,
                    "lat": lat,
                    "lon": lon,
                    "is_fraud": 1,
                    "fraud_type": kind,
                }
            )

        if kind == "card_testing":
            for k in range(int(rng.integers(2, 6))):
                row(
                    t0 + pd.Timedelta(minutes=float(k * rng.uniform(1, 8))),
                    rng.uniform(1, 9),
                    "online_services",
                    "online",
                )
            row(
                t0 + pd.Timedelta(minutes=float(rng.uniform(30, 90))),
                p["avg_amount"] * rng.uniform(3, 15),
                str(rng.choice(sorted(HIGH_RISK_CATEGORIES))),
                "online",
            )
        elif kind == "account_takeover":
            when = (t0.normalize() + pd.Timedelta(hours=float(rng.uniform(0.5, 5)))) if rng.random() < 0.5 else t0
            category = (
                str(rng.choice(sorted(HIGH_RISK_CATEGORIES)))
                if rng.random() < 0.7
                else str(rng.choice(FRAUD_CATEGORIES))
            )
            row(when, p["avg_amount"] * rng.uniform(2, 12), category, "online")
        else:
            for k in range(int(rng.integers(1, 3))):
                category = str(rng.choice(["electronics", "jewelry", "retail", "travel", "grocery", "gas"]))
                row(
                    t0 + pd.Timedelta(minutes=float(k * rng.uniform(10, 40))),
                    p["avg_amount"] * rng.uniform(1.5, 8),
                    category,
                    "in_store",
                )

    df = pd.concat([legit, pd.DataFrame(fraud_rows)], ignore_index=True)
    df["amount"] = df["amount"].round(2)
    df = df.sort_values(["timestamp", "user_id"], kind="stable").reset_index(drop=True)
    df.insert(0, "transaction_id", [f"T{i:07d}" for i in range(len(df))])
    return df


# ---------------------------------------------------------------------------
# Loan applicants
# ---------------------------------------------------------------------------

LOAN_PURPOSES = ["debt_consolidation", "home_improvement", "car", "education", "medical", "business", "personal"]


def indicative_rate(credit_score: float | np.ndarray) -> float | np.ndarray:
    """Annual interest rate (%) a lender might quote before risk-based adjustment."""
    return np.clip(7.0 + (760.0 - np.asarray(credit_score, dtype=float)) * 0.045, 6.0, 30.0)


def monthly_installment(principal, annual_rate_pct, months):
    """Standard amortising loan payment (EMI). Works on scalars or arrays."""
    principal = np.asarray(principal, dtype=float)
    r = np.asarray(annual_rate_pct, dtype=float) / 1200.0
    n = np.asarray(months, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        emi = np.where(r > 0, principal * r * (1 + r) ** n / ((1 + r) ** n - 1), principal / n)
    return emi if emi.ndim else float(emi)


def generate_loan_applicants(n: int = 5000, seed: int = 42) -> pd.DataFrame:
    """Loan applications with a ``defaulted`` outcome drawn from a known risk model."""
    rng = np.random.default_rng(seed)
    age = rng.integers(21, 66, n)
    employment_type = rng.choice(["salaried", "self_employed", "contract"], n, p=[0.6, 0.25, 0.15])
    employment_years = np.round(rng.uniform(0, 1, n) * (age - 20), 1)
    annual_income = np.round(np.exp(rng.normal(np.log(55000), 0.45, n)) * (1 + 0.012 * employment_years), -2)
    credit_score = np.clip(rng.normal(690, 70, n), 300, 850).round()
    credit_history_years = np.minimum(age - 18, rng.gamma(3, 3, n)).round(1)
    num_credit_lines = rng.poisson(4, n)
    credit_utilization = rng.beta(2, 5, n).round(3)
    late_payments_2y = rng.poisson(np.clip((720 - credit_score) / 80, 0.05, None))
    existing_monthly_debt = np.round(annual_income / 12 * rng.beta(2, 9, n), 2)
    loan_amount = np.round(annual_income * rng.uniform(0.1, 1.0, n), -2)
    loan_term_months = rng.choice([12, 24, 36, 48, 60], n)
    home_ownership = rng.choice(["rent", "mortgage", "own"], n, p=[0.45, 0.4, 0.15])
    purpose = rng.choice(LOAN_PURPOSES, n)

    df = pd.DataFrame(
        {
            "age": age,
            "annual_income": annual_income,
            "employment_type": employment_type,
            "employment_years": employment_years,
            "credit_score": credit_score,
            "credit_history_years": credit_history_years,
            "num_credit_lines": num_credit_lines,
            "credit_utilization": credit_utilization,
            "late_payments_2y": late_payments_2y,
            "existing_monthly_debt": existing_monthly_debt,
            "loan_amount": loan_amount,
            "loan_term_months": loan_term_months,
            "home_ownership": home_ownership,
            "purpose": purpose,
        }
    )
    emi = monthly_installment(df["loan_amount"], indicative_rate(df["credit_score"]), df["loan_term_months"])
    dti = (df["existing_monthly_debt"] + emi) / (df["annual_income"] / 12)

    logit = (
        -3.0
        + 4.0 * (dti - 0.35)
        - 0.014 * (credit_score - 690)
        + 0.35 * late_payments_2y
        + 1.6 * (credit_utilization - 0.3)
        - 0.035 * employment_years
        + 0.45 * (employment_type != "salaried")
        + 0.5 * (purpose == "business")
        - 0.3 * (home_ownership == "own")
        + rng.normal(0, 0.4, n)
    )
    df["defaulted"] = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    return df

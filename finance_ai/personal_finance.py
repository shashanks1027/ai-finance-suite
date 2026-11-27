"""Project 1 - AI-Powered Personal Finance Management.

* ``TransactionCategorizer`` - an NLP model (TF-IDF word + character n-grams
  feeding a logistic regression) that labels raw bank-statement lines.
* ``SpendingAnalyzer`` - monthly summaries, category trends, anomaly and
  subscription detection, a next-month forecast, a financial health score and
  personalised, quantified savings recommendations.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline

from .synthetic import generate_categorization_training_data

NEEDS = {"Rent", "Utilities", "Groceries", "Transport", "Health", "Education"}
WANTS = {"Dining", "Shopping", "Entertainment", "Travel", "Other"}
DISCRETIONARY = ["Dining", "Shopping", "Entertainment", "Travel"]

_NOISE = re.compile(r"(\bpos\b|\bonline\b|\bupi/?|\bdebit card\b|\bach\b|txn\d+|#\d+|\d+)")


def normalize_description(text: str) -> str:
    """Lower-case and strip bank noise (POS/UPI prefixes, reference numbers)."""
    text = _NOISE.sub(" ", str(text).lower())
    text = re.sub(r"[^a-z&+' ]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


# ---------------------------------------------------------------------------
# Categorisation
# ---------------------------------------------------------------------------


class TransactionCategorizer:
    """Text classifier that maps a transaction description to a category."""

    def __init__(self, min_confidence: float = 0.30):
        self.min_confidence = min_confidence
        self.pipeline = Pipeline(
            [
                (
                    "features",
                    FeatureUnion(
                        [
                            (
                                "words",
                                TfidfVectorizer(
                                    preprocessor=normalize_description, ngram_range=(1, 2), sublinear_tf=True
                                ),
                            ),
                            (
                                "chars",
                                TfidfVectorizer(
                                    preprocessor=normalize_description,
                                    analyzer="char_wb",
                                    ngram_range=(3, 5),
                                    min_df=2,
                                    sublinear_tf=True,
                                ),
                            ),
                        ]
                    ),
                ),
                ("clf", LogisticRegression(max_iter=3000, C=8.0)),
            ]
        )
        self.holdout_accuracy: float | None = None

    def fit(self, descriptions, categories) -> TransactionCategorizer:
        self.pipeline.fit(list(descriptions), list(categories))
        return self

    @property
    def classes_(self) -> list[str]:
        return list(self.pipeline.classes_)

    def predict_with_confidence(self, descriptions) -> pd.DataFrame:
        proba = self.pipeline.predict_proba(list(descriptions))
        best = proba.argmax(axis=1)
        confidence = proba.max(axis=1)
        labels = np.array(self.classes_)[best]
        labels = np.where(confidence >= self.min_confidence, labels, "Other")
        return pd.DataFrame({"category": labels, "confidence": confidence.round(3)})

    def predict(self, descriptions) -> list[str]:
        return self.predict_with_confidence(descriptions)["category"].tolist()

    @classmethod
    def pretrained(cls, seed: int = 7) -> TransactionCategorizer:
        """Train on the bundled labelled corpus and record held-out accuracy."""
        data = generate_categorization_training_data(seed=seed)
        x_tr, x_te, y_tr, y_te = train_test_split(
            data["description"], data["category"], test_size=0.2, random_state=seed, stratify=data["category"]
        )
        model = cls().fit(x_tr, y_tr)
        model.holdout_accuracy = float(accuracy_score(y_te, model.pipeline.predict(list(x_te))))
        return model.fit(data["description"], data["category"])  # refit on everything


# ---------------------------------------------------------------------------
# Input preparation
# ---------------------------------------------------------------------------


def prepare_transactions(df: pd.DataFrame, categorizer: TransactionCategorizer | None = None) -> pd.DataFrame:
    """Normalise an uploaded statement into date / description / amount / type / category.

    * ``type`` missing: negative amounts are expenses and positive ones income;
      if every amount is positive, rows whose description looks like income
      are income and the rest are expenses.
    * ``category`` missing or blank: predicted with ``categorizer``.
    """
    required = {"date", "description", "amount"}
    cols = {c.lower().strip(): c for c in df.columns}
    missing = required - cols.keys()
    if missing:
        raise ValueError(f"CSV is missing column(s): {', '.join(sorted(missing))}")

    out = pd.DataFrame(
        {
            "date": pd.to_datetime(df[cols["date"]], errors="coerce"),
            "description": df[cols["description"]].astype(str),
            "amount": pd.to_numeric(df[cols["amount"]], errors="coerce"),
        }
    )
    if "type" in cols:
        out["type"] = df[cols["type"]].astype(str).str.lower().str.strip()
    if "category" in cols:
        out["category"] = df[cols["category"]]
    out = out.dropna(subset=["date", "amount"]).reset_index(drop=True)

    if categorizer is None and ("category" not in out or out["category"].isna().any()):
        categorizer = TransactionCategorizer.pretrained()

    if "type" not in out:
        if (out["amount"] < 0).any():
            out["type"] = np.where(out["amount"] < 0, "expense", "income")
        else:
            predicted = categorizer.predict(out["description"]) if categorizer else []
            out["type"] = np.where(np.array(predicted) == "Income", "income", "expense")
    out["type"] = np.where(out["type"].isin(["income", "credit", "cr"]), "income", "expense")
    out["amount"] = out["amount"].abs()

    out["auto_categorized"] = False
    out["confidence"] = np.nan
    out["category"] = (out["category"] if "category" in out else pd.Series(None, index=out.index)).astype(object)
    needs_label = out["category"].isna() | (out["category"].astype(str).str.strip() == "")
    if needs_label.any():
        pred = categorizer.predict_with_confidence(out.loc[needs_label, "description"])
        out.loc[needs_label, "category"] = pred["category"].to_numpy()
        out.loc[needs_label, "confidence"] = pred["confidence"].to_numpy()
        out.loc[needs_label, "auto_categorized"] = True
    # Income rows are income regardless of what the text model guessed, and vice versa.
    out.loc[out["type"] == "income", "category"] = "Income"
    out.loc[(out["type"] == "expense") & (out["category"] == "Income"), "category"] = "Other"
    return out.sort_values("date", kind="stable").reset_index(drop=True)


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------


@dataclass
class Recommendation:
    title: str
    detail: str
    priority: str  # "high" | "medium" | "low"
    monthly_savings: float = 0.0


def future_value_of_monthly(amount: float, annual_rate: float = 0.07, years: int = 5) -> float:
    r, n = annual_rate / 12, years * 12
    return amount * ((1 + r) ** n - 1) / r


class SpendingAnalyzer:
    """Analytics over a prepared transactions frame (see ``prepare_transactions``)."""

    def __init__(self, transactions: pd.DataFrame):
        df = transactions.copy()
        df["date"] = pd.to_datetime(df["date"])
        df["month"] = df["date"].dt.to_period("M")
        self.df = df
        self.expenses = df[df["type"] == "expense"]
        self.income = df[df["type"] == "income"]
        self.months = sorted(df["month"].unique())

    # -- summaries ---------------------------------------------------------
    def monthly_summary(self) -> pd.DataFrame:
        idx = pd.PeriodIndex(self.months, freq="M", name="month")
        income = self.income.groupby("month")["amount"].sum().reindex(idx, fill_value=0.0)
        expenses = self.expenses.groupby("month")["amount"].sum().reindex(idx, fill_value=0.0)
        out = pd.DataFrame({"income": income, "expenses": expenses})
        out["net_savings"] = out["income"] - out["expenses"]
        out["savings_rate"] = np.where(out["income"] > 0, out["net_savings"] / out["income"], np.nan)
        return out

    def category_breakdown(self) -> pd.DataFrame:
        n_months = max(len(self.months), 1)
        total = self.expenses.groupby("category")["amount"].agg(["sum", "count"])
        total = total.rename(columns={"sum": "total", "count": "transactions"})
        total["monthly_avg"] = total["total"] / n_months
        total["share"] = total["total"] / total["total"].sum()
        return total.sort_values("total", ascending=False)

    def category_by_month(self, expenses: pd.DataFrame | None = None) -> pd.DataFrame:
        expenses = self.expenses if expenses is None else expenses
        table = expenses.pivot_table(index="month", columns="category", values="amount", aggfunc="sum", fill_value=0.0)
        return table.reindex(pd.PeriodIndex(self.months, freq="M"), fill_value=0.0)

    def budget_rule_split(self) -> pd.DataFrame:
        """Average monthly needs / wants / savings vs the 50/30/20 guideline."""
        summary = self.monthly_summary()
        avg_income = summary["income"].mean()
        if not avg_income:
            return pd.DataFrame()
        by_cat = self.category_breakdown()["monthly_avg"]
        needs = by_cat[by_cat.index.isin(NEEDS)].sum()
        wants = by_cat[~by_cat.index.isin(NEEDS)].sum()
        savings = avg_income - needs - wants
        return pd.DataFrame(
            {
                "bucket": ["Needs", "Wants", "Savings"],
                "actual_share": [needs / avg_income, wants / avg_income, savings / avg_income],
                "target_share": [0.50, 0.30, 0.20],
                "monthly_amount": [needs, wants, savings],
            }
        )

    # -- pattern detection -------------------------------------------------
    def unusual_transactions(self, threshold: float = 4.0) -> pd.DataFrame:
        """Expenses far above what is normal for their category (robust z-score)."""
        exp = self.expenses[self.expenses["category"] != "Rent"].copy()
        # Fixed recurring charges (subscriptions, bills) would drag category medians down.
        recurring = set(self.recurring_payments()["merchant"])
        exp = exp[~exp["description"].map(normalize_description).isin(recurring)]
        if exp.empty:
            return exp
        grp = exp.groupby("category")["amount"]
        median = grp.transform("median")
        mad = grp.transform(lambda s: (s - s.median()).abs().median())
        scale = (1.4826 * mad).where(mad > 0, exp["amount"].std() or 1.0)
        exp["robust_z"] = (exp["amount"] - median) / scale
        exp["times_typical"] = exp["amount"] / median
        flagged = exp[(exp["robust_z"] > threshold) & (exp["times_typical"] > 3)]
        return flagged.sort_values("robust_z", ascending=False)[
            ["date", "description", "category", "amount", "times_typical"]
        ]

    def recurring_payments(self, min_months: int = 3) -> pd.DataFrame:
        """Payments with the same merchant and a stable amount across months (subscriptions, bills)."""
        exp = self.expenses.copy()
        if exp.empty:
            return pd.DataFrame(columns=["merchant", "category", "months_seen", "typical_amount"])
        exp["merchant"] = exp["description"].map(normalize_description)
        stats = exp.groupby("merchant").agg(
            category=("category", "first"),
            months_seen=("month", "nunique"),
            typical_amount=("amount", "median"),
            cv=("amount", lambda s: s.std(ddof=0) / s.mean() if s.mean() else 1.0),
        )
        rec = stats[(stats["months_seen"] >= min(min_months, len(self.months))) & (stats["cv"] < 0.05)]
        return rec.drop(columns="cv").sort_values("typical_amount", ascending=False).reset_index()

    def forecast_next_month(self) -> pd.DataFrame:
        """Per-category forecast for next month.

        Regular categories use an exponentially weighted level plus a damped
        linear trend; lumpy ones (no spend in 1/3+ of months, e.g. travel) use
        the plain monthly average, since a trend through mostly-zero months is noise.
        One-off unusual purchases are left out so a single spike does not inflate it.
        """
        one_offs = self.unusual_transactions().index
        table = self.category_by_month(self.expenses.drop(index=one_offs, errors="ignore"))
        if table.empty:
            return pd.DataFrame(columns=["category", "last_month", "forecast", "trend_per_month"])
        rows = []
        x = np.arange(len(table))
        for cat in table.columns:
            y = table[cat].to_numpy(dtype=float)
            lumpy = (y == 0).mean() >= 1 / 3
            slope = float(np.polyfit(x, y, 1)[0]) if len(y) >= 3 and not lumpy else 0.0
            if lumpy:
                forecast = y.mean()
            else:
                level = float(pd.Series(y).ewm(alpha=0.5).mean().iloc[-1])
                forecast = max(0.0, level + 0.5 * slope)
            rows.append({"category": cat, "last_month": y[-1], "forecast": forecast, "trend_per_month": slope})
        out = pd.DataFrame(rows).sort_values("forecast", ascending=False).reset_index(drop=True)
        return out

    # -- scoring & advice --------------------------------------------------
    def health_score(self) -> dict:
        """0-100 composite: savings rate (60), wants discipline (20), consistency (20).

        Full savings points need a 25% savings rate; the 50/30/20 floor of 20% scores 48/60.
        """
        summary = self.monthly_summary()
        rate = float(summary["savings_rate"].mean()) if len(summary) else 0.0
        split = self.budget_rule_split()
        wants = float(split.loc[split["bucket"] == "Wants", "actual_share"].iloc[0]) if len(split) else 0.5
        negative_months = int((summary["net_savings"] < 0).sum())
        savings_pts = float(np.clip(rate / 0.25, 0, 1) * 60)
        wants_pts = float(np.clip(1 - max(0.0, wants - 0.30) / 0.30, 0, 1) * 20)
        consistency_pts = float(20 * (1 - negative_months / max(len(summary), 1)))
        score = round(savings_pts + wants_pts + consistency_pts)
        label = "Excellent" if score >= 80 else "Good" if score >= 60 else "Fair" if score >= 40 else "Needs attention"
        return {
            "score": score,
            "label": label,
            "savings_rate": rate,
            "wants_share": wants,
            "negative_months": negative_months,
        }

    def recommendations(self, currency: str = "") -> list[Recommendation]:
        def m(x: float, decimals: int = 0) -> str:
            return f"{currency}{x:,.{decimals}f}"

        recs: list[Recommendation] = []
        summary = self.monthly_summary()
        if summary.empty or summary["income"].sum() == 0:
            return [
                Recommendation(
                    "Add income transactions",
                    "No income was found, so savings rate and budgets cannot be computed.",
                    "high",
                )
            ]
        avg_income = summary["income"].mean()
        avg_expenses = summary["expenses"].mean()
        rate = summary["savings_rate"].mean()

        # 1. Savings rate
        if rate < 0.20:
            gap = (0.20 - rate) * avg_income
            recs.append(
                Recommendation(
                    "Raise your savings rate to 20%",
                    f"You save {rate:.0%} of income on average. Cutting {m(gap)}/month of spending reaches the "
                    f"20% guideline; automating a transfer on payday makes it stick.",
                    "high" if rate < 0.10 else "medium",
                    gap,
                )
            )
        else:
            recs.append(
                Recommendation(
                    "Put your surplus to work",
                    f"You save {rate:.0%} of income - above the 20% guideline. Once your emergency fund is full, "
                    f"investing {m(summary['net_savings'].mean())}/month at 7% grows to about "
                    f"{m(future_value_of_monthly(summary['net_savings'].mean()))} in 5 years.",
                    "low",
                )
            )

        # 2. Months in the red
        negative = int((summary["net_savings"] < 0).sum())
        if negative:
            recs.append(
                Recommendation(
                    "Stop overspending months",
                    f"You spent more than you earned in {negative} of {len(summary)} months. Set a hard monthly cap "
                    f"of {m(avg_income * 0.8)} and track it weekly.",
                    "high",
                )
            )

        # 3. Wants vs the 50/30/20 rule
        split = self.budget_rule_split()
        wants_share = float(split.loc[split["bucket"] == "Wants", "actual_share"].iloc[0])
        if wants_share > 0.30:
            excess = (wants_share - 0.30) * avg_income
            recs.append(
                Recommendation(
                    "Trim discretionary spending",
                    f"Wants (dining, shopping, entertainment, travel) take {wants_share:.0%} of income versus a 30% "
                    f"guideline - about {m(excess)}/month over.",
                    "medium",
                    excess,
                )
            )

        # 4. Fast-growing discretionary categories
        table = self.category_by_month()
        if len(table) >= 3:
            for cat in [c for c in DISCRETIONARY if c in table.columns]:
                earlier = table[cat].iloc[:-1].mean()
                last = table[cat].iloc[-1]
                if earlier > 50 and last > earlier * 1.2:
                    recs.append(
                        Recommendation(
                            f"{cat} spending is climbing",
                            f"{cat} was {m(last)} last month, {last / earlier - 1:.0%} above your earlier average of "
                            f"{m(earlier)}. Returning to that average saves {m(last - earlier)}/month.",
                            "medium",
                            last - earlier,
                        )
                    )

        # 5. Biggest discretionary lever
        breakdown = self.category_breakdown()
        disc = breakdown[breakdown.index.isin(DISCRETIONARY)]
        if not disc.empty:
            top = disc.index[0]
            cut = disc.loc[top, "monthly_avg"] * 0.15
            recs.append(
                Recommendation(
                    f"Biggest lever: {top}",
                    f"{top} averages {m(disc.loc[top, 'monthly_avg'])}/month. A 15% cut frees {m(cut)}/month - "
                    f"invested at 7%, that is about {m(future_value_of_monthly(cut))} after 5 years.",
                    "low",
                    cut,
                )
            )

        # 6. Subscriptions
        recurring = self.recurring_payments()
        subs = recurring[recurring["category"] == "Entertainment"] if not recurring.empty else recurring
        if len(subs):
            recs.append(
                Recommendation(
                    "Review your subscriptions",
                    f"{len(subs)} recurring entertainment payment(s) cost {m(subs['typical_amount'].sum(), 2)}/month "
                    f"({m(subs['typical_amount'].sum() * 12)}/year). Cancel any you no longer use.",
                    "low",
                )
            )

        # 7. Unusual transactions
        unusual = self.unusual_transactions()
        if len(unusual):
            top_row = unusual.iloc[0]
            recs.append(
                Recommendation(
                    "Check unusual transactions",
                    f"{len(unusual)} transaction(s) are far above your normal for their category - the largest is "
                    f"{m(top_row['amount'], 2)} at '{top_row['description']}' "
                    f"({top_row['times_typical']:.1f}x typical).",
                    "medium",
                )
            )

        # 8. Emergency fund
        recs.append(
            Recommendation(
                "Build a 6-month emergency fund",
                f"With average expenses of {m(avg_expenses)}/month, aim for an emergency fund of about "
                f"{m(avg_expenses * 6)} in a high-yield savings account before taking investment risk.",
                "low",
            )
        )

        order = {"high": 0, "medium": 1, "low": 2}
        return sorted(recs, key=lambda r: (order[r.priority], -r.monthly_savings))

    def context_summary(self) -> str:
        """Compact plain-text snapshot, used to give the chatbot personal context."""
        summary = self.monthly_summary()
        health = self.health_score()
        top = self.category_breakdown().head(5)
        lines = [
            f"Months analysed: {len(summary)} ({self.months[0]} to {self.months[-1]})",
            f"Average monthly income: {summary['income'].mean():,.0f}",
            f"Average monthly expenses: {summary['expenses'].mean():,.0f}",
            f"Average savings rate: {health['savings_rate']:.0%}",
            f"Financial health score: {health['score']}/100 ({health['label']})",
            "Top spending categories (monthly average): "
            + ", ".join(f"{c} {v:,.0f}" for c, v in top["monthly_avg"].items()),
        ]
        return "\n".join(lines)

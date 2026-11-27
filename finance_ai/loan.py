"""Project 4 - AI-Based Loan Eligibility and Credit Risk Assessment.

``LoanRiskModel`` estimates an applicant's probability of default (PD) from
income, credit history and existing debt. The default model is a logistic
regression scorecard (the industry-standard, explainable choice); a gradient
boosting model is available for comparison. ``assess`` combines the PD with
lender policy rules into a decision, a risk grade, a risk-based interest rate,
the maximum affordable loan and the factors behind the result.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .synthetic import generate_loan_applicants, indicative_rate, monthly_installment

NUMERIC = [
    "age",
    "log_income",
    "employment_years",
    "credit_score",
    "credit_history_years",
    "num_credit_lines",
    "credit_utilization",
    "late_payments_2y",
    "dti",
    "loan_to_income",
    "loan_term_months",
]
CATEGORICAL = ["employment_type", "home_ownership", "purpose"]
LABELS = {
    "age": "Age",
    "log_income": "Income",
    "employment_years": "Years employed",
    "credit_score": "Credit score",
    "credit_history_years": "Credit history length",
    "num_credit_lines": "Open credit lines",
    "credit_utilization": "Credit utilisation",
    "late_payments_2y": "Late payments (2 yrs)",
    "dti": "Debt-to-income ratio",
    "loan_to_income": "Loan-to-income ratio",
    "loan_term_months": "Loan term",
}

# Lender policy (knock-out rules applied before the model)
MIN_CREDIT_SCORE = 550
MAX_DTI = 0.50
MAX_AGE_AT_MATURITY = 70
MIN_ANNUAL_INCOME = 12_000
TARGET_DTI = 0.40  # used for the maximum affordable loan
APPROVE_PD, DECLINE_PD = 0.10, 0.25
GRADES = [(0.05, "A"), (0.10, "B"), (0.18, "C"), (0.25, "D"), (1.01, "E")]


def add_derived(df: pd.DataFrame) -> pd.DataFrame:
    """EMI, debt-to-income and loan-to-income from the raw application fields."""
    out = df.copy()
    rate = indicative_rate(out["credit_score"])
    out["emi"] = monthly_installment(out["loan_amount"], rate, out["loan_term_months"])
    monthly_income = out["annual_income"] / 12
    out["dti"] = (out["existing_monthly_debt"] + out["emi"]) / monthly_income
    out["loan_to_income"] = out["loan_amount"] / out["annual_income"]
    out["log_income"] = np.log(out["annual_income"].clip(lower=1))
    return out


def risk_grade(pd_value: float) -> str:
    return next(g for limit, g in GRADES if pd_value < limit)


@dataclass
class LoanAssessment:
    decision: str  # "Approved" | "Manual review" | "Declined"
    probability_of_default: float
    grade: str
    monthly_payment: float
    dti: float
    offered_rate: float | None
    max_affordable_loan: float
    reasons: list[str] = field(default_factory=list)
    factors: pd.DataFrame | None = None  # feature, contribution (positive = raises risk)


class LoanRiskModel:
    def __init__(self, model_type: str = "logistic", random_state: int = 42):
        self.model_type = model_type
        pre = ColumnTransformer(
            [
                ("num", StandardScaler(), NUMERIC),
                ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
            ]
        )
        if model_type == "logistic":
            clf = LogisticRegression(max_iter=2000, C=1.0)
        elif model_type == "gbm":
            clf = GradientBoostingClassifier(
                n_estimators=250, max_depth=3, learning_rate=0.05, subsample=0.8, random_state=random_state
            )
        else:
            raise ValueError("model_type must be 'logistic' or 'gbm'")
        self.pipeline = Pipeline([("pre", pre), ("clf", clf)])

    def fit(self, applicants: pd.DataFrame) -> LoanRiskModel:
        data = add_derived(applicants)
        self.pipeline.fit(data[NUMERIC + CATEGORICAL], data["defaulted"])
        return self

    def predict_pd(self, applicants: pd.DataFrame) -> np.ndarray:
        data = add_derived(applicants)
        return self.pipeline.predict_proba(data[NUMERIC + CATEGORICAL])[:, 1]

    def evaluate(self, applicants: pd.DataFrame) -> dict:
        y = applicants["defaulted"].to_numpy()
        p = self.predict_pd(applicants)
        fpr, tpr, _ = roc_curve(y, p)
        auc = roc_auc_score(y, p)
        return {
            "roc_auc": float(auc),
            "gini": float(2 * auc - 1),
            "ks": float(np.max(tpr - fpr)),  # Kolmogorov-Smirnov separation, a credit-risk staple
            "brier": float(brier_score_loss(y, p)),
            "accuracy_at_0.5": float(accuracy_score(y, p >= 0.5)),
            "default_rate": float(y.mean()),
            "roc_curve": pd.DataFrame({"fpr": fpr, "tpr": tpr}),
        }

    def factor_contributions(self, applicant: pd.DataFrame) -> pd.DataFrame:
        """Per-feature contribution to the log-odds of default (logistic model only)."""
        if self.model_type != "logistic":
            return pd.DataFrame(columns=["factor", "contribution"])
        data = add_derived(applicant)
        pre = self.pipeline.named_steps["pre"]
        coef = self.pipeline.named_steps["clf"].coef_[0]
        x = pre.transform(data[NUMERIC + CATEGORICAL])
        x = x.toarray()[0] if hasattr(x, "toarray") else np.asarray(x)[0]
        names = pre.get_feature_names_out()
        contrib = pd.DataFrame({"name": names, "contribution": coef * x})
        contrib = contrib[contrib["contribution"].abs() > 1e-9]

        def label(n: str) -> str:
            kind, feat = n.split("__", 1)
            if kind == "num":
                return LABELS.get(feat, feat)
            col = next(c for c in CATEGORICAL if feat.startswith(c + "_"))
            return f"{col.replace('_', ' ').capitalize()}: {feat[len(col) + 1 :].replace('_', ' ')}"

        contrib["factor"] = contrib["name"].map(label)
        contrib = contrib.reindex(contrib["contribution"].abs().sort_values(ascending=False).index)
        return contrib[["factor", "contribution"]].reset_index(drop=True)

    def assess(self, applicant: dict) -> LoanAssessment:
        app = pd.DataFrame([applicant])
        derived = add_derived(app).iloc[0]
        pd_value = float(self.predict_pd(app)[0])
        reasons: list[str] = []

        # Policy knock-outs
        if applicant["credit_score"] < MIN_CREDIT_SCORE:
            reasons.append(f"Credit score {applicant['credit_score']:.0f} is below the minimum of {MIN_CREDIT_SCORE}.")
        if derived["dti"] > MAX_DTI:
            reasons.append(f"Debt-to-income would be {derived['dti']:.0%} with this loan (maximum {MAX_DTI:.0%}).")
        if applicant["age"] + applicant["loan_term_months"] / 12 > MAX_AGE_AT_MATURITY:
            reasons.append(f"Applicant would be over {MAX_AGE_AT_MATURITY} when the loan matures.")
        if applicant["annual_income"] < MIN_ANNUAL_INCOME:
            reasons.append(f"Annual income is below the minimum of {MIN_ANNUAL_INCOME:,}.")

        if reasons:
            decision = "Declined"
        elif pd_value < APPROVE_PD:
            decision = "Approved"
            reasons.append(
                f"Estimated default risk {pd_value:.1%} is within the auto-approval limit ({APPROVE_PD:.0%})."
            )
        elif pd_value < DECLINE_PD:
            decision = "Manual review"
            reasons.append(
                f"Estimated default risk {pd_value:.1%} needs an underwriter's review "
                f"({APPROVE_PD:.0%}-{DECLINE_PD:.0%} band)."
            )
        else:
            decision = "Declined"
            reasons.append(f"Estimated default risk {pd_value:.1%} exceeds the {DECLINE_PD:.0%} limit.")

        base = float(indicative_rate(applicant["credit_score"]))
        offered_rate = None if decision == "Declined" else round(base + 20 * pd_value, 2)  # risk-based pricing

        factors = self.factor_contributions(app)
        if decision != "Approved" and len(factors):
            worst = factors[factors["contribution"] > 0].head(3)["factor"].tolist()
            if worst:
                reasons.append("Biggest risk drivers: " + ", ".join(worst) + ".")

        return LoanAssessment(
            decision=decision,
            probability_of_default=pd_value,
            grade=risk_grade(pd_value),
            monthly_payment=float(derived["emi"]),
            dti=float(derived["dti"]),
            offered_rate=offered_rate,
            max_affordable_loan=self.max_affordable_loan(applicant),
            reasons=reasons,
            factors=factors,
        )

    def max_affordable_loan(self, applicant: dict) -> float:
        """Largest amount that keeps DTI <= 40% and the PD below the review limit."""
        rate = float(indicative_rate(applicant["credit_score"])) / 1200
        n = applicant["loan_term_months"]
        spare = TARGET_DTI * applicant["annual_income"] / 12 - applicant["existing_monthly_debt"]
        if spare <= 0:
            return 0.0
        hi = spare * ((1 - (1 + rate) ** -n) / rate if rate > 0 else n)

        def acceptable(amount: float) -> bool:
            return self.predict_pd(pd.DataFrame([{**applicant, "loan_amount": amount}]))[0] < DECLINE_PD

        if acceptable(hi):
            return float(np.floor(hi / 100) * 100)
        lo = 0.0
        if not acceptable(lo + 100):
            return 0.0
        for _ in range(30):  # PD rises with loan size, so bisect
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if acceptable(mid) else (lo, mid)
        return float(np.floor(lo / 100) * 100)


def train_default_models(n: int = 6000, seed: int = 42) -> tuple[dict[str, LoanRiskModel], dict[str, dict]]:
    """Train both model types on synthetic applicants; return models and hold-out metrics."""
    data = generate_loan_applicants(n=n, seed=seed)
    train, test = train_test_split(data, test_size=0.25, random_state=seed, stratify=data["defaulted"])
    models, metrics = {}, {}
    for kind in ("logistic", "gbm"):
        model = LoanRiskModel(kind).fit(train)
        metrics[kind] = model.evaluate(test)
        models[kind] = model
    return models, metrics

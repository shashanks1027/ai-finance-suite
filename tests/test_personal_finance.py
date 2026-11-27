import numpy as np
import pandas as pd
import pytest

from finance_ai.personal_finance import (
    SpendingAnalyzer,
    TransactionCategorizer,
    normalize_description,
    prepare_transactions,
)
from finance_ai.synthetic import generate_personal_transactions


@pytest.fixture(scope="module")
def categorizer():
    return TransactionCategorizer.pretrained()


@pytest.fixture(scope="module")
def transactions():
    return generate_personal_transactions(months=6, seed=1, end_month="2026-10")


def test_normalize_strips_bank_noise():
    assert normalize_description("POS STARBUCKS #1234 TXN998877") == "starbucks"
    assert normalize_description("UPI/Swiggy food order") == "swiggy food order"


def test_categorizer_accuracy(categorizer, transactions):
    assert categorizer.holdout_accuracy > 0.95
    pred = categorizer.predict(transactions["description"])
    assert np.mean(np.array(pred) == transactions["category"].to_numpy()) > 0.95


@pytest.mark.parametrize(
    "text,expected",
    [
        ("Pizza Hut delivery", "Dining"),
        ("SHELL OIL 5543", "Transport"),
        ("Payroll ACME Corp", "Income"),
        ("City hospital pharmacy", "Health"),
    ],
)
def test_categorizer_generalises_to_unseen_merchants(categorizer, text, expected):
    assert categorizer.predict([text])[0] == expected


def test_prepare_transactions_infers_type_from_sign(categorizer, transactions):
    signed = transactions.assign(amount=np.where(transactions["type"] == "income", 1, -1) * transactions["amount"])
    prepared = prepare_transactions(signed[["date", "description", "amount"]], categorizer)
    assert (prepared["type"].to_numpy() == transactions["type"].to_numpy()).all()
    assert (prepared["amount"] >= 0).all()
    assert prepared["auto_categorized"].all()


def test_prepare_transactions_rejects_missing_columns():
    with pytest.raises(ValueError, match="description"):
        prepare_transactions(pd.DataFrame({"date": ["2026-01-01"], "amount": [1.0]}))


def test_prepare_transactions_keeps_given_categories(categorizer):
    df = pd.DataFrame(
        {
            "date": ["2026-01-01", "2026-01-02"],
            "description": ["anything", "Uber trip"],
            "amount": [-10.0, -5.0],
            "category": ["Groceries", None],
        }
    )
    out = prepare_transactions(df, categorizer)
    assert out.loc[0, "category"] == "Groceries" and not out.loc[0, "auto_categorized"]
    assert out.loc[1, "category"] == "Transport" and out.loc[1, "auto_categorized"]


def test_monthly_summary_balances(transactions):
    summary = SpendingAnalyzer(transactions).monthly_summary()
    assert len(summary) == 6
    assert np.allclose(summary["net_savings"], summary["income"] - summary["expenses"])
    assert summary["expenses"].sum() == pytest.approx(
        transactions.loc[transactions["type"] == "expense", "amount"].sum()
    )


def test_detects_injected_spike_and_subscriptions(transactions):
    analyzer = SpendingAnalyzer(transactions)
    unusual = analyzer.unusual_transactions()
    assert unusual["description"].str.contains("Best Buy", case=False).any()
    merchants = set(analyzer.recurring_payments()["merchant"])
    assert {"netflix subscription", "monthly apartment rent"} <= merchants


def test_budget_split_and_health_score(transactions):
    analyzer = SpendingAnalyzer(transactions)
    split = analyzer.budget_rule_split()
    assert split["actual_share"].sum() == pytest.approx(1.0)
    health = analyzer.health_score()
    assert 0 <= health["score"] <= 100


def test_forecast_is_non_negative(transactions):
    fc = SpendingAnalyzer(transactions).forecast_next_month()
    assert (fc["forecast"] >= 0).all()
    assert fc.loc[fc["category"] == "Rent", "forecast"].iloc[0] == pytest.approx(1500, rel=0.01)


def test_recommendations_flag_low_savings():
    low_saver = generate_personal_transactions(months=6, monthly_income=4300, seed=3, end_month="2026-10")
    low_saver = low_saver[~((low_saver["category"] == "Income") & (low_saver["amount"] < 4300))]  # salary only
    low_saver.loc[low_saver["category"] == "Income", "amount"] = 4300
    recs = SpendingAnalyzer(low_saver).recommendations()
    assert recs[0].priority == "high"
    assert any("savings rate" in r.title.lower() or "overspending" in r.title.lower() for r in recs)

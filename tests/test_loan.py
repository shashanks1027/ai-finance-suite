import pytest

from finance_ai.loan import LoanRiskModel, add_derived, risk_grade, train_default_models
from finance_ai.synthetic import generate_loan_applicants, monthly_installment

GOOD = dict(
    age=34,
    annual_income=85000.0,
    employment_type="salaried",
    employment_years=8,
    credit_score=760,
    credit_history_years=10,
    num_credit_lines=5,
    credit_utilization=0.15,
    late_payments_2y=0,
    existing_monthly_debt=400.0,
    loan_amount=25000.0,
    loan_term_months=48,
    home_ownership="mortgage",
    purpose="car",
)


@pytest.fixture(scope="module")
def trained():
    return train_default_models(n=3000)


def test_emi_formula():
    # 100,000 at 12% for 12 months -> 8,884.88 (standard amortisation table)
    assert monthly_installment(100_000, 12, 12) == pytest.approx(8884.88, abs=0.01)
    assert monthly_installment(1200, 0, 12) == pytest.approx(100)


def test_derived_features():
    d = add_derived(generate_loan_applicants(n=50))
    assert (d["dti"] > 0).all() and (d["loan_to_income"] > 0).all()


def test_models_discriminate(trained):
    _, metrics = trained
    for name in ("logistic", "gbm"):
        assert metrics[name]["roc_auc"] > 0.75
        assert 0 < metrics[name]["ks"] < 1


def test_good_applicant_is_approved(trained):
    models, _ = trained
    result = models["logistic"].assess(GOOD)
    assert result.decision == "Approved"
    assert result.grade in {"A", "B"}
    assert result.offered_rate is not None
    assert result.max_affordable_loan >= GOOD["loan_amount"]


def test_policy_knockouts(trained):
    models, _ = trained
    low_score = models["logistic"].assess({**GOOD, "credit_score": 520})
    assert low_score.decision == "Declined"
    assert any("Credit score" in r for r in low_score.reasons)
    too_much_debt = models["logistic"].assess({**GOOD, "existing_monthly_debt": 3500.0})
    assert too_much_debt.decision == "Declined" and any("Debt-to-income" in r for r in too_much_debt.reasons)
    too_old = models["logistic"].assess({**GOOD, "age": 68})
    assert too_old.decision == "Declined"


def test_risk_increases_with_worse_profile(trained):
    models, _ = trained
    worse = {**GOOD, "credit_score": 610, "late_payments_2y": 3, "credit_utilization": 0.8}
    m = models["logistic"]
    assert m.assess(worse).probability_of_default > m.assess(GOOD).probability_of_default


def test_factor_contributions_explain_risk(trained):
    models, _ = trained
    factors = models["logistic"].assess({**GOOD, "late_payments_2y": 4}).factors
    late = factors.loc[factors["factor"] == "Late payments (2 yrs)", "contribution"].iloc[0]
    assert late > 0


def test_grades():
    assert [risk_grade(p) for p in (0.01, 0.07, 0.15, 0.2, 0.5)] == ["A", "B", "C", "D", "E"]


def test_invalid_model_type():
    with pytest.raises(ValueError):
        LoanRiskModel("svm")

import pytest

from finance_ai import chatbot
from finance_ai.chatbot import FinanceChatbot, KnowledgeRetriever, emi, offline_answer, sip_future_value, try_calculator


def test_emi_and_sip_math():
    assert emi(500_000, 9, 60) == pytest.approx(10379.18, abs=0.01)
    assert sip_future_value(5000, 12, 120) == pytest.approx(1_161_695, rel=1e-4)


@pytest.mark.parametrize(
    "question,expected",
    [
        ("EMI for 5 lakh at 9% for 5 years", "10,379"),
        ("monthly payment on a 300k mortgage at 6.5% for 30 years", "1,896"),
        ("If I invest 5000 per month at 12% for 10 years", "1,161,695"),
        ("invest 100000 at 8% for 10 years", "215,892"),
        ("How long to save 100000 if I save 5000 per month?", "20 months"),
        ("budget for 60000 income", "30,000"),
    ],
)
def test_calculators(question, expected):
    answer = try_calculator(question)
    assert answer is not None and expected in answer


def test_calculator_asks_for_missing_inputs():
    assert "tenure" in try_calculator("what is the EMI for 20 lakh")


def test_non_calculation_returns_none():
    assert try_calculator("what is an index fund?") is None


@pytest.mark.parametrize(
    "question,topic",
    [
        ("how do I improve my credit score", "Credit score"),
        ("how much should I keep in an emergency fund", "Emergency fund"),
        ("avalanche or snowball for paying off my debt", "Debt repayment strategies"),
        ("what is an ETF", "Index funds and ETFs"),
    ],
)
def test_retrieval(question, topic):
    hits = KnowledgeRetriever().search(question)
    assert hits and hits[0][0].topic == topic


def test_out_of_scope_question():
    assert "not sure" in offline_answer("what's the weather in Paris?")


def test_falls_back_to_offline_when_claude_fails(monkeypatch):
    def broken(self, history):
        raise ConnectionError("no network")
        yield  # pragma: no cover

    monkeypatch.setattr(FinanceChatbot, "_claude_stream", broken)
    bot = FinanceChatbot(use_claude=True)
    reply = "".join(bot.reply([{"role": "user", "content": "EMI for 1 lakh at 10% for 1 year"}]))
    assert "unavailable" in reply and "8,792" in reply
    assert bot.last_engine == "offline"


def test_user_context_goes_into_system_prompt():
    bot = FinanceChatbot(use_claude=False, user_context="Average savings rate: 12%")
    assert "<user_finances>" in bot._system_prompt() and "12%" in bot._system_prompt()
    assert "<user_finances>" not in FinanceChatbot(use_claude=False)._system_prompt()


def test_claude_available_without_credentials(monkeypatch, tmp_path):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    assert chatbot.claude_available() is False
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    assert chatbot.claude_available() is True

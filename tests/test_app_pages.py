"""Smoke tests: every Streamlit page runs end to end without raising."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
PAGES = ["Home.py", *sorted(str(p.relative_to(ROOT)) for p in (ROOT / "pages").glob("*.py"))]


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    monkeypatch.setenv("FINANCE_SUITE_OFFLINE", "1")
    monkeypatch.chdir(ROOT)


@pytest.mark.parametrize("page", PAGES)
def test_page_runs(page):
    at = AppTest.from_file(str(ROOT / page), default_timeout=180)
    at.run()
    assert not at.exception, at.exception


def test_chatbot_answers_offline():
    at = AppTest.from_file(str(ROOT / "pages/5_Finance_Chatbot.py"), default_timeout=60)
    at.run()
    at.chat_input[0].set_value("EMI for 5 lakh at 9% for 5 years").run()
    assert not at.exception
    assert any("10,379" in m.markdown[0].value for m in at.chat_message if m.markdown)

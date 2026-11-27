"""Project 5 - AI-Powered Financial Chatbot.

Two engines behind one interface:

* **Claude** (when Anthropic credentials are configured): a streamed,
  multi-turn conversation with a financial-education system prompt, optionally
  grounded in the user's own spending summary from the Personal Finance module.
* **Offline NLP** (always available): intent detection for financial
  calculators (EMI, SIP / compound growth, savings goals, 50/30/20 budgets) and
  TF-IDF semantic retrieval over a curated knowledge base.

If a Claude request fails (no key, network, rate limit), the bot answers with
the offline engine instead of erroring.
"""

from __future__ import annotations

import math
import os
import re
from collections.abc import Iterator
from dataclasses import dataclass

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

CLAUDE_MODEL = os.environ.get("FINANCE_CHATBOT_MODEL", "claude-opus-5-5")
CLAUDE_EFFORT = os.environ.get("FINANCE_CHATBOT_EFFORT", "medium")

SYSTEM_PROMPT = """You are FinBot, a friendly financial-education assistant inside the AI Finance Suite app.

Help users understand budgeting, saving, debt and loans, credit scores, investing basics, insurance,
retirement and financial planning.

How to answer:
- Be clear and practical. Lead with the direct answer, then the reasoning. Keep most replies under
  250 words unless the user asks for depth.
- When a calculation helps (loan EMI, compound growth, savings timelines), show the formula and the
  worked numbers.
- Tax rules, account types and regulations differ by country. If it matters and the user has not said
  where they live, give the general principle and ask, or cover the main cases briefly.
- You provide education, not personalised investment, tax or legal advice. For a specific product
  choice or a large decision, say what to weigh and suggest a qualified, fee-only adviser - in one
  sentence, not a lecture.
- Never recommend specific stocks or claim to predict prices.
- Use Markdown (short lists, bold key numbers) because replies are rendered in a chat UI."""


def claude_available() -> bool:
    """True when the Anthropic SDK is installed and some credential source is configured."""
    try:
        import anthropic  # noqa: F401
    except ImportError:
        return False
    if os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"):
        return True
    # `ant auth login` profiles live here; the SDK picks them up automatically.
    return os.path.isdir(os.path.expanduser("~/.config/anthropic"))


# ---------------------------------------------------------------------------
# Offline engine: calculators
# ---------------------------------------------------------------------------

_MULTIPLIERS = {
    "k": 1e3,
    "thousand": 1e3,
    "lakh": 1e5,
    "lakhs": 1e5,
    "lac": 1e5,
    "crore": 1e7,
    "crores": 1e7,
    "cr": 1e7,
    "m": 1e6,
    "mn": 1e6,
    "million": 1e6,
    "b": 1e9,
    "billion": 1e9,
}
_NUMBER = r"(\d[\d,]*(?:\.\d+)?)\s*(k|thousand|lakhs?|lac|crores?|cr|mn|m|million|b|billion)?\b"


def _amounts(text: str) -> list[float]:
    """Money amounts in the text (ignores percentages and durations)."""
    values = []
    for m in re.finditer(_NUMBER + r"(?!\s*(?:%|percent|years?|yrs?|months?|mos?)\b)", text):
        if text[m.end() : m.end() + 1] == "%":
            continue
        value = float(m.group(1).replace(",", ""))
        if m.group(2):
            value *= _MULTIPLIERS[m.group(2).lower()]
        values.append(value)
    return values


def _rate(text: str) -> float | None:
    m = re.search(r"(\d+(?:\.\d+)?)\s*(?:%|percent)", text)
    return float(m.group(1)) if m else None


def _months(text: str) -> int | None:
    m = re.search(r"(\d+(?:\.\d+)?)\s*(years?|yrs?)\b", text)
    if m:
        return round(float(m.group(1)) * 12)
    m = re.search(r"(\d+)\s*(months?|mos?)\b", text)
    return int(m.group(1)) if m else None


def _money(x: float) -> str:
    return f"{x:,.0f}"


def emi(principal: float, annual_rate: float, months: int) -> float:
    r = annual_rate / 1200
    return principal / months if r == 0 else principal * r * (1 + r) ** months / ((1 + r) ** months - 1)


def sip_future_value(monthly: float, annual_rate: float, months: int) -> float:
    r = annual_rate / 1200
    return monthly * months if r == 0 else monthly * ((1 + r) ** months - 1) / r * (1 + r)


def try_calculator(question: str) -> str | None:
    """Answer calculation-style questions directly; ``None`` when no calculator applies."""
    q = question.lower()
    rate, months, amounts = _rate(q), _months(q), _amounts(q)
    monthly_words = re.search(r"(per month|a month|every month|monthly|/month|/mo\b|\bsip\b)", q)

    if re.search(r"\b(emi|installment|instalment|monthly payment|loan payment|mortgage payment)\b", q) and amounts:
        if rate is None or months is None:
            return (
                "To calculate an EMI I need the **loan amount**, **annual interest rate** and **tenure** - "
                'e.g. *"EMI for 5 lakh at 9% for 5 years"*.'
            )
        p = max(amounts)
        e = emi(p, rate, months)
        total = e * months
        return (
            f"**Monthly EMI: {_money(e)}**\n\n"
            f"- Loan: {_money(p)} at {rate:g}% a year for {months} months\n"
            f"- Total paid: {_money(total)} (interest: **{_money(total - p)}**)\n\n"
            f"Formula: EMI = P x r x (1+r)^n / ((1+r)^n - 1), with r = {rate:g}%/12 per month and n = {months}.\n\n"
            f"Tip: paying a little extra principal early cuts total interest the most."
        )

    if re.search(r"\b(how long|how many (months|years)|when will i)\b", q) and monthly_words and len(amounts) >= 2:
        goal, monthly = max(amounts), min(amounts)
        r = (rate or 0) / 1200
        n = goal / monthly if r == 0 else math.log(goal * r / monthly + 1) / math.log(1 + r)
        n = math.ceil(n)
        growth = f" earning {rate:g}% a year" if rate else ""
        return (
            f"Saving **{_money(monthly)} a month**{growth}, you reach **{_money(goal)}** in about "
            f"**{n} months ({n / 12:.1f} years)**."
            + (
                ""
                if rate
                else "\n\nIf the savings earn interest (say 6-7% in a diversified fund), it gets "
                "there sooner - ask me again with a rate."
            )
        )

    if re.search(r"\b(invest|sip|save|saving|deposit|put)\b", q) and rate is not None and months and amounts:
        if monthly_words:
            monthly = amounts[0]
            fv = sip_future_value(monthly, rate, months)
            invested = monthly * months
            return (
                f"Investing **{_money(monthly)} a month** at {rate:g}% a year for {months // 12} years "
                f"grows to about **{_money(fv)}**.\n\n"
                f"- You put in: {_money(invested)}\n- Growth from compounding: **{_money(fv - invested)}**\n\n"
                f"Formula (monthly contributions): FV = P x ((1+r)^n - 1) / r x (1+r). Returns on market-linked "
                f"investments are not guaranteed; {rate:g}% is an assumption, not a promise."
            )
        lump = max(amounts)
        fv = lump * (1 + rate / 100) ** (months / 12)
        return (
            f"A one-time **{_money(lump)}** at {rate:g}% a year for {months / 12:g} years grows to about "
            f"**{_money(fv)}** (gain: {_money(fv - lump)}).\n\n"
            f"Formula: FV = P x (1 + r)^t. **Rule of 72:** money doubles in about {72 / rate:.1f} years at {rate:g}%."
        )

    if re.search(r"\b(budget|50/30/20|50-30-20)\b", q) and amounts:
        income = max(amounts)
        return (
            f"A **50/30/20 budget** for a monthly take-home income of {_money(income)}:\n\n"
            f"| Bucket | Share | Amount |\n|---|---|---|\n"
            f"| Needs (rent, groceries, bills, EMIs) | 50% | **{_money(income * 0.5)}** |\n"
            f"| Wants (dining, shopping, travel) | 30% | **{_money(income * 0.3)}** |\n"
            f"| Savings & debt payoff | 20% | **{_money(income * 0.2)}** |\n\n"
            f"Automate the 20% on payday so you save first and spend what is left."
        )
    return None


# ---------------------------------------------------------------------------
# Offline engine: knowledge base retrieval
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class KnowledgeEntry:
    topic: str
    questions: str  # example phrasings and keywords used for retrieval
    answer: str


KNOWLEDGE_BASE: list[KnowledgeEntry] = [
    KnowledgeEntry(
        "Budgeting basics",
        "how to make a budget create budget start budgeting track expenses spending plan monthly budget",
        '**Build a budget in 4 steps:**\n1. **Know your take-home income** (after tax).\n2. **Track 1-2 months of spending** - the Personal Finance page can categorise a bank statement for you.\n3. **Choose a framework:** 50/30/20 (needs/wants/savings) is a good default; zero-based budgeting gives every unit of money a job.\n4. **Automate:** move savings out on payday, then review weekly for 10 minutes.\n\nAsk me *"budget for 60000 income"* for a 50/30/20 split.',
    ),
    KnowledgeEntry(
        "50/30/20 rule",
        "50 30 20 rule needs wants savings split percentage of income",
        "The **50/30/20 rule** splits take-home pay into **50% needs** (rent, groceries, utilities, minimum loan payments), **30% wants** (dining out, shopping, travel, subscriptions) and **20% savings and extra debt repayment**. In high-cost cities needs often exceed 50% - then trim wants first and protect the 20% if you can.",
    ),
    KnowledgeEntry(
        "Emergency fund",
        "emergency fund rainy day savings how much cash should i keep safety net job loss",
        "Keep an **emergency fund of 3-6 months of essential expenses** (6+ if your income is irregular or you support dependants). Hold it somewhere **safe and liquid** - a high-yield savings account or sweep/liquid fund - not in stocks. Build it before investing aggressively; it stops a surprise bill turning into high-interest debt.",
    ),
    KnowledgeEntry(
        "Saving money",
        "how to save more money tips to save cut expenses reduce spending saving tips",
        "**High-impact ways to save:**\n- **Pay yourself first** - automate a transfer on payday.\n- **Attack the big three:** housing, transport and food usually beat cutting small treats.\n- **Audit subscriptions** every quarter.\n- Use a **24-hour rule** for non-essential purchases.\n- **Save raises:** bank at least half of every pay rise.\n- Negotiate insurance, internet and phone bills yearly.",
    ),
    KnowledgeEntry(
        "Debt repayment strategies",
        "pay off debt faster avalanche snowball method credit card debt multiple loans which debt first",
        "Two proven strategies:\n- **Avalanche:** pay minimums on everything, put extra money on the **highest interest rate** first. Mathematically cheapest.\n- **Snowball:** clear the **smallest balance** first for quick wins. Better if motivation is the problem.\n\nEither way: stop adding new debt, and consider a lower-rate consolidation loan or balance transfer only if you will not run the cards back up.",
    ),
    KnowledgeEntry(
        "Credit score",
        "credit score improve credit score cibil fico what affects credit rating",
        "**What drives a credit score** (FICO-style weights, similar for CIBIL):\n- **Payment history (~35%)** - pay every bill on time; set up autopay for minimums.\n- **Credit utilisation (~30%)** - keep card balances under **30%** of limits (under 10% is ideal).\n- **Length of history (~15%)** - keep old cards open.\n- **Credit mix (~10%)** and **new applications (~10%)** - avoid many applications in a short time.\n\nCheck your report yearly and dispute errors.",
    ),
    KnowledgeEntry(
        "Loan eligibility",
        "loan eligibility how much loan can i get qualify for a loan bank approval criteria debt to income",
        "Lenders mainly look at:\n- **Credit score and repayment history**\n- **Debt-to-income (DTI)** - total monthly debt payments / gross monthly income. Many lenders want **under 36-40%**, including the new loan.\n- **Income stability** - years employed, salaried vs self-employed\n- **Loan-to-value** for secured loans\n\nThe Loan Risk page estimates eligibility, risk grade and maximum affordable amount from these factors.",
    ),
    KnowledgeEntry(
        "Loan EMI and interest",
        "what is emi loan interest how emi is calculated reduce emi prepayment tenure",
        'An **EMI** (equated monthly instalment) repays a loan in equal monthly amounts: early EMIs are mostly interest, later ones mostly principal. **Longer tenure means a lower EMI but much more total interest.** Prepaying principal early saves the most. Ask me *"EMI for 10 lakh at 8.5% for 20 years"* to calculate one.',
    ),
    KnowledgeEntry(
        "Good vs bad debt",
        "good debt bad debt should i take a loan personal loan vs credit card",
        "**Productive debt** finances something that grows in value or earning power at a reasonable rate - a sensible home loan, education with a clear payoff. **Costly debt** funds consumption at high rates - credit card balances (often 30-40%+ a year), payday loans, buy-now-pay-later used for wants. Rule of thumb: avoid borrowing for anything that loses value faster than you repay it.",
    ),
    KnowledgeEntry(
        "Credit cards",
        "credit card tips minimum payment interest free period rewards",
        "Use credit cards as a **payment tool, not a loan**: pay the **full statement balance** every month to stay in the interest-free period. Paying only the minimum can take years and cost more than the original purchase. Keep utilisation under 30% and never withdraw cash on a card.",
    ),
    KnowledgeEntry(
        "Investing basics",
        "how to start investing beginner invest money where to invest stock market for beginners",
        "**Starting to invest:**\n1. Clear high-interest debt and build an emergency fund first.\n2. Define the goal and horizon - money needed within ~3 years should not be in stocks.\n3. Start with **low-cost, diversified index funds or ETFs**.\n4. **Invest monthly** (SIP / dollar-cost averaging) instead of timing the market.\n5. Keep costs low - expense ratios compound against you too.\n6. Rebalance yearly and ignore daily noise.",
    ),
    KnowledgeEntry(
        "Index funds and ETFs",
        "index fund etf passive investing mutual fund vs index fund expense ratio",
        "An **index fund/ETF** holds every stock in a market index (e.g. S&P 500, Nifty 50), giving instant diversification at very low cost. Over long periods most actively managed funds fail to beat their index after fees, which is why low-cost index funds are a popular core holding. Compare **expense ratio**, **tracking error** and fund size.",
    ),
    KnowledgeEntry(
        "SIP and dollar-cost averaging",
        "sip systematic investment plan dollar cost averaging invest monthly",
        'A **SIP / dollar-cost averaging** invests a fixed amount at regular intervals. You buy more units when prices are low and fewer when high, it builds the habit, and it removes the temptation to time the market. Ask me *"if I invest 5000 per month at 12% for 15 years"* to see the compounding.',
    ),
    KnowledgeEntry(
        "Compound interest",
        "compound interest power of compounding rule of 72 how money grows",
        "**Compounding** means you earn returns on past returns: FV = P x (1 + r)^t. The **Rule of 72** estimates doubling time: 72 / rate - about 10 years at 7%. Time matters more than the amount: starting 10 years earlier can roughly double the final corpus at typical equity returns.",
    ),
    KnowledgeEntry(
        "Diversification and risk",
        "diversification risk tolerance asset allocation stocks vs bonds portfolio",
        "**Asset allocation** - the mix of stocks, bonds and cash - drives most of a portfolio's risk and return. Stocks: higher long-term growth, big swings. Bonds: steadier, lower returns. A common starting point is roughly *(100 to 110 minus your age)%* in stocks, adjusted for your goals and how you handle drops. Diversify across sectors and countries, and rebalance yearly.",
    ),
    KnowledgeEntry(
        "Stocks vs fixed deposits",
        "should i invest in stocks or fd fixed deposit savings account bonds safe investment",
        "**Fixed deposits / bonds** offer predictable returns but often barely beat inflation after tax. **Stocks** have historically returned more over 7+ years, with drops of 30-50% along the way. Match the tool to the timeline: short-term money in deposits, long-term goals (retirement, 10+ years) mostly in diversified equity.",
    ),
    KnowledgeEntry(
        "Retirement planning",
        "retirement planning how much to retire 401k ira pension nps ppf epf retirement corpus",
        "**Retirement basics:** estimate annual expenses in retirement; a common rule targets a corpus of **25-30x that amount** (a ~3.5-4% withdrawal rate). Use tax-advantaged accounts first (e.g. 401(k)/IRA in the US; EPF/PPF/NPS in India) and grab any employer match - it is free money. Start early: compounding over decades does most of the work.",
    ),
    KnowledgeEntry(
        "Inflation",
        "inflation purchasing power real return why money loses value",
        "**Inflation** erodes purchasing power: at 6% inflation, prices double in about 12 years. What matters is the **real return** (return minus inflation). Cash under the mattress loses value; long-term money needs assets that historically beat inflation, such as equities.",
    ),
    KnowledgeEntry(
        "Insurance",
        "insurance term life insurance health insurance how much cover",
        "Insurance protects your plan from shocks:\n- **Term life insurance** if anyone depends on your income - commonly **10-15x annual income** in cover. Avoid mixing insurance with investment (endowment/ULIP-style plans are usually costly).\n- **Health insurance** for yourself and family, even if your employer covers you.\n- Consider disability, home and motor cover as relevant.",
    ),
    KnowledgeEntry(
        "Taxes",
        "income tax save tax deductions tax planning",
        "Tax rules depend on your country, so the specifics vary - but the principles carry: **use tax-advantaged retirement and savings accounts**, claim the deductions and credits you are eligible for, hold long-term investments long enough for lower capital-gains rates where they exist, and keep records. Tell me your country for more specific pointers, and check large decisions with a tax professional.",
    ),
    KnowledgeEntry(
        "Financial goals",
        "financial planning set financial goals short term long term goals plan my finances",
        "Make goals **SMART**: specific, measurable, achievable, relevant, time-bound. Split them by horizon - **short (under 3 yrs):** emergency fund, a trip -> deposits/savings; **medium (3-7 yrs):** a car, a down payment -> balanced/hybrid funds; **long (7+ yrs):** retirement, a child's education -> mostly diversified equity. Work out the monthly amount each goal needs and automate it.",
    ),
    KnowledgeEntry(
        "Buying a house",
        "buy a house rent vs buy home loan down payment mortgage",
        "**Rent vs buy:** buying makes sense if you will stay 5-7+ years, can make a **20% down payment**, and the total monthly cost (EMI, maintenance, taxes, insurance) stays within about **30-35% of income**. Count closing costs and the investment return lost on the down payment. Renting is not wasted money - it buys flexibility.",
    ),
    KnowledgeEntry(
        "Fraud protection",
        "fraud scam protect my account phishing card fraud identity theft",
        '**Protect yourself from financial fraud:** never share OTPs, PINs or passwords - banks never ask for them. Turn on transaction alerts and 2FA, check statements weekly, use virtual cards for online shopping, and be suspicious of urgency ("your account will be blocked"). Report unauthorised transactions to your bank immediately - fast reporting limits liability.',
    ),
    KnowledgeEntry(
        "About this app",
        "what can you do help features what is this app who are you",
        'I am **FinBot**, the chatbot module of the AI Finance Suite. I can explain budgeting, saving, debt, loans, credit scores, investing and planning, and run calculators: **EMI**, **SIP / compound growth**, **savings goals** and **50/30/20 budgets**. Try *"EMI for 20 lakh at 8.5% for 15 years"* or *"How do I improve my credit score?"*',
    ),
]


class KnowledgeRetriever:
    """TF-IDF semantic search over the knowledge base."""

    def __init__(self, entries: list[KnowledgeEntry] = KNOWLEDGE_BASE, min_score: float = 0.12):
        self.entries = entries
        self.min_score = min_score
        corpus = [f"{e.topic} {e.topic} {e.questions}" for e in entries]
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english")
        self.matrix = self.vectorizer.fit_transform(corpus)

    def search(self, query: str, k: int = 3) -> list[tuple[KnowledgeEntry, float]]:
        scores = cosine_similarity(self.vectorizer.transform([query]), self.matrix)[0]
        best = scores.argsort()[::-1][:k]
        return [(self.entries[i], float(scores[i])) for i in best if scores[i] >= self.min_score]


_retriever: KnowledgeRetriever | None = None


def offline_answer(question: str) -> str:
    global _retriever
    calc = try_calculator(question)
    if calc:
        return calc
    _retriever = _retriever or KnowledgeRetriever()
    hits = _retriever.search(question)
    if not hits:
        return (
            "I'm not sure about that one. I can help with **budgeting, saving, debt, loans, credit scores, "
            "investing, insurance and retirement**, and calculate **EMIs, SIP growth, savings goals and "
            "budgets**. Try rephrasing, or enable Claude mode for open-ended questions."
        )
    answer = hits[0][0].answer
    related = [e.topic for e, _ in hits[1:]]
    if related:
        answer += "\n\n*Related topics: " + ", ".join(related) + "*"
    return answer


# ---------------------------------------------------------------------------
# Chatbot facade
# ---------------------------------------------------------------------------


class FinanceChatbot:
    """Streams replies from Claude when possible, otherwise from the offline engine."""

    def __init__(self, use_claude: bool | None = None, user_context: str | None = None):
        self.use_claude = claude_available() if use_claude is None else use_claude
        self.user_context = user_context
        self.last_engine = "offline"
        self._client = None

    def _system_prompt(self) -> str:
        if not self.user_context:
            return SYSTEM_PROMPT
        return (
            SYSTEM_PROMPT + "\n\nThe user shared this snapshot of their own finances from the app's Personal "
            "Finance analysis. Use it when relevant to personalise answers:\n<user_finances>\n"
            + self.user_context
            + "\n</user_finances>"
        )

    def reply(self, history: list[dict]) -> Iterator[str]:
        """Yield the assistant's reply to ``history`` ([{role, content}, ...], last turn from the user)."""
        question = history[-1]["content"]
        if self.use_claude:
            try:
                yield from self._claude_stream(history)
                self.last_engine = "claude"
                return
            except Exception as exc:  # fall back rather than break the chat
                self.last_engine = "offline"
                yield f"_Claude is unavailable right now ({type(exc).__name__}); answering offline._\n\n"
        self.last_engine = "offline"
        yield offline_answer(question)

    def _claude_stream(self, history: list[dict]) -> Iterator[str]:
        import anthropic

        if self._client is None:
            self._client = anthropic.Anthropic()
        messages = [{"role": m["role"], "content": m["content"]} for m in history if m["role"] in ("user", "assistant")]
        with self._client.beta.messages.stream(
            model=CLAUDE_MODEL,
            max_tokens=16000,
            system=self._system_prompt(),
            messages=messages,
            output_config={"effort": CLAUDE_EFFORT},
            cache_control={"type": "ephemeral"},  # cache the growing conversation prefix across turns
            # If the model declines for policy reasons, let the API retry on its default fallback model.
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        ) as stream:
            yield from stream.text_stream
            final = stream.get_final_message()
        if final.stop_reason == "refusal":
            yield "\n\n_I can't help with that request. Try asking about a different financial topic._"
        elif final.stop_reason == "max_tokens":
            yield "\n\n_(Reply truncated - ask me to continue.)_"

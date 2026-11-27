import streamlit as st

from finance_ai.chatbot import CLAUDE_MODEL, FinanceChatbot, claude_available
from finance_ai.ui import disclaimer, page_setup

page_setup("Financial Chatbot", "🤖", "Ask about budgeting, savings, loans, investments and financial planning.")

EXAMPLES = [
    "How do I build an emergency fund?",
    "EMI for 5 lakh at 9% for 5 years",
    "If I invest 500 per month at 10% for 20 years",
    "Avalanche vs snowball - which debt should I pay first?",
    "How can I improve my credit score?",
    "Make a budget for 4000 monthly income",
]

has_claude = claude_available()
with st.sidebar:
    st.header("Assistant")
    use_claude = st.toggle(
        "Use Claude",
        value=has_claude,
        disabled=not has_claude,
        help=None if has_claude else "Set ANTHROPIC_API_KEY and restart the app to enable.",
    )
    if use_claude:
        st.success(f"Engine: **Claude** ({CLAUDE_MODEL})", icon="✨")
    else:
        st.info(
            "Engine: **offline NLP** - calculators + knowledge-base search. "
            + ("" if has_claude else "Add an `ANTHROPIC_API_KEY` to unlock open-ended answers."),
            icon="🔌",
        )
    context = st.session_state.get("finance_context")
    share = st.checkbox(
        "Share my spending summary",
        value=False,
        disabled=not (context and use_claude),
        help="Visit Personal Finance first; the summary is sent to Claude to personalise answers."
        if not context
        else "Adds your Personal Finance summary to the conversation.",
    )
    if share and context:
        with st.expander("What will be shared"):
            st.text(context)
    if st.button("Clear conversation"):
        st.session_state["chat"] = []
        st.rerun()

st.session_state.setdefault("chat", [])
bot = FinanceChatbot(use_claude=use_claude, user_context=context if share else None)

if not st.session_state["chat"]:
    st.markdown("**Try asking:**")
    cols = st.columns(3)
    for i, example in enumerate(EXAMPLES):
        if cols[i % 3].button(example, key=f"ex{i}"):
            st.session_state["pending"] = example
            st.rerun()

for msg in st.session_state["chat"]:
    with st.chat_message(msg["role"], avatar="🧑" if msg["role"] == "user" else "🤖"):
        st.markdown(msg["content"])

prompt = st.chat_input("Ask a money question...") or st.session_state.pop("pending", None)
if prompt:
    st.session_state["chat"].append({"role": "user", "content": prompt})
    with st.chat_message("user", avatar="🧑"):
        st.markdown(prompt)
    with st.chat_message("assistant", avatar="🤖"):
        answer = st.write_stream(bot.reply(st.session_state["chat"]))
    st.session_state["chat"].append({"role": "assistant", "content": answer})

disclaimer("The chatbot gives general education, not personalised advice.")

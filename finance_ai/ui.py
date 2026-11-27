"""Shared Streamlit helpers (imported only by the app pages)."""

from __future__ import annotations

import os

import streamlit as st

CURRENCIES = {"$ (USD)": "$", "₹ (INR)": "₹", "€ (EUR)": "€", "£ (GBP)": "£"}

PALETTE = {
    "primary": "#2563eb",
    "positive": "#16a34a",
    "negative": "#dc2626",
    "warning": "#d97706",
    "muted": "#64748b",
}
STANCE_COLORS = {"bullish": PALETTE["positive"], "bearish": PALETTE["negative"], "neutral": PALETTE["muted"]}


def load_secrets_into_env() -> None:
    """Expose ANTHROPIC_API_KEY from .streamlit/secrets.toml (e.g. on Streamlit Community Cloud) to the SDK."""
    try:
        key = st.secrets.get("ANTHROPIC_API_KEY")
    except Exception:  # no secrets file configured
        return
    if key:
        os.environ.setdefault("ANTHROPIC_API_KEY", str(key))


def page_setup(title: str, icon: str, caption: str | None = None) -> None:
    st.set_page_config(page_title=f"{title} · AI Finance Suite", page_icon=icon, layout="wide")
    load_secrets_into_env()
    st.title(f"{icon} {title}")
    if caption:
        st.caption(caption)

    # Widget state is dropped when switching pages, so persist the choice under a separate key.
    def _remember_currency() -> None:
        st.session_state["currency_label"] = st.session_state["_currency_widget"]

    with st.sidebar:
        st.selectbox(
            "Currency",
            list(CURRENCIES),
            key="_currency_widget",
            on_change=_remember_currency,
            index=list(CURRENCIES).index(st.session_state.get("currency_label", "$ (USD)")),
        )


def cur() -> str:
    return CURRENCIES.get(st.session_state.get("currency_label", "$ (USD)"), "$")


def money(x: float, decimals: int = 0) -> str:
    sign = "-" if x < 0 else ""
    return f"{sign}{cur()}{abs(x):,.{decimals}f}"


def disclaimer(extra: str = "") -> None:
    st.info(
        "**Educational project.** Models are trained on synthetic data unless you upload your own, and nothing "
        "here is financial, investment, credit or legal advice. " + extra,
        icon="ℹ️",
    )

"""Telemetry display component for the Streamlit dashboard."""

from typing import Any

import streamlit as st


def render_cost(task: dict[str, Any]) -> None:
    """Render token usage, GPU split, latency and local cloud-savings panel."""
    st.subheader("Run telemetry")
    col_a, col_b = st.columns(2)
    with col_a:
        st.metric("Tokens via Strata", int(task.get("tokens_strata") or 0))
    with col_b:
        st.metric("Tokens via Ollama", int(task.get("tokens_ollama") or 0))
    st.metric("Latency (ms)", float(task.get("latency_ms") or 0.0))
    st.metric("Est. cloud savings (USD)", float(task.get("estimated_cloud_savings_usd") or 0.0))

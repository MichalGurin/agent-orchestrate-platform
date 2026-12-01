"""Live graph status component for the Streamlit dashboard."""

from typing import Any

import streamlit as st


def render_progress(task: dict[str, Any]) -> None:
    """Render the current task status."""
    status = str(task.get("status") or "pending")
    if status in {"pending", "running"}:
        st.status("Agent is working on your task...", state="running")
    elif status == "awaiting_approval":
        st.warning("Human approval required before external side effects (PR / publish).")
    elif status == "completed":
        st.success("Task completed successfully.")
    elif status == "failed":
        st.error(f"Task failed: {task.get('error')}")

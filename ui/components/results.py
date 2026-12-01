"""Result display component for the Streamlit dashboard."""

from typing import Any

import streamlit as st


def render_results(task: dict[str, Any]) -> None:
    """Render the PR link or the final published article."""
    pr_url = task.get("pr_url")
    if pr_url:
        st.success("Pull request created", icon=":octocat:")
        st.link_button("View pull request", str(pr_url), type="primary")
        return
    final_article = task.get("final_article")
    if final_article:
        st.success("Article published", icon=":page_facing_up:")
        st.markdown(str(final_article))
        return
    st.info("No external side effect output available yet.")

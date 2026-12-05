"""Result display component for the Streamlit dashboard."""

from typing import Any

import streamlit as st


def render_results(task: dict[str, Any]) -> None:
    """Render the PR link or the final article, labeled by the task's real status.

    Side-effect output can exist on a task that did not complete: the content lane
    writes ``final_article`` before the HITL gate, so a ``publisher_node`` failure
    leaves the article in state while the run is ``failed``. Only a completed task
    may be labeled published / created; otherwise the output is surfaced as an
    explicit failure (the draft is still shown so it can be salvaged), so a failed
    run can never masquerade as a successful publish.
    """
    status = str(task.get("status") or "")
    pr_url = task.get("pr_url")
    if pr_url:
        if status == "completed":
            st.success("Pull request created", icon=":material/code:")
        else:
            st.warning("Task did not complete, but a pull request was created earlier.")
        st.link_button("View pull request", str(pr_url), type="primary")
        return
    final_article = task.get("final_article")
    if final_article:
        if status == "completed":
            st.success("Article published", icon=":material/article:")
        else:
            st.error("Publishing failed — the article was generated but NOT published.")
        st.markdown(str(final_article))
        return
    st.info("No external side effect output available yet.")

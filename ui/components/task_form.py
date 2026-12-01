"""Task submission form component for the Streamlit dashboard."""

import streamlit as st


def render_task_form() -> tuple[str, str] | None:
    """Render the lane selector and task prompt input.

    Returns:
        A ``(task_type, user_prompt)`` tuple, or ``None`` when the task cannot be submitted.
    """
    task_type = st.selectbox(
        "Workflow lane",
        ["code", "content"],
        help="Code lane: planner -> coder -> reviewer -> HITL -> PR. Content lane: CrewAI -> HITL -> publish.",
    )
    user_prompt = st.text_area(
        "Task prompt",
        placeholder="Describe the task for the agent...",
        height=150,
    )
    if not user_prompt.strip():
        return None
    return task_type, user_prompt

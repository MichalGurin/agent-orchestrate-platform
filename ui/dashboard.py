"""Streamlit thin frontend client for the agent platform."""

import json
import os
import time
import urllib.error
import urllib.request
from typing import Any

import streamlit as st

from ui.components.cost_panel import render_cost
from ui.components.progress import render_progress
from ui.components.results import render_results
from ui.components.task_form import render_task_form

API_BASE_URL = os.environ.get("API_BASE_URL", "http://localhost:8000").rstrip("/")


def _api_request(method: str, path: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
    """Call the FastAPI agent platform backend."""
    url = f"{API_BASE_URL}{path}"
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    request = urllib.request.Request(url=url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.loads(response.read().decode("utf-8"))


def create_task(task_type: str, user_prompt: str) -> dict[str, Any]:
    """Start a new agent run on the requested lane."""
    return _api_request("POST", "/tasks", {"task_type": task_type, "user_prompt": user_prompt})


def get_task(task_id: str) -> dict[str, Any]:
    """Fetch the latest task state."""
    return _api_request("GET", f"/tasks/{task_id}")


def submit_approval(task_id: str, decision: str, feedback: str | None) -> dict[str, Any]:
    """Submit a human approval / rejection / modification decision."""
    try:
        return _api_request(
            "POST",
            f"/tasks/{task_id}/approval",
            {"decision": decision, "feedback": feedback},
        )
    except urllib.error.HTTPError as exc:
        if exc.code != 409:
            raise
        return {"task_id": task_id, "status": "running", "conflict": True}


def main() -> None:
    """Render the thin dashboard: task submission, live progress, HITL and results."""
    st.set_page_config(page_title="Agent Platform", page_icon=":robot:", layout="wide")
    st.title("Agent Platform")

    task_id = st.session_state.get("task_id")
    task: dict[str, Any] = dict(st.session_state.get("task") or {})
    status = str(task.get("status") or "pending")

    if task_id is None or not task:
        task_type, user_prompt = render_task_form() or ("code", "")
        if st.button("Submit task"):
            task = create_task(task_type, user_prompt)
            task_id = str(task.get("task_id") or "")
            st.session_state.task_id = task_id
            st.session_state.task = task

    if task_id is None or not task:
        return

    task_id = str(task.get("task_id") or task_id)
    task = dict(task or get_task(task_id))
    st.session_state.task = task
    status = str(task.get("status") or "pending")

    if status in {"pending", "running"}:
        task = get_task(task_id)
        st.session_state.task = task
        status = str(task.get("status") or status)

    render_progress(task)

    if status == "awaiting_approval":
        decision = st.radio("Human decision", ["approve", "reject", "modify"], key="approval_decision")
        feedback = st.text_area("Reviewer feedback", key="approval_feedback") if decision == "modify" else None
        if st.button("Submit decision"):
            approval_result = submit_approval(task_id, decision, feedback)
            task = get_task(task_id)
            st.session_state.task = task
            status = str(task.get("status") or approval_result.get("status") or "running")
            if approval_result.get("conflict"):
                st.info("Your decision is already being processed or approval is no longer available.")
            else:
                st.rerun()

    if status == "completed":
        render_results(task)
        render_cost(task)
    elif status == "failed":
        render_results(task)

    # Keep the dashboard responsive while the task is still in flight.
    if status in {"pending", "running"}:
        time.sleep(2)
        task = get_task(task_id)
        st.session_state.task = task
        st.rerun()


if __name__ == "__main__":
    main()

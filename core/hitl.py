"""Human-in-the-loop approval gate and post-approval routing."""

from typing import Any

from langgraph.types import interrupt

from core.state import PlatformState

GLOBAL_MAX_ITERATIONS = 10


def prepare_approval(state: PlatformState) -> dict[str, Any]:
    """Commit the review pause to the checkpoint before the gate suspends the run.

    ``interrupt()`` stops the node before any of its updates are applied, so the pause has
    to be recorded by the node that runs *before* the gate. Without it the checkpoint keeps
    reporting ``running`` and clients never learn that a human decision is required.
    """
    if state.get("status") == "failed":
        return {"status": "failed"}
    return {"status": "awaiting_approval"}


def approval_gate(state: PlatformState) -> dict[str, Any]:
    """Block execution before PR creation or publishing until human reviews."""
    if state.get("status") == "failed":
        return {"approval_decision": "reject"}

    summary = (
        f"Files modified: {state.get('files_modified')}"
        if state.get("task_type") == "code"
        else f"Article ready (Editor score: {state.get('editor_score')}/100)"
    )
    payload = interrupt(
        {
            "message": f"Review output before external action.\n\n{summary}",
            "options": ["approve", "reject", "modify"],
        }
    )
    decision = payload.get("decision", "reject") if isinstance(payload, dict) else str(payload)
    feedback = payload.get("feedback") if isinstance(payload, dict) else None

    if decision == "approve":
        return {"approval_decision": "approve", "status": "running"}

    if decision == "modify":
        current_human_revs = state.get("human_revision_iterations", 0)
        max_human_revs = state.get("max_human_revisions", 2)
        if (
            current_human_revs >= max_human_revs
            or state.get("total_iterations", 0) >= GLOBAL_MAX_ITERATIONS
        ):
            return {
                "approval_decision": "reject",
                "status": "failed",
                "error": "Maximum human revision iterations reached.",
            }
        return {
            "approval_decision": "modify",
            "human_feedback": feedback,
            "human_revision_iterations": current_human_revs + 1,
            "status": "running",
        }

    return {"approval_decision": "reject", "status": "failed", "error": "User rejected output"}


def route_after_approval(state: PlatformState) -> str:
    """Route to the side-effect node, back into the lane, or to END."""
    decision = state.get("approval_decision")
    if decision == "approve":
        return "pr" if state.get("task_type") == "code" else "publisher"
    if decision == "modify":
        return "coder" if state.get("task_type") == "code" else "content_crew"
    return "end"

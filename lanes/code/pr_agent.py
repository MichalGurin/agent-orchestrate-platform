"""GitHub pull request creation node (post-HITL)."""

import asyncio
from typing import Any

from core.state import PlatformState
from tools.github_tools import github_create_pr


async def pr_node(state: PlatformState) -> dict[str, Any]:
    """Create a GitHub pull request after the human approval gate."""
    pr_url = await asyncio.to_thread(
        github_create_pr,
        repo=str(state.get("repo_url") or ""),
        branch=f"agent/{state.get('task_id')}",
        title="Agent-generated changes",
        body=f"Automated pull request for task {state.get('task_id')}.",
    )
    return {"pr_url": pr_url, "status": "completed"}

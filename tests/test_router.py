"""Unit tests for the lane router node."""

from typing import Any

from core.router import router_node


async def test_router_node_honours_explicit_content_lane() -> None:
    """Regression: an explicitly requested lane must not be reclassified away.

    The autouse fixture makes the fake classifier always answer ``code``, so a
    content task with a code-flavoured prompt would flip lanes without this fix.
    """
    state: dict[str, Any] = {
        "task_type": "content",
        "user_prompt": "fix the broken deploy script",
    }
    result = await router_node(state)  # type: ignore[arg-type]
    assert result["task_type"] == "content"
    assert result["max_auto_reviews"] == 0
    assert result["status"] == "running"
    # Classification was skipped entirely: no LLM usage was recorded.
    assert result.get("tokens_ollama", 0) == 0


async def test_router_node_keeps_explicit_code_lane_without_llm_call() -> None:
    state: dict[str, Any] = {"task_type": "code", "user_prompt": "write marketing copy"}
    result = await router_node(state)  # type: ignore[arg-type]
    assert result["task_type"] == "code"
    assert result["max_auto_reviews"] == 3
    assert result.get("tokens_ollama", 0) == 0


async def test_router_node_classifies_when_no_lane_requested() -> None:
    state: dict[str, Any] = {"user_prompt": "add a caching layer"}
    result = await router_node(state)  # type: ignore[arg-type]
    # The fake classifier in conftest always answers "code".
    assert result["task_type"] == "code"
    assert result["max_auto_reviews"] == 3
    assert result["tokens_ollama"] > 0

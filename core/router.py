"""Async lane router: honours the requested lane, else detects intent via structured output."""

import time
from typing import Any, cast

from core.cost_tracker import record_llm_usage
from core.memory import load_shared_memory
from core.model_router import get_langchain_llm
from core.state import PlatformState, RouteDecision


async def router_node(state: PlatformState) -> dict[str, Any]:
    """Route to a lane: honour an explicit request, else classify it via structured output."""
    start_ts = time.perf_counter()
    requested = state.get("task_type")
    if requested in ("code", "content"):
        # The caller already named the lane; classification must not silently override it.
        task_type = requested
        telemetry: dict[str, Any] = {}
    else:
        llm = get_langchain_llm("router", temperature=0.0, reasoning=False).with_structured_output(
            RouteDecision
        )
        prompt = (
            "Classify whether this request requires software engineering ('code') "
            f"or editorial/marketing writing ('content').\n\nTask: {state['user_prompt']}"
        )
        decision = cast(RouteDecision, await llm.ainvoke(prompt))
        task_type = decision.task_type
        telemetry = record_llm_usage(
            state=state,
            backend="ollama",
            prompt_text=prompt,
            completion_text=decision.model_dump_json(),
            latency_ms=(time.perf_counter() - start_ts) * 1000.0,
        )
    shared_memory = load_shared_memory(task_type)
    return {
        "task_type": task_type,
        "shared_memory": shared_memory,
        "max_auto_reviews": 3 if task_type == "code" else 0,
        "max_human_revisions": 2,
        "status": "running",
        **telemetry,
    }

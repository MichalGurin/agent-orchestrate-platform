"""Async structured intent detection router node."""

import time
from typing import Any, cast

from core.cost_tracker import record_llm_usage
from core.memory import load_shared_memory
from core.model_router import get_langchain_llm
from core.state import PlatformState, RouteDecision


async def router_node(state: PlatformState) -> dict[str, Any]:
    """Classify user intent deterministically via async structured output."""
    start_ts = time.perf_counter()
    llm = get_langchain_llm("router", temperature=0.0, reasoning=False).with_structured_output(
        RouteDecision
    )
    prompt = (
        "Classify whether this request requires software engineering ('code') "
        f"or editorial/marketing writing ('content').\n\nTask: {state['user_prompt']}"
    )
    decision: RouteDecision = cast(RouteDecision, await llm.ainvoke(prompt))
    elapsed_ms = (time.perf_counter() - start_ts) * 1000.0
    telemetry = record_llm_usage(
        state=state,
        backend="ollama",
        prompt_text=prompt,
        completion_text=decision.model_dump_json(),
        latency_ms=elapsed_ms,
    )
    shared_memory = load_shared_memory(decision.task_type)
    return {
        "task_type": decision.task_type,
        "shared_memory": shared_memory,
        "max_auto_reviews": 3 if decision.task_type == "code" else 0,
        "max_human_revisions": 2,
        "status": "running",
        **telemetry,
    }

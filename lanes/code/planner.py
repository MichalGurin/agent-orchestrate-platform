"""Async task decomposition node for the code lane."""

import time
from typing import Any, cast

from pydantic import BaseModel, Field

from core.cost_tracker import record_llm_usage
from core.model_router import get_langchain_llm
from core.state import PlatformState


class PlannedTasks(BaseModel):
    """Structured output of the planner node."""

    tasks: list[str] = Field(min_length=1)


async def planner_node(state: PlatformState) -> dict[str, Any]:
    """Decompose the user request into an ordered list of implementation tasks."""
    start_ts = time.perf_counter()
    llm = get_langchain_llm("planner", temperature=0.0).with_structured_output(PlannedTasks)
    prompt = (
        "Decompose the following request into a prioritized, ordered list of "
        "implementation tasks. Return at least one task.\n\nTask: "
        f"{state['user_prompt']}"
    )
    plan: PlannedTasks = cast(PlannedTasks, await llm.ainvoke(prompt))
    elapsed_ms = (time.perf_counter() - start_ts) * 1000.0
    telemetry = record_llm_usage(
        state=state,
        backend="strata",
        prompt_text=prompt,
        completion_text=plan.model_dump_json(),
        latency_ms=elapsed_ms,
    )
    return {
        "planned_tasks": [task.strip() for task in plan.tasks],
        "status": "running",
        **telemetry,
    }

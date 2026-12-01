"""Async critic loop node for the code lane."""

import time
from typing import Any, cast

from core.cost_tracker import record_llm_usage
from core.model_router import get_langchain_llm
from core.state import PlatformState, ReviewVerdict


async def reviewer_node(state: PlatformState) -> dict[str, Any]:
    """Run the automated critic loop and emit a ReviewVerdict."""
    start_ts = time.perf_counter()
    llm = get_langchain_llm("reviewer", temperature=0.0).with_structured_output(ReviewVerdict)
    prompt = (
        "Review the generated code and return a structured verdict.\n\n"
        f"{state.get('generated_code') or ''}"
    )
    verdict: ReviewVerdict = cast(ReviewVerdict, await llm.ainvoke(prompt))
    elapsed_ms = (time.perf_counter() - start_ts) * 1000.0
    telemetry = record_llm_usage(
        state=state,
        backend="strata",
        prompt_text=prompt,
        completion_text=verdict.model_dump_json(),
        latency_ms=elapsed_ms,
    )
    return {
        "review_verdict": verdict,
        "auto_review_iterations": state.get("auto_review_iterations", 0) + 1,
        "status": "awaiting_approval" if verdict.passed else "running",
        **telemetry,
    }

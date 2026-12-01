"""Async CrewAI content lane node."""

import asyncio
import time
from typing import Any, cast

from crewai import CrewOutput

from core.cost_tracker import record_llm_usage
from core.state import EditorOutput, PlatformState, ResearchOutput, SEOOutput
from lanes.content.crew import build_content_crew


async def content_crew_node(state: PlatformState) -> dict[str, Any]:
    """Wrap the CrewAI sequential crew in an async LangGraph node via asyncio.to_thread."""
    start_ts = time.perf_counter()
    topic = state["user_prompt"]
    brand_voice = state.get("shared_memory") or ""
    revision_note = (
        f"\nAddress this human feedback: {state['human_feedback']}"
        if state.get("human_feedback")
        else ""
    )
    crew = build_content_crew(topic=topic, brand_voice=brand_voice, revision_note=revision_note)
    result = await asyncio.to_thread(crew.kickoff)
    elapsed_ms = (time.perf_counter() - start_ts) * 1000.0
    crew_result = cast(CrewOutput, result)
    editor_out: EditorOutput | None = cast(EditorOutput | None, crew_result.pydantic)
    research_task = crew.tasks[0]
    writing_task = crew.tasks[1]
    seo_task = crew.tasks[2]
    research_out: ResearchOutput | None = (
        cast(ResearchOutput | None, research_task.output.pydantic) if research_task.output else None
    )
    seo_out: SEOOutput | None = (
        cast(SEOOutput | None, seo_task.output.pydantic) if seo_task.output else None
    )
    draft: str | None = writing_task.output.raw if writing_task.output else None
    if editor_out is None:
        return {
            "status": "failed",
            "error": "Editor agent failed to produce structured EditorOutput JSON.",
            "total_iterations": state.get("total_iterations", 0) + 1,
        }
    telemetry = record_llm_usage(
        state=state,
        backend="strata",
        prompt_text=topic,
        completion_text=editor_out.final_article,
        latency_ms=elapsed_ms,
    )
    return {
        "research_findings": research_out,
        "draft": draft,
        "seo_metadata": seo_out,
        "final_article": editor_out.final_article,
        "editor_score": editor_out.score,
        "total_iterations": state.get("total_iterations", 0) + 1,
        "human_feedback": None,
        **telemetry,
    }

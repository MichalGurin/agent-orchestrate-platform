"""Markdown publishing node (post-HITL)."""

import time
from typing import Any

from core.cost_tracker import record_llm_usage
from core.state import PlatformState
from tools.cms_tools import publish_markdown


async def publisher_node(state: PlatformState) -> dict[str, Any]:
    """Persist the final article to the local output directory after approval."""
    start_ts = time.perf_counter()
    final_article = state.get("final_article") or ""
    seo_metadata = state.get("seo_metadata")
    title = str(seo_metadata.title_tag) if seo_metadata and seo_metadata.title_tag else "Untitled"
    published_path = publish_markdown(
        slug=str(state.get("task_id") or "article"),
        content=final_article,
        title=title,
    )
    elapsed_ms = (time.perf_counter() - start_ts) * 1000.0
    telemetry = record_llm_usage(
        state=state,
        backend="strata",
        prompt_text=final_article,
        completion_text=final_article,
        latency_ms=elapsed_ms,
    )
    return {
        "published_path": published_path,
        "status": "completed",
        **telemetry,
    }

"""Async code generation node for the code lane."""

import time
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage

from core.cost_tracker import record_llm_usage
from core.model_router import get_langchain_llm
from core.state import PlatformState
from lanes.code.prompts import CODER_SYSTEM_PROMPT
from tools.mcp_client import MCPToolRegistry
from tools.repo_tools import write_files_from_response


async def coder_node(state: PlatformState) -> dict[str, Any]:
    """Generate code via Strata with MCP tools, then write files into the task sandbox."""
    start_ts = time.perf_counter()
    mcp_tools = await MCPToolRegistry.get_tools()
    tool_map = {t.name: t for t in mcp_tools}
    llm = get_langchain_llm("coder", temperature=0.0).bind_tools(mcp_tools)
    context = state.get("repo_context") or ""
    shared_memory = state.get("shared_memory") or ""
    repo_url = state.get("repo_url") or ""
    tasks = state.get("planned_tasks") or []
    feedback_parts: list[str] = []
    verdict = state.get("review_verdict")
    if verdict is not None and not verdict.passed:
        feedback_parts.append(f"Automated review issues:\n{verdict.issues}")
    if state.get("human_feedback"):
        feedback_parts.append(f"Human reviewer feedback:\n{state['human_feedback']}")
    feedback_block = "\n\n".join(feedback_parts)
    human_prompt = (
        f"Target repository: {repo_url}\n"
        f"Engineering conventions:\n{shared_memory}\n\n"
        f"Complete these tasks:\n{chr(10).join(f'- {t}' for t in tasks)}\n\n"
        f"Repository context:\n{context}\n\n{feedback_block}"
    )
    messages = [
        SystemMessage(content=CODER_SYSTEM_PROMPT),
        HumanMessage(content=human_prompt),
    ]
    response = await llm.ainvoke(messages)
    while getattr(response, "tool_calls", None):
        messages.append(response)
        for call in response.tool_calls:
            tool = tool_map[call["name"]]
            tool_out = await tool.ainvoke(call["args"])
            messages.append(ToolMessage(content=str(tool_out), tool_call_id=call["id"]))
        response = await llm.ainvoke(messages)
    elapsed_ms = (time.perf_counter() - start_ts) * 1000.0
    output_text = str(response.content)
    files_modified = write_files_from_response(output_text, task_id=state["task_id"])
    telemetry = record_llm_usage(
        state=state,
        backend="strata",
        prompt_text=human_prompt,
        completion_text=output_text,
        latency_ms=elapsed_ms,
    )
    is_human_revision = state.get("human_feedback") is not None
    return {
        "generated_code": output_text,
        "files_modified": files_modified,
        "auto_review_iterations": state.get("auto_review_iterations", 0) + (0 if is_human_revision else 1),
        "total_iterations": state.get("total_iterations", 0) + 1,
        "human_feedback": None,
        **telemetry,
    }

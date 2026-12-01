"""FastAPI backend exposing the agent platform graph, SSE streaming and HITL endpoints."""

import asyncio
import json
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any, Literal

from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from pydantic import BaseModel

from core.graph import build_graph
from tools.mcp_client import MCPToolRegistry

TERMINAL_STATUSES = {"completed", "failed"}

checkpointer: BaseCheckpointSaver = InMemorySaver()


class TaskRequest(BaseModel):
    task_type: Literal["code", "content"]
    user_prompt: str


class TaskResponse(BaseModel):
    task_id: str
    status: str
    task_type: str | None = None
    pr_url: str | None = None
    published_path: str | None = None
    final_article: str | None = None
    editor_score: int | None = None
    error: str | None = None
    tokens_strata: int = 0
    tokens_ollama: int = 0
    latency_ms: float = 0.0
    estimated_cloud_savings_usd: float = 0.0


class ApprovalRequest(BaseModel):
    decision: Literal["approve", "reject", "modify"]
    feedback: str | None = None


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Manage the MCP tool registry for the lifetime of the API."""
    await MCPToolRegistry.startup()
    yield
    await MCPToolRegistry.shutdown()


app = FastAPI(title="Agent Platform", version="0.1.0", lifespan=lifespan)

_graph: Any = None
_task_queues: dict[str, asyncio.Queue] = {}


def get_graph() -> Any:
    """Lazily build (and cache) the orchestration graph with the process checkpointer."""
    global _graph
    if _graph is None:
        _graph = build_graph(checkpointer)
    return _graph


async def _execute_task(task_id: str, initial_state: dict[str, Any]) -> None:
    """Stream graph state updates for a task into its per-task queue."""
    queue: asyncio.Queue = _task_queues.setdefault(task_id, asyncio.Queue())
    graph = get_graph()
    config = {"configurable": {"thread_id": task_id}}
    try:
        async for chunk in graph.astream(initial_state, config, stream_mode="values"):
            await queue.put(chunk)
    except Exception as exc:  # noqa: BLE001
        await queue.put({"status": "failed", "error": str(exc)})
    finally:
        _task_queues.pop(task_id, None)


@app.get("/health")
async def health() -> dict[str, str]:
    """Liveness probe for container orchestration."""
    return {"status": "ok"}


@app.post("/tasks")
async def create_task(task_request: TaskRequest) -> TaskResponse:
    """Start a new agent run on the requested lane."""
    task_id = uuid.uuid4().hex
    initial_state: dict[str, Any] = {
        "task_type": task_request.task_type,
        "user_prompt": task_request.user_prompt,
        "task_id": task_id,
        "status": "pending",
    }
    asyncio.create_task(_execute_task(task_id, initial_state))
    return TaskResponse(task_id=task_id, status="pending")


@app.get("/tasks/{task_id}")
async def get_task(task_id: str) -> TaskResponse:
    """Read the latest checkpointed state of a task."""
    graph = get_graph()
    snapshot = await graph.aget_state({"configurable": {"thread_id": task_id}})
    values: dict[str, Any] = dict(snapshot.values) if snapshot is not None else {}
    return TaskResponse(
        task_id=task_id,
        status=str(values.get("status") or "pending"),
        task_type=values.get("task_type"),
        pr_url=values.get("pr_url"),
        published_path=values.get("published_path"),
        final_article=values.get("final_article"),
        editor_score=values.get("editor_score"),
        error=values.get("error"),
        tokens_strata=values.get("tokens_strata") or 0,
        tokens_ollama=values.get("tokens_ollama") or 0,
        latency_ms=values.get("latency_ms") or 0.0,
        estimated_cloud_savings_usd=values.get("estimated_cloud_savings_usd") or 0.0,
    )


@app.post("/tasks/{task_id}/approval")
async def resolve_approval(task_id: str, approval: ApprovalRequest) -> dict[str, Any]:
    """Resume an interrupted (HITL) task with an approve / reject / modify decision."""
    graph = get_graph()
    config = {"configurable": {"thread_id": task_id}}
    await graph.update_state(config, Command(resume=approval.model_dump()))
    return {"task_id": task_id, "status": "running"}


@app.get("/tasks/{task_id}/events")
async def task_events(task_id: str) -> StreamingResponse:
    """Server-sent events stream of the task state updates."""
    queue = _task_queues.get(task_id)
    if queue is None:
        from fastapi import HTTPException

        raise HTTPException(status_code=404, detail="Task not found")

    graph = get_graph()
    config = {"configurable": {"thread_id": task_id}}

    async def event_stream() -> AsyncIterator[str]:
        while True:
            try:
                chunk = await asyncio.wait_for(queue.get(), timeout=1.0)
            except TimeoutError:
                snapshot = await graph.aget_state(config)
                status = snapshot.values.get("status") if snapshot is not None else None
                if status in TERMINAL_STATUSES:
                    break
                continue
            yield f"event: state\ndata: {json.dumps(chunk)}\n\n"
            status = (chunk or {}).get("status")
            if status in TERMINAL_STATUSES:
                break

    return StreamingResponse(event_stream(), media_type="text/event-stream")

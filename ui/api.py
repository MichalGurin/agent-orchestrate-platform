"""FastAPI backend exposing the agent platform graph, SSE streaming and HITL endpoints."""

import asyncio
import json
import uuid
from collections.abc import AsyncIterator, Coroutine
from contextlib import asynccontextmanager
from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command
from pydantic import BaseModel

from core.graph import build_graph
from core.state import PlatformState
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
_task_queues: dict[str, asyncio.Queue[Any]] = {}
_background_runs: set[asyncio.Task[None]] = set()
# Tasks with an approval resume in flight. The claim is registered synchronously in
# ``resolve_approval`` and released by ``_resume_run`` once the resumed graph has
# actually executed, so concurrent submissions cannot resume the same interrupt twice.
_pending_resumes: set[str] = set()


def get_graph() -> Any:
    """Lazily build (and cache) the orchestration graph with the process checkpointer."""
    global _graph
    if _graph is None:
        _graph = build_graph(checkpointer)
    return _graph


def _task_queue(task_id: str) -> asyncio.Queue[Any]:
    """Return the queue collecting state updates for a task, creating it on first use."""
    return _task_queues.setdefault(task_id, asyncio.Queue())


def _spawn_run(coroutine: Coroutine[Any, Any, None]) -> None:
    """Run a graph in the background, holding a reference until it finishes."""
    task = asyncio.create_task(coroutine)
    _background_runs.add(task)
    task.add_done_callback(_background_runs.discard)


async def _record_status_node(state: PlatformState) -> dict[str, Any]:
    """No-op node; the status graph exists only to write updates into the checkpoint."""
    return {}


def _status_graph() -> Any:
    """Minimal graph used to persist task status when the real graph is unavailable.

    It shares the process checkpointer, so updates written through it are visible
    to ``GET /tasks/{id}`` and the ``/events`` replay just like the real graph's.
    """
    graph: Any = StateGraph(PlatformState)
    graph.add_node("record_status", _record_status_node)
    graph.add_edge(START, "record_status")
    graph.add_edge("record_status", END)
    return graph.compile(checkpointer=checkpointer)


def _jsonable(value: Any) -> Any:
    """Fallback encoder so lane outputs (Pydantic models) survive JSON serialization."""
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    return str(value)


async def _state_event(chunk: dict[str, Any]) -> str:
    """Render one graph state update as a server-sent event."""
    payload = {key: value for key, value in chunk.items() if key != "__interrupt__"}
    return f"event: state\ndata: {json.dumps(payload, default=_jsonable)}\n\n"


async def _stream_run(task_id: str, graph_input: Any) -> None:
    """Stream graph state updates for a task into its per-task queue.

    The queue is only released once the run reaches a terminal status: a run that stops at
    the HITL gate is paused, not finished, and both ``/events`` and the approval endpoint
    still need the queue to deliver the updates produced after the human decision.
    """
    queue = _task_queue(task_id)
    config = {"configurable": {"thread_id": task_id}}
    status = "pending"
    graph: Any = None
    try:
        # Built inside the try so a construction failure is reported like any other
        # graph error instead of killing the runner before it can record anything.
        graph = get_graph()
        async for chunk in graph.astream(graph_input, config, stream_mode="values"):
            await queue.put(chunk)
            status = str(chunk.get("status") or status)
    except Exception as exc:  # noqa: BLE001
        error = str(exc)
        # Record the failure in the checkpoint itself so GET /tasks/{id} and the
        # /events replay of a finished task report it, not just live SSE followers.
        # When construction failed there is no graph to update, so the minimal
        # status graph persists the failure through the same checkpointer;
        # aupdate_state also creates the thread when the run died before its first
        # checkpoint, so the task never stays "pending" forever.
        try:
            target = graph if graph is not None else _status_graph()
            await target.aupdate_state(config, {"status": "failed", "error": error})
        except Exception:  # noqa: BLE001, S110
            # Persistence failed; live followers should still see the failure.
            pass
        await queue.put({"status": "failed", "error": error})
        status = "failed"
    finally:
        if status in TERMINAL_STATUSES:
            _task_queues.pop(task_id, None)


async def _resume_run(task_id: str, graph_input: Any) -> None:
    """Run an approval resume, releasing the task's claim when the run is done.

    The claim in ``_pending_resumes`` is held from the moment a resume is scheduled
    until this run finishes, because the checkpoint only clears the interrupt once
    the resumed graph has actually executed. Without the hold, a second submission
    arriving in that window would still see the pending interrupt and schedule a
    duplicate resume of the same decision point.
    """
    try:
        await _stream_run(task_id, graph_input)
    finally:
        _pending_resumes.discard(task_id)


async def _replay_state(values: dict[str, Any]) -> AsyncIterator[str]:
    """Emit the final state of a run that already finished before a client connected."""
    yield await _state_event(values)


async def _follow_queue(
    graph: Any, config: dict[str, Any], queue: asyncio.Queue[Any]
) -> AsyncIterator[str]:
    """Yield queued state updates until the task reaches a terminal status."""
    while True:
        try:
            chunk = await asyncio.wait_for(queue.get(), timeout=1.0)
        except TimeoutError:
            snapshot = await graph.aget_state(config)
            status = snapshot.values.get("status") if snapshot is not None else None
            if status in TERMINAL_STATUSES:
                break
            continue
        yield await _state_event(chunk)
        if (chunk or {}).get("status") in TERMINAL_STATUSES:
            break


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
    _spawn_run(_stream_run(task_id, initial_state))
    return TaskResponse(task_id=task_id, status="pending")


@app.get("/tasks/{task_id}")
async def get_task(task_id: str) -> TaskResponse:
    """Read the latest checkpointed state of a task."""
    graph = get_graph()
    snapshot = await graph.aget_state({"configurable": {"thread_id": task_id}})
    values: dict[str, Any] = dict(snapshot.values) if snapshot is not None else {}
    status = str(values.get("status") or "pending")
    if (
        status == "awaiting_approval"
        and snapshot is not None
        and (task_id in _pending_resumes or not snapshot.interrupts)
    ):
        status = "running"
    return TaskResponse(
        task_id=task_id,
        status=status,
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
    """Resume an interrupted (HITL) task with an approve / reject / modify decision.

    Concurrent submissions are serialised through a per-task claim: the claim is
    registered synchronously (no ``await`` between the check and the add, so the
    event loop cannot interleave two requests in the critical section), and the
    interrupt check then re-reads the checkpoint under the claim. Exactly one
    submission can resume a given decision point; every other one gets a 409 —
    either "already resuming" (a resume is in flight) or "not awaiting approval"
    (the checkpoint advanced past the interrupt while this request was queued).
    Without this, two racing POSTs would both observe the pending interrupt and
    schedule two resumes, repeating post-gate side effects such as PR creation.
    """
    if task_id in _pending_resumes:
        raise HTTPException(status_code=409, detail="Task is already resuming")
    _pending_resumes.add(task_id)
    scheduled = False
    try:
        graph = get_graph()
        config = {"configurable": {"thread_id": task_id}}
        snapshot = await graph.aget_state(config)
        if snapshot is None or not snapshot.values:
            raise HTTPException(status_code=404, detail="Task not found")
        if not snapshot.interrupts:
            raise HTTPException(status_code=409, detail="Task is not awaiting approval")
        # Resuming an interrupt means re-running the graph from the checkpoint: updating the
        # state alone would leave the interrupted node (and everything after it) unexecuted.
        _spawn_run(_resume_run(task_id, Command(resume=approval.model_dump())))
        scheduled = True
    finally:
        if not scheduled:
            _pending_resumes.discard(task_id)
    return {"task_id": task_id, "status": "running"}


@app.get("/tasks/{task_id}/events")
async def task_events(task_id: str) -> StreamingResponse:
    """Server-sent events stream of the task state updates."""
    graph = get_graph()
    config = {"configurable": {"thread_id": task_id}}
    queue = _task_queues.get(task_id)
    if queue is None:
        # No live run: the task either finished and released its queue, or never existed.
        snapshot = await graph.aget_state(config)
        if snapshot is None or not snapshot.values:
            raise HTTPException(status_code=404, detail="Task not found")
        return StreamingResponse(
            _replay_state(dict(snapshot.values)), media_type="text/event-stream"
        )

    return StreamingResponse(_follow_queue(graph, config, queue), media_type="text/event-stream")

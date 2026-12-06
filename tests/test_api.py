"""End-to-end API tests for the HITL pause, approval resume and event endpoints.

The app is served against minimal graphs — the real HITL nodes
(``prepare_approval`` -> ``approval_gate``) for the pause/resume plumbing, and a
single raising node for the error path — so no lane, LLM, crew or GitHub call is
needed to exercise the API.
"""

import threading
import time
from typing import Any

import pytest
from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from core.hitl import approval_gate, prepare_approval
from core.state import PlatformState
from ui import api

TIMEOUT_SECONDS = 30.0


def _build_gate_graph() -> Any:
    """Compile a graph with the real HITL nodes and no side-effect nodes."""
    graph: Any = StateGraph(PlatformState)
    graph.add_node("prepare_approval", prepare_approval)
    graph.add_node("approval", approval_gate)
    graph.add_edge(START, "prepare_approval")
    graph.add_edge("prepare_approval", "approval")
    graph.add_edge("approval", END)
    return graph.compile(checkpointer=InMemorySaver())


def _build_failing_graph() -> Any:
    """Compile a graph whose only node raises, to exercise the error path."""

    async def boom(state: PlatformState) -> dict[str, Any]:
        raise RuntimeError("boom")

    graph: Any = StateGraph(PlatformState)
    graph.add_node("boom", boom)
    graph.add_edge(START, "boom")
    graph.add_edge("boom", END)
    return graph.compile(checkpointer=InMemorySaver())


def _build_counting_gate_graph(side_effects: list[str]) -> Any:
    """Gate graph whose post-gate node records each execution into ``side_effects``.

    A duplicate resume would run that node again, exactly like a duplicated PR
    creation or publish in the real lanes.
    """

    def record_side_effect(state: PlatformState) -> dict[str, Any]:
        side_effects.append(str(state.get("task_id") or ""))
        return {}

    graph: Any = StateGraph(PlatformState)
    graph.add_node("prepare_approval", prepare_approval)
    graph.add_node("approval", approval_gate)
    graph.add_node("side_effect", record_side_effect)
    graph.add_edge(START, "prepare_approval")
    graph.add_edge("prepare_approval", "approval")
    graph.add_edge("approval", "side_effect")
    graph.add_edge("side_effect", END)
    return graph.compile(checkpointer=InMemorySaver())


def _make_test_client(monkeypatch: pytest.MonkeyPatch, graph: Any) -> Any:
    """Build a TestClient serving ``graph`` with isolated task state.

    The client must be used as a context manager so one event loop stays alive
    across requests; without it the ``asyncio.create_task`` background run can be
    orphaned before it streams to the interrupt, making the polling tests flaky.
    The MCP registry is stubbed so the lifespan does not spawn a real subprocess.
    """
    monkeypatch.setattr(api, "_graph", graph)
    api._task_queues.clear()

    async def _noop() -> None:
        return None

    monkeypatch.setattr(api.MCPToolRegistry, "startup", classmethod(lambda cls: _noop()))
    monkeypatch.setattr(api.MCPToolRegistry, "shutdown", classmethod(lambda cls: _noop()))
    return TestClient(api.app)


@pytest.fixture()
def client(monkeypatch: pytest.MonkeyPatch) -> Any:
    """Serve the API against the gate-only graph."""
    with _make_test_client(monkeypatch, _build_gate_graph()) as test_client:
        yield test_client


@pytest.fixture()
def failing_client(monkeypatch: pytest.MonkeyPatch) -> Any:
    """Serve the API against a graph whose node always raises."""
    with _make_test_client(monkeypatch, _build_failing_graph()) as test_client:
        yield test_client


@pytest.fixture()
def unconfigured_client(monkeypatch: pytest.MonkeyPatch) -> Any:
    """Serve the API with no pre-built graph, so get_graph() calls build_graph()."""
    with _make_test_client(monkeypatch, None) as test_client:
        yield test_client


def _create_task(client: TestClient, prompt: str = "write an article") -> str:
    response = client.post("/tasks", json={"task_type": "content", "user_prompt": prompt})
    assert response.status_code == 200
    return str(response.json()["task_id"])


def _wait_for_status(client: TestClient, task_id: str, status: str) -> dict[str, Any]:
    """Poll the checkpoint endpoint until the run reports the given status."""
    deadline = time.monotonic() + TIMEOUT_SECONDS
    last: dict[str, Any] = {}
    while time.monotonic() < deadline:
        response = client.get(f"/tasks/{task_id}")
        assert response.status_code == 200
        last = response.json()
        if last.get("status") == status:
            return last
        time.sleep(0.05)
    raise AssertionError(f"task never reached {status!r}, last state: {last}")


def _post_approval(client: TestClient, task_id: str, payload: dict[str, Any]) -> Any:
    """POST an approval, retrying while the run is still in flight (409).

    The approval endpoint answers 409 until the graph has actually parked at the
    HITL gate again: the checkpoint reports ``awaiting_approval`` one superstep
    before the interrupt is registered, and a resumed (modify) run re-executes
    its lane before the next gate. Retrying models a client submitting the
    decision as soon as the task is genuinely approvable.
    """
    deadline = time.monotonic() + TIMEOUT_SECONDS
    while True:
        response = client.post(f"/tasks/{task_id}/approval", json=payload)
        if response.status_code != 409 or time.monotonic() >= deadline:
            return response
        time.sleep(0.05)


def test_run_pauses_awaiting_approval_and_keeps_its_queue(client: TestClient) -> None:
    """The checkpoint must report the pause, and the SSE queue must survive it."""
    task_id = _create_task(client)
    state = _wait_for_status(client, task_id, "awaiting_approval")
    assert state["task_type"] == "content"
    # A paused run is not finished: /events must still find its live queue.
    assert task_id in api._task_queues


def test_task_status_is_running_while_approval_resume_is_pending(client: TestClient) -> None:
    """Do not advertise the old approval gate while its decision is executing."""
    task_id = _create_task(client)
    _wait_for_status(client, task_id, "awaiting_approval")
    api._pending_resumes.add(task_id)
    try:
        response = client.get(f"/tasks/{task_id}")
    finally:
        api._pending_resumes.discard(task_id)

    assert response.status_code == 200
    assert response.json()["status"] == "running"


def test_approval_resumes_the_interrupted_run(client: TestClient) -> None:
    """Regression: update_state() alone never re-runs the interrupted node."""
    task_id = _create_task(client)
    _wait_for_status(client, task_id, "awaiting_approval")

    decision = _post_approval(client, task_id, {"decision": "reject"})
    assert decision.status_code == 200
    assert decision.json()["status"] == "running"

    # The gate's reject branch must actually execute and terminate the run.
    state = _wait_for_status(client, task_id, "failed")
    assert state["error"] == "User rejected output"
    # Terminal status releases the queue for late SSE clients (replay path).
    assert task_id not in api._task_queues


def test_approval_unknown_task_returns_404(client: TestClient) -> None:
    response = client.post("/tasks/does-not-exist/approval", json={"decision": "approve"})
    assert response.status_code == 404


def test_approval_on_finished_task_returns_409(client: TestClient) -> None:
    task_id = _create_task(client)
    _post_approval(client, task_id, {"decision": "reject"})
    _wait_for_status(client, task_id, "failed")

    second = client.post(f"/tasks/{task_id}/approval", json={"decision": "reject"})
    assert second.status_code == 409


def test_concurrent_duplicate_approvals_schedule_a_single_resume(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression: two racing submissions must not both resume the same interrupt.

    The old handler checked ``snapshot.interrupts`` and scheduled the resume without
    mutual exclusion: two concurrent POSTs both observed the pending interrupt and
    both scheduled a resume, so the post-gate side effects (PR creation, publishing)
    could run twice. The endpoint now claims the task synchronously before re-reading
    the checkpoint, so exactly one submission wins and the other is rejected — either
    "already resuming" (a resume is in flight) or "not awaiting approval" (the
    checkpoint advanced past the interrupt before this request could act).
    """
    side_effects: list[str] = []
    with _make_test_client(monkeypatch, _build_counting_gate_graph(side_effects)) as client:
        task_id = _create_task(client)
        _wait_for_status(client, task_id, "awaiting_approval")

        scheduled: list[str] = []
        real_resume = api._resume_run

        def _counting_resume(resume_task_id: str, graph_input: Any) -> Any:
            scheduled.append(resume_task_id)
            return real_resume(resume_task_id, graph_input)

        monkeypatch.setattr(api, "_resume_run", _counting_resume)

        responses: list[Any] = []
        responses_lock = threading.Lock()
        barrier = threading.Barrier(2)

        def _submit() -> None:
            barrier.wait(timeout=TIMEOUT_SECONDS)
            response = client.post(f"/tasks/{task_id}/approval", json={"decision": "reject"})
            with responses_lock:
                responses.append(response)

        threads = [threading.Thread(target=_submit) for _ in range(2)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=TIMEOUT_SECONDS)
        assert not any(thread.is_alive() for thread in threads)

        # Exactly one submission may win the decision point; the other is rejected.
        codes = sorted(response.status_code for response in responses)
        assert codes == [200, 409]
        # Exactly one resume coroutine was scheduled for the single interrupt.
        assert scheduled == [task_id]

        final = _wait_for_status(client, task_id, "failed")
        assert final["error"] == "User rejected output"
        # The post-gate side effect ran exactly once.
        assert side_effects == [task_id]


def test_events_replays_state_of_finished_task(client: TestClient) -> None:
    task_id = _create_task(client)
    _post_approval(client, task_id, {"decision": "reject"})
    _wait_for_status(client, task_id, "failed")

    response = client.get(f"/tasks/{task_id}/events")
    assert response.status_code == 200
    assert "failed" in response.text


def test_events_unknown_task_returns_404(client: TestClient) -> None:
    assert client.get("/tasks/does-not-exist/events").status_code == 404


def test_graph_exception_marks_the_task_failed(failing_client: TestClient) -> None:
    """A crashing graph must be visible through the checkpoint, not just the queue.

    Regression: the old handler only pushed a failed event into the in-memory SSE
    queue, so GET /tasks/{id} kept reporting the last checkpointed status forever
    and the /events replay of the finished task could not show the failure.
    """
    task_id = _create_task(failing_client)
    state = _wait_for_status(failing_client, task_id, "failed")
    assert state["error"] == "boom"
    # Terminal status releases the queue...
    assert task_id not in api._task_queues
    # ...and the replay path for late SSE clients still reports the failure.
    response = failing_client.get(f"/tasks/{task_id}/events")
    assert response.status_code == 200
    assert "failed" in response.text
    assert "boom" in response.text


def test_events_stream_delivers_graph_failure(failing_client: TestClient) -> None:
    """An SSE client following a crashing run still receives the failure event."""
    task_id = _create_task(failing_client)
    response = failing_client.get(f"/tasks/{task_id}/events")
    assert response.status_code == 200
    assert "failed" in response.text
    assert "boom" in response.text


def test_graph_construction_failure_marks_the_task_failed(
    unconfigured_client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A get_graph() failure must surface as failed, not a task stuck pending.

    Regression: get_graph() used to run before the try that records failures, so a
    construction error left the task pending forever and the queue registered.
    """
    real_build = api.build_graph
    attempts = {"count": 0}

    def flaky_build(checkpointer: Any) -> Any:
        attempts["count"] += 1
        if attempts["count"] == 1:
            raise RuntimeError("construction boom")
        return real_build(checkpointer)

    monkeypatch.setattr(api, "build_graph", flaky_build)
    task_id = _create_task(unconfigured_client)

    # Wait for the background runner to finish; it releases the queue in finally.
    deadline = time.monotonic() + TIMEOUT_SECONDS
    while task_id in api._task_queues and time.monotonic() < deadline:
        time.sleep(0.01)
    assert task_id not in api._task_queues

    # The checkpoint must report the failure (the second build_graph call succeeds).
    state = _wait_for_status(unconfigured_client, task_id, "failed")
    assert state["error"] == "construction boom"
    response = unconfigured_client.get(f"/tasks/{task_id}/events")
    assert response.status_code == 200
    assert "construction boom" in response.text


# ---------------------------------------------------------------- unit-level API tests


async def test_record_status_node_is_a_noop() -> None:
    assert await api._record_status_node({}) == {}  # type: ignore[dict-item]


def test_jsonable_covers_pydantic_and_scalar_fallbacks() -> None:
    from core.state import ReviewVerdict

    dumped = api._jsonable(ReviewVerdict(passed=True, score=88))
    assert dumped == {"passed": True, "score": 88, "issues": [], "suggestions": []}
    sentinel = object()
    assert api._jsonable(sentinel) == str(sentinel)
    assert api._jsonable(sentinel).startswith("<object object at 0x")
    assert api._jsonable(42) == "42"


async def test_state_event_serializes_basemodel_values() -> None:
    from core.state import ReviewVerdict

    event = await api._state_event(
        {"status": "running", "review_verdict": ReviewVerdict(passed=False, score=30)}
    )
    assert event.startswith("event: state\n")
    assert '"passed": false' in event
    assert '"score": 30' in event


async def test_health_endpoint() -> None:
    assert await api.health() == {"status": "ok"}


class _FakeSnapshot:
    def __init__(self, values: dict[str, Any]) -> None:
        self.values = values


class _FakeFollowGraph:
    """Graph stub returning scripted state snapshots for _follow_queue tests."""

    def __init__(self, snapshot_values: dict[str, Any]) -> None:
        self._snapshot = _FakeSnapshot(snapshot_values)
        self.get_state_calls = 0

    async def aget_state(self, config: Any) -> _FakeSnapshot:
        self.get_state_calls += 1
        return self._snapshot


async def test_follow_queue_emits_chunks_and_stops_on_terminal() -> None:
    import asyncio

    queue: asyncio.Queue[Any] = asyncio.Queue()
    graph = _FakeFollowGraph({"status": "completed"})
    await queue.put({"status": "running"})
    await queue.put({"status": "completed"})

    events = [event async for event in api._follow_queue(graph, {}, queue)]
    assert len(events) == 2
    assert '"running"' in events[0]
    assert '"completed"' in events[1]


async def test_follow_queue_recovers_from_timeout_when_checkpoint_is_terminal() -> None:
    """A queue that missed the terminal event must still end via the checkpoint."""
    import asyncio

    queue: asyncio.Queue[Any] = asyncio.Queue()
    graph = _FakeFollowGraph({"status": "failed"})
    # Nothing queued: every get() times out (1s) and the checkpoint says failed.
    events = [event async for event in api._follow_queue(graph, {}, queue)]
    assert events == []
    assert graph.get_state_calls >= 1


async def test_follow_queue_survives_nonterminal_timeouts(monkeypatch: pytest.MonkeyPatch) -> None:
    """Non-terminal checkpoint snapshots must not end the stream prematurely."""
    import asyncio

    real_wait_for = asyncio.wait_for

    async def _fast_wait(awaitable: Any, timeout: float) -> Any:
        # Collapse the 1s idle timeout so the test stays fast.
        return await real_wait_for(awaitable, timeout=0.01)

    monkeypatch.setattr(api.asyncio, "wait_for", _fast_wait)

    queue: asyncio.Queue[Any] = asyncio.Queue()
    scripted = [{"status": "running"}, {"status": "completed"}]

    class _FlakySnapshotGraph:
        async def aget_state(self, config: Any) -> _FakeSnapshot:
            values = scripted.pop(0) if scripted else {"status": "completed"}
            return _FakeSnapshot(values)

    # The queue stays empty: the stream survives a running-status timeout and only
    # ends when the checkpoint flips to a terminal status.
    events = [event async for event in api._follow_queue(_FlakySnapshotGraph(), {}, queue)]
    assert events == []
    assert not scripted


async def test_follow_queue_empty_chunk_does_not_stop_the_stream() -> None:
    import asyncio

    queue: asyncio.Queue[Any] = asyncio.Queue()
    graph = _FakeFollowGraph({"status": "completed"})
    await queue.put({})
    await queue.put({"status": "completed"})
    events = [event async for event in api._follow_queue(graph, {}, queue)]
    assert len(events) == 2


def test_events_serves_live_queue_with_terminal_chunk(
    client: TestClient,
) -> None:
    """A pre-seeded live queue is drained by _follow_queue (the /events live path)."""
    task_id = _create_task(client)
    queue = api._task_queues[task_id]
    # Simulate a run that finished between the queue lookup and the stream start.
    queue.put_nowait({"status": "completed"})
    response = client.get(f"/tasks/{task_id}/events")
    assert response.status_code == 200
    assert "completed" in response.text


async def test_stream_run_survives_persistence_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    """When even aupdate_state fails, the failure must still reach the SSE queue."""

    class _BrokenGraph:
        async def astream(self, graph_input: Any, config: Any, stream_mode: str) -> Any:
            raise RuntimeError("stream boom")
            yield {}  # pragma: no cover - makes astream an async generator

        async def aupdate_state(self, config: Any, values: Any) -> None:
            raise RuntimeError("checkpoint store down")

    monkeypatch.setattr(api, "_graph", _BrokenGraph())
    api._task_queues.clear()
    queue = api._task_queue("persist-fail-task")
    await api._stream_run("persist-fail-task", {"task_id": "persist-fail-task"})
    # The terminal failure was pushed into the queue despite the persistence error.
    assert not queue.empty()
    chunk = queue.get_nowait()
    assert chunk["status"] == "failed"
    assert chunk["error"] == "stream boom"
    # Terminal status released the queue.
    assert "persist-fail-task" not in api._task_queues

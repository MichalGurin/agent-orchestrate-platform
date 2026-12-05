"""End-to-end scenario tests driving the REAL orchestration graph through the API.

Every external boundary (LLM backends, MCP tools, the CrewAI crew, GitHub and the
CMS output directory) is faked, while the LangGraph orchestration, the HITL
pause/resume plumbing, the SSE endpoints and the FastAPI layer are the real thing.
Each test walks one full usage scenario from task creation to terminal status.
"""

import time
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver

from core.state import EditorOutput, ResearchOutput, ReviewVerdict, SEOOutput
from lanes.code import pr_agent as pr_agent_module
from lanes.content import crew_node as crew_node_module
from tools.mcp_client import MCPToolRegistry
from ui import api

TIMEOUT_SECONDS = 30.0
FAKE_PR_URL = "https://github.com/org/repo/pull/1"


class _FakeCrewOutput:
    def __init__(self, pydantic: Any) -> None:
        self.pydantic = pydantic


class _FakeCrewTask:
    """Crew task stub: only ``.output`` is read by the crew node."""

    def __init__(self, pydantic: Any = None, raw: str = "") -> None:
        self.output = SimpleNamespace(pydantic=pydantic, raw=raw)


class _FakeCrew:
    def __init__(self) -> None:
        self.tasks = [
            _FakeCrewTask(pydantic=ResearchOutput(findings=["finding"], sources=["source"])),
            _FakeCrewTask(raw="# Draft article"),
            _FakeCrewTask(
                pydantic=SEOOutput(
                    title_tag="Title",
                    meta_description="Description",
                    keywords=["kw"],
                    readability_score=80,
                )
            ),
        ]

    def kickoff(self) -> _FakeCrewOutput:
        return _FakeCrewOutput(EditorOutput(final_article="# E2E article", score=88, notes=[]))


class _CrewRecorder:
    """Stand-in for ``build_content_crew`` recording every assembly call."""

    def __init__(self) -> None:
        self.builds: list[dict[str, Any]] = []

    def build(self, topic: str, brand_voice: str, revision_note: str = "") -> _FakeCrew:
        self.builds.append(
            {"topic": topic, "brand_voice": brand_voice, "revision_note": revision_note}
        )
        return _FakeCrew()


class _PrRecorder:
    """Stand-in for ``github_create_pr`` recording every PR creation call."""

    def __init__(self) -> None:
        self.calls: list[dict[str, str]] = []

    def __call__(self, repo: str, branch: str, title: str, body: str) -> str:
        self.calls.append({"repo": repo, "branch": branch, "title": title, "body": body})
        return FAKE_PR_URL


@pytest.fixture()
def e2e(monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> Any:
    """Serve the API against the real graph with every external boundary faked."""
    monkeypatch.setenv("SANDBOX_ROOT", str(tmp_path / "sandbox"))

    async def _no_tools() -> list[Any]:
        return []

    async def _noop() -> None:
        return None

    # The coder must not spawn a real MCP subprocess, and the lifespan hook of the
    # TestClient context must not either.
    monkeypatch.setattr(MCPToolRegistry, "get_tools", _no_tools)
    monkeypatch.setattr(api.MCPToolRegistry, "startup", classmethod(lambda cls: _noop()))
    monkeypatch.setattr(api.MCPToolRegistry, "shutdown", classmethod(lambda cls: _noop()))

    crews = _CrewRecorder()
    monkeypatch.setattr(crew_node_module, "build_content_crew", crews.build)
    prs = _PrRecorder()
    monkeypatch.setattr(pr_agent_module, "github_create_pr", prs)

    api._task_queues.clear()
    monkeypatch.setattr(api, "_graph", api.build_graph(InMemorySaver()))
    with TestClient(api.app) as client:
        yield SimpleNamespace(client=client, crews=crews, prs=prs, sandbox=tmp_path / "sandbox")


def _create_task(e2e: Any, task_type: str, prompt: str = "do the thing") -> str:
    response = e2e.client.post("/tasks", json={"task_type": task_type, "user_prompt": prompt})
    assert response.status_code == 200
    return str(response.json()["task_id"])


def _wait_for_status(e2e: Any, task_id: str, status: str) -> dict[str, Any]:
    deadline = time.monotonic() + TIMEOUT_SECONDS
    last: dict[str, Any] = {}
    while time.monotonic() < deadline:
        response = e2e.client.get(f"/tasks/{task_id}")
        assert response.status_code == 200
        last = response.json()
        if last.get("status") == status:
            return last
        time.sleep(0.05)
    raise AssertionError(f"task never reached {status!r}, last state: {last}")


def _post_approval(e2e: Any, task_id: str, payload: dict[str, Any]) -> Any:
    """POST an approval, retrying while the run is still in flight (409).

    The approval endpoint answers 409 until the graph has actually parked at the
    HITL gate again: the checkpoint reports ``awaiting_approval`` one superstep
    before the interrupt is registered, and a resumed (modify) run re-executes
    its lane before the next gate. Retrying models a client submitting the
    decision as soon as the task is genuinely approvable.
    """
    deadline = time.monotonic() + TIMEOUT_SECONDS
    while True:
        response = e2e.client.post(f"/tasks/{task_id}/approval", json=payload)
        if response.status_code != 409 or time.monotonic() >= deadline:
            return response
        time.sleep(0.05)


def test_code_lane_happy_path_creates_pr_after_approval(e2e: Any) -> None:
    """Full code-lane walk: pause at the gate, approve, PR created, run completed."""
    task_id = _create_task(e2e, "code", "add a health endpoint")
    state = _wait_for_status(e2e, task_id, "awaiting_approval")
    assert state["task_type"] == "code"
    # The paused run keeps its queue alive for post-approval SSE followers.
    assert task_id in api._task_queues

    decision = _post_approval(e2e, task_id, {"decision": "approve"})
    assert decision.status_code == 200

    final = _wait_for_status(e2e, task_id, "completed")
    assert final["pr_url"] == FAKE_PR_URL
    assert e2e.prs.calls == [
        {
            "repo": "",
            "branch": f"agent/{task_id}",
            "title": "Agent-generated changes",
            "body": f"Automated pull request for task {task_id}.",
        }
    ]
    # The queue is released once terminal, and late SSE clients get a replay.
    assert task_id not in api._task_queues
    replay = e2e.client.get(f"/tasks/{task_id}/events")
    assert replay.status_code == 200
    assert "completed" in replay.text


def test_code_lane_rejection_fails_before_any_pr(e2e: Any) -> None:
    """Rejecting at the gate must terminate the run without touching GitHub."""
    task_id = _create_task(e2e, "code")
    _wait_for_status(e2e, task_id, "awaiting_approval")

    rejection = _post_approval(e2e, task_id, {"decision": "reject"})
    assert rejection.status_code == 200
    final = _wait_for_status(e2e, task_id, "failed")

    assert final["error"] == "User rejected output"
    assert e2e.prs.calls == []


def test_code_lane_failed_review_sends_the_code_back_to_the_coder(
    e2e: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failing auto-review loops through the coder once, then the pass reaches the gate."""
    verdicts = [
        ReviewVerdict(passed=False, score=50, issues=["missing tests"], suggestions=["add tests"]),
        ReviewVerdict(passed=True, score=90),
    ]

    class _ScriptedStructured:
        def __init__(self) -> None:
            self.index = 0

        async def ainvoke(self, prompt: Any, config: Any = None) -> ReviewVerdict:
            verdict = verdicts[min(self.index, len(verdicts) - 1)]
            self.index += 1
            return verdict

    scripted = _ScriptedStructured()

    class _ScriptedReviewerLLM:
        def with_structured_output(self, schema: type) -> _ScriptedStructured:
            return scripted

    coder_calls = {"count": 0}

    class _RecordingCoderLLM:
        def bind_tools(self, tools: Any) -> "_RecordingCoderLLM":
            return self

        async def ainvoke(self, messages: Any, config: Any = None) -> AIMessage:
            coder_calls["count"] += 1
            return AIMessage(content="fake response")

    import lanes.code.coder as coder_module
    import lanes.code.reviewer as reviewer_module

    monkeypatch.setattr(
        reviewer_module, "get_langchain_llm", lambda *args, **kwargs: _ScriptedReviewerLLM()
    )
    monkeypatch.setattr(
        coder_module, "get_langchain_llm", lambda *args, **kwargs: _RecordingCoderLLM()
    )

    task_id = _create_task(e2e, "code")
    state = _wait_for_status(e2e, task_id, "awaiting_approval")

    # The coder ran twice (initial + one rework) and the reviewer twice (fail, then pass).
    assert coder_calls["count"] == 2
    assert scripted.index == 2
    assert state["task_type"] == "code"


def test_content_lane_happy_path_publishes_after_approval(e2e: Any) -> None:
    """Full content-lane walk: crew, pause, approve, article published to the sandbox."""
    task_id = _create_task(e2e, "content", "write about caching")
    _wait_for_status(e2e, task_id, "awaiting_approval")
    assert e2e.crews.builds[0]["topic"] == "write about caching"

    approval = _post_approval(e2e, task_id, {"decision": "approve"})
    assert approval.status_code == 200
    final = _wait_for_status(e2e, task_id, "completed")

    assert final["final_article"] == "# E2E article"
    assert final["editor_score"] == 88
    # publisher_node writes through publish_markdown: {SANDBOX_ROOT}/{task_id}.md
    articles = list(e2e.sandbox.glob("*.md")) if e2e.sandbox.exists() else []
    assert len(articles) == 1
    assert articles[0].name == f"{task_id}.md"
    text = articles[0].read_text(encoding="utf-8")
    assert "# E2E article" in text
    assert "title:" in text


def test_content_lane_modify_reruns_the_crew_with_feedback(e2e: Any) -> None:
    """A modify decision sends the article back through the crew with the human feedback."""
    task_id = _create_task(e2e, "content")
    _wait_for_status(e2e, task_id, "awaiting_approval")
    assert len(e2e.crews.builds) == 1

    decision = _post_approval(e2e, task_id, {"decision": "modify", "feedback": "make it punchier"})
    assert decision.status_code == 200

    # The resumed graph re-runs the crew and pauses at the gate again.
    deadline = time.monotonic() + TIMEOUT_SECONDS
    while len(e2e.crews.builds) < 2 and time.monotonic() < deadline:
        time.sleep(0.05)
    assert len(e2e.crews.builds) == 2
    assert "make it punchier" in e2e.crews.builds[1]["revision_note"]

    approval = _post_approval(e2e, task_id, {"decision": "approve"})
    assert approval.status_code == 200
    final = _wait_for_status(e2e, task_id, "completed")
    assert final["final_article"] == "# E2E article"


def test_content_lane_rejection_fails_before_publishing(e2e: Any) -> None:
    """Rejecting the content lane must not publish anything."""
    task_id = _create_task(e2e, "content")
    _wait_for_status(e2e, task_id, "awaiting_approval")

    rejection = _post_approval(e2e, task_id, {"decision": "reject"})
    assert rejection.status_code == 200
    final = _wait_for_status(e2e, task_id, "failed")

    assert final["error"] == "User rejected output"
    assert final["published_path"] is None
    assert not e2e.sandbox.exists() or not any(e2e.sandbox.rglob("*.md"))

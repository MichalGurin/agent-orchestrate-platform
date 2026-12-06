"""AppTest-driven tests for the Streamlit dashboard and its UI components.

The dashboard is executed for real through ``streamlit.testing.v1.AppTest``;
the only boundary replaced is ``urllib.request.urlopen`` (patched at the
module attribute level, which the script picks up at call time regardless of
its own exec namespace).

Note: ``time.sleep`` must NOT be patched globally — Streamlit's own test
harness polls with ``time.sleep`` and a no-op sleep deadlocks the runner.
The dashboard's 2s polling backoff is left intact; only the tests that
actually traverse the in-flight branch pay for it.
"""

import json
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any, Self

import pytest
from streamlit.testing.v1 import AppTest

from ui import dashboard

DASHBOARD_PATH = str(Path(__file__).resolve().parent.parent / "ui" / "dashboard.py")
API_BASE = "http://localhost:8000"

COMPLETED_TASK: dict[str, Any] = {
    "task_id": "task-done",
    "status": "completed",
    "task_type": "content",
    "final_article": "# The Article\n\nBody text",
    "editor_score": 91,
    "pr_url": None,
    "published_path": "/sandbox/task-done.md",
    "error": None,
    "tokens_strata": 1234,
    "tokens_ollama": 56,
    "latency_ms": 4321.5,
    "estimated_cloud_savings_usd": 0.031,
}

FAILED_TASK: dict[str, Any] = {
    "task_id": "task-fail",
    "status": "failed",
    "task_type": "code",
    "error": "graph exploded",
}

# A content task whose article was generated but whose publisher_node failed:
# the run is failed while final_article is still present in the state.
FAILED_CONTENT_TASK: dict[str, Any] = {
    "task_id": "task-fail-publish",
    "status": "failed",
    "task_type": "content",
    "final_article": "# Draft Article\n\nGenerated but never published",
    "pr_url": None,
    "published_path": None,
    "error": "publish_markdown exploded",
}

APPROVAL_TASK: dict[str, Any] = {
    "task_id": "task-gate",
    "status": "awaiting_approval",
    "task_type": "code",
}

RUNNING_TASK: dict[str, Any] = {"task_id": "task-run", "status": "running", "task_type": "code"}


class _FakeResponse:
    """Minimal stand-in for the urlopen context-manager response."""

    def __init__(self, payload: dict[str, Any]) -> None:
        self._payload = payload

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def read(self) -> bytes:
        return json.dumps(self._payload).encode("utf-8")


class _FakeAPI:
    """Scriptable ``urlopen`` replacement recording every dashboard call."""

    def __init__(self, handler: Callable[[str, str, Any], dict[str, Any]]) -> None:
        self._handler = handler
        self.calls: list[tuple[str, str, Any]] = []

    def __call__(self, request: Any, timeout: float = 30) -> _FakeResponse:
        payload_in = json.loads(request.data.decode("utf-8")) if request.data else None
        self.calls.append((request.method, request.full_url, payload_in))
        return _FakeResponse(self._handler(request.method, request.full_url, payload_in))

    def gets(self, path_suffix: str) -> list[tuple[str, str, Any]]:
        return [c for c in self.calls if c[0] == "GET" and c[1].endswith(path_suffix)]


def _install_api(
    monkeypatch: pytest.MonkeyPatch, handler: Callable[[str, str, Any], dict[str, Any]]
) -> _FakeAPI:
    fake = _FakeAPI(handler)
    monkeypatch.setattr(urllib.request, "urlopen", fake)
    return fake


def _run_app(
    monkeypatch: pytest.MonkeyPatch,
    handler: Callable[[str, str, Any], dict[str, Any]],
    session_state: dict[str, Any] | None = None,
) -> tuple[AppTest, _FakeAPI]:
    """Run the dashboard once with the scripted API; returns (AppTest, fake)."""
    fake = _install_api(monkeypatch, handler)
    at = AppTest.from_file(DASHBOARD_PATH, default_timeout=30)
    if session_state:
        for key, value in session_state.items():
            at.session_state[key] = value
    at.run()
    return at, fake


# ------------------------------------------------------------------ API glue


def test_api_request_builds_json_post(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}

    def _fake_urlopen(request: Any, timeout: float = 30) -> _FakeResponse:
        captured["url"] = request.full_url
        captured["method"] = request.method
        captured["data"] = request.data
        captured["headers"] = dict(request.headers)
        captured["timeout"] = timeout
        return _FakeResponse({"ok": True})

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)
    assert dashboard._api_request("POST", "/tasks", {"a": 1}) == {"ok": True}
    assert captured["url"] == f"{API_BASE}/tasks"
    assert captured["method"] == "POST"
    assert json.loads(captured["data"]) == {"a": 1}  # type: ignore[union-attr]
    assert captured["headers"]["Content-type"] == "application/json"
    assert captured["timeout"] == 30


def test_api_request_get_sends_no_payload(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}

    def _fake_urlopen(request: Any, timeout: float = 30) -> _FakeResponse:
        captured["method"] = request.method
        captured["data"] = request.data
        return _FakeResponse({})

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)
    dashboard._api_request("GET", "/tasks/abc")
    assert captured["method"] == "GET"
    assert captured["data"] is None


def test_wrapper_helpers_shape_the_requests(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _install_api(monkeypatch, lambda method, url, data: {"status": "running"})
    dashboard.create_task("code", "do it")
    dashboard.get_task("t1")
    dashboard.submit_approval("t1", "modify", "tighten it")
    assert fake.calls[0] == (
        "POST",
        f"{API_BASE}/tasks",
        {"task_type": "code", "user_prompt": "do it"},
    )
    assert fake.calls[1] == ("GET", f"{API_BASE}/tasks/t1", None)
    assert fake.calls[2] == (
        "POST",
        f"{API_BASE}/tasks/t1/approval",
        {"decision": "modify", "feedback": "tighten it"},
    )


# ---------------------------------------------------------------- main flows


def test_dashboard_renders_form_and_submits_new_task(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fresh session: form renders, Submit task creates the run and lands on results."""
    gets = {"count": 0}

    def handler(method: str, url: str, data: Any) -> dict[str, Any]:
        if method == "POST":
            assert url == f"{API_BASE}/tasks"
            assert data == {"task_type": "code", "user_prompt": "build me something"}
            return {"task_id": "task-new", "status": "pending"}
        gets["count"] += 1
        return COMPLETED_TASK

    at, fake = _run_app(monkeypatch, handler)
    assert not at.exception
    assert at.title[0].value == "Agent Platform"
    assert at.selectbox[0].options == ["code", "content"]
    assert at.text_area[0].placeholder == "Describe the task for the agent..."
    assert [b.label for b in at.button] == ["Submit task"]

    at.text_area[0].set_value("build me something")
    at.button[0].click()
    at.run()

    assert not at.exception
    assert at.session_state["task_id"] == "task-new"
    assert at.session_state["task"]["status"] == "completed"
    # The pending task was polled once and resolved to the terminal state.
    assert gets["count"] == 1
    assert fake.calls[0][0] == "POST"
    assert any("Task completed successfully." in s.value for s in at.success)
    assert any("The Article" in md.value for md in at.markdown)


def test_dashboard_empty_prompt_still_submits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A blank prompt falls back to ('code', '') and still creates a task."""

    def handler(method: str, url: str, data: Any) -> dict[str, Any]:
        if method == "POST":
            assert data == {"task_type": "code", "user_prompt": ""}
            return {"task_id": "task-blank", "status": "completed"}
        return COMPLETED_TASK

    at, _fake = _run_app(monkeypatch, handler)
    at.button[0].click()
    at.run()
    assert not at.exception
    assert at.session_state["task_id"] == "task-blank"


def test_dashboard_approval_modify_shows_feedback_field(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    at, _fake = _run_app(
        monkeypatch,
        lambda method, url, data: APPROVAL_TASK,
        session_state={"task_id": "task-gate", "task": APPROVAL_TASK},
    )
    assert not at.exception
    assert any("approval required" in w.value.lower() for w in at.warning)
    assert at.radio[0].options == ["approve", "reject", "modify"]
    # Feedback field only appears for the modify decision.
    assert len(at.text_area) == 0
    at.radio[0].set_value("modify")
    at.run()
    assert len(at.text_area) == 1
    assert at.text_area[0].key == "approval_feedback"


def test_dashboard_submits_modify_decision_with_feedback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def handler(method: str, url: str, data: Any) -> dict[str, Any]:
        if method == "POST":
            return {"task_id": "task-gate", "status": "running"}
        return COMPLETED_TASK

    at, fake = _run_app(
        monkeypatch,
        handler,
        session_state={"task_id": "task-gate", "task": APPROVAL_TASK},
    )
    at.radio[0].set_value("modify")
    at.run()
    at.text_area[0].set_value("tighten it")
    submit = next(b for b in at.button if b.label == "Submit decision")
    submit.click()
    at.run()

    assert not at.exception
    approvals = [c for c in fake.calls if c[1].endswith("/approval")]
    assert approvals == [
        (
            "POST",
            f"{API_BASE}/tasks/task-gate/approval",
            {"decision": "modify", "feedback": "tighten it"},
        )
    ]
    # After the decision the dashboard shows the completed results.
    assert at.session_state["task"]["status"] == "completed"
    assert any("Task completed successfully." in s.value for s in at.success)


def test_dashboard_submits_approve_decision(monkeypatch: pytest.MonkeyPatch) -> None:
    def handler(method: str, url: str, data: Any) -> dict[str, Any]:
        if method == "POST":
            return {"task_id": "task-gate", "status": "running"}
        return dict(COMPLETED_TASK, pr_url="https://github.com/org/repo/pull/1")

    at, fake = _run_app(
        monkeypatch,
        handler,
        session_state={"task_id": "task-gate", "task": APPROVAL_TASK},
    )
    # Default radio selection is the first option: approve.
    submit = next(b for b in at.button if b.label == "Submit decision")
    submit.click()
    at.run()

    assert not at.exception
    approvals = [c for c in fake.calls if c[1].endswith("/approval")]
    assert approvals == [
        ("POST", f"{API_BASE}/tasks/task-gate/approval", {"decision": "approve", "feedback": None})
    ]
    assert any("Pull request created" in s.value for s in at.success)


def test_dashboard_handles_already_resuming_approval(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def handler(method: str, url: str, data: Any) -> dict[str, Any]:
        if method == "POST":
            raise urllib.error.HTTPError(url, 409, "Conflict", None, None)
        return COMPLETED_TASK

    at, fake = _run_app(
        monkeypatch,
        handler,
        session_state={"task_id": "task-gate", "task": APPROVAL_TASK},
    )
    submit = next(b for b in at.button if b.label == "Submit decision")
    submit.click()
    at.run()

    assert not at.exception
    assert any("already being processed" in i.value for i in at.info)
    assert len([c for c in fake.calls if c[1].endswith("/approval")]) == 1
    assert any("Article published" in s.value for s in at.success)


def test_dashboard_renders_results_and_cost_when_completed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    at, _fake = _run_app(
        monkeypatch,
        lambda method, url, data: COMPLETED_TASK,
        session_state={"task_id": "task-done", "task": COMPLETED_TASK},
    )
    assert not at.exception
    assert any("Task completed successfully." in s.value for s in at.success)
    assert any("Article published" in s.value for s in at.success)
    assert any("The Article" in md.value for md in at.markdown)
    labels = [m.label for m in at.metric]
    assert labels == [
        "Tokens via Strata",
        "Tokens via Ollama",
        "Latency (ms)",
        "Est. cloud savings (USD)",
    ]
    strata = at.metric[labels.index("Tokens via Strata")]
    assert strata.value == "1234"
    assert at.metric[labels.index("Est. cloud savings (USD)")].value == "0.031"


def test_dashboard_renders_pr_link_for_code_lane(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    task = dict(COMPLETED_TASK, pr_url="https://github.com/org/repo/pull/9")
    at, _fake = _run_app(
        monkeypatch,
        lambda method, url, data: task,
        session_state={"task_id": "task-done", "task": task},
    )
    assert not at.exception
    assert any("Pull request created" in s.value for s in at.success)
    assert [lb.label for lb in at.link_button] == ["View pull request"]


def test_dashboard_renders_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    at, _fake = _run_app(
        monkeypatch,
        lambda method, url, data: FAILED_TASK,
        session_state={"task_id": "task-fail", "task": FAILED_TASK},
    )
    assert not at.exception
    assert any("graph exploded" in e.value for e in at.error)
    # No PR and no article yet: render_results falls back to the info branch.
    assert any("No external side effect output" in i.value for i in at.info)


def test_dashboard_failed_publish_does_not_claim_article_published(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression: a failed publisher must never be labeled "Article published".

    The content lane writes ``final_article`` before the HITL gate, so a run whose
    ``publisher_node`` failed still carries the article in state. The dashboard
    must surface the failure and present the article as an explicitly unpublished
    draft — the success label is reserved for completed tasks.
    """
    at, _fake = _run_app(
        monkeypatch,
        lambda method, url, data: FAILED_CONTENT_TASK,
        session_state={"task_id": "task-fail-publish", "task": FAILED_CONTENT_TASK},
    )
    assert not at.exception
    # The run failure is surfaced by the progress component ...
    assert any("Task failed: publish_markdown exploded" in e.value for e in at.error)
    # ... and the article is explicitly labeled as NOT published.
    assert not any("Article published" in s.value for s in at.success)
    assert any("generated but NOT published" in e.value for e in at.error)
    # The generated draft is still rendered so the user can salvage it.
    assert any("Draft Article" in md.value for md in at.markdown)


def test_dashboard_failed_task_with_pr_url_does_not_claim_success(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The symmetric case: side-effect output on a non-completed task is a warning.

    render_results labels output by the task's real status, so a failed task that
    somehow carries a pr_url gets a warning instead of the "Pull request created"
    success — the link itself remains available.
    """
    task = dict(FAILED_TASK, pr_url="https://github.com/org/repo/pull/2")
    at, _fake = _run_app(
        monkeypatch,
        lambda method, url, data: task,
        session_state={"task_id": "task-fail", "task": task},
    )
    assert not at.exception
    assert not any("Pull request created" in s.value for s in at.success)
    assert any("pull request was created" in w.value for w in at.warning)
    assert [lb.label for lb in at.link_button] == ["View pull request"]


def test_dashboard_polls_in_flight_task_then_reruns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A running task polls the API and reruns until the checkpoint flips."""
    gets = {"count": 0}

    def handler(method: str, url: str, data: Any) -> dict[str, Any]:
        gets["count"] += 1
        if gets["count"] <= 2:
            return RUNNING_TASK
        return COMPLETED_TASK

    at, fake = _run_app(
        monkeypatch,
        handler,
        session_state={"task_id": "task-run", "task": RUNNING_TASK},
    )
    assert not at.exception
    # Two in-flight passes (poll at the top + poll before the rerun), then done.
    assert gets["count"] == 3
    assert fake.gets("/tasks/task-run")
    assert at.session_state["task"]["status"] == "completed"

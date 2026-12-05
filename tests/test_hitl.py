"""Unit tests for the HITL approval gate and post-approval routing."""

from core import hitl


def _state(**overrides: object) -> dict:
    base: dict = {
        "task_type": "code",
        "user_prompt": "add feature",
        "task_id": "task-1",
        "status": "awaiting_approval",
        "human_revision_iterations": 0,
        "max_human_revisions": 2,
        "total_iterations": 1,
        "approval_decision": None,
        "human_feedback": None,
    }
    base.update(overrides)  # type: ignore[arg-type]
    return base


def test_prepare_approval_records_the_pause_before_the_gate_interrupts() -> None:
    result = hitl.prepare_approval(_state(status="running"))
    assert result == {"status": "awaiting_approval"}


def test_prepare_approval_keeps_failed_runs_failed() -> None:
    result = hitl.prepare_approval(_state(status="failed"))
    assert result == {"status": "failed"}


def test_failed_status_short_circuits_to_reject_without_interrupt(monkeypatch) -> None:
    def _fail(*args, **kwargs):
        raise AssertionError("interrupt() must not be called for failed runs")

    monkeypatch.setattr(hitl, "interrupt", _fail)
    result = hitl.approval_gate(_state(status="failed"))
    assert result["approval_decision"] == "reject"


def test_approve_routes_code_lane_to_pr(monkeypatch) -> None:
    monkeypatch.setattr(hitl, "interrupt", lambda payload: {"decision": "approve"})
    state = _state(task_type="code", files_modified=["src/main.py"])
    result = hitl.approval_gate(state)
    assert result["approval_decision"] == "approve"
    assert result["status"] == "running"
    assert hitl.route_after_approval({**state, "approval_decision": "approve"}) == "pr"


def test_approve_routes_content_lane_to_publisher(monkeypatch) -> None:
    monkeypatch.setattr(hitl, "interrupt", lambda payload: {"decision": "approve"})
    state = _state(task_type="content", editor_score=80)
    assert hitl.route_after_approval({**state, "approval_decision": "approve"}) == "publisher"


def test_reject_marks_run_failed_and_routes_to_end(monkeypatch) -> None:
    monkeypatch.setattr(hitl, "interrupt", lambda payload: {"decision": "reject"})
    state = _state()
    result = hitl.approval_gate(state)
    assert result["approval_decision"] == "reject"
    assert result["status"] == "failed"
    assert result["error"] == "User rejected output"
    assert hitl.route_after_approval({**state, "approval_decision": "reject"}) == "end"


def test_modify_within_limits_increments_human_revision(monkeypatch) -> None:
    monkeypatch.setattr(hitl, "interrupt", lambda payload: {"decision": "modify", "feedback": "please refactor"})
    state = _state(human_revision_iterations=1)
    result = hitl.approval_gate(state)
    assert result["approval_decision"] == "modify"
    assert result["human_feedback"] == "please refactor"
    assert result["human_revision_iterations"] == 2
    assert result["status"] == "running"


def test_modify_over_max_human_revisions_fails_run(monkeypatch) -> None:
    monkeypatch.setattr(hitl, "interrupt", lambda payload: {"decision": "modify", "feedback": "fix"})
    state = _state(human_revision_iterations=2)
    result = hitl.approval_gate(state)
    assert result["status"] == "failed"
    assert result["error"] == "Maximum human revision iterations reached."
    assert hitl.route_after_approval({**state, "approval_decision": "modify"}) == "coder"


def test_modify_blocked_by_global_iteration_cap(monkeypatch) -> None:
    monkeypatch.setattr(hitl, "interrupt", lambda payload: {"decision": "modify", "feedback": "fix"})
    state = _state(total_iterations=hitl.GLOBAL_MAX_ITERATIONS)
    result = hitl.approval_gate(state)
    assert result["status"] == "failed"
    assert result["error"] == "Maximum human revision iterations reached."


def test_modify_returns_to_code_lane_or_content_crew() -> None:
    code_state = _state(task_type="code", approval_decision="modify", human_revision_iterations=1)
    assert hitl.route_after_approval(code_state) == "coder"

    content_state = _state(task_type="content", approval_decision="modify", human_revision_iterations=1)
    assert hitl.route_after_approval(content_state) == "content_crew"

"""Unit tests for the top-level LangGraph orchestration graph."""

from langgraph.checkpoint.memory import InMemorySaver

from core import graph as graph_module
from core.state import ReviewVerdict


def _fake_router(state: dict) -> dict:
    return {"task_type": state.get("task_type") or "code", "status": "running"}


def _fake_planner(state: dict) -> dict:
    return {"planned_tasks": ["task-1"], "status": "running"}


def _fake_coder(state: dict) -> dict:
    return {
        "generated_code": "print('hi')",
        "files_modified": ["src/main.py"],
        "status": "running",
    }


def _fake_reviewer(state: dict) -> dict:
    return {
        "review_verdict": ReviewVerdict(passed=True, score=95),
        "auto_review_iterations": state.get("auto_review_iterations", 0) + 1,
        "status": "awaiting_approval",
    }


def _fake_failing_reviewer(state: dict) -> dict:
    return {
        "review_verdict": ReviewVerdict(passed=False, score=40, issues=["bug found"], suggestions=["fix"]),
        "auto_review_iterations": state.get("auto_review_iterations", 0) + 1,
        "status": "running",
    }


def _fake_approval(state: dict) -> dict:
    return {"approval_decision": "approve", "status": "running"}


def _fake_pr(state: dict) -> dict:
    return {"pr_url": "https://github.com/org/repo/pull/1", "status": "completed"}


def _fake_content_crew(state: dict) -> dict:
    return {
        "final_article": "# Article",
        "editor_score": 88,
        "status": "awaiting_approval",
    }


def _fake_publisher(state: dict) -> dict:
    task_id = state.get("task_id") or "task-1"
    return {"published_path": f"articles/{task_id}.md", "status": "completed"}


async def test_code_lane_full_run_reaches_pr_after_approval(monkeypatch) -> None:
    monkeypatch.setattr(graph_module, "router_node", _fake_router)
    monkeypatch.setattr(graph_module, "planner_node", _fake_planner)
    monkeypatch.setattr(graph_module, "coder_node", _fake_coder)
    monkeypatch.setattr(graph_module, "reviewer_node", _fake_reviewer)
    monkeypatch.setattr(graph_module, "approval_gate", _fake_approval)
    monkeypatch.setattr(graph_module, "pr_node", _fake_pr)

    app = graph_module.build_graph(InMemorySaver())
    result = await app.ainvoke(
        {
            "task_type": "code",
            "user_prompt": "add feature",
            "task_id": "task-1",
            "status": "pending",
        },
        config={"configurable": {"thread_id": "test-code-lane"}},
    )
    assert result["pr_url"] == "https://github.com/org/repo/pull/1"
    assert result["status"] == "completed"


async def test_content_lane_full_run_reaches_publisher_after_approval(monkeypatch) -> None:
    monkeypatch.setattr(graph_module, "router_node", _fake_router)
    monkeypatch.setattr(graph_module, "content_crew_node", _fake_content_crew)
    monkeypatch.setattr(graph_module, "approval_gate", _fake_approval)
    monkeypatch.setattr(graph_module, "publisher_node", _fake_publisher)

    app = graph_module.build_graph(InMemorySaver())
    result = await app.ainvoke(
        {
            "task_type": "content",
            "user_prompt": "write about caching",
            "task_id": "task-2",
            "status": "pending",
        },
        config={"configurable": {"thread_id": "test-content-lane"}},
    )
    assert result["published_path"] == "articles/task-2.md"
    assert result["status"] == "completed"


async def test_code_lane_critic_loop_rejects_then_reaches_pr(monkeypatch) -> None:
    monkeypatch.setattr(graph_module, "router_node", _fake_router)
    monkeypatch.setattr(graph_module, "planner_node", _fake_planner)
    monkeypatch.setattr(graph_module, "coder_node", _fake_coder)
    monkeypatch.setattr(graph_module, "reviewer_node", _fake_failing_reviewer)
    monkeypatch.setattr(graph_module, "approval_gate", _fake_approval)
    monkeypatch.setattr(graph_module, "pr_node", _fake_pr)

    app = graph_module.build_graph(InMemorySaver())
    result = await app.ainvoke(
        {
            "task_type": "code",
            "user_prompt": "add feature",
            "task_id": "task-3",
            "status": "pending",
            "auto_review_iterations": 1,
            "max_auto_reviews": 3,
            "total_iterations": 0,
        },
        config={"configurable": {"thread_id": "test-critic-loop"}},
    )
    # Failing review -> coder -> reviewer (auto-review budget exhausted) -> approval -> PR -> END
    assert result["pr_url"] == "https://github.com/org/repo/pull/1"
    assert result["status"] == "completed"

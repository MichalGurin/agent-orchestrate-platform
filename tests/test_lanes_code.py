"""Unit tests for the code-lane graph nodes: planner, coder, reviewer and PR agent."""

from typing import Any

import pytest
from langchain_core.messages import AIMessage, ToolMessage

from core.state import PlatformState, ReviewVerdict
from lanes.code.coder import coder_node
from lanes.code.planner import planner_node
from lanes.code.pr_agent import pr_node
from lanes.code.reviewer import reviewer_node
from tools.mcp_client import MCPToolRegistry

FAKE_PR_URL = "https://github.com/org/repo/pull/42"


def _base_state(**overrides: Any) -> PlatformState:
    state: PlatformState = {
        "task_type": "code",
        "user_prompt": "add a health endpoint",
        "task_id": "task-1",
    }
    state.update(overrides)  # type: ignore[arg-type]
    return state


async def test_planner_node_returns_trimmed_tasks_and_running_status() -> None:
    result = await planner_node(_base_state())
    # The conftest fake returns PlannedTasks(tasks=["fake task"]).
    assert result["planned_tasks"] == ["fake task"]
    assert result["status"] == "running"
    assert result["tokens_strata"] > 0
    assert result["latency_ms"] >= 0.0


class _FakeTool:
    """Minimal tool stub matching the MCPToolRegistry element contract."""

    def __init__(self, name: str, output: str = "tool output") -> None:
        self.name = name
        self.output = output
        self.calls: list[Any] = []

    async def ainvoke(self, args: Any) -> str:
        self.calls.append(args)
        return self.output


class _ScriptedToolLLM:
    """LLM stub that emits one tool call round, then a final answer."""

    def __init__(self) -> None:
        self.prompts: list[Any] = []
        self._round = 0

    def bind_tools(self, tools: Any) -> "_ScriptedToolLLM":
        return self

    async def ainvoke(self, messages: Any, config: Any = None) -> AIMessage:
        self.prompts.append(messages)
        self._round += 1
        if self._round == 1:
            return AIMessage(
                content="",
                tool_calls=[{"name": "web_search", "args": {"query": "q"}, "id": "call-1"}],
            )
        return AIMessage(content="app.py path=src/app.py\ndef health():\n    return {}\n")


async def test_coder_node_runs_tool_call_loop_then_writes_files(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SANDBOX_ROOT", str(tmp_path / "sandbox"))
    tool = _FakeTool("web_search")

    async def _tools() -> list[_FakeTool]:
        return [tool]

    monkeypatch.setattr(MCPToolRegistry, "get_tools", _tools)

    llm = _ScriptedToolLLM()
    import lanes.code.coder as coder_module

    monkeypatch.setattr(coder_module, "get_langchain_llm", lambda *args, **kwargs: llm)

    result = await coder_node(_base_state(planned_tasks=["task a"], repo_context="ctx"))

    # The tool was invoked once and its result fed back as a ToolMessage.
    assert tool.calls == [{"query": "q"}]
    second_prompt = llm.prompts[1]
    assert isinstance(second_prompt[-1], ToolMessage)
    assert second_prompt[-1].content == "tool output"  # type: ignore[union-attr]
    assert result["generated_code"].startswith("app.py path=")
    assert result["files_modified"] == ["src/app.py"]
    # Initial run (no human revision): auto-review counter ticks.
    assert result["total_iterations"] == 1
    assert result["auto_review_iterations"] == 1
    written = tmp_path / "sandbox" / "task-1" / "src" / "app.py"
    assert written.read_text(encoding="utf-8") == "def health():\n    return {}\n"


async def test_coder_node_includes_review_and_human_feedback_in_prompt(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SANDBOX_ROOT", str(tmp_path / "sandbox"))

    async def _no_tools() -> list[Any]:
        return []

    monkeypatch.setattr(MCPToolRegistry, "get_tools", _no_tools)

    class _CapturingLLM:
        def __init__(self) -> None:
            self.messages: Any = None

        def bind_tools(self, tools: Any) -> "_CapturingLLM":
            return self

        async def ainvoke(self, messages: Any, config: Any = None) -> AIMessage:
            self.messages = messages
            return AIMessage(content="x.py path=x.py\n# x\n")

    llm = _CapturingLLM()
    import lanes.code.coder as coder_module

    monkeypatch.setattr(coder_module, "get_langchain_llm", lambda *args, **kwargs: llm)

    verdict = ReviewVerdict(passed=False, score=40, issues=["missing tests"], suggestions=[])
    result = await coder_node(
        _base_state(
            review_verdict=verdict,
            human_feedback="please add logging",
            auto_review_iterations=2,
        )
    )

    human_prompt = str(llm.messages[1].content)
    assert "missing tests" in human_prompt
    assert "please add logging" in human_prompt
    assert "Automated review issues" in human_prompt
    assert "Human reviewer feedback" in human_prompt
    # Human revisions do NOT tick the auto-review counter and clear the feedback.
    assert result["auto_review_iterations"] == 2
    assert result["human_feedback"] is None
    assert result["total_iterations"] == 1


async def test_reviewer_node_pass_and_fail_branches() -> None:
    result = await reviewer_node(_base_state(generated_code="code", auto_review_iterations=1))
    assert isinstance(result["review_verdict"], ReviewVerdict)
    assert result["review_verdict"].passed is True
    # Verdict passed -> the graph proceeds to the human gate.
    assert result["status"] == "awaiting_approval"
    assert result["auto_review_iterations"] == 2

    # FakeStructuredOutput always returns passed=True, so the "running" branch is
    # exercised end-to-end in tests/test_e2e.py with a scripted failing verdict.
    assert result["tokens_strata"] > 0


async def test_pr_node_creates_pull_request_from_state(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[str, str]] = []

    def _fake_create_pr(repo: str, branch: str, title: str, body: str) -> str:
        calls.append({"repo": repo, "branch": branch, "title": title, "body": body})
        return FAKE_PR_URL

    import lanes.code.pr_agent as pr_agent_module

    monkeypatch.setattr(pr_agent_module, "github_create_pr", _fake_create_pr)

    result = await pr_node(_base_state(repo_url="org/repo"))
    assert result == {"pr_url": FAKE_PR_URL, "status": "completed"}
    assert calls == [
        {
            "repo": "org/repo",
            "branch": "agent/task-1",
            "title": "Agent-generated changes",
            "body": "Automated pull request for task task-1.",
        }
    ]


async def test_pr_node_tolerates_missing_repo_url(monkeypatch: pytest.MonkeyPatch) -> None:
    def _fake_create_pr(repo: str, branch: str, title: str, body: str) -> str:
        return FAKE_PR_URL

    import lanes.code.pr_agent as pr_agent_module

    monkeypatch.setattr(pr_agent_module, "github_create_pr", _fake_create_pr)
    result = await pr_node(_base_state())
    assert result["pr_url"] == FAKE_PR_URL
    assert result["status"] == "completed"

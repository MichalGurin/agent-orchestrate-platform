"""Unit tests for the async code generation node."""

from typing import Any

from langchain_core.messages import AIMessage

from lanes.code import coder as coder_module
from tools.mcp_client import MCPToolRegistry


def _fake_llm(content: str) -> Any:
    class FakeLLM:
        def bind_tools(self, tools: Any) -> "FakeLLM":
            return self

        async def ainvoke(self, messages: Any, config: Any = None) -> AIMessage:
            return AIMessage(content=content)

    return FakeLLM()


def _state(**overrides: Any) -> dict:
    base: dict[str, Any] = {
        "task_type": "code",
        "user_prompt": "add feature",
        "task_id": "task-1",
        "shared_memory": "",
        "repo_context": "",
        "repo_url": "org/repo",
        "planned_tasks": ["task-1"],
        "review_verdict": None,
        "human_feedback": None,
    }
    base.update(overrides)
    return base


async def test_coder_writes_generated_files_into_sandbox(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("SANDBOX_ROOT", str(tmp_path / "sandbox"))
    monkeypatch.setattr(coder_module, "get_langchain_llm", lambda *args, **kwargs: _fake_llm("ok\napp.py path=src/app.py\nprint('hi')\n"))
    async def _fake_get_tools() -> list:
        return []

    monkeypatch.setattr(MCPToolRegistry, "get_tools", _fake_get_tools)

    result = await coder_module.coder_node(_state())

    assert result["files_modified"] == ["src/app.py"]
    assert (tmp_path / "sandbox" / "task-1" / "src" / "app.py").read_text(encoding="utf-8") == "print('hi')\n"
    assert result["generated_code"].startswith("ok")
    assert result["auto_review_iterations"] == 1
    assert result["total_iterations"] == 1
    assert result["human_feedback"] is None


async def test_coder_skips_auto_review_counter_for_human_revision(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("SANDBOX_ROOT", str(tmp_path / "sandbox"))
    monkeypatch.setattr(coder_module, "get_langchain_llm", lambda *args, **kwargs: _fake_llm("ok\napp.py path=src/app.py\nprint('hi')\n"))
    async def _fake_get_tools() -> list:
        return []

    monkeypatch.setattr(MCPToolRegistry, "get_tools", _fake_get_tools)

    result = await coder_module.coder_node(_state(human_feedback="please refactor the naming"))

    assert result["auto_review_iterations"] == 0
    assert result["total_iterations"] == 1

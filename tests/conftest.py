"""Shared pytest fixtures: mocked LLM backends and test checkpointer."""

from typing import Any

import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver

from core.state import EditorOutput, ResearchOutput, ReviewVerdict, RouteDecision, SEOOutput
from lanes.code.planner import PlannedTasks


class FakeStructuredOutput:
    """Stand-in for `BaseChatModel.with_structured_output` returning deterministic fakes."""

    def __init__(self, schema: type) -> None:
        self._schema = schema

    async def ainvoke(self, prompt: Any, config: Any = None) -> Any:
        if self._schema is RouteDecision:
            return RouteDecision(task_type="code", reasoning="fake decision")
        if self._schema is ReviewVerdict:
            return ReviewVerdict(passed=True, score=90)
        if self._schema is PlannedTasks:
            return PlannedTasks(tasks=["fake task"])
        if self._schema is ResearchOutput:
            return ResearchOutput(findings=["finding"], sources=["source"])
        if self._schema is SEOOutput:
            return SEOOutput(title_tag="Title", meta_description="Description", keywords=["kw"], readability_score=80)
        if self._schema is EditorOutput:
            return EditorOutput(final_article="# Article", score=85, notes=[])
        return None


class FakeChatModel:
    """Minimal fake LangChain chat model with tool binding and structured output support."""

    def bind_tools(self, tools: Any) -> "FakeChatModel":
        return self

    def with_structured_output(self, schema: type) -> FakeStructuredOutput:
        return FakeStructuredOutput(schema)

    async def ainvoke(self, messages: Any, config: Any = None) -> AIMessage:
        return AIMessage(content="fake response")


@pytest.fixture(autouse=True)
def fake_llm_backends(monkeypatch: pytest.MonkeyPatch) -> None:
    """Point every LLM-backed module at in-memory fakes so unit tests never hit a network."""
    for module_name in (
        "core.router",
        "lanes.code.coder",
        "lanes.code.planner",
        "lanes.code.reviewer",
    ):
        monkeypatch.setattr(f"{module_name}.get_langchain_llm", lambda *args, **kwargs: FakeChatModel())


@pytest.fixture
def checkpointer() -> InMemorySaver:
    """LangGraph checkpointer backed by in-memory state."""
    return InMemorySaver()

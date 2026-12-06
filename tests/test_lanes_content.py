"""Unit tests for the content lane: crew assembly, crew node and publisher node."""

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from core.state import EditorOutput, ResearchOutput, SEOOutput
from lanes.content.crew_node import content_crew_node
from lanes.content.publisher import publisher_node

_DEFAULT_EDITOR = EditorOutput(final_article="# Article", score=90, notes=[])


class _FakeCrewTask:
    def __init__(self, pydantic: Any = None, raw: str = "") -> None:
        self.output = SimpleNamespace(pydantic=pydantic, raw=raw)


class _FakeCrew:
    """Crew stub mimicking the CrewOutput / tasks shape read by the crew node."""

    def __init__(
        self,
        editor: EditorOutput | None = _DEFAULT_EDITOR,
    ) -> None:
        self.pydantic = editor
        self.tasks = [
            _FakeCrewTask(pydantic=ResearchOutput(findings=["f1"], sources=["s1"])),
            _FakeCrewTask(raw="# Draft"),
            _FakeCrewTask(
                pydantic=SEOOutput(
                    title_tag="Tag", meta_description="Desc", keywords=["k"], readability_score=70
                )
            ),
        ]

    def kickoff(self) -> "_FakeCrew":
        return self


async def test_content_crew_node_maps_crew_outputs_into_state() -> None:
    crew = _FakeCrew()
    import lanes.content.crew_node as crew_node_module

    original_build = crew_node_module.build_content_crew
    crew_node_module.build_content_crew = lambda **kwargs: crew  # type: ignore[assignment]
    try:
        result = await content_crew_node(
            {
                "task_type": "content",
                "user_prompt": "write about caching",
                "task_id": "task-1",
            }
        )
    finally:
        crew_node_module.build_content_crew = original_build  # type: ignore[assignment]

    assert result["final_article"] == "# Article"
    assert result["editor_score"] == 90
    assert result["draft"] == "# Draft"
    assert isinstance(result["research_findings"], ResearchOutput)
    assert result["research_findings"].findings == ["f1"]
    assert isinstance(result["seo_metadata"], SEOOutput)
    assert result["seo_metadata"].title_tag == "Tag"
    assert result["total_iterations"] == 1
    assert result["human_feedback"] is None
    assert result["tokens_strata"] > 0


async def test_content_crew_node_passes_revision_note_into_crew_build() -> None:
    captured: dict[str, Any] = {}

    def _build(topic: str, brand_voice: str, revision_note: str = "") -> _FakeCrew:
        captured.update(
            {"topic": topic, "brand_voice": brand_voice, "revision_note": revision_note}
        )
        return _FakeCrew()

    import lanes.content.crew_node as crew_node_module

    original_build = crew_node_module.build_content_crew
    crew_node_module.build_content_crew = _build  # type: ignore[assignment]
    try:
        result = await content_crew_node(
            {
                "task_type": "content",
                "user_prompt": "topic here",
                "task_id": "task-1",
                "shared_memory": "brand voice X",
                "human_feedback": "be concise",
            }
        )
    finally:
        crew_node_module.build_content_crew = original_build  # type: ignore[assignment]

    assert captured["topic"] == "topic here"
    assert captured["brand_voice"] == "brand voice X"
    assert "be concise" in captured["revision_note"]
    assert result["human_feedback"] is None


async def test_content_crew_node_fails_when_editor_output_missing() -> None:
    crew = _FakeCrew(editor=None)
    import lanes.content.crew_node as crew_node_module

    original_build = crew_node_module.build_content_crew
    crew_node_module.build_content_crew = lambda **kwargs: crew  # type: ignore[assignment]
    try:
        result = await content_crew_node(
            {
                "task_type": "content",
                "user_prompt": "topic",
                "task_id": "task-1",
                "total_iterations": 1,
            }
        )
    finally:
        crew_node_module.build_content_crew = original_build  # type: ignore[assignment]

    assert result["status"] == "failed"
    assert "EditorOutput" in str(result["error"])
    assert result["total_iterations"] == 2


async def test_publisher_node_writes_article_with_title(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SANDBOX_ROOT", str(tmp_path / "sandbox"))
    seo = SEOOutput(title_tag="My Title", meta_description="d", keywords=[], readability_score=50)
    result = await publisher_node(
        {
            "task_type": "content",
            "user_prompt": "topic",
            "task_id": "task-1",
            "final_article": "# Final\n\nBody",
            "seo_metadata": seo,
        }
    )
    assert result["status"] == "completed"
    published = result["published_path"]
    assert published.endswith("task-1.md")
    text = Path(published).read_text(encoding="utf-8")
    assert "title: My Title" in text
    assert "# Final" in text


async def test_publisher_node_defaults_title_and_content(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SANDBOX_ROOT", str(tmp_path / "sandbox"))
    result = await publisher_node(
        {"task_type": "content", "user_prompt": "topic", "task_id": "task-2"}
    )
    text = Path(result["published_path"]).read_text(encoding="utf-8")
    assert "title: Untitled" in text
    assert result["status"] == "completed"


def test_build_content_crew_assembles_four_agents_and_tasks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Integration test: real task factories wired with Agent/Crew/LLM boundaries stubbed."""
    from lanes.content import crew as crew_module

    created_agents: list[Any] = []

    class _FakeAgent:
        def __init__(self, **kwargs: Any) -> None:
            self.role = kwargs.get("role")
            created_agents.append(self)

    created_crews: list[Any] = []

    class _FakeCrewClass:
        def __init__(self, **kwargs: Any) -> None:
            self.agents = kwargs.get("agents")
            self.tasks = kwargs.get("tasks")
            created_crews.append(self)

    monkeypatch.setattr(crew_module, "Agent", _FakeAgent)
    monkeypatch.setattr(crew_module, "Crew", _FakeCrewClass)
    monkeypatch.setattr(crew_module, "get_crewai_llm", lambda *args, **kwargs: object())

    # The real task factories build crewai Task objects; stub them with sentinels so
    # the crew assembly (roles, wiring, process) is what gets asserted here. The
    # factories themselves are covered by test_content_task_factories_bind_prompts_and_schemas.
    built_tasks: list[Any] = []

    def _make_task(description: str, agent: Any) -> Any:
        task = SimpleNamespace(description=description, agent=agent)
        built_tasks.append(task)
        return task

    monkeypatch.setattr(
        crew_module, "research_task", lambda a, t, revision_note="": _make_task(t, a)
    )
    monkeypatch.setattr(
        crew_module, "writing_task", lambda a, r, t, revision_note="": _make_task(t, a)
    )
    monkeypatch.setattr(crew_module, "seo_task", lambda a, w: _make_task("seo", a))
    monkeypatch.setattr(crew_module, "editing_task", lambda a, w, s: _make_task("edit", a))

    crew = crew_module.build_content_crew("topic", "voice", revision_note="note")
    assert crew is created_crews[0]
    assert [a.role for a in created_agents] == ["Researcher", "Writer", "SEO Specialist", "Editor"]
    assert len(crew.tasks) == 4
    assert [t.description for t in crew.tasks] == ["topic", "topic", "seo", "edit"]
    assert len(built_tasks) == 4


def test_search_tool_is_accepted_by_crewai_agent() -> None:
    """The researcher tool must use CrewAI's BaseTool schema, not LangChain's."""
    from crewai import Agent

    from tools.search_tools import crew_search_tool

    agent = Agent(
        role="Researcher",
        goal="Research the requested topic",
        backstory="Gather factual information from reliable sources.",
        tools=[crew_search_tool],
    )
    assert agent.tools == [crew_search_tool]


def test_content_task_factories_bind_prompts_and_schemas() -> None:
    """Direct unit tests for the crew task factories."""
    from crewai import Task

    from lanes.content.tasks import editing_task, research_task, seo_task, writing_task

    research = research_task(None, "caching", revision_note="extra note")
    assert isinstance(research, Task)
    assert "Research the topic: caching" in research.description
    assert "extra note" in research.description

    writing = writing_task(None, research, "caching", revision_note="revise")
    assert "1500-word markdown article" in writing.description
    assert writing.context == [research]

    seo = seo_task(None, writing)
    assert seo.output_pydantic.__name__ == "SEOOutput"
    assert seo.context == [writing]

    editing = editing_task(None, writing, seo)
    assert editing.output_pydantic.__name__ == "EditorOutput"
    assert editing.context == [writing, seo]

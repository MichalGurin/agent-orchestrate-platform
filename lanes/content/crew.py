"""CrewAI crew definition assembling the content lane agents and tasks."""

from crewai import Agent, Crew, Process

from core.model_router import get_crewai_llm
from lanes.content.prompts import (
    EDITOR_PROMPT,
    RESEARCHER_PROMPT,
    SEO_PROMPT,
    WRITER_PROMPT,
)
from lanes.content.tasks import editing_task, research_task, seo_task, writing_task
from tools.search_tools import crew_search_tool


def build_content_crew(topic: str, brand_voice: str, revision_note: str = "") -> Crew:
    """Assemble the sequential researcher -> writer -> seo -> editor crew."""
    llm_heavy = get_crewai_llm("writer", temperature=0.3)
    llm_light = get_crewai_llm("seo", temperature=0.2)

    researcher = Agent(
        role="Researcher",
        goal=f"Gather comprehensive, factual information about: {topic}",
        backstory=RESEARCHER_PROMPT,
        llm=llm_heavy,
        tools=[crew_search_tool],
        allow_delegation=False,
    )
    writer = Agent(
        role="Writer",
        goal="Write a compelling, well-structured technical article based on research",
        backstory=f"{WRITER_PROMPT} {brand_voice}",
        llm=llm_heavy,
        allow_delegation=False,
    )
    seo_agent = Agent(
        role="SEO Specialist",
        goal="Optimize the article metadata for search engines",
        backstory=SEO_PROMPT,
        llm=llm_light,
        allow_delegation=False,
    )
    editor = Agent(
        role="Editor",
        goal="Final quality check: grammar, tone, factual accuracy, readability",
        backstory=f"{EDITOR_PROMPT} {brand_voice}",
        llm=llm_heavy,
        allow_delegation=False,
    )

    research = research_task(researcher, topic, revision_note=revision_note)
    drafting = writing_task(writer, research, topic, revision_note=revision_note)
    search = seo_task(seo_agent, drafting)
    review = editing_task(editor, drafting, search)

    return Crew(
        agents=[researcher, writer, seo_agent, editor],
        tasks=[research, drafting, search, review],
        process=Process.sequential,
        memory=False,
        verbose=True,
    )

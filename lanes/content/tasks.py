"""Task definitions for the content lane crew, bound to structured output schemas."""

from crewai import Task
from crewai.agents.agent_builder.base_agent import BaseAgent

from core.state import EditorOutput, ResearchOutput, SEOOutput


def research_task(agent: BaseAgent, topic: str, revision_note: str = "") -> Task:
    """Research the topic and return structured findings with sources."""
    return Task(
        description=f"Research the topic: {topic}. Return structured findings with source URLs.{revision_note}",
        expected_output="Structured findings and sources",
        agent=agent,
        output_pydantic=ResearchOutput,
    )


def writing_task(agent: BaseAgent, research: Task, topic: str, revision_note: str = "") -> Task:
    """Write the markdown article based on the research findings."""
    return Task(
        description=f"Write a 1500-word markdown article based on the research findings.{revision_note}",
        expected_output="Markdown article with H1, H2 sections, and inline citations",
        agent=agent,
        context=[research],
    )


def seo_task(agent: BaseAgent, writing: Task) -> Task:
    """Generate SEO metadata for the drafted article."""
    return Task(
        description="Generate SEO metadata (title tag, meta description, keywords, readability score).",
        expected_output="Structured SEO metadata",
        agent=agent,
        context=[writing],
        output_pydantic=SEOOutput,
    )


def editing_task(editor: BaseAgent, writing: Task, seo: Task) -> Task:
    """Review and polish the article into the final output."""
    return Task(
        description="Review and polish the article. Return the final markdown article, quality score (0-100), and notes.",
        expected_output="Final edited article and score",
        agent=editor,
        context=[writing, seo],
        output_pydantic=EditorOutput,
    )

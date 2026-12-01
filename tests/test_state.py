"""Unit tests for the platform state schema and Pydantic output models."""

import pytest
from pydantic import ValidationError

from core.state import EditorOutput, ResearchOutput, ReviewVerdict, RouteDecision, SEOOutput


def test_route_decision_accepts_known_task_types() -> None:
    assert RouteDecision(task_type="code", reasoning="needs implementation").task_type == "code"
    assert RouteDecision(task_type="content", reasoning="needs article").task_type == "content"


def test_route_decision_rejects_unknown_task_type() -> None:
    with pytest.raises(ValidationError):
        RouteDecision(task_type="docs", reasoning="unsupported task type")  # type: ignore[arg-type]


def test_review_verdict_score_is_bounded_to_0_100() -> None:
    ReviewVerdict(passed=True, score=0)
    ReviewVerdict(passed=False, score=100)
    with pytest.raises(ValidationError):
        ReviewVerdict(passed=True, score=101)
    with pytest.raises(ValidationError):
        ReviewVerdict(passed=True, score=-1)


def test_editor_output_requires_article_and_bounded_score() -> None:
    editor = EditorOutput(final_article="# Title", score=90, notes=["solid"])
    assert editor.final_article == "# Title"
    assert editor.score == 90
    assert editor.notes == ["solid"]
    with pytest.raises(ValidationError):
        EditorOutput(score=50, notes=[])  # type: ignore[call-arg]


def test_editor_output_rejects_score_out_of_bounds() -> None:
    with pytest.raises(ValidationError):
        EditorOutput(final_article="# Title", score=101)  # type: ignore[call-arg]


def test_research_output_defaults_to_empty_collections() -> None:
    research = ResearchOutput(findings=["finding"], sources=["source"])
    assert research.findings == ["finding"]
    assert research.sources == ["source"]


def test_seo_output_requires_core_fields() -> None:
    seo = SEOOutput(title_tag="Title", meta_description="Description", keywords=["kw"], readability_score=70)
    assert seo.title_tag == "Title"
    assert seo.meta_description == "Description"
    assert seo.keywords == ["kw"]
    assert seo.readability_score == 70

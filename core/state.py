"""Shared platform state schema for the agent platform."""

from typing import Literal, NotRequired, TypedDict

from pydantic import BaseModel, Field


class RouteDecision(BaseModel):
    task_type: Literal["code", "content"]
    reasoning: str


class ReviewVerdict(BaseModel):
    passed: bool
    score: int = Field(ge=0, le=100)
    issues: list[str] = Field(default_factory=list)
    suggestions: list[str] = Field(default_factory=list)


class ResearchOutput(BaseModel):
    findings: list[str] = Field(default_factory=list)
    sources: list[str] = Field(default_factory=list)


class SEOOutput(BaseModel):
    title_tag: str
    meta_description: str
    keywords: list[str] = Field(default_factory=list)
    readability_score: int


class EditorOutput(BaseModel):
    final_article: str
    score: int = Field(ge=0, le=100)
    notes: list[str] = Field(default_factory=list)


class PlatformState(TypedDict):
    """Runtime state shared across the router, lanes and HITL gate."""

    # Routing & shared memory
    task_type: Literal["code", "content"]
    user_prompt: str
    task_id: str
    shared_memory: NotRequired[str | None]
    # Code lane
    repo_url: NotRequired[str | None]
    repo_context: NotRequired[str | None]
    planned_tasks: NotRequired[list[str] | None]
    generated_code: NotRequired[str | None]
    files_modified: NotRequired[list[str] | None]
    review_verdict: NotRequired[ReviewVerdict | None]
    pr_url: NotRequired[str | None]
    # Content lane
    research_findings: NotRequired[ResearchOutput | None]
    draft: NotRequired[str | None]
    seo_metadata: NotRequired[SEOOutput | None]
    final_article: NotRequired[str | None]
    editor_score: NotRequired[int | None]
    published_path: NotRequired[str | None]
    # Shared control & telemetry (decoupled auto-review vs human-revision counters)
    auto_review_iterations: NotRequired[int]
    max_auto_reviews: NotRequired[int]
    human_revision_iterations: NotRequired[int]
    max_human_revisions: NotRequired[int]
    total_iterations: NotRequired[int]
    approval_decision: NotRequired[Literal["approve", "reject", "modify"] | None]
    human_feedback: NotRequired[str | None]
    tokens_strata: NotRequired[int]
    tokens_ollama: NotRequired[int]
    latency_ms: NotRequired[float]
    estimated_cloud_savings_usd: NotRequired[float]
    status: NotRequired[Literal["pending", "running", "awaiting_approval", "completed", "failed"]]
    error: NotRequired[str | None]
    created_at: NotRequired[str]
    updated_at: NotRequired[str]

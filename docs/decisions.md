# Decisions

## ADR-0001: LangGraph as outer orchestrator, CrewAI as inner orchestrator

The outer LangGraph state machine owns routing, iteration control and the HITL gate.
CrewAI owns role-based delegation within the content lane. This keeps the critical
control flow (loops, budgets, human gate) in one auditable place.

## ADR-0002: Strata MoE + Ollama hybrid inference

Heavy tasks (planner, coder, reviewer, researcher, writer, editor) run on Strata (MoE,
GPU 0) via an OpenAI-compatible endpoint; light tasks (router, seo, summarizer, formatter)
run on Ollama (dense, GPU 1). All inference is local-first.

## ADR-0003: Sandbox before HITL ordering

The HITL approval gate always runs before external side effects (GitHub PR creation,
CMS publishing) so a human approves the artifact before it leaves the platform.

## ADR-0004: Structured outputs on every LLM call

Every LLM response that feeds control flow is parsed through Pydantic models
(`RouteDecision`, `ReviewVerdict`, `ResearchOutput`, `SEOOutput`, `EditorOutput`).
Prompts live in versioned `prompts.py` modules.

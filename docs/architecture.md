# Architecture

## Overview

The platform orchestrates two workflow lanes behind a single LangGraph `StateGraph`.

```text
START -> ROUTER -> (planner | content_crew) -> ... -> HITL -> (PR | PUBLISH) -> END
```

## Lanes

### Code lane

`router` classifies the intent, then the graph runs:

`planner -> coder -> reviewer -> [approval | coder loop]`

The reviewer emits a structured `ReviewVerdict`; the loop is bounded by:

- auto review iterations (`max_auto_reviews`, default 3),
- human revisions (`max_human_revisions`, default 2),
- global iteration cap (`GLOBAL_MAX_ITERATIONS = 10`).

The HITL gate runs before the PR node so no external side effect happens without human approval.

### Content lane

`router` classifies the intent as `content`, then the CrewAI crew runs
(researcher -> writer -> seo -> editor), the editor emits a structured `EditorOutput`,
and the HITL gate runs before the publisher node writes the markdown article.

## Key components

- `core/state.py` — `PlatformState` TypedDict + Pydantic models for LLM outputs.
- `core/model_router.py` — hybrid Strata (GPU 0) / Ollama (GPU 1) client factory.
- `core/hitl.py` — interrupt-based approval gate and routing.
- `core/graph.py` — compiled `StateGraph`.
- `lanes/code/coder.py` — MCP tool loop + sandboxed file writes.
- `lanes/content/crew_node.py` — async CrewAI orchestration.
- `tools/repo_tools.py` — sandbox path resolution with traversal protection.

## Data flow

```text
FastAPI (/tasks) -> LangGraph run -> HITL interrupt -> human decision -> side effect
                    (code: PR via GitHub)   (content: publish markdown via CMS)
```

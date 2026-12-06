# agent-platform

Unified multi-agent system with two workflow lanes (code + content), orchestrated by
LangGraph, using CrewAI for role-based delegation in the content lane, running on a hybrid
local inference stack (Strata MoE expert-streaming + Ollama dense inference).

## Stack

- **Language**: Python 3.13
- **Outer orchestrator**: LangGraph (`StateGraph`, conditional edges, checkpointing, HITL interrupts)
- **Inner orchestration (content lane)**: CrewAI (`crewai[litellm]`)
- **Heavy LLM runtime**: Strata (MoE expert streaming on GPU 0, OpenAI-compatible `/v1` API)
- **Light LLM runtime**: Ollama (dense inference on GPU 1)
- **State persistence**: SQLite (dev) / Postgres 16 (prod)
- **Tooling**: MCP (stdio) tool server + `PyGithub` + Tavily/DuckDuckGo web search
- **Backend**: FastAPI + Uvicorn (graph engine, SSE, HITL) · **Frontend**: Streamlit (dashboard)
- **Quality gates**: `ruff`, `mypy --strict`, `pytest`

## Usage scenarios

### Code lane

Use this lane when a task should result in a proposed code change. For example, ask it to
add validation to a model or implement a small, well-scoped feature in a repository. The
planner breaks the request into work, the coder uses MCP tools to edit files in the task
sandbox, and the reviewer returns a structured `ReviewVerdict`.

```text
POST /tasks (task_type=code)
  -> planner -> coder -> reviewer
  -> human approval -> GitHub PR
```

Review and human revision loops are bounded. The human approval step happens before the
GitHub PR action; approving permits the PR action, rejecting ends the task, and requesting
modifications returns feedback to the code lane. GitHub credentials and a target repository
must be configured to create PRs.

### Content lane

Use this lane to draft a developer article from a topic or brief. For example, request an
article explaining local LLM caching and specify the intended audience or key points. The
CrewAI crew coordinates research, writing, SEO review, and editing, then returns a
structured `EditorOutput`.

```text
POST /tasks (task_type=content)
  -> researcher -> writer -> SEO -> editor
  -> human approval -> rendered Markdown in the task sandbox
```

The article is rendered with the Jinja2 template after approval. Rejecting ends the task;
requesting modifications sends feedback back through the content workflow. Web research
can use Tavily when configured, with DuckDuckGo as the fallback.

### Try a task through the API

Start the API and UI with `make docker-up`, then submit a task using the API. For example:

```bash
curl -X POST http://localhost:8000/tasks \
  -H 'Content-Type: application/json' \
  -d '{"task_type":"content","user_prompt":"Write a practical developer guide to local LLM caching."}'
```

Use the returned `task_id` to inspect progress with `GET /tasks/{task_id}` or stream updates
from `GET /tasks/{task_id}/events`. When the task reaches the human approval gate, submit
`approve`, `reject`, or `modify` to `POST /tasks/{task_id}/approval`. The request and response
shapes are documented in the [API reference](docs/api.md).

## Architecture

The FastAPI service starts and resumes task runs; LangGraph owns routing, state transitions,
iteration limits, and the human approval gate. Lane-specific workers produce an artifact,
which is only sent to a side-effect node after approval.

```mermaid
flowchart LR
    User[User / Streamlit UI] --> API[FastAPI]
    API --> Graph[LangGraph state graph]
    Graph --> Route{Task lane}
    Route -->|Code| Code[Planner → Coder → Reviewer]
    Route -->|Content| Crew[CrewAI: Researcher → Writer → SEO → Editor]
    Code --> Gate{Human approval}
    Crew --> Gate
    Gate -->|Modify| Revise[Bounded revision loop]
    Revise --> Route
    Gate -->|Reject| Stop[End task]
    Gate -->|Approve: code| PR[GitHub PR]
    Gate -->|Approve: content| Publish[Render Markdown]
    Graph <--> State[(Checkpointed state)]
    Code -. tools .-> MCP[MCP / sandbox tools]
    Crew -. research .-> Search[Tavily / DuckDuckGo]
    Code -. heavy inference .-> Strata[Strata]
    Crew -. heavy inference .-> Strata
    Graph -. light inference .-> Ollama[Ollama]
```

```mermaid
sequenceDiagram
    actor Human
    participant API as FastAPI
    participant Graph as LangGraph
    participant Lane as Code or content lane
    participant Effect as GitHub PR or Markdown publisher
    Human->>API: Submit task
    API->>Graph: Start run
    Graph->>Lane: Execute selected workflow
    Lane-->>Graph: Reviewable artifact
    Graph-->>Human: Pause at approval gate
    Human->>API: Approve, reject, or modify
    API->>Graph: Resume checkpoint
    alt Approved
        Graph->>Effect: Publish approved artifact
    else Modified
        Graph->>Lane: Revise with feedback
    else Rejected
        Graph-->>Human: End task without publishing
    end
```

See the [architecture notes](docs/architecture.md) for workflow limits and component
responsibilities.

## Architecture decisions

| Decision | Why it matters |
|---|---|
| [LangGraph outside, CrewAI inside](docs/decisions.md#adr-0001-langgraph-as-outer-orchestrator-crewai-as-inner-orchestrator) | Keeps routing, bounded loops, and approval control in one explicit state graph while using role delegation inside content generation. |
| [Hybrid local inference](docs/decisions.md#adr-0002-strata-moe--ollama-hybrid-inference) | Assigns heavier generation to Strata and lighter routing/formatting work to Ollama, keeping inference local-first. |
| [Approval before side effects](docs/decisions.md#adr-0003-sandbox-before-hitl-ordering) | Ensures a person reviews the artifact before a PR is created or content is published. |
| [Structured LLM outputs](docs/decisions.md#adr-0004-structured-outputs-on-every-llm-call) | Uses Pydantic models at control-flow boundaries to make routing and review decisions inspectable. |

The [decision log](docs/decisions.md) has the full rationale for each choice.

### Modes

- **Air-gapped**: fully local inference, markdown/git output only, no external calls.
- **Connected**: GitHub PR creation and web research (Tavily / DuckDuckGo) enabled via env.

## Layout

```text
agent-platform/
+-- core/       # State schema, model router, router, HITL gate, graph, memory, cost tracking
+-- lanes/      # Code lane (planner -> coder -> reviewer -> HITL -> PR) and content lane (CrewAI -> HITL -> publisher)
+-- tools/      # Repo sandbox, GitHub, search, CMS, MCP server & client
+-- tests/      # Unit + integration tests (LLM/GitHub/MCP mocked)
+-- ui/         # FastAPI engine + Streamlit dashboard
+-- infra/      # Dockerfiles & compose
+-- docs/       # Architecture, ADRs, setup, API docs
+-- models/     # Local GGUF weights (gitignored)
+-- output/     # Generated articles, sandboxed PR artifacts (gitignored)
```

## Running locally

### Full stack via Docker Compose (recommended)

```bash
make docker-up    # build & start strata, ollama, postgres, api, ui
make docker-down  # stop the stack
```

- API: http://localhost:8000 (docs: `/docs`, health: `/health`)
- UI: http://localhost:8501
- Strata: http://localhost:8080
- Ollama: http://localhost:11434

### Local development (without Docker)

```bash
make setup      # install Python deps; start Strata Qwen4 Compact + Ollama
make test       # run the test suite
make run-api   # uv run uvicorn ui.api:app --reload --port 8000
make run-ui     # uv run streamlit run ui/dashboard.py --server.port 8501
```

### Configuration

Make targets use `.env` when present, otherwise they fall back to `.env.example`. For a
personal configuration, copy the example to `.env` and replace the local API key and database
password placeholders. Add GitHub or search credentials only if needed. `.env` is ignored by
Git; never commit real credentials.

## Development

```bash
make setup        # install Python deps; start Strata Qwen4 Compact + Ollama
make test        # run the test suite
make docker-up   # start strata, ollama, postgres, api, ui
```

See [docs/](docs/) for the [API reference](docs/api.md), [setup guide](docs/setup.md),
[architecture notes](docs/architecture.md), and [decision log](docs/decisions.md).

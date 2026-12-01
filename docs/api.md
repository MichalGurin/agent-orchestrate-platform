# API Reference

FastAPI backend exposing the agent platform graph, server-sent events and human-in-the-loop endpoints.

## Endpoints

### `GET /health`

Liveness probe. Returns `{"status": "ok"}`.

### `POST /tasks`

Start a new agent run.

**Request body:**

```json
{
  "task_type": "code",
  "user_prompt": "Add input validation to the user model"
}
```

`task_type` is either `"code"` or `"content"`.

**Response:** `TaskResponse` with `task_id`, `status` (`pending` initially) and telemetry fields.

### `GET /tasks/{task_id}`

Read the latest checkpointed task state.

**Response:** `TaskResponse` with status, lane output (`pr_url` / `final_article` / `published_path` / `editor_score`) and telemetry (`tokens_strata`, `tokens_ollama`, `latency_ms`, `estimated_cloud_savings_usd`).

### `POST /tasks/{task_id}/approval`

Resume an interrupted task (HITL gate) with a decision.

**Request body:**

```json
{
  "decision": "approve | reject | modify",
  "feedback": "optional reviewer feedback"
}
```

- `approve` → route to the side-effect node (PR creation for code lane, publish for content lane).
- `reject` → mark the task failed.
- `modify` → feed feedback back into the lane (bounded by `max_human_revisions`).

### `GET /tasks/{task_id}/events`

Server-sent events stream (`text/event-stream`) of graph state updates for a task.

Each event has the shape:

```text
event: state
data: {"task_id": "...", "status": "...", ...}
```

The stream closes when the task reaches a terminal status (`completed` / `failed`).

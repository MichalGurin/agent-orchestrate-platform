# Setup

## Prerequisites

- Docker with the NVIDIA Container Toolkit (Strata on GPU 0, Ollama on GPU 1)
- Docker Compose
- uv (`curl -LsSf https://astral.sh/uv/install.sh | sh`)

## Local development

```bash
make setup        # uv python install 3.13 + uv sync --extra dev
make test        # run the test suite
make docker-up   # start strata, ollama, postgres, api, ui
```

## Configuration

Copy `.env.example` to `.env` and fill in the inference backends, database, GitHub and
search credentials. Secrets are never committed (see `.gitignore`).

## Running the stack

```bash
docker compose -f infra/docker-compose.yml up -d --build
```

- API: http://localhost:8000 (docs: /docs, health: /health)
- UI: http://localhost:8501
- Strata: http://localhost:8080
- Ollama: http://localhost:11434

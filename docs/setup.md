# Setup

## Prerequisites

- Docker with the NVIDIA Container Toolkit (Strata on GPU 0, Ollama on GPU 1)
- Docker Compose
- uv (`curl -LsSf https://astral.sh/uv/install.sh | sh`)

## Local development

```bash
make setup        # install Python deps; start Strata Qwen4 Compact + Ollama
make test        # run the test suite
make docker-up   # start strata, ollama, postgres, api, ui
```

## Configuration

Make targets use `.env` when present, otherwise they fall back to `.env.example`. For a
personal configuration, copy the example to `.env` and fill in the inference backends,
database, GitHub and search credentials. Secrets are never committed (see `.gitignore`).

## Running the stack

```bash
make docker-up
```

- API: http://localhost:8000 (docs: /docs, health: /health)
- UI: http://localhost:8501
- Strata: http://localhost:8080
- Ollama: http://localhost:11434

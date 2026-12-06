.PHONY: setup uv-sync setup-models run-api run-ui test docker-up docker-down models

COMPOSE_ENV_FILE ?= $(if $(wildcard .env),.env,.env.example)
COMPOSE = docker compose --env-file $(COMPOSE_ENV_FILE) -f infra/docker-compose.yml

setup: uv-sync setup-models

uv-sync:
	uv python install 3.13
	uv sync --extra dev

setup-models:
	$(COMPOSE) up -d strata ollama

run-api:
	uv run uvicorn ui.api:app --reload --port 8000

run-ui:
	uv run streamlit run ui/dashboard.py --server.port 8501

test:
	uv run pytest tests/ -v

docker-up:
	$(COMPOSE) up -d --build

docker-down:
	$(COMPOSE) down

models:
	@echo "--- Strata (GPU 0) ---"
	curl -s http://localhost:8080/v1/models
	@echo "\n--- Ollama (GPU 1) ---"
	$(COMPOSE) exec ollama ollama list

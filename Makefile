.PHONY: setup uv-sync setup-models run-api run-ui test evals docker-up docker-down models

setup: uv-sync setup-models

uv-sync:
	uv python install 3.13
	uv sync --extra dev

setup-models:
	mkdir -p models
	uv run huggingface-cli download Qwen/Qwen3.8-Flash-Next-GGUF --include "IQ4_XS.gguf" --local-dir models/
	docker compose -f infra/docker-compose.yml exec ollama ollama pull qwen3.5:9b

run-api:
	uv run uvicorn ui.api:app --reload --port 8000

run-ui:
	uv run streamlit run ui/dashboard.py --server.port 8501

test:
	uv run pytest tests/ -v

evals:
	uv run python evals/run_all.py

docker-up:
	docker compose -f infra/docker-compose.yml up -d --build

docker-down:
	docker compose -f infra/docker-compose.yml down

models:
	@echo "--- Strata (GPU 0) ---"
	curl -s http://localhost:8080/v1/models
	@echo "\n--- Ollama (GPU 1) ---"
	docker compose -f infra/docker-compose.yml exec ollama ollama list

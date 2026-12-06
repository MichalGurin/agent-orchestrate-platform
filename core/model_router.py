"""Hybrid inference backend routing: Strata (MoE, GPU 0) vs Ollama (dense, GPU 1)."""

import os

from crewai import LLM as CrewLLM
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI
from pydantic import SecretStr

HEAVY_TASKS = {"planner", "coder", "reviewer", "researcher", "writer", "editor"}
LIGHT_TASKS = {"router", "seo", "summarizer", "formatter"}


def is_heavy_task(task_type: str) -> bool:
    """Return True when the task is served by the heavy MoE model on GPU 0."""
    return task_type in HEAVY_TASKS


def get_model_name(task_type: str) -> str:
    """Return the concrete model name for the requested task type."""
    if is_heavy_task(task_type):
        return os.getenv("STRATA_MODEL", "qwen4-35b-a3b-compact")
    return os.getenv("OLLAMA_MODEL_LIGHT", "qwen3.5:9b")


def get_langchain_llm(
    task_type: str,
    temperature: float = 0.0,
    reasoning: bool = True,
) -> BaseChatModel:
    """Return a LangChain chat model routed to Strata (GPU 0) or Ollama (GPU 1)."""
    if is_heavy_task(task_type):
        return ChatOpenAI(
            model=get_model_name(task_type),
            base_url=os.getenv("STRATA_BASE_URL", "http://strata:8080/v1"),
            api_key=SecretStr(os.getenv("STRATA_API_KEY", "strata-local")),
            temperature=temperature,
            max_completion_tokens=12288,
            timeout=900.0,
            max_retries=2,
        )

    return ChatOllama(
        model=get_model_name(task_type),
        base_url=os.getenv("OLLAMA_BASE_URL", "http://ollama:11434"),
        temperature=temperature,
        reasoning=reasoning,
    )


def get_crewai_llm(task_type: str, temperature: float = 0.2) -> CrewLLM:
    """Return a CrewAI LiteLLM wrapper routed to Strata (GPU 0) or Ollama (GPU 1)."""
    model_name = get_model_name(task_type)
    if is_heavy_task(task_type):
        return CrewLLM(
            model=f"openai/{model_name}",
            base_url=os.getenv("STRATA_BASE_URL", "http://strata:8080/v1"),
            api_key=os.getenv("STRATA_API_KEY", "strata-local"),
            temperature=temperature,
            max_tokens=12288,
            timeout=900.0,
        )

    return CrewLLM(
        model=f"ollama/{model_name}",
        base_url=os.getenv("OLLAMA_BASE_URL", "http://ollama:11434"),
        temperature=temperature,
    )

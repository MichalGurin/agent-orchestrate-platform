"""Unit tests for the hybrid LLM model router."""

import pytest
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI

from core import model_router


def test_is_heavy_task_classifies_known_heavy_tasks() -> None:
    assert model_router.is_heavy_task("planner") is True
    assert model_router.is_heavy_task("coder") is True
    assert model_router.is_heavy_task("editor") is True
    assert model_router.is_heavy_task("router") is False
    assert model_router.is_heavy_task("seo") is False
    assert model_router.is_heavy_task("formatter") is False


def test_get_model_name_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("STRATA_MODEL", raising=False)
    monkeypatch.delenv("OLLAMA_MODEL_LIGHT", raising=False)
    assert model_router.get_model_name("coder") == "qwen4-35b-a3b-compact"
    assert model_router.get_model_name("router") == "qwen3.5:9b"


def test_get_model_name_honours_env_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("STRATA_MODEL", "Qwen3.8-Flash-Next-32B")
    monkeypatch.setenv("OLLAMA_MODEL_LIGHT", "qwen3.5:7b")
    assert model_router.get_model_name("coder") == "Qwen3.8-Flash-Next-32B"
    assert model_router.get_model_name("router") == "qwen3.5:7b"


def test_get_langchain_llm_routes_heavy_task_to_strata(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("STRATA_BASE_URL", "http://strata:8080/v1")
    llm = model_router.get_langchain_llm("coder")
    assert isinstance(llm, ChatOpenAI)
    assert llm.model == "qwen4-35b-a3b-compact"
    assert llm.openai_api_base == "http://strata:8080/v1"
    assert llm.temperature == 0.0
    assert llm.max_tokens == 12288
    assert llm.max_retries == 2


def test_get_langchain_llm_routes_light_task_to_ollama(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://ollama:11434")
    llm = model_router.get_langchain_llm("router", temperature=0.0, reasoning=False)
    assert isinstance(llm, ChatOllama)
    assert llm.model == "qwen3.5:9b"
    assert llm.base_url == "http://ollama:11434"
    assert llm.temperature == 0.0
    assert llm.reasoning is False


def test_get_crewai_llm_routes_heavy_task_to_strata(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("STRATA_BASE_URL", "http://strata:8080/v1")
    llm = model_router.get_crewai_llm("editor", temperature=0.2)
    assert llm.model == "qwen4-35b-a3b-compact"
    assert llm.api_key == "strata-local"
    assert llm.temperature == 0.2


def test_get_crewai_llm_routes_light_task_to_ollama(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://ollama:11434")
    llm = model_router.get_crewai_llm("seo", temperature=0.5)
    # CrewLLM strips the litellm provider prefix and appends /v1 to the base URL.
    assert llm.model == "qwen3.5:9b"
    assert str(llm.base_url) == "http://ollama:11434/v1"
    assert llm.temperature == 0.5


def test_get_crewai_llm_honours_env_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("STRATA_MODEL", "Qwen3.8-Flash-Next-32B")
    monkeypatch.setenv("STRATA_BASE_URL", "http://strata-alt:8080/v1")
    monkeypatch.setenv("STRATA_API_KEY", "secret-key")
    llm = model_router.get_crewai_llm("planner")
    assert llm.model == "Qwen3.8-Flash-Next-32B"
    assert llm.base_url == "http://strata-alt:8080/v1"
    assert llm.api_key == "secret-key"
    assert llm.temperature == 0.2  # default


def test_get_crewai_llm_light_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OLLAMA_MODEL_LIGHT", "qwen3.5:7b")
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://ollama-alt:11434")
    llm = model_router.get_crewai_llm("formatter")
    assert llm.model == "qwen3.5:7b"
    assert str(llm.base_url) == "http://ollama-alt:11434/v1"

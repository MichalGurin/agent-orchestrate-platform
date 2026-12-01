"""Unit tests for local token / latency / cloud-savings accounting."""

from typing import Any

from core.cost_tracker import CLOUD_EQUIV_PER_1M_TOKENS, _estimate_tokens, record_llm_usage


def _state(**overrides: Any) -> dict:
    base: dict[str, Any] = {
        "tokens_strata": 0,
        "tokens_ollama": 0,
        "latency_ms": 0.0,
        "estimated_cloud_savings_usd": 0.0,
    }
    base.update(overrides)
    return base


def test_estimate_tokens_rounds_down_to_at_least_one_token() -> None:
    assert _estimate_tokens("abcd") == 1
    assert _estimate_tokens("abcde") == 1


def test_record_llm_usage_accumulates_strata_telemetry() -> None:
    state = _state(tokens_strata=0, latency_ms=10.0, estimated_cloud_savings_usd=0.0)
    telemetry = record_llm_usage(
        state=state,
        backend="strata",
        prompt_text="abcd",
        completion_text="efgh",
        latency_ms=5.0,
    )
    # Two character-length-4 strings -> 2 estimated tokens for this call.
    assert telemetry["tokens_strata"] == 2
    assert telemetry["tokens_ollama"] == 0
    assert telemetry["latency_ms"] == 15.0
    assert telemetry["estimated_cloud_savings_usd"] == round((2 / 1_000_000) * CLOUD_EQUIV_PER_1M_TOKENS["strata"], 6)


def test_record_llm_usage_accumulates_ollama_telemetry_separately() -> None:
    state = _state()
    telemetry = record_llm_usage(
        state=state,
        backend="ollama",
        prompt_text="abcd",
        completion_text="efgh",
        latency_ms=2.0,
    )
    assert telemetry["tokens_ollama"] == 2
    assert telemetry["tokens_strata"] == 0
    assert telemetry["estimated_cloud_savings_usd"] == round((2 / 1_000_000) * CLOUD_EQUIV_PER_1M_TOKENS["ollama"], 6)


def test_record_llm_usage_accumulates_latency_and_savings_across_calls() -> None:
    state = _state(latency_ms=1.0, estimated_cloud_savings_usd=0.0)
    first = record_llm_usage(state=state, backend="strata", prompt_text="a", completion_text="b", latency_ms=1.0)
    second = record_llm_usage(state=first, backend="strata", prompt_text="a", completion_text="b", latency_ms=2.0)
    assert second["latency_ms"] == 4.0
    assert second["estimated_cloud_savings_usd"] > first["estimated_cloud_savings_usd"]


def test_cloud_equivalent_rates_are_defined_per_backend() -> None:
    assert CLOUD_EQUIV_PER_1M_TOKENS["strata"] == 2.50
    assert CLOUD_EQUIV_PER_1M_TOKENS["ollama"] == 0.15

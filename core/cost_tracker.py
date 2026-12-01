"""Local token / latency / cloud-savings accounting."""

from typing import Any, Literal

from core.state import PlatformState

# Reference cloud equivalent rates ($ per 1M tokens) to quantify local hardware savings.
CLOUD_EQUIV_PER_1M_TOKENS = {
    "strata": 2.50,  # Frontier reasoning/coding tier equivalent
    "ollama": 0.15,  # Fast classification/utility tier equivalent
}


def _estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4)


def record_llm_usage(
    state: PlatformState,
    backend: Literal["strata", "ollama"],
    prompt_text: str,
    completion_text: str,
    latency_ms: float,
) -> dict[str, Any]:
    """Accumulate local token counts, wall-clock latency, and cloud-equivalent savings."""
    tokens = _estimate_tokens(prompt_text) + _estimate_tokens(completion_text)
    tokens_strata = state.get("tokens_strata", 0) + (tokens if backend == "strata" else 0)
    tokens_ollama = state.get("tokens_ollama", 0) + (tokens if backend == "ollama" else 0)
    added_savings = (tokens / 1_000_000) * CLOUD_EQUIV_PER_1M_TOKENS[backend]
    return {
        "tokens_strata": tokens_strata,
        "tokens_ollama": tokens_ollama,
        "latency_ms": round(state.get("latency_ms", 0.0) + latency_ms, 2),
        "estimated_cloud_savings_usd": round(
            state.get("estimated_cloud_savings_usd", 0.0) + added_savings, 6
        ),
    }

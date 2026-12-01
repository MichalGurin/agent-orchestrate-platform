"""Shared memory loader (brand voice, codebase conventions)."""

from pathlib import Path
from typing import Literal

MEMORY_DIR = Path("docs/memory")


def load_shared_memory(task_type: Literal["code", "content"]) -> str:
    """Load persistent repo conventions or brand voice guidelines from disk."""
    filename = "code_conventions.md" if task_type == "code" else "brand_voice.md"
    path = MEMORY_DIR / filename
    if path.exists():
        return path.read_text(encoding="utf-8")
    if task_type == "code":
        return "Follow PEP 8, strict type annotations, and write unit tests for new functions."
    return "Write clear, authoritative, developer-focused technical prose with concrete examples."

"""Sandboxed repository file read/write tools with path-traversal enforcement."""

import os
import re
from pathlib import Path

FILE_BLOCK_PATTERN = re.compile(r"[a-zA-Z0-9_+-]*\s+path=([^\n]+)\n(.*)", re.DOTALL)


def resolve_sandbox_path(task_id: str, relative_path: str) -> Path:
    """Resolve a target path inside the task sandbox and block directory traversal."""
    sandbox_root = Path(os.getenv("SANDBOX_ROOT", "./output/sandbox")).resolve()
    task_root = (sandbox_root / task_id).resolve()
    if not task_root.is_relative_to(sandbox_root):
        raise ValueError(f"Invalid task_id outside sandbox: {task_id}")
    candidate = (task_root / relative_path.lstrip("/")).resolve()
    if not candidate.is_relative_to(task_root):
        raise ValueError(f"Path traversal blocked: {relative_path}")
    return candidate


def write_files_from_response(response_text: str, task_id: str) -> list[str]:
    """Parse path=... file blocks and write safely inside the task sandbox."""
    written: list[str] = []
    for rel_path, content in FILE_BLOCK_PATTERN.findall(response_text):
        clean_rel = rel_path.strip()
        target = resolve_sandbox_path(task_id, clean_rel)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        written.append(clean_rel)
    return written

"""Unit tests for the sandboxed repository file writer."""

import pytest

from tools.repo_tools import resolve_sandbox_path, write_files_from_response


def test_write_files_from_response_writes_declared_file(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("SANDBOX_ROOT", str(tmp_path / "sandbox"))
    response = "app.py path=src/app.py\ndef main():\n    pass\n"
    written = write_files_from_response(response, task_id="task-1")
    assert written == ["src/app.py"]
    target = tmp_path / "sandbox" / "task-1" / "src" / "app.py"
    assert target.read_text(encoding="utf-8") == "def main():\n    pass\n"


def test_write_files_from_response_blocks_path_traversal(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("SANDBOX_ROOT", str(tmp_path / "sandbox"))
    response = "evil.py path=../../evil.py\nraise RuntimeError()\n"
    with pytest.raises(ValueError, match="Path traversal blocked"):
        write_files_from_response(response, task_id="task-1")
    assert not (tmp_path / "evil.py").exists()


def test_resolve_sandbox_path_rejects_task_id_traversal(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("SANDBOX_ROOT", str(tmp_path / "sandbox"))
    with pytest.raises(ValueError, match="Invalid task_id outside sandbox"):
        resolve_sandbox_path("../evil", "src/main.py")


def test_resolve_sandbox_path_allows_nested_path_inside_task(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("SANDBOX_ROOT", str(tmp_path / "sandbox"))
    target = resolve_sandbox_path("task-1", "src/main.py")
    assert target == tmp_path / "sandbox" / "task-1" / "src" / "main.py"

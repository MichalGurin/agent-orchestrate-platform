"""Unit tests for the shared memory loader."""

from core import memory


def test_load_shared_memory_returns_code_fallback_when_no_file(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(memory, "MEMORY_DIR", tmp_path)
    assert memory.load_shared_memory("code") == (
        "Follow PEP 8, strict type annotations, and write unit tests for new functions."
    )


def test_load_shared_memory_returns_content_fallback_when_no_file(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(memory, "MEMORY_DIR", tmp_path)
    assert "developer-focused technical prose" in memory.load_shared_memory("content")


def test_load_shared_memory_reads_existing_code_conventions(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(memory, "MEMORY_DIR", tmp_path)
    conventions = tmp_path / "code_conventions.md"
    conventions.write_text("Always add type annotations.", encoding="utf-8")
    assert memory.load_shared_memory("code") == "Always add type annotations."


def test_load_shared_memory_reads_existing_brand_voice(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(memory, "MEMORY_DIR", tmp_path)
    brand_voice = tmp_path / "brand_voice.md"
    brand_voice.write_text("Write authoritatively.", encoding="utf-8")
    assert memory.load_shared_memory("content") == "Write authoritatively."

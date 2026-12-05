"""Unit tests for the integration tools: CMS, GitHub, web search and MCP client/server."""

from types import SimpleNamespace
from typing import Any, Self

import pytest

from tools import github_tools, search_tools
from tools.cms_tools import publish_markdown
from tools.github_tools import github_create_pr, github_read_file
from tools.mcp_client import MCPToolRegistry
from tools.search_tools import WebSearchTool, _duckduckgo_fallback

# --------------------------------------------------------------------------- CMS


def test_publish_markdown_renders_front_matter(tmp_path: Any) -> None:
    out = publish_markdown(
        slug="post-1",
        content="# Body",
        output_dir=str(tmp_path),
        title="My Post",
    )
    assert out.endswith("post-1.md")
    text = open(out, encoding="utf-8").read()  # noqa: SIM115
    # jinja2 Template trims the trailing newline by default.
    assert text == "---\ntitle: My Post\n---\n\n# Body"


def test_publish_markdown_falls_back_to_sandbox_root(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SANDBOX_ROOT", str(tmp_path / "sandbox"))
    out = publish_markdown(slug="s", content="c")
    assert out == str(tmp_path / "sandbox" / "s.md")


# ----------------------------------------------------------------------- GitHub


def test_github_create_pr_requires_token(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    with pytest.raises(RuntimeError, match="GITHUB_TOKEN is not set"):
        github_create_pr(repo="o/r", branch="b", title="t", body="x")


def test_github_create_pr_returns_html_url(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GITHUB_TOKEN", "tok")

    class _FakePull:
        html_url = "https://github.com/o/r/pull/7"

    class _FakeRepo:
        def create_pull(self, title: str, body: str, head: str, base: str) -> _FakePull:
            assert (title, body, head, base) == ("t", "b", "agent/1", "main")
            return _FakePull()

    class _FakeGithub:
        def __init__(self, token: str) -> None:
            assert token == "tok"

        def get_repo(self, repo: str) -> _FakeRepo:
            assert repo == "o/r"
            return _FakeRepo()

    monkeypatch.setattr(github_tools, "Github", _FakeGithub)
    assert github_create_pr(repo="o/r", branch="agent/1", title="t", body="b") == (
        "https://github.com/o/r/pull/7"
    )


def test_github_read_file_variants(monkeypatch: pytest.MonkeyPatch) -> None:
    class _FakeRepo:
        def __init__(self, contents: Any) -> None:
            self._contents = contents

        def get_contents(self, path: str) -> Any:
            assert path == "src/app.py"
            return self._contents

    def _patch_github(contents: Any) -> None:
        class _FakeGithub:
            def __init__(self, token: str) -> None:
                pass

            def get_repo(self, repo: str) -> _FakeRepo:
                return _FakeRepo(contents)

        monkeypatch.setattr(github_tools, "Github", _FakeGithub)

    _patch_github(SimpleNamespace(content=b"hello bytes"))
    assert github_read_file(repo="o/r", path="src/app.py") == "hello bytes"

    _patch_github(SimpleNamespace(content="plain str"))
    assert github_read_file(repo="o/r", path="src/app.py") == "plain str"

    # Directory listings come back as a list of contents; only the first is read.
    _patch_github([SimpleNamespace(content=b"first"), SimpleNamespace(content=b"second")])
    assert github_read_file(repo="o/r", path="src/app.py") == "first"


# ----------------------------------------------------------------- Web search


def test_web_search_uses_tavily_when_key_present(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TAVILY_API_KEY", "tvly-test")
    captured: dict[str, Any] = {}

    class _FakeTavilyClient:
        def __init__(self, api_key: str) -> None:
            captured["api_key"] = api_key

        def search(self, query: str, max_results: int) -> dict[str, Any]:
            captured["query"] = query
            captured["max_results"] = max_results
            return {
                "results": [
                    {"title": "One", "content": "first"},
                    {"title": "Two", "content": "second"},
                ]
            }

    monkeypatch.setattr(search_tools, "TavilyClient", _FakeTavilyClient)
    out = WebSearchTool().run("find stuff")
    assert captured == {"api_key": "tvly-test", "query": "find stuff", "max_results": 5}
    assert out == "One: first; Two: second"


def test_web_search_falls_back_to_duckduckgo(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)

    class _FakeDDGS:
        def __enter__(self) -> Self:
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def text(self, query: str, max_results: int) -> list[dict[str, str]]:
            return [{"title": "Result", "body": "snippet"}]

    import sys
    import types

    fake_module = types.ModuleType("duckduckgo_search")
    fake_module.DDGS = _FakeDDGS  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "duckduckgo_search", fake_module)

    assert _duckduckgo_fallback("q") == "Result: snippet"
    assert WebSearchTool().run("q") == "Result: snippet"


def test_web_search_tavily_empty_results(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TAVILY_API_KEY", "tvly-test")

    class _FakeTavilyClient:
        def __init__(self, api_key: str) -> None:
            pass

        def search(self, query: str, max_results: int) -> dict[str, Any]:
            return {"results": None}

    monkeypatch.setattr(search_tools, "TavilyClient", _FakeTavilyClient)
    assert WebSearchTool().run("q") == ""


# ------------------------------------------------------------------ MCP client


async def test_mcp_tool_registry_lifecycle(monkeypatch: pytest.MonkeyPatch) -> None:
    class _FakeClient:
        def __init__(self, config: dict[str, Any]) -> None:
            self.config = config

        async def get_tools(self) -> list[str]:
            return ["tool-a", "tool-b"]  # type: ignore[list-item]

    monkeypatch.setattr("tools.mcp_client.MultiServerMCPClient", _FakeClient)
    MCPToolRegistry._client = None
    MCPToolRegistry._tools = None
    try:
        tools = await MCPToolRegistry.get_tools()
        assert tools == ["tool-a", "tool-b"]  # type: ignore[list-item]
        # Second call must reuse the cached client (no new subprocess).
        assert await MCPToolRegistry.get_tools() is tools

        await MCPToolRegistry.shutdown()
        assert MCPToolRegistry._client is None
        assert MCPToolRegistry._tools is None

        # Startup after shutdown rebuilds the client.
        await MCPToolRegistry.startup()
        assert MCPToolRegistry._client is not None
        assert MCPToolRegistry._tools is not None
    finally:
        MCPToolRegistry._client = None
        MCPToolRegistry._tools = None


# ------------------------------------------------------------------ MCP server


async def test_mcp_server_list_tools() -> None:
    from tools.mcp_server import list_tools

    tools = await list_tools()
    names = {tool.name for tool in tools}
    assert names == {"github_create_pr", "github_read_file", "web_search", "publish_markdown"}
    for tool in tools:
        assert tool.description
        assert tool.inputSchema.get("type") == "object"


async def test_mcp_server_call_tool_dispatch(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mcp.types import TextContent

    from tools import mcp_server

    monkeypatch.setenv("SANDBOX_ROOT", str(tmp_path))
    result = await mcp_server.call_tool("publish_markdown", {"slug": "srv", "content": "# Served"})
    assert isinstance(result, list) and all(isinstance(r, TextContent) for r in result)
    assert (tmp_path / "srv.md").exists()

    with pytest.raises(ValueError, match="Unknown tool"):
        await mcp_server.call_tool("nope", {})


async def test_mcp_server_call_tool_web_search_dispatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tools import mcp_server

    monkeypatch.delenv("TAVILY_API_KEY", raising=False)

    class _FakeDDGS:
        def __enter__(self) -> Self:
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def text(self, query: str, max_results: int) -> list[dict[str, str]]:
            return [{"title": "Hit", "body": "body"}]

    import sys
    import types

    fake_module = types.ModuleType("duckduckgo_search")
    fake_module.DDGS = _FakeDDGS  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "duckduckgo_search", fake_module)

    result = await mcp_server.call_tool("web_search", {"query": "q"})
    # The dispatch calls the sync WebSearchTool inline: the DuckDuckGo fallback
    # result is returned as real text (never an un-awaited coroutine).
    assert result[0].text == "Hit: body"
    assert "coroutine" not in result[0].text


async def test_mcp_server_call_tool_github_dispatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tools import github_tools, mcp_server

    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    with pytest.raises(RuntimeError, match="GITHUB_TOKEN"):
        await mcp_server.call_tool(
            "github_create_pr", {"repo": "o/r", "branch": "b", "title": "t", "body": "x"}
        )

    class _FakeRepo:
        def get_contents(self, path: str) -> Any:
            return SimpleNamespace(content=b"remote")

    class _FakeGithub:
        def __init__(self, token: str) -> None:
            pass

        def get_repo(self, repo: str) -> _FakeRepo:
            return _FakeRepo()

    monkeypatch.setattr(github_tools, "Github", _FakeGithub)
    result = await mcp_server.call_tool("github_read_file", {"repo": "o/r", "path": "p"})
    assert result[0].text == "remote"

"""MCP stdio server exposing the agent platform tools to the coder agent."""

import asyncio
from typing import Any

from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import TextContent, Tool

from tools.cms_tools import publish_markdown
from tools.github_tools import github_create_pr, github_read_file
from tools.search_tools import WebSearchTool

app = Server("agent-platform-tools")


@app.list_tools()  # type: ignore
async def list_tools() -> list[Tool]:
    """List the tools exposed over MCP."""
    return [
        Tool(
            name="github_create_pr",
            description="Create a GitHub pull request",
            inputSchema={
                "type": "object",
                "properties": {
                    "repo": {"type": "string"},
                    "branch": {"type": "string"},
                    "title": {"type": "string"},
                    "body": {"type": "string"},
                },
                "required": ["repo", "branch", "title", "body"],
            },
        ),
        Tool(
            name="github_read_file",
            description="Read a file from a GitHub repository",
            inputSchema={
                "type": "object",
                "properties": {
                    "repo": {"type": "string"},
                    "path": {"type": "string"},
                },
                "required": ["repo", "path"],
            },
        ),
        Tool(
            name="web_search",
            description="Search the web via Tavily or DuckDuckGo fallback",
            inputSchema={
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        ),
        Tool(
            name="publish_markdown",
            description="Render and save article markdown to output directory",
            inputSchema={
                "type": "object",
                "properties": {
                    "slug": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["slug", "content"],
            },
        ),
    ]


@app.call_tool()  # type: ignore
async def call_tool(name: str, arguments: dict[str, Any]) -> list[TextContent]:
    """Dispatch a tool call to the platform tool implementations."""

    # All platform tools are synchronous; dispatching them inline avoids
    # returning un-awaited coroutines from the MCP response.
    dispatch: dict[str, Any] = {
        "github_create_pr": lambda a: github_create_pr(**a),
        "github_read_file": lambda a: github_read_file(**a),
        "web_search": lambda a: WebSearchTool().invoke(a),
        "publish_markdown": lambda a: publish_markdown(**a),
    }
    if name not in dispatch:
        raise ValueError(f"Unknown tool: {name}")
    result = dispatch[name](arguments)
    return [TextContent(type="text", text=str(result))]


async def main() -> None:
    """Run the MCP server over stdio."""
    async with stdio_server() as (read, write):
        await app.run(read, write, app.create_initialization_options())


if __name__ == "__main__":
    asyncio.run(main())

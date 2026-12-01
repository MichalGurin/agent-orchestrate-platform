"""Persistent MCP client used by the coder agent to obtain tool access."""

from langchain_core.tools import BaseTool
from langchain_mcp_adapters.client import MultiServerMCPClient


class MCPToolRegistry:
    """Process-level MCP tool cache initialized once at API startup to avoid subprocess churn."""

    _client: MultiServerMCPClient | None = None
    _tools: list[BaseTool] | None = None

    @classmethod
    async def startup(cls) -> None:
        if cls._client is None:
            cls._client = MultiServerMCPClient(
                {
                    "platform": {
                        "command": "python",
                        "args": ["-m", "tools.mcp_server"],
                        "transport": "stdio",
                    }
                }
            )
        cls._tools = await cls._client.get_tools()

    @classmethod
    async def get_tools(cls) -> list[BaseTool]:
        if cls._tools is None:
            await cls.startup()
        assert cls._tools is not None
        return cls._tools

    @classmethod
    async def shutdown(cls) -> None:
        cls._client = None
        cls._tools = None

"""Web search tools backed by the Tavily API with a DuckDuckGo fallback."""

import os

from crewai.tools import BaseTool
from pydantic import BaseModel, Field
from tavily import TavilyClient


class WebSearchInput(BaseModel):
    query: str = Field(description="The search query to look up on the web.")


def _duckduckgo_fallback(query: str) -> str:
    """Free fallback web search via DuckDuckGo."""
    from duckduckgo_search import DDGS

    with DDGS() as ddgs:
        results = ddgs.text(query, max_results=5)
    return "; ".join(f"{r.get('title')}: {r.get('body')}" for r in results)


class WebSearchTool(BaseTool):
    """Web search tool backed by Tavily with a DuckDuckGo fallback."""

    args_schema: type[BaseModel] = WebSearchInput
    name: str = "web_search"
    description: str = "Search the web for information and return relevant results."

    def _run(self, query: str) -> str:
        api_key = os.getenv("TAVILY_API_KEY")
        if api_key:
            client = TavilyClient(api_key=api_key)
            response = client.search(query=query, max_results=5)
            results = response.get("results") or []
            return "; ".join(f"{r.get('title')}: {r.get('content')}" for r in results)
        return _duckduckgo_fallback(query)


crew_search_tool = WebSearchTool()

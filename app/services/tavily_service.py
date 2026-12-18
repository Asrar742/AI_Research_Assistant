from typing import Any

from langchain_core.tools import tool
from tavily import TavilyClient

from app.schemas.research import SourceItem


class TavilySearchService:
    """Wrapper around the Tavily Search API with structured SourceItem normalization."""

    def __init__(self, api_key: str, max_results: int = 5) -> None:
        if not api_key.strip():
            raise ValueError(
                "TAVILY_API_KEY is missing. Set it in your .env file to enable web research."
            )
        self._client = TavilyClient(api_key=api_key)
        self._default_max_results = max_results

    def search(
        self,
        query: str,
        *,
        max_results: int | None = None,
        search_depth: str = "advanced",
    ) -> list[SourceItem]:
        """Execute a Tavily search and normalize results into SourceItem objects."""
        limit = max_results or self._default_max_results
        response: dict[str, Any] = self._client.search(
            query=query,
            max_results=limit,
            search_depth=search_depth,
            include_answer=False,
        )
        raw_results = response.get("results", []) or []
        items: list[SourceItem] = []
        for entry in raw_results:
            url = str(entry.get("url") or "").strip()
            if not url:
                continue
            items.append(
                SourceItem(
                    query=query,
                    title=str(entry.get("title") or url).strip(),
                    url=url,
                    snippet=str(entry.get("content") or "").strip(),
                    score=entry.get("score"),
                    published_date=entry.get("published_date"),
                )
            )
        return items

    def as_langchain_tool(self):
        """Return a LangChain @tool bound to this TavilySearchService instance."""
        service = self

        @tool("tavily_web_search")
        def tavily_web_search(query: str) -> list[dict[str, Any]]:
            """Search the web for up-to-date facts, statistics, and primary sources."""
            results = service.search(query)
            return [item.model_dump() for item in results]

        return tavily_web_search

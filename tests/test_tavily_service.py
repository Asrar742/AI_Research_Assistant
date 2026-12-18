from unittest.mock import patch

import pytest

from app.services.tavily_service import TavilySearchService


def test_tavily_requires_api_key():
    with pytest.raises(ValueError, match="TAVILY_API_KEY is missing"):
        TavilySearchService(api_key="   ")


def test_tavily_search_normalizes_results():
    fake_response = {
        "results": [
            {
                "title": "Sample Report",
                "url": "https://example.com/report",
                "content": "Market grew by 24% in 2025.",
                "score": 0.94,
                "published_date": "2025-11-01",
            },
            {
                "title": "Missing URL should be skipped",
                "url": "",
                "content": "Ignored",
            },
        ]
    }
    with patch("app.services.tavily_service.TavilyClient") as mock_client_cls:
        mock_client_cls.return_value.search.return_value = fake_response
        service = TavilySearchService(api_key="tvly-test-key", max_results=3)
        items = service.search("AI market growth 2025")

    assert len(items) == 1
    assert items[0].title == "Sample Report"
    assert items[0].url == "https://example.com/report"
    assert items[0].score == 0.94

    tool = service.as_langchain_tool()
    assert tool.name == "tavily_web_search"

"""Web search wrapper that normalizes Tavily results for LangGraph."""
from __future__ import annotations

from typing import Sequence

from langchain_core.documents import Document
from langchain_tavily import TavilySearch
from src.config import WEB_SEARCH_RESULTS


class WebSearchTool:
    """Wraps Tavily search to expose Document-like output."""

    def __init__(self, k: int = WEB_SEARCH_RESULTS) -> None:
        self.tool = TavilySearch(k=k)

    def search(self, query: str) -> Sequence[Document]:
        result = self.tool.invoke({"query": query})

        def to_text(value) -> str:
            if isinstance(value, str):
                return value.strip()

            if isinstance(value, list):
                parts = []
                for item in value:
                    if isinstance(item, dict):
                        parts.append(
                            item.get("content", "")
                            or item.get("snippet", "")
                            or item.get("title", "")
                            or str(item)
                        )
                    else:
                        parts.append(str(item))
                return "\n".join(p for p in parts if p.strip())

            if isinstance(value, dict):
                if "results" in value and isinstance(value["results"], list):
                    return to_text(value["results"])
                return (
                    value.get("content", "")
                    or value.get("snippet", "")
                    or value.get("answer", "")
                    or str(value)
                ).strip()

            return str(value).strip()

        text = to_text(result)
        if not text:
            return []

        return [Document(page_content=text, metadata={"source": "web_search"})]
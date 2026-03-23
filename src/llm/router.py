"""Question routing helpers that choose between retrieval or web search."""
from __future__ import annotations

import json
import logging

from pydantic import BaseModel
from typing import Literal

from src.llm.client import OllamaClient

logger = logging.getLogger(__name__)

ROUTER_SYSTEM_PROMPT = """You are an expert agent controller. Select a single data source for any user question.
Allowed values are 'vectorstore' or 'web_search'. Respond with JSON containing {"datasource": "..."}.
"""
ROUTER_TEMPLATE = """\nQuestion: {question}\nReturn only JSON with datasource."""


class RouteQuery(BaseModel):
    datasource: Literal["vectorstore", "web_search"]


class QuestionRouter:
    """Ask Ollama to classify a question's knowledge source."""

    def __init__(self, client: OllamaClient):
        self.client = client

    def route(self, question: str) -> RouteQuery:
        response = self.client.chat(
            ROUTER_TEMPLATE.format(question=question),
            system_prompt=ROUTER_SYSTEM_PROMPT,
        )
        try:
            payload = json.loads(response)
            parsed = RouteQuery(**payload)
        except json.JSONDecodeError:
            logger.warning(
                "Router could not parse JSON from response (%s). Using vectorstore fallback.",
                response,
            )
            parsed = RouteQuery(datasource="vectorstore")
        except Exception:  # pragma: no cover - fallback branch
            parsed = RouteQuery(datasource="vectorstore")
        return parsed

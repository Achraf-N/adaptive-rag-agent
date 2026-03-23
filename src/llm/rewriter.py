"""Helpers to reformulate questions before retrieval."""
from __future__ import annotations

import json
import logging

from src.llm.client import OllamaClient

logger = logging.getLogger(__name__)

REWRITER_SYSTEM_PROMPT = """You are a question editor. Improve clarity while preserving intent. Return JSON {"question": "<improved>"}."""
REWRITER_TEMPLATE = """\nQuestion: {question}\nReturn JSON with the rewritten question."""


class QuestionRewriter:
    def __init__(self, client: OllamaClient):
        self.client = client

    def rewrite(self, question: str) -> str:
        response = self.client.chat(
            REWRITER_TEMPLATE.format(question=question),
            system_prompt=REWRITER_SYSTEM_PROMPT,
        )
        try:
            payload = json.loads(response)
            rewritten = payload.get("question")
            if rewritten:
                return rewritten.strip()
        except json.JSONDecodeError:
            logger.warning("Rewriter returned unexpected JSON: %s", response)
        return question

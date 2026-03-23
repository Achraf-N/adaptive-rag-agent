"""Local Ollama client helper for structured prompts."""
from __future__ import annotations

import logging

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_ollama import ChatOllama
from src.config import OLLAMA_BASE_URL, OLLAMA_MODEL, OLLAMA_TEMPERATURE

logger = logging.getLogger(__name__)


class OllamaClient:
    """Wraps langchain's Ollama model with a simplified interface."""

    def __init__(
        self,
        model: str = OLLAMA_MODEL,
        base_url: str = OLLAMA_BASE_URL,
        temperature: float = OLLAMA_TEMPERATURE,
    ):  # pragma: no cover - thin wrapper
        self.llm = ChatOllama(model=model, base_url=base_url, temperature=temperature)

    def chat(self, prompt: str, *, system_prompt: str | None = None) -> str:
        """Return raw assistant content for the provided prompt pair."""

        messages: list[HumanMessage | SystemMessage] = []
        if system_prompt:
            messages.append(SystemMessage(content=system_prompt))
        messages.append(HumanMessage(content=prompt))

        response = self.llm.invoke(messages)
        content = response.content.strip()
        logger.debug("Ollama client response: %s", content)
        return content

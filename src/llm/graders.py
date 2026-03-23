"""Binary grading utilities for retrieval and generation steps."""
from __future__ import annotations

import json
import logging
from typing import Sequence

from src.llm.client import OllamaClient

logger = logging.getLogger(__name__)

DOC_SYSTEM_PROMPT = """Assess whether the given document contains relevant facts for the user question. Respond JSON {\"binary_score\": \"yes\"|\"no\"}."""
DOC_PROMPT = """\nQuestion: {question}\nDocument: {document}\nReturn JSON with binary_score."""

HALLUCINATION_SYSTEM_PROMPT = """Decide if the final answer is grounded in the supporting facts. Respond with JSON {\"binary_score\": \"yes\"|\"no\"}."""
HALLUCINATION_PROMPT = """\nGenerated answer: {generation}\nFacts: {documents}\nReturn JSON with binary_score."""

ANSWER_SYSTEM_PROMPT = """Assess whether the answer resolves the user question. Respond JSON {\"binary_score\": \"yes\"|\"no\"}."""
ANSWER_PROMPT = """\nQuestion: {question}\nAnswer: {generation}\nReturn JSON with binary_score."""


class BaseBinaryGrader:
    def __init__(self, client: OllamaClient, prompt_template: str, system_prompt: str) -> None:
        self.client = client
        self.prompt_template = prompt_template
        self.system_prompt = system_prompt

    def _call(self, **kwargs) -> str:
        prompt = self.prompt_template.format(**kwargs)
        response = self.client.chat(prompt, system_prompt=self.system_prompt)
        return self._parse(response)

    @staticmethod
    def _parse(response: str) -> str:
        try:
            payload = json.loads(response)
            return payload.get("binary_score", "no").strip().lower()
        except json.JSONDecodeError:
            logger.warning("Grader returned invalid JSON: %s", response)
            return "no"


class DocumentRelevanceGrader(BaseBinaryGrader):
    def __init__(self, client: OllamaClient) -> None:
        super().__init__(client, DOC_PROMPT, DOC_SYSTEM_PROMPT)

    def grade(self, question: str, document: str) -> str:
        return self._call(question=question, document=document)


class HallucinationGrader(BaseBinaryGrader):
    def __init__(self, client: OllamaClient) -> None:
        super().__init__(client, HALLUCINATION_PROMPT, HALLUCINATION_SYSTEM_PROMPT)

    def grade(self, documents: Sequence[str], generation: str) -> str:
        joined = "\n\n".join(documents)
        return self._call(documents=joined, generation=generation)


class AnswerGrader(BaseBinaryGrader):
    def __init__(self, client: OllamaClient) -> None:
        super().__init__(client, ANSWER_PROMPT, ANSWER_SYSTEM_PROMPT)

    def grade(self, question: str, generation: str) -> str:
        return self._call(question=question, generation=generation)

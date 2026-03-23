"""RAG generation helper that calls Ollama to produce final answers."""
from __future__ import annotations

from typing import Sequence

from langchain_core.documents import Document


from src.llm.client import OllamaClient

GENERATION_SYSTEM_PROMPT = """You are a concise assistant that answers questions using the provided context. Do not hallucinate facts."""
GENERATION_PROMPT = """\nContext:\n{context}\n\nQuestion: {question}\nAnswer:"""


class RAGGenerator:
    def __init__(self, client: OllamaClient) -> None:
        self.client = client

    def generate(self, question: str, documents: Sequence[Document]) -> str:
        context = "\n\n".join(doc.page_content for doc in documents)
        prompt = GENERATION_PROMPT.format(context=context, question=question)
        return self.client.chat(prompt, system_prompt=GENERATION_SYSTEM_PROMPT)

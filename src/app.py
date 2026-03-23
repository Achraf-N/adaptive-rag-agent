"""Entrypoint for the production-ready adaptive RAG workflow."""
from __future__ import annotations

import argparse
import logging

from langchain_core.retrievers import BaseRetriever
from src.config import DEFAULT_DOCUMENT_URLS, DEFAULT_QUESTION
from src.data.index import prepare_retriever
from src.graph import GraphDependencies, build_state_graph
from src.llm.client import OllamaClient
from src.llm.generator import RAGGenerator
from src.llm.graders import AnswerGrader, DocumentRelevanceGrader, HallucinationGrader
from src.llm.rewriter import QuestionRewriter
from src.llm.router import QuestionRouter
from src.tools.web_search import WebSearchTool

logger = logging.getLogger(__name__)


def build_dependencies(retriever: BaseRetriever) -> GraphDependencies:
    client = OllamaClient()
    return GraphDependencies(
        retriever=retriever,
        rag_generator=RAGGenerator(client),
        question_router=QuestionRouter(client),
        document_grader=DocumentRelevanceGrader(client),
        hallucination_grader=HallucinationGrader(client),
        answer_grader=AnswerGrader(client),
        question_rewriter=QuestionRewriter(client),
        web_search_tool=WebSearchTool(),
    )


def run(question: str, *, rebuild_index: bool = False) -> str:
    retriever = prepare_retriever(DEFAULT_DOCUMENT_URLS, rebuild=rebuild_index)
    deps = build_dependencies(retriever)
    app = build_state_graph(deps)

    last_packet = {}
    inputs = {"question": question}
    for packet in app.stream(inputs):
        last_packet = packet
        for node, state in packet.items():
            logger.info("Node %s executed with keys %s", node, list(state.get("keys", [])))
    final_answer = ""
    if last_packet:
        final_state = list(last_packet.values())[-1]
        final_answer = final_state.get("generation", "")
    #logger.info("Final answer: %s", final_answer)
    return final_answer


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description="Run the adaptive RAG application.")
    parser.add_argument(
        "--question",
        type=str,
        default=DEFAULT_QUESTION,
        help="Question to ask the RAG workflow.",
    )
    parser.add_argument(
        "--rebuild-index",
        action="store_true",
        help="Force rebuilding the Chromadb vector store from source documents.",
    )
    args = parser.parse_args()
    answer = run(args.question, rebuild_index=args.rebuild_index)
    print("\n---\nFinal answer:\n", answer)


if __name__ == "__main__":
    main()

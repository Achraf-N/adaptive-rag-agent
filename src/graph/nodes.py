"""Graph nodes and workflow builder for the adaptive RAG pipeline."""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pprint import pprint

from langchain_core.retrievers import BaseRetriever
from langchain_core.documents import Document
from typing_extensions import TypedDict

from langgraph.graph import END, START, StateGraph

from src.llm.generator import RAGGenerator
from src.llm.graders import (
    AnswerGrader,
    DocumentRelevanceGrader,
    HallucinationGrader,
)
from src.llm.rewriter import QuestionRewriter
from src.llm.router import QuestionRouter
from src.tools.web_search import WebSearchTool

logger = logging.getLogger(__name__)


class GraphState(TypedDict):
    """State captured at each node of the workflow."""

    question: str
    documents: list[Document]
    generation: str


@dataclass(frozen=True)
class GraphDependencies:
    retriever: BaseRetriever
    rag_generator: RAGGenerator
    question_router: QuestionRouter
    document_grader: DocumentRelevanceGrader
    hallucination_grader: HallucinationGrader
    answer_grader: AnswerGrader
    question_rewriter: QuestionRewriter
    web_search_tool: WebSearchTool


def build_state_graph(deps: GraphDependencies) -> StateGraph[GraphState]:
    """Compile the LangGraph workflow using the provided dependencies."""

    workflow = StateGraph(GraphState)

    def route_question(state: GraphState) -> str:  # noqa: D202
        question = state["question"]
        logger.info("Routing question: %s", question)
        return deps.question_router.route(question).datasource

    def retrieve(state: GraphState) -> GraphState:
        question = state["question"]
        docs = deps.retriever.get_relevant_documents(question)
        logger.info("Retrieved %d documents", len(docs))
        return {"question": question, "documents": docs, "generation": ""}

    def web_search(state: GraphState) -> GraphState:
        question = state["question"]
        docs = deps.web_search_tool.search(question)
        logger.info("Web search returned %d snippets", len(docs))
        return {"question": question, "documents": docs, "generation": ""}

    def grade_documents(state: GraphState) -> GraphState:
        question = state["question"]
        documents = state.get("documents", [])
        filtered = []
        for doc in documents:
            score = deps.document_grader.grade(question, doc.page_content)
            if score == "yes":
                filtered.append(doc)
        logger.info("Filtered down to %d relevant documents", len(filtered))
        return {"question": question, "documents": filtered, "generation": ""}

    def transform_query(state: GraphState) -> GraphState:
        question = state["question"]
        better = deps.question_rewriter.rewrite(question)
        logger.info("Transformed query to: %s", better)
        return {"question": better, "documents": state.get("documents", []), "generation": ""}

    def generate(state: GraphState) -> GraphState:
        question = state["question"]
        documents = state.get("documents", [])
        if not documents:
            logger.warning("No documents available before generation.")
        generation = deps.rag_generator.generate(question, documents)
        logger.info("Generated answer of length %d", len(generation))
        #pprint(generation)
        return {"question": question, "documents": documents, "generation": generation}

    def decide_to_generate(state: GraphState) -> str:
        documents = state.get("documents", [])
        if not documents:
            return "transform_query"
        return "generate"

    def grade_generation(state: GraphState) -> str:
        question = state["question"]
        documents = state.get("documents", [])
        generation = state.get("generation", "")
        hallucination_score = deps.hallucination_grader.grade(
            [doc.page_content for doc in documents], generation
        )
        if hallucination_score != "yes":
            logger.info("Hallucination grader failed")
            return "not supported"
        answer_score = deps.answer_grader.grade(question, generation)
        return "useful" if answer_score == "yes" else "not useful"

    workflow.add_node("web_search", web_search)
    workflow.add_node("retrieve", retrieve)
    workflow.add_node("grade_documents", grade_documents)
    workflow.add_node("generate", generate)
    workflow.add_node("transform_query", transform_query)

    workflow.add_conditional_edges(
        START,
        route_question,
        {"web_search": "web_search", "vectorstore": "retrieve"},
    )
    workflow.add_edge("web_search", "generate")
    workflow.add_edge("retrieve", "grade_documents")
    workflow.add_conditional_edges(
        "grade_documents",
        decide_to_generate,
        {"transform_query": "transform_query", "generate": "generate"},
    )
    workflow.add_edge("transform_query", "retrieve")
    workflow.add_conditional_edges(
        "generate",
        grade_generation,
        {
            "not supported": "generate",
            "useful": END,
            "not useful": "transform_query",
        },
    )

    return workflow.compile()

"""Vector store builders for the adaptive RAG workflow."""
from __future__ import annotations

import logging
import shutil
from pathlib import Path
from typing import Iterable, Sequence

from langchain_ollama import OllamaEmbeddings

from langchain_core.retrievers import BaseRetriever
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import WebBaseLoader
from langchain_chroma import Chroma
from src.config import (
    CHROMA_COLLECTION_NAME,
    CHROMA_PERSIST_DIR,
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    DEFAULT_DOCUMENT_URLS,
    EMBEDDING_MODEL,
)

logger = logging.getLogger(__name__)


def _load_documents(urls: Iterable[str]) -> Sequence[Document]:
    docs: list[Document] = []
    for url in urls:
        logger.info("Loading documents from %s", url)
        loader = WebBaseLoader(url)
        batch = loader.load()
        docs.extend(batch)
    return docs


def _split_documents(documents: Sequence[Document]) -> Sequence[Document]:
    splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    return splitter.split_documents(list(documents))


def prepare_retriever(
    urls: Iterable[str] = DEFAULT_DOCUMENT_URLS, *, rebuild: bool = False
) -> BaseRetriever:
    """Return a retriever backed by a persisted Chroma store."""

    persist_dir = Path(CHROMA_PERSIST_DIR)
    persist_dir.mkdir(parents=True, exist_ok=True)

    embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL)

    if rebuild and persist_dir.exists():
        logger.info("Rebuilding vector store (%s)", persist_dir)
        shutil.rmtree(persist_dir)
        persist_dir.mkdir(parents=True, exist_ok=True)

    if persist_dir.exists() and any(persist_dir.iterdir()):
        logger.info("Loading existing vector store from %s", persist_dir)
        vectorstore = Chroma(
            collection_name=CHROMA_COLLECTION_NAME,
            embedding_function=embeddings,
            persist_directory=str(persist_dir),
        )
    else:
        logger.info("Creating vector store for %s documents", len(list(urls)))
        docs = _load_documents(urls)
        if not docs:
            raise ValueError("No documents were loaded for the vector store.")
        doc_splits = _split_documents(docs)
        vectorstore = Chroma.from_documents(
            documents=doc_splits,
            collection_name=CHROMA_COLLECTION_NAME,
            embedding=embeddings,
            persist_directory=str(persist_dir),
        )
        vectorstore.persist()

    return vectorstore.as_retriever(search_kwargs={"k": 5})

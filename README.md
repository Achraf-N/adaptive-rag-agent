# Local Adaptive RAG Agent (LangGraph + Ollama)
An **agentic Retrieval-Augmented Generation (RAG)** system with **dynamic routing**, **self-reflection**, and **tool usage**, built using **LangGraph** and **local LLMs (Ollama)**.

# Overview

This project implements an **adaptive RAG pipeline** that intelligently decides how to answer a question:

- 📚 Use **RAG (vector database)** for known knowledge
- 🌍 Use **web search** for external or recent information
- 🧠 Apply **self-reflection loops** to improve answer quality

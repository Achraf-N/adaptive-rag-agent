# Local Adaptive RAG Agent (LangGraph + Ollama)
An **agentic Retrieval-Augmented Generation (RAG)** system with **dynamic routing**, **self-reflection**, and **tool usage**, built using **LangGraph** and **local LLMs (Ollama)**.

This project is designed to demonstrate advanced RAG architectures, not to optimize for minimal cost or latency.
The pipeline decomposes the task into multiple reasoning steps:
  * Query routing
  * Retrieval grading
  * Answer generation
  * Hallucination detection
  * Answer validation
  * Question rewriting

# Overview

This project implements an **adaptive RAG pipeline** that intelligently decides how to answer a question:

- 📚 Use **RAG (vector database)** for known knowledge
- 🌍 Use **web search** for external or recent information
- 🧠 Apply **self-reflection loops** to improve answer quality

## In our implementation, we will route between:

Web search: for questions related to recent events
Self-corrective RAG: for questions related to our index

<img width="1701" height="818" alt="image" src="https://github.com/user-attachments/assets/cac36d91-8996-4c29-89bf-78d7c3e574db" />

# Trade-offs

This design introduces:

  ###   ⏱️ Higher latency
  ### 💰 Increased computational cost (in API-based systems)
  ### 🧩 More complex orchestration

However, it enables:

  #### ✅ Better answer quality
  #### ✅ Reduced hallucinations
  #### ✅ More robust reasoning
  #### ✅ Adaptive behavior (RAG vs Web search)

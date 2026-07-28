# Local Ollama RAG: Final Project Stages

This document outlines the roadmap and core stages for developing a production-ready, locally hosted RAG (Retrieval-Augmented Generation) pipeline.

---

## 1. Conversation Memory

*   **The Goal:** Enable users to ask follow-up questions in a natural conversation thread instead of isolated, single-turn prompts.
*   **How to do it:**
    *   Save the ongoing conversation history in memory using Streamlit's `st.session_state`.
    *   Write a prompt template that makes a small local Ollama model condense the chat history and new question into a single optimized search query.
    *   Run this combined query through your Vector Database and FlashRank for context retrieval.

---

## 2. System Guardrails

*   **The Goal:** Prevent your local Ollama model from guessing or fabricating answers (hallucinations) outside the scope of your uploaded documents.
*   **How to do it:**
    *   Update your main LLM prompt with strict structural rules and boundaries.
    *   Explicitly instruct the model: *"Use ONLY the provided context. If the answer is not there, say 'I do not know'. Do not use your outside knowledge."*

---

## 3. Local Observability & Tracing

*   **The Goal:** Monitor the system execution timeline to identify latency bottlenecks and pinpoint precisely where a response fails.
*   **How to do it:**
    *   Install a free, local observability framework like **Arize Phoenix** or **Langfuse** in your python environment.
    *   Visualize the trace timeline in your browser to inspect exactly how many milliseconds your Vector DB retrieval, FlashRank reranking, and Ollama completion take to run.

---

## 4. Local Evaluation

*   **The Goal:** Quantify the accuracy and retrieval quality of your RAG pipeline using mathematical metrics without manual grading.
*   **How to do it:**
    *   Integrate a Python evaluation library like **Ragas** and configure a local Ollama model to act as the evaluator.
    *   Cross-check generated answers against retrieved context chunks (from FlashRank) and the original questions to calculate faithfulness and answer relevance.

---

## 5. Optimization & Sharing

*   **The Goal:** Optimize resource utilization to prevent system crashes and securely share your application.
*   **How to do it:**
    *   Use lightweight 4-bit quantized model variants (e.g., `llama3:8b-instruct-q4_K_M`) in Ollama to save system RAM.
    *   Extract local URLs, configurations, and model names into a hidden `.env` file instead of hardcoding them in scripts.
    *   Deploy a temporary tunnel using tools like **Ngrok** to securely share your local Streamlit server with external reviewers.

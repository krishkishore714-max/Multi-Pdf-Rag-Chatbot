# 📜 Code Change History Log

This log tracks all major code modifications, structural changes, and bug fixes applied to the RAG Chatbot repository.

---

## 📅 2026-07-03

### 1. Fix Embedding Model Configuration
* **Files Modified**: `config.py`
* **Change**: Swapped out the HuggingFace identifier `"sentence-transformers/all-MiniLM-L6-v2"` for the correct local Ollama embedding model name `"nomic-embed-text"`.
* **Reason**: Ollama does not directly recognize HuggingFace paths, leading to 404 response errors when generating embeddings.

### 2. Implement Batched Embedding Generation with Retries
* **Files Modified**: `vector_store.py`
* **Change**: Replaced the default single-call `Chroma.from_documents` with an incremental constructor adding document chunks in batches of 10. Added exponential backoff retry logic (up to 3 attempts).
* **Reason**: Massive concurrent embedding requests were overwhelming the local Ollama instance under heavy PDF loads, causing HTTP protocol disconnections.

### 3. Resolve Windows Database File-Locking (`WinError 32`)
* **Files Modified**: `app.py`
* **Change**: Removed the logic that ran `shutil.rmtree` on the database path during initialization. Configured a hash-based directory naming scheme (`chroma_db/<file_hash>`) to isolate different documents.
* **Reason**: Windows prevents deleting directory resources that are held open in-memory by existing Chroma instances. Separating directories also enabled caching/reusing existing embeddings.

### 4. Normalize persist_directory Paths for Windows
* **Files Modified**: `config.py`, `vector_store.py`, `app.py`
* **Change**: Replaced raw string joins and relative paths with absolute `pathlib.Path` resolutions. Ensured directories are automatically created using `Path.mkdir(parents=True, exist_ok=True)`.
* **Reason**: Windows treats escape sequences (like `\v` in `\vector_db`) as control characters, rendering the directory location invalid.

### 5. Filter Embedding Models from Selector & Format Display
* **Files Modified**: `ollama_utils.py`, `app.py`
* **Change**: Excluded embedding-only model keywords (like `nomic-embed`, `bge`, `embed`) from the chat model dropdown. Added detailed retrieval displaying model size and modified dates in the sidebar.
* **Reason**: Embedding models are incapable of generating chat completions and would cause crashes if selected by the user.

### 6. Support Simultaneous Multi-PDF Uploads & Incremental Appends
* **Files Modified**: `app.py`, `vector_store.py`
* **Change**:
  * Configured `st.file_uploader(accept_multiple_files=True)`.
  * Computes a combined hash of all active documents to isolate the database session.
  * Added `add_documents_batched(chunks)` to support loading files sequentially into a single database.
* **Reason**: Expanding utility to query across several uploaded documents simultaneously instead of limiting usage to one PDF.

### 7. Optional Web Search Integration (DuckDuckGo RAG)
* **Files Modified**: `requirements.txt`, `rag_chain.py`, `app.py`
* **Change**:
  * Added `duckduckgo-search` and `ddgs` dependencies.
  * Integrated LangChain's `DuckDuckGoSearchRun` tool.
  * Augmented the `RAGChain` prompt to process retrieved local PDF chunks together with external web search context.
  * Added a dynamic "Enable Web Search" toggle switch to the Streamlit UI.
* **Reason**: Enhances response accuracy and allows querying recent information not present in the uploaded documents.

### 8. Resolve Missing Search Wrapper Dependency (`ddgs`)
* **Files Modified**: `requirements.txt`
* **Change**: Explicitly added `ddgs` wrapper module.
* **Reason**: The latest versions of `langchain-community` expect `ddgs` to be present on the system to bind properly to the DuckDuckGo Search APIs.

---

## 📅 2026-07-06

### 9. Implement Local Reranking with FlashRank
* **Files Modified / Added**: `requirements.txt`, `config.py`, `reranker.py` (New), `rag_chain.py`, `app.py`, `query.py`
* **Change**:
  * Added `flashrank` package to the dependencies list.
  * Defined default configuration constants in `config.py` for reranking models, top_n selections, and initial search pool sizes.
  * Designed a modular `reranker.py` component to isolate FlashRank loading, preventing import order issues and Pydantic warnings.
  * Updated the RAG execution pipeline in `rag_chain.py` to route queries through a `ContextualCompressionRetriever` with robust namespace fallbacks (`langchain_classic` vs. `langchain`).
  * Integrated setting toggles and candidate sliders directly in `app.py`'s Streamlit sidebar. Updated cache invalidation keys to reset chat states dynamically on toggle updates.
  * Modified `query.py` to run queries using local reranking for CLI evaluation.
* **Reason**: Upgrades the RAG system to a two-stage retrieval pipeline. A larger initial pool of candidates is retrieved via fast vector search, then re-ordered by a precise local cross-encoder model, and finally sliced to the absolute most relevant chunks. This reduces LLM context noise and improves answer accuracy.

### 10. Format Project Roadmap Markdown
* **Files Modified**: `## Local Ollama RAG Final Project S.md`
* **Change**: Restructured the file for professional readability. Fixed broken syntax escaping (e.g., `\##`, `\***`, `&#x20;`), applied consistent heading hierarchies, and styled keywords as inline code blocks.
* **Reason**: To clearly outline the upcoming architectural stages (Conversation Memory, Guardrails, Observability, Evaluation, and Optimization) in a highly readable, standardized format.

---

*Last updated: 2026-07-06 21:35 IST*



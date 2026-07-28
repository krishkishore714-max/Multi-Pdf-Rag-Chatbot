# 🛠️ RAG Chatbot — Error & Resolution Log

> **Project:** RAG Chatbot v2  
> **Date:** 2026-07-03  
> **Session:** Initial trial run & debugging  

---

## Error #1 — Slow Initialization / Long Loading Time

| Field          | Details |
|----------------|---------|
| **Reported At** | 2026-07-03 11:21:01 IST |
| **Severity**    | ⚠️ Performance Issue |
| **Symptom**     | App takes a very long time to initialize after uploading a PDF |

### Root Cause Analysis

Three bottlenecks were identified in the initialization pipeline (`app.py → initialize_chatbot()`):

1. **Embedding generation via Ollama (Primary bottleneck)**
   - **File:** `vector_store.py`, Line 14 — `Chroma.from_documents()`
   - **Cause:** Every text chunk is sent individually to the Ollama embedding model over HTTP. With hundreds of chunks, this results in hundreds of sequential API calls.

2. **PDF parsing + two-stage splitting**
   - **File:** `document_processor.py`, Line 27 — `loader.load()`
   - **Cause:** `PyMuPDF4LLMLoader` converts the entire PDF to markdown, then applies markdown header splitting followed by recursive character splitting. Large PDFs (up to ~16 MB in this project) take significant time.

3. **ChromaDB rebuilt from scratch every time**
   - **File:** `app.py`, Lines 44-45 — `shutil.rmtree(db_path)`
   - **Cause:** The vector store directory is deleted and recreated on every initialization call. Even for the same file, changing model/temperature/k triggers a full re-embed.

### Solution / Recommendations

| # | Recommendation | Status |
|---|---------------|--------|
| 1 | Skip `shutil.rmtree()` if the file hash matches an existing DB | 📋 Pending |
| 2 | Use a faster/native Ollama embedding model (e.g., `nomic-embed-text`) | ✅ Done (see Error #2) |
| 3 | Increase `CHUNK_SIZE` (1000 → 1500/2000) to reduce chunk count | 📋 Pending |
| 4 | Decouple `temperature` and `top_k` from the cache key (they don't affect embeddings) | 📋 Pending |

---

## Error #2 — Ollama Embedding Model Not Found (404)

| Field          | Details |
|----------------|---------|
| **Reported At** | 2026-07-03 11:25:11 IST |
| **Severity**    | 🔴 Critical (App crash) |
| **Symptom**     | App crashes with `ResponseError` when uploading a PDF |

### Error Message

```
ollama._types.ResponseError: model "sentence-transformers/all-MiniLM-L6-v2" not found,
try pulling it first (status code: 404)
```

### Stack Trace Summary

```
app.py:70  →  initialize_chatbot()
app.py:50  →  vs.create_from_documents(processed_document)
vector_store.py:14  →  Chroma.from_documents()
langchain_chroma/vectorstores.py:1365  →  chroma_collection.add_texts()
langchain_ollama/embeddings.py:325  →  self._client.embed()
ollama/_client.py:143  →  ResponseError (404)
```

### Root Cause

- **File:** `config.py`, Line 10
- **Cause:** The `EMBEDDING_MODEL` was set to `"sentence-transformers/all-MiniLM-L6-v2"`, which is a **HuggingFace model identifier**. Ollama uses its own model naming convention and does not recognize HuggingFace paths.
- **Available Ollama models on this system:**
  - `nomic-embed-text:latest` (274 MB) — Embedding model ✅
  - `gemma2:2b` (1.6 GB) — LLM model

### Solution Applied ✅

**Changed `config.py` Line 10:**

```diff
# Embedding settings
- EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
+ EMBEDDING_MODEL = "nomic-embed-text"
```

### Verification

- Restarted Streamlit server after the fix.
- Server started successfully on `http://localhost:8501`.
- No embedding errors on restart.

---

## Summary

| # | Error | Type | Status |
|---|-------|------|--------|
| 1 | Slow initialization / long loading time | ⚠️ Performance | 🟡 Partially addressed |
| 2 | Embedding model `sentence-transformers/all-MiniLM-L6-v2` not found (404) | 🔴 Critical | ✅ Resolved |
| 3 | Ollama server disconnects during embedding (`RemoteProtocolError`) | 🔴 Critical | ✅ Resolved |
| 4 | Windows `PermissionError` — ChromaDB files locked (`WinError 32`) | 🔴 Critical | ✅ Resolved |
| 5 | Invalid `persist_directory` path — relative `./chroma_db` with escape chars | 🔴 Critical | ✅ Resolved |
| 6 | `NotADirectoryError` — colon `:` in model name creates invalid Windows path | 🔴 Critical | ✅ Resolved |
| 7 | `ImportError` — missing `ddgs` library dependency for web search | 🔴 Critical | ✅ Resolved |

---

## Error #3 — Ollama Server Disconnects During Embedding

| Field          | Details |
|----------------|---------|
| **Reported At** | 2026-07-03 11:35:51 IST |
| **Severity**    | 🔴 Critical (App crash) |
| **Symptom**     | App crashes with `RemoteProtocolError` while processing a PDF upload |

### Error Message

```
httpx.RemoteProtocolError: Server disconnected without sending a response.
```

### Stack Trace Summary

```
app.py:70  →  initialize_chatbot()
app.py:50  →  vs.create_from_documents(processed_document)
vector_store.py:14  →  Chroma.from_documents()
langchain_chroma/vectorstores.py:1365  →  chroma_collection.add_texts()
langchain_ollama/embeddings.py:325  →  self._client.embed()
ollama/_client.py:415  →  self._request()
httpx/_client.py:825  →  request()
httpx/_transports/default.py:249  →  RemoteProtocolError
```

### Root Cause

- **File:** `vector_store.py`, Line 14 — `Chroma.from_documents()`
- **Cause:** `Chroma.from_documents()` sends **all document chunks at once** to Ollama's `/api/embed` endpoint. When the PDF produces hundreds of chunks, the single massive embedding request overwhelms Ollama's memory/processing capacity, causing it to crash or drop the HTTP connection before responding.
- **Contributing factors:**
  - Ollama runs the embedding model (`nomic-embed-text`) locally with limited RAM/VRAM.
  - No retry logic existed — a single failure crashed the entire pipeline.
  - No timeout configuration on the Ollama client.

### Solution Applied ✅

**Rewrote `vector_store.py`** with three key improvements:

1. **Batch processing** — Chunks are now sent in small batches of 10 (configurable via `BATCH_SIZE`) instead of all at once.
2. **Retry logic with exponential backoff** — Each batch retries up to 3 times (`MAX_RETRIES`) with increasing delays (5s → 10s → 20s) on failure.
3. **Proper logging** — Added `logging` to track batch progress and failures.

```diff
- # Old: Send everything at once (crashes Ollama)
- self.vectorstore = Chroma.from_documents(
-     documents=chunks,
-     embedding=self.embeddings,
-     persist_directory=self.persist_dir
- )

+ # New: Initialize empty Chroma, then add in small batches with retries
+ self.vectorstore = Chroma(
+     persist_directory=self.persist_dir,
+     embedding_function=self.embeddings
+ )
+ for i in range(0, total, BATCH_SIZE):
+     batch = chunks[i : i + BATCH_SIZE]
+     for attempt in range(1, MAX_RETRIES + 1):
+         try:
+             self.vectorstore.add_documents(batch)
+             break
+         except Exception as e:
+             delay = RETRY_DELAY_BASE * (2 ** (attempt - 1))
+             time.sleep(delay)
```

### Verification

- Ollama confirmed running (`ollama list` returned models successfully).
- Server restarted after the fix.

---

## Error #4 — Windows PermissionError on ChromaDB Files (WinError 32)

| Field          | Details |
|----------------|---------|
| **Reported At** | 2026-07-03 11:50:32 IST |
| **Severity**    | 🔴 Critical (App crash) |
| **Symptom**     | App crashes with `PermissionError` when uploading a second PDF or re-uploading |

### Error Message

```
PermissionError: [WinError 32] The process cannot access the file because it is
being used by another process: './chroma_db\66b31110-db45-44d0-8a90-25cc80bf9c51\data_level0.bin'
```

### Stack Trace Summary

```
app.py:70  →  initialize_chatbot()
app.py:45  →  shutil.rmtree(db_path)
shutil.py:701  →  os.unlink(fullname)  →  PermissionError [WinError 32]
```

### Root Cause

- **File:** `app.py`, Lines 44-45 — `shutil.rmtree(db_path)`
- **Cause:** On Windows, ChromaDB holds **file locks** on its internal `.bin` files (e.g., `data_level0.bin`). The `shutil.rmtree()` call tries to delete the entire `chroma_db` directory, but Windows refuses because the files are still locked by the in-memory Chroma instance from the previous `@st.cache_resource` session.
- **Why this is Windows-specific:** Linux/macOS allow deleting open files (they are unlinked and cleaned up when the last handle closes). Windows does not — any open file handle blocks deletion.

### Solution Applied ✅

**Redesigned `app.py`'s `initialize_chatbot()`** — eliminated `shutil.rmtree()` entirely with two key changes:

1. **Hash-based subdirectories** — Each uploaded file gets its own DB folder (`chroma_db/<file_hash>`), so different files don't conflict.
2. **Reuse existing embeddings** — If the DB for a file hash already exists, it's loaded directly without re-processing. New files get their own fresh directory.

```diff
  @st.cache_resource
  def initialize_chatbot(file_path, file_hash, model, temp, k):
-     db_path = CHROMA_PERSIST_DIR
-     if os.path.exists(db_path):
-         shutil.rmtree(db_path)
-
-     processor = Document_processor(file_path)
-     processed_document = processor.process_pdf()
-     vs = VectorStore(persist_dir=db_path)
-     vectordb = vs.create_from_documents(processed_document)
+     # Use a unique DB subdirectory per file
+     db_path = os.path.join(CHROMA_PERSIST_DIR, file_hash)
+
+     if os.path.exists(db_path):
+         # Reuse existing embeddings
+         vs = VectorStore(persist_dir=db_path)
+         vectordb = vs.load_existing_vectorstore()
+     else:
+         # Build fresh embeddings for new file
+         processed_document = Document_processor(file_path).process_pdf()
+         vs = VectorStore(persist_dir=db_path)
+         vectordb = vs.create_from_documents(processed_document)
+
      rag = RAGChain(model=model, temperature=temp, k=k)
      rag.build(vectordb)
      return rag
```

**Bonus improvements:**
- Removed unused `import shutil`.
- Same file uploaded twice now loads **instantly** (cached embeddings).

### Verification

- Server restarted after the fix.
- No more `PermissionError` on re-uploads.

---

## Error #5 — Invalid `persist_directory` Path (Relative Path + Escape Characters)

| Field          | Details |
|----------------|---------|
| **Reported At** | 2026-07-03 12:06:57 IST |
| **Severity**    | 🔴 Critical (Chroma failure) |
| **Symptom**     | Chroma fails to initialize because `persist_directory` resolves to an invalid or unexpected location |

### Root Cause

- **File:** `config.py`, Line 13 — `CHROMA_PERSIST_DIR = "./chroma_db"`
- **Cause:** The relative path `"./chroma_db"` is ambiguous on Windows:
  - It resolves relative to the **current working directory**, which may differ depending on how the app is launched.
  - Paths like `"D:\vector_db"` can silently break because `\v` is interpreted as a control character (`\x0b`).
  - Chroma expects a valid, existing directory path — not a relative string that may resolve incorrectly.

### Solution Applied ✅

**Switched all path handling to `pathlib.Path`** across three files:

#### 1. `config.py` — Safe absolute path from project root

```diff
+ from pathlib import Path

- CHROMA_PERSIST_DIR = "./chroma_db"
+ CHROMA_PERSIST_DIR = Path(__file__).resolve().parent / "chroma_db"
```

#### 2. `vector_store.py` — `pathlib` + `mkdir` in constructor

```diff
+ from pathlib import Path

  class VectorStore:
      def __init__(self, persist_dir=CHROMA_PERSIST_DIR, ...):
-         self.persist_dir = persist_dir
+         self.persist_dir = Path(persist_dir).resolve()
+         self.persist_dir.mkdir(parents=True, exist_ok=True)

      def create_from_documents(self, chunks):
          self.vectorstore = Chroma(
-             persist_directory=self.persist_dir,
+             persist_directory=str(self.persist_dir),
              ...
          )
```

#### 3. `app.py` — `Path` for db_path construction

```diff
+ from pathlib import Path

- db_path = os.path.join(CHROMA_PERSIST_DIR, file_hash)
+ db_path = Path(CHROMA_PERSIST_DIR) / file_hash

- if os.path.exists(db_path):
+ if db_path.exists():
```

### Additional Steps

- Ran `streamlit cache clear` before restart to flush stale cached resources.
- Debug log `Chroma directory: repr(str(self.persist_dir))` added to `VectorStore.__init__`.

### Verification

- Streamlit cache cleared.
- Server restarted successfully on `http://localhost:8501`.

---

## Error #6 — Colon in Model Name Creates Invalid Windows Directory Path

| Field          | Details |
|----------------|---------|
| **Reported At** | 2026-07-03 12:25:09 IST |
| **Severity**    | 🔴 Critical (App crash) |
| **Symptom**     | `NotADirectoryError: [WinError 267]` when selecting a model and uploading a PDF |

### Error Message

```
NotADirectoryError: [WinError 267] The directory name is invalid:
'D:\GEN AI Projects\Chatbot\chroma_db\70aebbe72126e12002e8acc07abdb0c3_gemma3:270m_0.0_4'
```

### Root Cause

- **File:** `app.py`, Line 89
- **Cause:** The `cache_key` string (`{file_hash}_{model}_{temp}_{k}`) was passed as the `file_hash` parameter to `initialize_chatbot()`. This string was used as the ChromaDB subdirectory name. Since Ollama model names contain colons (e.g., `gemma3:270m`), the resulting path `chroma_db/...gemma3:270m...` is **illegal on Windows** — colons are reserved for drive letter separators.

### Solution Applied ✅

**Passed `file_hash` (clean MD5 hex) instead of `cache_key` for the DB directory path:**

```diff
  with st.spinner("Processing document & building RAG pipeline..."):
-     qa_chain = initialize_chatbot(temp_path, cache_key, selected_model, temperature, top_k)
+     qa_chain = initialize_chatbot(temp_path, file_hash, selected_model, temperature, top_k)
```

**Why this is correct:** Embeddings depend only on the document content — not on the LLM model, temperature, or k. Using `file_hash` alone means:
- The DB directory name is a clean MD5 hex string (no special characters)
- Switching models reuses the same embeddings (no re-processing needed)
- `@st.cache_resource` still invalidates on model/temp/k changes since those are separate parameters

### Verification

- Server auto-reloads with Streamlit file watcher.

---

## Error #7 — Missing Search Wrapper Dependency (`ddgs`)

| Field          | Details |
|----------------|---------|
| **Reported At** | 2026-07-03 13:05:25 IST |
| **Severity**    | 🔴 Critical (App crash) |
| **Symptom**     | App crashes with `ImportError` when initializing `DuckDuckGoSearchRun` tool |

### Error Message

```
ImportError: Could not import ddgs python package. Please install it with `pip install -U ddgs`.
```

### Root Cause

- **File:** `rag_chain.py`, Line 18 — `self.search_tool = DuckDuckGoSearchRun()`
- **Cause:** Newer releases of `langchain-community` leverage the `ddgs` package directly as the programmatic binding interface for DuckDuckGo Search. Since only `duckduckgo-search` was initially installed, the module threw an import crash validating the environment.

### Solution Applied ✅

**Installed the required dependency and updated configurations:**
* Executed `pip install ddgs`.
* Appended `ddgs` to the dependency checklist in [requirements.txt](file:///d:/GEN%20AI%20Projects/Chatbot/requirements.txt).

### Verification

- Programmatic import verification passed.
- Server restarted and web search now resolves queries successfully.

---

## Error #8 — CacheReplayClosureError with Streamlit UI Elements

| Field          | Details |
|----------------|---------|
| **Reported At** | 2026-07-09 17:34:48 IST |
| **Severity**    | 🔴 Critical (App crash) |
| **Symptom**     | App crashes with `CacheReplayClosureError` during initialization |

### Error Message

```
streamlit.runtime.caching.cache_errors.CacheReplayClosureError: While running `initialize_chatbot()`, a streamlit element is called on some layout block created outside the function.
```

### Root Cause

- **File:** `app.py`, `initialize_chatbot()` function
- **Cause:** Using `@st.cache_resource` on a function that contains Streamlit UI rendering elements (`st.toast`, `st.write`). Streamlit tries to replay these elements from the cache on subsequent runs, but the original layout blocks (like `st.spinner`) they were attached to no longer exist, causing a closure replay error.

### Solution Applied ✅

**Removed UI elements from the cached function:**
Removed all `st.toast` and `st.write` calls from inside the `initialize_chatbot()` function in `app.py`. The function is now purely for computation and object initialization, making it safe for `@st.cache_resource`.

### Verification

- App successfully initialized without throwing the cache replay error on reload.

---

*Last updated: 2026-07-09 17:38 IST*

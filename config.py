"""Centralized configuration for the RAG Chatbot.

All settings (models, paths, chunking, reranking) are defined here
so you only need to change values in ONE place instead of hunting
through every file.
"""

import logging
from pathlib import Path

# --- Logging Setup ---
# This makes all logging.info / logging.warning / logging.error calls
# across the entire project actually print to the console.
# Without this line, every log message is silently thrown away.
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(name)-20s | %(levelname)-7s | %(message)s",
    datefmt="%H:%M:%S"
)

# Ollama settings
import os
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
DEFAULT_LLM_MODEL = "qwen2.5:1.5b"
DEFAULT_TEMPERATURE = 0.0
DEFAULT_TOP_K = 4

# Embedding settings
EMBEDDING_MODEL = "nomic-embed-text"

# Vector store settings — resolved to an absolute path safely
CHROMA_PERSIST_DIR = Path(__file__).resolve().parent / "chroma_db"

# Document processing settings
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 100

# Reranking settings
DEFAULT_ENABLE_RERANKING = False
DEFAULT_RERANK_TOP_N = 3
DEFAULT_RERANK_MODEL = "ms-marco-MiniLM-L-12-v2"


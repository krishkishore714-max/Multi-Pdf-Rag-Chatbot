"""Utility functions for interacting with the Ollama server."""

import requests
from config import OLLAMA_BASE_URL, EMBEDDING_MODEL

# Known embedding-only model families that should not appear in the chat model selector
EMBEDDING_MODEL_KEYWORDS = [
    "embed", "nomic-embed", "all-minilm", "bge", "e5-", "gte-",
    "sentence-transformers", "mxbai-embed"
]


def check_ollama_running(base_url=OLLAMA_BASE_URL):
    """Check if the Ollama server is reachable."""
    try:
        r = requests.get(f"{base_url}/api/tags", timeout=3)
        return r.status_code == 200
    except requests.ConnectionError:
        return False


def _is_embedding_model(model_name):
    """Check if a model name looks like an embedding-only model."""
    name_lower = model_name.lower()
    # Exclude the configured embedding model
    if name_lower == EMBEDDING_MODEL.lower():
        return True
    # Exclude models matching known embedding keywords
    return any(kw in name_lower for kw in EMBEDDING_MODEL_KEYWORDS)


def get_ollama_models(base_url=OLLAMA_BASE_URL):
    """Fetch list of locally installed Ollama chat/LLM models (excludes embedding models)."""
    try:
        r = requests.get(f"{base_url}/api/tags", timeout=3)
        models = r.json().get("models", [])
        # Filter out embedding-only models
        chat_models = [m["name"] for m in models if not _is_embedding_model(m["name"])]
        return chat_models
    except Exception:
        return []


def get_ollama_models_detailed(base_url=OLLAMA_BASE_URL):
    """Fetch detailed info for all locally installed chat models."""
    try:
        r = requests.get(f"{base_url}/api/tags", timeout=3)
        models = r.json().get("models", [])
        detailed = []
        for m in models:
            if not _is_embedding_model(m["name"]):
                size_gb = m.get("size", 0) / (1024 ** 3)
                detailed.append({
                    "name": m["name"],
                    "size": f"{size_gb:.1f} GB" if size_gb >= 1 else f"{m.get('size', 0) / (1024 ** 2):.0f} MB",
                    "modified": m.get("modified_at", "Unknown"),
                })
        return detailed
    except Exception:
        return []

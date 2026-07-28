"""Modular reranking utility using FlashRank."""

import logging
from config import DEFAULT_RERANK_MODEL

logger = logging.getLogger(__name__)


def get_reranker(model_name: str = DEFAULT_RERANK_MODEL, top_n: int = 3):
    """
    Safely initialize and return a LangChain-compatible FlashRank document compressor.
    
    Falls back to None if the library is not installed or fails to initialize.
    Import order of flashrank.Ranker is explicitly controlled to prevent 
    potential PydanticUserError issues in langchain_community.
    """
    try:
        # Import order is critical to prevent Pydantic initialization issues
        from flashrank import Ranker
        from langchain_community.document_compressors import FlashrankRerank

        logger.info(f"Initializing FlashRank reranker with model: {model_name} (top_n={top_n})")
        return FlashrankRerank(model=model_name, top_n=top_n)
    except Exception as e:
        logger.error(f"Failed to initialize FlashRank reranker: {e}. Reranking will be bypassed.")
        return None

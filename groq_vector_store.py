"""Vector store module using ChromaDB and HuggingFace SentenceTransformers embeddings.

Specifically designed for cloud/online deployment (e.g. Streamlit Cloud, HuggingFace Spaces)
without requiring local Ollama server running.
"""

import time
import logging
from pathlib import Path
from langchain_chroma import Chroma

try:
    from langchain_huggingface import HuggingFaceEmbeddings
except ImportError:
    from langchain_community.embeddings import HuggingFaceEmbeddings

logger = logging.getLogger(__name__)

DEFAULT_HF_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
BATCH_SIZE = 32
MAX_RETRIES = 3
RETRY_DELAY_BASE = 2


class GroqVectorStore:
    """Vector store manager utilizing HuggingFace SentenceTransformers for embeddings."""

    def __init__(self, persist_dir="./chroma_db_groq", embedding_model=DEFAULT_HF_MODEL):
        self.persist_dir = Path(persist_dir).resolve()
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.model_name = embedding_model

        logger.info(f"Initializing HuggingFace Embeddings with model: {embedding_model}")
        self.embeddings = HuggingFaceEmbeddings(
            model_name=embedding_model,
            model_kwargs={'device': 'cpu'},
            encode_kwargs={'normalize_embeddings': True}
        )
        self.vectorstore = None

    def create_from_documents(self, chunks):
        """Create vector store from document chunks with batched embeddings."""
        self.vectorstore = Chroma(
            persist_directory=str(self.persist_dir),
            embedding_function=self.embeddings
        )

        total = len(chunks)
        if total == 0:
            return self.vectorstore

        logger.info(f"Embedding {total} chunks in batches of {BATCH_SIZE} using {self.model_name}...")

        for i in range(0, total, BATCH_SIZE):
            batch = chunks[i : i + BATCH_SIZE]
            batch_num = (i // BATCH_SIZE) + 1
            total_batches = (total + BATCH_SIZE - 1) // BATCH_SIZE

            for attempt in range(1, MAX_RETRIES + 1):
                try:
                    self.vectorstore.add_documents(batch)
                    logger.info(f"  ✅ Batch {batch_num}/{total_batches} embedded successfully.")
                    break
                except Exception as e:
                    delay = RETRY_DELAY_BASE * (2 ** (attempt - 1))
                    if attempt < MAX_RETRIES:
                        logger.warning(f"  ⚠️ Batch {batch_num} failed (attempt {attempt}): {e}. Retrying in {delay}s...")
                        time.sleep(delay)
                    else:
                        logger.error(f"  ❌ Batch {batch_num} failed after {MAX_RETRIES} retries: {e}")
                        raise e

        logger.info(f"✅ All {total} chunks embedded successfully.")
        return self.vectorstore

    def add_documents_batched(self, chunks):
        """Add new document chunks to the existing vector store."""
        if not self.vectorstore:
            self.load_existing_vectorstore()

        total = len(chunks)
        if total == 0:
            return self.vectorstore

        for i in range(0, total, BATCH_SIZE):
            batch = chunks[i : i + BATCH_SIZE]
            self.vectorstore.add_documents(batch)
        return self.vectorstore

    def load_existing_vectorstore(self):
        """Load existing vector store from persistence directory."""
        self.vectorstore = Chroma(
            persist_directory=str(self.persist_dir),
            embedding_function=self.embeddings
        )
        return self.vectorstore

    def get_retriever(self, k=5):
        """Get retriever interface from vectorstore."""
        if not self.vectorstore:
            self.load_existing_vectorstore()
        return self.vectorstore.as_retriever(search_kwargs={"k": k})

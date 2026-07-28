"""Vector store module using ChromaDB.

Handles creating, loading, and adding documents to the local
ChromaDB vector database. Includes batched embedding with
automatic retry logic to handle Ollama timeouts.
"""

import time
import logging
from pathlib import Path
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings
from config import CHROMA_PERSIST_DIR, EMBEDDING_MODEL

logger = logging.getLogger(__name__)

# --- Batching & Retry Settings ---
BATCH_SIZE = 10          # Number of chunks sent to Ollama per embedding call
MAX_RETRIES = 3          # Retry attempts per batch on failure
RETRY_DELAY_BASE = 5     # Base delay in seconds (doubles each retry)


class VectorStore:

    def __init__(self, persist_dir=CHROMA_PERSIST_DIR, embedding_model=EMBEDDING_MODEL):
        # Ensure persist_dir is a proper Path and create it if needed
        self.persist_dir = Path(persist_dir).resolve()
        self.persist_dir.mkdir(parents=True, exist_ok=True)

        self.embeddings = OllamaEmbeddings(model=embedding_model)
        self.vectorstore = None

        logger.info(f"Chroma directory: {repr(str(self.persist_dir))}")

    def create_from_documents(self, chunks):
        """Create vector store from document chunks using batched embedding with retries."""

        # Initialize an empty Chroma collection with a safe absolute path
        self.vectorstore = Chroma(
            persist_directory=str(self.persist_dir),
            embedding_function=self.embeddings
        )

        total = len(chunks)
        logger.info(f"Embedding {total} chunks in batches of {BATCH_SIZE}...")

        for i in range(0, total, BATCH_SIZE):
            batch = chunks[i : i + BATCH_SIZE]
            batch_num = (i // BATCH_SIZE) + 1
            total_batches = (total + BATCH_SIZE - 1) // BATCH_SIZE

            for attempt in range(1, MAX_RETRIES + 1):
                try:
                    self.vectorstore.add_documents(batch)
                    logger.info(f"  ✅ Batch {batch_num}/{total_batches} done ({len(batch)} chunks)")
                    break  # Success — move to next batch
                except Exception as e:
                    delay = RETRY_DELAY_BASE * (2 ** (attempt - 1))
                    if attempt < MAX_RETRIES:
                        logger.warning(
                            f"  ⚠️ Batch {batch_num} failed (attempt {attempt}/{MAX_RETRIES}): {e}\n"
                            f"     Retrying in {delay}s..."
                        )
                        time.sleep(delay)
                    else:
                        logger.error(
                            f"  ❌ Batch {batch_num} failed after {MAX_RETRIES} attempts: {e}"
                        )
                        raise  # Re-raise after all retries exhausted

        logger.info(f"✅ All {total} chunks embedded successfully.")
        return self.vectorstore

    def add_documents_batched(self, chunks):
        """Add new document chunks to the existing vector store in batches with retries."""
        if not self.vectorstore:
            self.load_existing_vectorstore()

        total = len(chunks)
        if total == 0:
            return self.vectorstore

        logger.info(f"Adding {total} new chunks to vector store in batches of {BATCH_SIZE}...")
        for i in range(0, total, BATCH_SIZE):
            batch = chunks[i : i + BATCH_SIZE]
            batch_num = (i // BATCH_SIZE) + 1
            total_batches = (total + BATCH_SIZE - 1) // BATCH_SIZE

            for attempt in range(1, MAX_RETRIES + 1):
                try:
                    self.vectorstore.add_documents(batch)
                    logger.info(f"  ✅ Batch {batch_num}/{total_batches} done ({len(batch)} chunks)")
                    break
                except Exception as e:
                    delay = RETRY_DELAY_BASE * (2 ** (attempt - 1))
                    if attempt < MAX_RETRIES:
                        logger.warning(
                            f"  ⚠️ Batch {batch_num} failed (attempt {attempt}/{MAX_RETRIES}): {e}\n"
                            f"     Retrying in {delay}s..."
                        )
                        time.sleep(delay)
                    else:
                        logger.error(
                            f"  ❌ Batch {batch_num} failed after {MAX_RETRIES} attempts: {e}"
                        )
                        raise
        return self.vectorstore

    def load_existing_vectorstore(self):
        self.vectorstore = Chroma(
            persist_directory=str(self.persist_dir),
            embedding_function=self.embeddings
        )
        return self.vectorstore

    def get_retriever(self, k=5):
        return self.vectorstore.as_retriever(search_kwargs={"k": k})

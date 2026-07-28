import os
from dotenv import load_dotenv
from document_processor import DocumentProcessor
from vector_store import VectorStore
from config import CHROMA_PERSIST_DIR


def main():
    load_dotenv()

    pdf_path = os.getenv("PDF_PATH", "ISO Rag sample pdf.pdf")

    print(f"Loading and splitting document: {pdf_path}")
    processor = DocumentProcessor(pdf_path)
    chunks = processor.process_pdf()

    print("Generating embeddings and updating local vector store...")
    vs = VectorStore(persist_dir=CHROMA_PERSIST_DIR)
    vs.create_from_documents(chunks)
    print("Database built and saved successfully! You can now use query.py.")


if __name__ == "__main__":
    main()
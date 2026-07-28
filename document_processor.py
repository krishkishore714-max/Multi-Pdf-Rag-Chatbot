"""Document processing module.

Handles loading PDF files, splitting them by Markdown headers,
and then further splitting into smaller overlapping chunks
that are small enough for the embedding model to process.
"""

from langchain_pymupdf4llm import PyMuPDF4LLMLoader
from langchain_core.documents import Document
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter
from config import CHUNK_SIZE, CHUNK_OVERLAP


class DocumentProcessor:
    def __init__(self, file_path, chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP):
        self.file_path = file_path
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def process_pdf(self):
        loader = PyMuPDF4LLMLoader(
            self.file_path,
            mode="single"
        )
        headers_to_split_on = [
            ("#", "Header_1"),
            ("##", "Header_2"),
            ("###", "Header_3"),
        ]
        markdown_splitter = MarkdownHeaderTextSplitter(
            headers_to_split_on=headers_to_split_on,
            strip_headers=False
        )
        docs = loader.load()
        markdown_content = "\n\n".join(doc.page_content for doc in docs)
        structural_chunks = markdown_splitter.split_text(markdown_content)
        for chunk in structural_chunks:
            chunk.metadata["source"] = self.file_path

        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap
        )
        return text_splitter.split_documents(structural_chunks)

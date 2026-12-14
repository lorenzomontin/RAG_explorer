"""The same dense retrieval, built with LangChain, so both can be scored alike.

Two splitters, so you can change one thing at a time:
  words     - our own chunks. Only embedding storage and search are LangChain's.
  recursive - LangChain's splitter, measured in CHARACTERS and applied per page.
"""
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from rag.chunking import chunk_pages
from rag.loading import read_file, read_pages

RECURSIVE_SIZE = 1000  # characters
RECURSIVE_OVERLAP = 150


def split_words(path, size, overlap):
    """Our chunker, wrapped in LangChain Documents."""
    return [Document(page_content=text, metadata={"pages": pages})
            for text, pages in chunk_pages(read_pages(path), size, overlap)]


def split_recursive(path):
    """LangChain's loader and splitter."""
    if str(path).lower().endswith(".pdf"):
        documents = PyPDFLoader(str(path)).load()  # one Document per page
    else:
        documents = [Document(page_content=read_file(path), metadata={})]
    splitter = RecursiveCharacterTextSplitter(chunk_size=RECURSIVE_SIZE, chunk_overlap=RECURSIVE_OVERLAP)
    chunks = splitter.split_documents(documents)
    for chunk in chunks:
        chunk.metadata["pages"] = {chunk.metadata.get("page", 0) + 1}  # LangChain counts from 0
    return chunks


def build_index(paths, size, overlap, embeddings, splitter="words"):
    """Same shape as rag.pipeline.build_index, with a FAISS store instead of a matrix."""
    documents = []
    for path in paths:
        parts = split_words(path, size, overlap) if splitter == "words" else split_recursive(path)
        for part in parts:
            part.metadata.update(id=len(documents), source=Path(path).name)
            documents.append(part)
    if not documents:
        return None
    return {
        "chunks": [(d.metadata["source"], d.page_content) for d in documents],
        "pages": [d.metadata["pages"] for d in documents],
        "store": FAISS.from_documents(documents, embeddings),
    }


def search(question, index, depth=10):
    """Chunk indices, best first."""
    return [d.metadata["id"] for d in index["store"].similarity_search(question, k=depth)]

"""RAG pipeline: index documents, search them, build the prompt."""
from pathlib import Path

from rag.chunking import chunk_pages
from rag.loading import read_pages
from rag.retrieval import build_bm25, fuse_ranks, retrieve_bm25, retrieve_dense


def build_index(paths, size, overlap, embedder):
    """Read, chunk and embed the documents. Returns None if there is no text."""
    chunks = []  # (source, text)
    pages = []  # page numbers of each chunk, in the same order
    for path in paths:
        for text, numbers in chunk_pages(read_pages(path), size, overlap):
            chunks.append((Path(path).name, text))
            pages.append(numbers)
    if not chunks:
        return None
    vectors = embedder.encode([text for _, text in chunks], normalize_embeddings=True)
    return {"chunks": chunks, "pages": pages, "vectors": vectors, "bm25": build_bm25(chunks)}


def search(question, index, embedder, retriever="dense", depth=10, prefix=""):
    """Return (chunk indices, best first; cosine similarity of every chunk)."""
    dense, scores = retrieve_dense(question, index["vectors"], embedder, depth, prefix)
    if retriever == "dense":
        return list(dense), scores
    lexical = retrieve_bm25(question, index["bm25"], depth)
    if retriever == "bm25":
        return list(lexical), scores
    return fuse_ranks(dense, lexical, depth), scores


def make_prompt(question, chunks, flag_conflicts=False):
    """Build the grounded prompt from a list of (source, text) chunks."""
    context = "\n\n".join(
        f"[{n}] (source: {source}) {text}" for n, (source, text) in enumerate(chunks, start=1)
    )
    instructions = (
        "Answer the question using only the context below. "
        "Quote numbers exactly as they appear in the context, digit for digit. "
        "If a specific fact is not stated in the context, say 'not stated in the context' for that fact. "
        "Do not guess. If the context does not contain the answer at all, say you don't know."
    )
    if flag_conflicts:
        instructions += (
            " If different sources give different answers, do not pick one silently: "
            "mention both answers and name the source of each."
        )
    return f"{instructions}\n\nContext:\n{context}\n\nQuestion: {question}\nAnswer:"
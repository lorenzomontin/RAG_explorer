"""Retrieval: dense (cosine), BM25 (keywords) and rank fusion."""

import math
import re
from collections import defaultdict

import numpy as np


def retrieve_dense(question, vectors, embedder, k, prefix=""):
    """Return (indices of the k most similar chunks, similarity of every chunk).
    `vectors` must be normalized, so a dot product equals cosine similarity.
    `prefix` is added to the question only (some models, such as bge, expect it).
    """
    q_vec = embedder.encode([prefix + question], normalize_embeddings=True)[0]
    scores = vectors @ q_vec
    return np.argsort(-scores)[:k], scores


# ---------- BM25 (lexical) retrieval ----------
BM25_K1 = 1.5  # term-frequency saturation: the 10th repetition adds little
BM25_B = 0.75  # length normalization: long chunks don't win by being long


def bm25_tokenize(text):
    """Lowercase word tokens, digits kept: '93,239' and 'CatBoost' both match."""
    return re.findall(r"[a-z0-9]+", text.lower())


def build_bm25(chunks):
    """Pure-python BM25 index over all chunks: tokenized documents, inverse
    document frequencies, and average document length. No extra dependency."""
    doc_tokens = [bm25_tokenize(t) for _, t in chunks]
    df = {}
    for tokens in doc_tokens:
        for term in set(tokens):
            df[term] = df.get(term, 0) + 1
    n_docs = len(doc_tokens)
    idf = {t: math.log((n_docs - d + 0.5) / (d + 0.5) + 1.0) for t, d in df.items()}
    avgdl = sum(len(t) for t in doc_tokens) / max(len(doc_tokens), 1)
    return doc_tokens, idf, avgdl


def retrieve_bm25(question, bm25_index, k):
    """Indices of up to k chunks with the highest BM25 score for the question
    (fewer, or none, if few chunks share a word with it).
    BM25 rewards exact term matches, especially rare ones: '77,863',
    'CatBoost', 'langdetect'. It cannot bridge vocabulary differences, which
    is exactly what the dense retriever is good at."""
    doc_tokens, idf, avgdl = bm25_index
    q_terms = bm25_tokenize(question)
    scores = []
    for tokens in doc_tokens:
        score, dl = 0.0, len(tokens)
        for term in q_terms:
            if term not in idf:
                continue
            tf = tokens.count(term)
            score += (
                idf[term]
                * tf
                * (BM25_K1 + 1)
                / (tf + BM25_K1 * (1 - BM25_B + BM25_B * dl / avgdl))
            )
        scores.append(score)
    scores = np.array(scores)
    best = np.argsort(-scores)[:k]
    return best[scores[best] > 0]  # a zero score means no shared word: not a result


def fuse_ranks(dense_order, bm25_order, k, rrf_k=60):
    """Reciprocal Rank Fusion: score(chunk) = sum of 1/(60 + rank) across both
    retrievers. Merges two ranked lists without comparing raw scores (BM25
    and cosine live on different scales). One retriever being very sure beats
    two being lukewarm."""
    fused = defaultdict(float)
    for order in (dense_order, bm25_order):
        for rank, i in enumerate(order, start=1):
            fused[i] += 1.0 / (rrf_k + rank)
    best = sorted(fused.items(), key=lambda item: -item[1])
    return [i for i, _ in best[:k]]

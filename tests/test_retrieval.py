import numpy as np

from rag.retrieval import build_bm25, fuse_ranks, retrieve_bm25, retrieve_dense


class FakeEmbedder:
    """Stands in for the real model: every question points along the x axis."""

    def encode(self, texts, normalize_embeddings=True):
        return np.array([[1.0, 0.0]])


def test_dense_returns_the_most_similar_chunk_first():
    vectors = np.array([[0.0, 1.0], [1.0, 0.0], [0.6, 0.8]])
    top, _ = retrieve_dense("any question", vectors, FakeEmbedder(), k=2)
    assert list(top) == [1, 2]


def test_bm25_prefers_the_chunk_with_the_rare_word():
    chunks = [("a.txt", "the model was trained"),
              ("a.txt", "the CatBoost model"),
              ("a.txt", "the data was split")]
    top = retrieve_bm25("CatBoost", build_bm25(chunks), k=1)
    assert list(top) == [1]


def test_fusion_rewards_chunks_that_both_retrievers_like():
    assert fuse_ranks([1, 2, 3], [2, 4, 1], k=2) == [2, 1]


def test_bm25_returns_nothing_when_no_word_matches():
    chunks = [("a.txt", "the model was trained"), ("a.txt", "the data was split")]
    assert len(retrieve_bm25("zebra", build_bm25(chunks), k=3)) == 0


def test_bm25_returns_only_chunks_that_share_a_word():
    chunks = [("a.txt", "alpha beta"), ("a.txt", "gamma delta"), ("a.txt", "alpha gamma")]
    top = retrieve_bm25("alpha", build_bm25(chunks), k=3)
    assert set(top) == {0, 2}

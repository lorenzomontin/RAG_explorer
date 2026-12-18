import pytest

pytest.importorskip("langchain_community")
pytest.importorskip("faiss")

from langchain_core.embeddings import DeterministicFakeEmbedding

from rag.langchain_backend import build_index, search


def test_a_chunk_finds_itself(tmp_path):
    path = tmp_path / "doc.txt"
    path.write_text("one two three four five six")
    index = build_index(
        [path], size=2, overlap=0, embeddings=DeterministicFakeEmbedding(size=32)
    )
    assert search("three four", index, depth=1) == [1]
    assert index["chunks"][1] == ("doc.txt", "three four")

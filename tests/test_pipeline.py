import numpy as np

from rag.pipeline import build_index, make_prompt, search


class FakeEmbedder:
    """Stands in for the real model: counts two words."""

    def encode(self, texts, normalize_embeddings=True):
        counts = np.array([[t.count("cat") + 0.01, t.count("dog") + 0.01] for t in texts])
        return counts / np.linalg.norm(counts, axis=1, keepdims=True)


def test_index_then_search_finds_the_right_document(tmp_path):
    (tmp_path / "cats.txt").write_text("cat cat cat")
    (tmp_path / "dogs.txt").write_text("dog dog dog")
    paths = [tmp_path / "cats.txt", tmp_path / "dogs.txt"]
    index = build_index(paths, size=10, overlap=0, embedder=FakeEmbedder())
    order, _ = search("dog", index, FakeEmbedder())
    assert index["chunks"][order[0]][0] == "dogs.txt"


def test_prompt_numbers_the_chunks_and_names_the_source():
    prompt = make_prompt("Who?", [("a.txt", "first"), ("b.txt", "second")])
    assert "[1] (source: a.txt) first" in prompt
    assert "[2] (source: b.txt) second" in prompt

def test_conflict_instruction_only_when_asked():
    assert "different sources" not in make_prompt("Q?", [("a.txt", "x")])
    assert "different sources" in make_prompt("Q?", [("a.txt", "x")], flag_conflicts=True)


def test_hybrid_search_returns_indices(tmp_path):
    (tmp_path / "cats.txt").write_text("cat cat cat")
    (tmp_path / "dogs.txt").write_text("dog dog dog")
    index = build_index([tmp_path / "cats.txt", tmp_path / "dogs.txt"], size=10, overlap=0,
                        embedder=FakeEmbedder())
    order, _ = search("dog", index, FakeEmbedder(), retriever="hybrid")
    assert index["chunks"][order[0]][0] == "dogs.txt"

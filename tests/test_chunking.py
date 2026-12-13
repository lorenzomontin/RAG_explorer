from rag.chunking import chunk_text

def test_neighbouring_chunks_share_the_overlap():
    chunks = chunk_text("a b c d e f g", size=4, overlap=1)
    assert chunks == ["a b c d", "d e f g", "g"]

def test_empty_text_chunks():
    assert chunk_text("", size=4 , overlap=1) == []
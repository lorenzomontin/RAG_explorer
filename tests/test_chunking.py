from rag.chunking import chunk_text


def test_neighbouring_chunks_share_the_overlap():
    chunks = chunk_text("a b c d e f g", size=4, overlap=1)
    assert chunks == ["a b c d", "d e f g"]  # no extra chunk that only repeats "g"


def test_empty_text_chunks():
    assert chunk_text("", size=4, overlap=1) == []


def test_short_tail_with_new_words_is_kept():
    # "g h" adds new words (h), so it is not redundant.
    assert chunk_text("a b c d e f g h", size=4, overlap=1) == [
        "a b c d",
        "d e f g",
        "g h",
    ]


def test_text_shorter_than_one_chunk_gives_one_chunk():
    assert chunk_text("a b", size=4, overlap=1) == ["a b"]

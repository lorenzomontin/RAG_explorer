def chunk_text(text,size,overlap):
    """Splitting text into chunks of words, neighbours share 'overlap' words"""
    words = text.split()
    size = int(size)
    step = max(size - int(overlap),1)
    chunks = []
    for i in range(0, len(words), step):
        chunks.append(" ".join(words[i:i + size]))
        if i + size >= len(words):
            break  # the next chunk would lie entirely inside this one
    return chunks


def chunk_pages(pages, size, overlap):
    """Like chunk_text, but also return the page numbers (from 1) each chunk touches."""
    page_of_word = [n for n, page in enumerate(pages, start=1) for _ in page.split()]
    size = int(size)
    step = max(size - int(overlap), 1)
    chunks = chunk_text(" ".join(pages), size, overlap)
    return [(chunk, set(page_of_word[i * step:i * step + size])) for i, chunk in enumerate(chunks)]

def chunk_text(text,size,overlap):
    """Splitting text into chunks of words, neighbours share 'overlap' words"""
    words = text.split()
    size = int(size)
    step = max(size - int(overlap),1)
    return [" ".join(words[i:i + size]) for i in range(0, len(words), step)]
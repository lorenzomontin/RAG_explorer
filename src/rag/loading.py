from pypdf import PdfReader


def read_pages(path):
    """Return a document as a list of page texts. TXT and MD files count as one page."""
    path = str(path)
    if path.lower().endswith(".pdf"):
        return [page.extract_text() or "" for page in PdfReader(path).pages]
    with open(path, encoding="utf-8", errors="ignore") as f:
        return [f.read()]


def read_file(path):
    """Return the whole text of a document."""
    return "\n".join(read_pages(path))

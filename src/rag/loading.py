from pypdf import PdfReader


def read_file(path):
    """Return the text of a PDF, TXT or MD file."""
    path = str(path)
    if path.lower().endswith(".pdf"):
        return "\n".join(page.extract_text() or "" for page in PdfReader(path).pages)
    with open(path, encoding="utf-8", errors="ignore") as f:
        return f.read()
"""Scoring shared by every pipeline: find the gold chunk, then compute metrics."""
import re

# Common words that say nothing about WHERE an answer lives.
STOPWORDS = {
    "the", "a", "an", "and", "or", "of", "to", "in", "on", "for", "with",
    "was", "were", "is", "are", "be", "been", "being", "by", "as", "at",
    "from", "that", "this", "these", "those", "not", "only", "than", "then",
    "when", "where", "which", "while", "so", "such", "both", "each", "more",
    "most", "other", "some", "any", "all", "into", "over", "under",
    "between", "during", "after", "before", "above", "below", "up", "down",
    "out", "off", "again", "further", "once", "here", "there", "its", "it",
    "they", "them", "their", "we", "our", "you", "your", "he", "she", "his",
    "her", "do", "does", "did", "have", "has", "had", "will", "would", "can",
    "could", "should", "may", "might", "must", "also", "however", "therefore",
    "instead", "across", "within", "without", "per", "via", "one", "two",
    "three", "four", "five", "using", "used", "use", "based", "data",
    "dataset", "datasets", "model", "models", "thesis", "article",
    "articles", "results", "result", "value", "values", "table", "section",
    "chapter", "test", "training", "validation",
}

# Superscripts to plain digits, so 'R²' in the PDF matches 'R2' in the answer.
SUPERSCRIPTS = {"²": "2", "³": "3", "¹": "1", "⁰": "0"}


# ---------- Gold matching ----------
def replace_superscripts(text):
    """'R²' -> 'R2'. Must run before tokenizing, or the regex cuts 'R²' down to 'R'."""
    for sup, digit in SUPERSCRIPTS.items():
        text = text.replace(sup, digit)
    return text


def normalize(text):
    """Lowercase, superscripts to digits, drop thousands separators:
    '93,239' then matches '93239'-style text and 'R²' matches 'R2'."""
    return replace_superscripts(text).lower().replace(",", "")


def extract_anchors(ground_truth):
    """Distinctive tokens of the expected answer: numbers, percentages,
    capitalized terms, and long words that are not stopwords."""
    anchors = set()
    # Commas are allowed inside a token so '93,239' stays one number; trailing
    # punctuation is stripped so 'sample.' and '2016.' (end of sentence) match
    # the same words in the middle of a chunk.
    for tok in re.findall(r"[A-Za-z0-9][A-Za-z0-9'+%./,-]*", replace_superscripts(ground_truth)):
        tok = tok.rstrip(".,'-/")
        low = tok.lower()
        if low in STOPWORDS:
            continue
        if any(c.isdigit() for c in tok) or tok[0].isupper() or len(low) >= 7:
            anchors.add(normalize(tok))
    return sorted(anchors)


def anchor_in(anchor, chunk_norm):
    """Whole-token match, so 'r2' does not fire inside '2016'."""
    return re.search(r"(?<!\w)" + re.escape(anchor) + r"(?!\w)", chunk_norm) is not None


def rank_of_gold(order, gold, chunks_norm):
    """Rank (1-based) of the first chunk in `order` (a retriever's ranked
    chunk indices) containing the gold signal, or None. `gold` is a snippet
    string or a list of anchors."""
    for rank, i in enumerate(order, start=1):
        if isinstance(gold, str):  # verbatim snippet: exact match
            if normalize(gold) in chunks_norm[i]:
                return rank
        else:  # anchors: at least half of them must appear
            hits = sum(anchor_in(a, chunks_norm[i]) for a in gold)
            if hits * 2 >= len(gold):
                return rank
    return None


# ---------- Metrics ----------
def compute_metrics(ranks, top_k):
    """hit@1, hit@k and MRR from the gold rank of each question (None = not found)."""
    n = len(ranks)
    return {
        "questions": n,
        "hit@1": sum(r == 1 for r in ranks) / n,
        f"hit@{top_k}": sum(r is not None and r <= top_k for r in ranks) / n,
        "mrr": sum(1 / r for r in ranks if r) / n,
    }


# ---------- Page-based precision and recall ----------
def parse_pages(text):
    """Turn a pdf_pages cell such as '10;13' into {10, 13}."""
    return {int(part) for part in text.split(";") if part.strip()}


def precision_recall_at_k(order, chunk_pages, gold_pages, k):
    """A chunk is relevant if it touches a gold page.

    precision = relevant chunks in the top k / k
    recall    = relevant chunks in the top k / all relevant chunks
    """
    relevant = {i for i, pages in enumerate(chunk_pages) if pages & gold_pages}
    found = sum(i in relevant for i in order[:k])
    return found / k, (found / len(relevant) if relevant else 0.0)

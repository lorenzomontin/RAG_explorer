from rag.chunking import chunk_pages
from rag.evaluation import (
    compute_metrics,
    extract_anchors,
    normalize,
    parse_pages,
    precision_recall_at_k,
    rank_of_gold,
)


def test_metrics_match_a_hand_calculation():
    # Four questions: found at rank 1, rank 2, rank 4, and not found.
    m = compute_metrics([1, 2, 4, None], top_k=3)
    assert m["hit@1"] == 1 / 4
    assert m["hit@3"] == 2 / 4
    assert m["mrr"] == (1 + 1 / 2 + 1 / 4) / 4


def test_gold_rank_is_the_first_chunk_with_the_anchors():
    chunks = [normalize("nothing here"), normalize("CatBoost had an RMSE of 1.330")]
    gold = extract_anchors("CatBoost: RMSE 1.330")
    assert rank_of_gold([0, 1], gold, chunks) == 2


def test_precision_and_recall_by_page():
    # Chunks 0 and 2 touch page 12; only chunk 0 is in the top 3.
    pages = [{12}, {3}, {12, 13}, {4}]
    precision, recall = precision_recall_at_k([0, 1, 3, 2], pages, parse_pages("12"), k=3)
    assert precision == 1 / 3
    assert recall == 1 / 2


def test_chunks_remember_their_pages():
    chunks = chunk_pages(["a b c", "d e"], size=2, overlap=0)
    assert chunks == [("a b", {1}), ("c d", {1, 2}), ("e", {2})]


def test_anchors_keep_numbers_whole_and_drop_trailing_punctuation():
    anchors = extract_anchors("93,239 articles in the raw dataset and 77,863 in the final sample.")
    assert "93239" in anchors and "77863" in anchors
    assert not any(a.endswith(".") for a in anchors)  # 'sample.' used to sneak in via its dot


def test_gold_is_found_mid_sentence_despite_final_punctuation():
    chunks = [normalize("The final sample has 77,863 articles, published in 2016, in total")]
    gold = extract_anchors("77,863 articles in the final sample, published in 2016.")
    assert rank_of_gold([0], gold, chunks) == 1


def test_superscripts_in_the_ground_truth_become_digits():
    assert "r2" in extract_anchors("The R² was 0.532") and "r" not in extract_anchors("The R² was 0.532")

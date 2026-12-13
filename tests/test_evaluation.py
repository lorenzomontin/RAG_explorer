from rag.evaluation import compute_metrics, extract_anchors, normalize, rank_of_gold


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
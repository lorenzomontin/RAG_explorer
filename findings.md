# RAG pipeline findings

Experiment log for the first RAG project (Montin thesis Q&A). Pipeline: pypdf extraction → word chunking → SentenceTransformer dense retrieval (cosine) → llama3.2:3b via Ollama. Eval: 15 hand-written questions with ground-truth answers (13 answerable, 2 unanswerable traps), scored by hit@1, hit@3, MRR using keyword anchors derived from ground truth.

All retrieval numbers below were measured on 2026-12-16 with the corrected evaluator (13 answerable questions, top-k 3, `--no-llm`) and are logged in `results.json`. Entries in that file dated before 2026-12-16 come from the earlier evaluator, which split numbers like `93,239` and kept sentence-final dots on keywords, so it under-counted hits. One question is worth about 7.7 points, so small gaps are hints, not proof.

## Retriever comparison

Chunk size 200, overlap 20, all-MiniLM-L6-v2, 62 chunks.

| Retriever | hit@1 | hit@3 | MRR |
| --- | --- | --- | --- |
| Dense | 53.8% | 100% | 0.744 |
| BM25 | 53.8% | 76.9% | 0.664 |
| Hybrid (RRF) | 76.9% | 92.3% | 0.865 |

Hybrid puts the gold chunk first for three more questions than dense does. Dense never misses in the top 3; BM25 and hybrid miss the single `comparison` question.

## Chunking and embedder ladder (dense retriever)

| Config | Chunks | hit@1 | hit@3 | MRR |
| --- | --- | --- | --- | --- |
| 100 words / overlap 20 | 138 | 53.8% | 84.6% | 0.731 |
| 150 / 20 | 85 | 46.2% | 76.9% | 0.643 |
| **200 / 20 (chosen)** | 62 | 53.8% | **100%** | **0.744** |
| 200 / 0 | 56 | 38.5% | 69.2% | 0.579 |
| 200 / 50 | 74 | 46.2% | 84.6% | 0.665 |
| 200 / 20, gte-small | 62 | 53.8% | 69.2% | 0.637 |
| 200 / 20, bge-small with query prefix | 62 | 46.2% | 69.2% | 0.591 |

## Retrieval findings

1. **Chunk size 200 with overlap 20 is the best setting tried.** It has the top hit@3 and MRR. The trend is not monotonic: 100 words beats 150 (MRR 0.731 against 0.643), and 100 is close to 200 on MRR, so the gain over 100 is two questions at hit@3.
2. **Overlap matters.** With no overlap, hit@3 falls from 100% to 69.2% and MRR to 0.579 (facts on chunk boundaries get split). Overlap 50 is also worse than 20 (hit@3 84.6%).
3. **MiniLM beat both alternatives** at this configuration: gte-small and bge-small (with the query prefix it needs) trail by about 0.11 and 0.15 MRR.
4. **Dense finds the right chunk but not always first.** With dense retrieval every question type reaches 100% hit@3, but MRR is low for `multi_hop` (0.417), `synthesis` (0.333) and the comparison and paraphrase questions (0.5). Hybrid lifts MRR to 0.865.

## Generation findings (manual grading, full run at winner config)

Graded before the evaluator fix, so the `Gold rank` column uses the old matching (for example question 2 shows `-` only because of the anchor bug).

| # | Type | Gold rank | Verdict | Note |
| --- | --- | --- | --- | --- |
| 1 | factual | 1 | partial | Dataset right, but claimed the period is "not in context" although the gold chunk was ranked 1st |
| 2 | multi_hop | - | **pass** | Both counts correct (93,239 / 77,863): the gold-rank miss was an anchor-matching artifact, not a retrieval failure |
| 3 | factual | 2 | **fail** | Inverted the -1/0 treatment: said -1 = no shares, zeros excluded; truth is -1 removed, zeros kept |
| 4 | explanatory | 1 | **pass** | Correct reason + langdetect |
| 5 | table_lookup | 2 | partial | 20.6% exact; other two rounded to "57-58%" |
| 6 | factual | 1 | **pass** | 70/10/20 chronological per topic |
| 7 | paraphrase_multi_hop | 5 | partial | Only CatBoost covered; RF/LightGBM encodings missing (gold beyond top-3) |
| 8 | table_lookup | 1 | partial | Model + RMSE 1.330 right; MAE and R2 digits wrong (1.009 vs 1.002, 0.517 vs 0.532) |
| 9 | table_lookup | 1 | partial | Right model, omitted the RMSE 0.773 |
| 10 | comparison | 2 | partial | Most-overfitted right; missed "least = CatBoost" |
| 11 | synthesis | 3 | **pass** | Negligible effect sizes, r < 0.08 |
| 12 | multi_hop | 2 | partial | Obama + median 39 right; RMSE wrong (1.261 vs 1.565) |
| 13 | explanatory | 1 | partial | Temporal-leakage half right; missed the "144 time-sliced post-publication metrics" half |
| 14 | trap | - | **pass** | Honest refusal, correctly named the three models actually used |
| 15 | trap | - | **pass** | Honest refusal, correctly placed FinBERT as future work only |

**Score: 4 full passes / 8 partial / 1 fail (answerable), 2/2 traps passed.**

### What this changes

In this run retrieval reached 84.6% hit@3 (the corrected evaluator gives 100% for the same configuration), but only 4 of 13 answerable questions got a fully correct answer. **The bottleneck has moved from retrieval to generation.** Three specific defects:

1. **Numeric fidelity**: three questions produced wrong digits from otherwise-correct context (8, 12, and the inverted 3). Small LLM misreading dense prose and pypdf-flattened tables. Candidates: prompt for verbatim numbers, cleaner table extraction, or a larger model.
2. **Answer completeness**: even with the gold chunk at rank 1 (question 1), the model missed a fact sitting in its context. The model, not the retriever, dropped it.
3. **Grounding works where it matters**: both traps were refused honestly and precisely. The grounding prompt is doing its job.

## Next steps

1. **Generation fixes first** (highest value now): prompt instruction to quote exact figures and say "not stated" per-fact rather than per-answer; evaluate llama3.1:8b or qwen2.5:7b for numeric fidelity.
2. ~~BM25 + reciprocal rank fusion~~ (done, see README results table).
3. ~~LangChain port~~ (done: `--backend langchain`); it must reproduce the dense numbers on this eval set.
4. **Re-run the generation grading** with the hybrid retriever, temperature 0 and the larger context window, since the table above predates those changes.

## Reproduce

```bash
python answers.py --docs Montin_thesis.pdf --eval thesis_rag_eval.csv \
  --chunk-size 200 --overlap 20 --json results.json
```

All runs above are logged in `results.json` in the repo root.
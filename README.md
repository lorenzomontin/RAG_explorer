# RAG Explorer

A small, local RAG (retrieval-augmented generation) app for learning how retrieval works. Upload documents, ask a question, and see exactly which chunks the retriever fetched and what the model answered from them. Everything runs on your own machine: embeddings with `sentence-transformers`, answers from a local model through [Ollama](https://ollama.com).

The repo also contains an evaluation script that scores the retrieval step (hit@k, MRR, precision@k, recall@k) so that every change to the pipeline can be measured instead of guessed.

## How it works

```
documents ──► chunks ──► embeddings ──┐
                                      ├──► top-k chunks ──► prompt ──► local LLM ──► answer
question ──► dense / BM25 / hybrid ───┘
```

1. **Chunking:** text is split into overlapping chunks of words (default 200 words, 20 overlap).
2. **Retrieval:** chunks are ranked by cosine similarity (dense), BM25 (keywords), or both merged with reciprocal rank fusion (hybrid).
3. **Generation:** the best chunks go into a prompt that tells the model to answer only from the context.

## Run it with Docker (recommended)

You only need [Docker](https://docs.docker.com/get-docker/). Ollama runs in its own container, so nothing else is installed on your machine.

```bash
docker compose up -d
docker compose exec ollama ollama pull llama3.2:3b   # one time, about 2 GB
```

Open <http://localhost:7860>, upload a PDF, click **Build knowledge base**, and ask a question.

The first start is slow: the images and the model are downloaded once and kept in Docker volumes. Later starts take seconds.

```bash
docker compose down        # stop (models are kept)
docker compose up -d       # start again
docker compose logs -f app # follow the app's logs
```

## Run it without Docker

Requires Python 3.12+ and [Ollama](https://ollama.com) running locally.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[langchain,dev]"
ollama pull llama3.2:3b
python app.py
```

The `langchain` extra is only needed for the LangChain backend and can be left out.

## Evaluate retrieval

The evaluation set is `thesis_rag_eval.csv`: 15 hand-written questions about a Master's thesis, with the expected answer and the PDF pages where the answer is. Two of them are trap questions that the documents cannot answer.

The thesis PDF is not included in the repo. To reproduce the numbers, put your own PDF next to the CSV, or write a new evaluation CSV with the same columns (`id, question, ground_truth, pdf_pages, section, type, answerable`).

```bash
# retrieval only, no Ollama needed
python answers.py --docs Montin_thesis.pdf --eval thesis_rag_eval.csv --no-llm

# other retrievers
python answers.py --docs Montin_thesis.pdf --eval thesis_rag_eval.csv --no-llm --retriever bm25
python answers.py --docs Montin_thesis.pdf --eval thesis_rag_eval.csv --no-llm --retriever hybrid

# the LangChain implementation, scored by the same evaluator
python answers.py --docs Montin_thesis.pdf --eval thesis_rag_eval.csv --no-llm --backend langchain

# also generate answers (needs Ollama), and log the run to results.json
python answers.py --docs Montin_thesis.pdf --eval thesis_rag_eval.csv --json results.json
```

A chunk counts as a hit when it contains at least half of the distinctive words and numbers from the expected answer. This is a heuristic, so a miss is a soft signal rather than proof.

### What the metrics mean

| Metric | Question it answers |
|---|---|
| hit@k | In how many questions was a correct chunk among the top k? |
| MRR | On average, how high was the first correct chunk? (1 for rank 1, 0.5 for rank 2, 0 if not found) |
| precision@k | Of the k chunks fetched, how many are on a correct page? |
| recall@k | Of all chunks on the correct pages, how many did we fetch? |

### Results

Chunk size 200 words, overlap 20, top-k 3, `all-MiniLM-L6-v2`, 13 answerable questions.

| Retriever | hit@1 | hit@3 | MRR | precision@3 (pages) | recall@3 (pages) |
|---|---|---|---|---|---|
| Dense | 54% | 100% | 0.744 | 28% | 24% |
| BM25 | 54% | 77% | 0.664 | 49% | 37% |
| Hybrid (dense + BM25) | 77% | 92% | 0.865 | 36% | 27% |

Measured after the anchor-extraction fix; each run is logged in `results.json` (entries dated before 2026-12-16 come from the earlier evaluator). Hybrid puts the right chunk first more often (hit@1 77% against 54%), but dense never missed the right chunk in its top 3, while hybrid and BM25 missed the one `comparison` question. The page-based metrics use a different definition of relevance (a chunk is relevant if it touches a gold page), so they do not rank the retrievers the same way; with 13 questions, treat the differences as hints.

With 13 questions, one question is worth about 8 percentage points. Treat these as promising, not proven.

More experiments (chunk size, overlap, other embedding models, manual grading of generated answers) are in [findings.md](findings.md).

**Known weak spots**

- Multi-hop and paraphrase questions are found in the top 3 but often not first (dense MRR 0.417 on `multi_hop`), and BM25 and hybrid miss the single `comparison` question.
- The 3B model sometimes misreads numbers or says it does not know even when the right chunk was retrieved. Retrieval is no longer the main bottleneck, generation is.

## Project layout

```
app.py                   Gradio interface
answers.py               Evaluation script (retrieval metrics + generated answers)
src/rag/
  config.py              Default settings (chunk size, model, Ollama address)
  loading.py             Read PDF / TXT / MD files
  chunking.py            Word chunks that remember their pages
  retrieval.py           Dense, BM25 and rank fusion
  pipeline.py            Index, search, build the prompt
  llm.py                 Call Ollama
  evaluation.py          Gold matching and metrics
  langchain_backend.py   Same dense retrieval built with LangChain + FAISS
tests/                   pytest tests
thesis_rag_eval.csv      Evaluation questions
results.json             Log of evaluation runs
Dockerfile, docker-compose.yaml
```

The app and the evaluation script share the same `rag` package, so the numbers measured by the evaluator describe what the app actually does.

## Configuration

Defaults live in `src/rag/config.py`. The address of Ollama can be set without editing code:

```bash
OLLAMA_URL=http://localhost:11434/api/chat python app.py
```

Inside Docker Compose this is set to the `ollama` container automatically.

## Tests

```bash
pytest -q
```
# Architecture Overview

RAG Explorer is a small, fully local RAG app. Two entry points share one core
package (`src/rag`), so the evaluation metrics describe exactly what the web
app does.

## Components and connections

```mermaid
flowchart TB
    subgraph docker["Docker Compose (recommended)"]
        app_container["app container<br/>(Dockerfile: python:3.13-slim + app)"]
        ollama_container["ollama container<br/>(ollama/ollama image)"]
    end

    subgraph entries["Entry points"]
        app_py["app.py<br/>Gradio UI on :7860"]
        answers_py["answers.py<br/>CLI evaluation script"]
    end

    subgraph rag["src/rag — shared core package"]
        config["config.py<br/>defaults: chunk size, models, OLLAMA_URL"]
        loading["loading.py<br/>read PDF / TXT / MD into pages"]
        chunking["chunking.py<br/>overlapping word chunks + page numbers"]
        retrieval["retrieval.py<br/>dense cosine, BM25, RRF fusion"]
        pipeline["pipeline.py<br/>build_index / search / make_prompt"]
        llm["llm.py<br/>HTTP call to Ollama /api/chat"]
        evaluation["evaluation.py<br/>gold matching, hit@k, MRR, P/R@k"]
        langchain_backend["langchain_backend.py<br/>LangChain + FAISS variant"]
    end

    embedder["SentenceTransformer<br/>all-MiniLM-L6-v2<br/>(local embeddings)"]
    ollama["Ollama server<br/>llama3.2:3b"]
    eval_csv["thesis_rag_eval.csv<br/>15 questions + gold answers"]
    results["results.json / answers.csv<br/>metric history + answers"]
    tests["tests/<br/>pytest suite"]

    app_py --> pipeline
    app_py --> llm
    answers_py --> pipeline
    answers_py --> llm
    answers_py --> evaluation
    answers_py --> langchain_backend
    tests --> rag

    pipeline --> loading
    pipeline --> chunking
    pipeline --> retrieval
    pipeline --> config
    llm --> config
    answers_py --> eval_csv
    answers_py --> results
    langchain_backend --> chunking
    langchain_backend --> loading

    pipeline -. "encode chunks / question" .-> embedder
    app_py -. "encode" .-> embedder
    llm -. "POST OLLAMA_URL" .-> ollama
    app_container --- app_py
    ollama_container --- ollama
    app_container -. "OLLAMA_URL=http://ollama:11434/api/chat" .-> ollama_container
```

## Data flow for a typical request

Two phases: building the knowledge base (offline), then asking a question
(online).

```mermaid
sequenceDiagram
    actor User
    participant UI as app.py (Gradio)
    participant P as rag.pipeline
    participant R as rag.retrieval
    participant E as SentenceTransformer
    participant L as rag.llm → Ollama

    Note over User,L: Phase 1 — Build knowledge base
    User->>UI: upload PDF/TXT/MD, click "Build knowledge base"
    UI->>P: build_index(paths, chunk_size, overlap, embedder)
    P->>P: loading.read_pages → chunking.chunk_pages
    P->>E: encode all chunk texts (normalized)
    P->>R: build_bm25(chunks)
    P-->>UI: index = {chunks, pages, vectors, bm25}

    Note over User,L: Phase 2 — Ask a question
    User->>UI: type question, click "Ask"
    UI->>P: search(question, index, embedder)
    P->>E: encode question
    P->>R: retrieve_dense / retrieve_bm25 / fuse_ranks (RRF)
    R-->>P: ranked chunk indices (top-k)
    P-->>UI: top-k chunks
    UI->>P: make_prompt(question, chunks)
    P-->>UI: grounded prompt (instructions + [n] context + question)
    UI->>L: call_llm(prompt)
    L-->>UI: answer from llama3.2:3b
    UI-->>User: answer + table of retrieved chunks (rank, source, score, text)
```

## Component explanations

| Component | What it does |
|---|---|
| `app.py` | Gradio web UI (port 7860). Holds the built index in a `gr.State`. Two flows: `build_index` (upload → chunk → embed) and `ask` (retrieve → prompt → LLM), plus a table showing exactly which chunks were fetched. |
| `answers.py` | CLI evaluation entry point. Reads an eval CSV, builds the same index, scores retrieval (hit@k, MRR, precision/recall@k), optionally generates answers via Ollama, and appends metrics to `results.json`. Supports `--retriever dense/bm25/hybrid` and `--backend ours/langchain`. |
| `src/rag/config.py` | Shared defaults: `all-MiniLM-L6-v2` embedder, chunk size 200 / overlap 20, top-k 3, `llama3.2:3b`, and `OLLAMA_URL` (env-overridable so Docker points at the `ollama` container). |
| `src/rag/loading.py` | Turns PDF (via pypdf, page by page), TXT and MD files into a list of page texts. |
| `src/rag/chunking.py` | Splits pages into overlapping word chunks (default 200 words, 20 overlap) and records which PDF pages each chunk touches — that page info feeds the precision/recall@k metrics. |
| `src/rag/retrieval.py` | Three retrievers over the same chunks: dense (cosine similarity on normalized embeddings), BM25 (pure-Python keyword index), and hybrid (reciprocal rank fusion of both rankings). |
| `src/rag/pipeline.py` | Orchestrates the core: `build_index` (load → chunk → embed → BM25), `search` (rank chunks), `make_prompt` (grounded prompt instructing the model to answer only from the context). |
| `src/rag/llm.py` | Thin HTTP client: POSTs the prompt to Ollama's `/api/chat` and returns the model's text. |
| `src/rag/evaluation.py` | Gold matching (anchors = numbers, capitalized terms, long non-stopwords; a chunk is a hit when it contains at least half) plus the metrics: hit@k, MRR, and page-based precision/recall@k. |
| `src/rag/langchain_backend.py` | Optional alternative backend: same dense retrieval rebuilt with LangChain + FAISS, scored by the same evaluator so the two implementations can be compared. |
| `SentenceTransformer` | Local embedding model (`all-MiniLM-L6-v2`), loaded once per process; used for both chunk vectors and question vectors. |
| Ollama container | Runs the local LLM (`llama3.2:3b`). In Docker Compose it is a separate service reached via `OLLAMA_URL=http://ollama:11434/api/chat`; models persist in the `ollama_models` volume. |
| `tests/` | pytest suite covering chunking, retrieval, pipeline, evaluation and the LangChain backend. |

## Key design points

- **One core, two frontends.** `app.py` and `answers.py` both import `src/rag`, so evaluation numbers reflect the app's actual behavior.
- **Index = plain data.** `build_index` returns a dict of chunks, page sets, an embedding matrix and a BM25 index — no hidden state, easy to inspect and test.
- **Retriever is pluggable.** Dense, BM25 and hybrid (RRF) share the same `search()` signature; the evaluator can score each one with identical code.
- **Everything local.** Embeddings via sentence-transformers, generation via Ollama; the only network calls are to `localhost` (or the sibling Docker container).

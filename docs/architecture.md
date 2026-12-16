# Architecture Overview

RAG Explorer is a small, fully local RAG app. Two entry points share one core
package (`src/rag`), so the evaluation metrics describe the code the web app
actually runs.

## Code structure

Solid arrows are imports or calls. Dashed arrows are runtime dependencies
(model loading, HTTP, files).

```mermaid
flowchart TB
    app["app.py<br/>Gradio UI"]
    ans["answers.py<br/>evaluation CLI"]

    subgraph core["src/rag"]
        pipe["pipeline.py<br/>build_index, search, make_prompt"]
        ev["evaluation.py<br/>gold matching, metrics"]
        llm["llm.py<br/>Ollama client"]
        lc["langchain_backend.py<br/>optional dense variant"]
        load["loading.py"]
        chunk["chunking.py"]
        retr["retrieval.py<br/>dense, BM25, RRF"]
    end

    subgraph models["Local models"]
        emb[("SentenceTransformer<br/>all-MiniLM-L6-v2")]
        ollama[("Ollama<br/>llama3.2:3b")]
    end

    app --> pipe
    ans --> pipe
    ans --> ev
    app --> llm
    ans --> llm
    ans -.->|"--backend langchain"| lc
    pipe --> load
    pipe --> chunk
    pipe --> retr
    lc --> load
    lc --> chunk
    pipe -.->|"encode"| emb
    llm -.->|"POST /api/chat"| ollama
```

Not drawn, to keep the picture readable:

- `config.py` is imported by `app.py`, `answers.py` and `llm.py`. The pipeline does not read it: the entry points pass chunk size, overlap and the embedder in, and they are also the ones that create the `SentenceTransformer`.
- `answers.py` reads the evaluation CSV and writes `results.json` and `answers.csv`.

## Docker deployment

```mermaid
flowchart LR
    user(["Browser<br/>localhost:7860"]) --> app
    subgraph compose["docker compose"]
        app["app container<br/>Gradio + rag package"] -->|"OLLAMA_URL = http://ollama:11434/api/chat"| ollama["ollama container<br/>llama3.2:3b"]
        hf[("hf_cache volume<br/>embedding model")] --- app
        models[("ollama_models volume<br/>LLM weights")] --- ollama
    end
```

Only the app's port 7860 is published. Ollama is reachable only from the app
container.

## What happens in a request

Two phases: building the knowledge base (offline), then asking a question
(online).

```mermaid
sequenceDiagram
    actor User
    participant UI as app.py (Gradio)
    participant P as rag.pipeline
    participant R as rag.retrieval
    participant E as SentenceTransformer
    participant L as rag.llm / Ollama

    Note over User,L: Phase 1 - build the knowledge base
    User->>UI: upload files, click "Build knowledge base"
    UI->>P: build_index(paths, chunk_size, overlap, embedder)
    P->>P: loading.read_pages, chunking.chunk_pages
    P->>E: encode all chunks (normalized)
    P->>R: build_bm25(chunks)
    P-->>UI: index = chunks, pages, vectors, bm25

    Note over User,L: Phase 2 - ask a question
    User->>UI: type question, click "Ask"
    UI->>P: search(question, index, embedder, retriever)
    P->>E: encode question
    P->>R: retrieve_dense / retrieve_bm25 / fuse_ranks
    R-->>P: ranked chunk indices
    P-->>UI: ranked indices + cosine score of every chunk
    UI->>UI: keep the top-k chunks
    UI->>P: make_prompt(question, chunks)
    P-->>UI: grounded prompt
    UI->>L: call_llm(prompt)
    L-->>UI: answer
    UI-->>User: answer + table (rank, source, cosine similarity, text)
```

The `retriever` argument (`dense`, `bm25` or `hybrid`) comes from
`RETRIEVER` in `config.py`.

## Components

| Component | What it does |
|---|---|
| `app.py` | Gradio web UI (port 7860). Loads the embedding model, keeps the built index in a `gr.State`, and shows exactly which chunks were fetched. |
| `answers.py` | Evaluation CLI. Reads an eval CSV, builds the same index, scores retrieval (hit@k, MRR, page precision/recall), optionally generates answers with Ollama, and appends metrics to `results.json`. Options: `--retriever dense/bm25/hybrid`, `--backend ours/langchain`. |
| `config.py` | Defaults: embedder, chunk size 200, overlap 20, top-k 3, `RETRIEVER` (hybrid), LLM name, context window, temperature, and `OLLAMA_URL` (overridable by environment variable, which Docker uses). |
| `loading.py` | Turns PDF (page by page with pypdf), TXT and MD files into a list of page texts. |
| `chunking.py` | Overlapping word chunks, each with the set of pages it touches (used by the page metrics). The last chunk is skipped when it would lie entirely inside the previous one. |
| `retrieval.py` | Dense cosine similarity, pure-Python BM25 (returns only chunks that share a word with the question), and reciprocal rank fusion of the two rankings. |
| `pipeline.py` | `build_index` (load, chunk, embed, BM25), `search` (rank chunks) and `make_prompt` (grounded prompt). |
| `llm.py` | Sends the prompt to Ollama's `/api/chat` with the configured context window and temperature. |
| `evaluation.py` | Anchor extraction from the expected answer (numbers, capitalized terms, long non-stopwords), gold matching (a chunk is a hit when it contains at least half of the anchors), hit@k, MRR and page-based precision/recall. |
| `langchain_backend.py` | Optional: the same dense retrieval built with LangChain and FAISS, scored by the same evaluator. |
| `tests/` | pytest suite for chunking, retrieval, pipeline, evaluation and the LangChain backend. |

## Design points

- **One core, two frontends.** `app.py` and `answers.py` both use `src/rag`, so the numbers measured by the evaluator describe the app.
- **The index is plain data.** `build_index` returns a dict (chunks, page sets, embedding matrix, BM25 index): easy to inspect and test.
- **The retriever is a setting.** Dense, BM25 and hybrid share one `search()` function, so the evaluator can score each with identical code.
- **Dependencies are passed in.** The embedder is created by the entry points and handed to the pipeline, which is why tests can use a fake one.
- **Local by default.** Generation runs through Ollama on your machine or in the sibling container. The embedding model is downloaded from Hugging Face on first use and cached afterwards.

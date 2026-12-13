# RAG Explorer

Local RAG app: upload documents, ask questions, see the retrieved chunks.

## Setup
    python -m venv .venv && source .venv/bin/activate
    pip install -e ".[langchain,dev]"
    ollama pull llama3.2:3b

## Run
    python app.py

## Evaluate retrieval
    python answers.py --docs <your.pdf> --eval thesis_rag_eval.csv --no-llm

Results and experiment log: [findings.md](findings.md)
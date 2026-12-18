"""Settings shared by the app and the evaluator"""

import os

EMBEDDER = "all-MiniLM-L6-v2"
CHUNK_SIZE = 200  # words, best of the sizes tried
OVERLAP = 20
TOP_K = 3
RETRIEVER = "hybrid"  # "dense", "bm25" or "hybrid" (best hit@1 in the README table)
LLM_MODEL = "llama3.2:3b"
LLM_TEMPERATURE = 0  # more consistent answers for evaluation (not guaranteed identical)
LLM_CONTEXT = (
    8192  # tokens; Ollama's default window is small and silently cuts the prompt
)
# Read from the environment so Docker can point somewhere else later.
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434/api/chat")

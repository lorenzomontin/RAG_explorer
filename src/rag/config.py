"""Settings shared by the app and the evaluator"""

import os 

EMBEDDER = "all-MiniLM-L6-v2"
CHUNK_SIZE = 200  # words; the winner in findings.md
OVERLAP = 20
TOP_K = 3
LLM_MODEL = "llama3.2:3b"
# Read from the environment so Docker can point somewhere else later.
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434/api/chat")
 
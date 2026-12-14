"""Talk to the local Ollama model."""
import requests

from rag.config import LLM_MODEL, OLLAMA_URL


def call_llm(prompt, model=LLM_MODEL):
    """Return the model's answer. Raises a requests error if the call fails."""
    r = requests.post(
        OLLAMA_URL,
        json={"model": model, "messages": [{"role": "user", "content": prompt}], "stream": False},
        timeout=300,
    )
    r.raise_for_status()
    return r.json()["message"]["content"]
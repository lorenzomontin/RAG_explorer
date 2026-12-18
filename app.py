"""Local RAG teaching app.

Learners upload documents, build the knowledge base, ask questions, and see
exactly which chunks the retriever fetched and what answer the model produced.
Everything runs locally: embeddings via sentence-transformers, answers via Ollama.
"""

import gradio as gr
import requests
from sentence_transformers import SentenceTransformer

from rag import pipeline
from rag.config import CHUNK_SIZE, EMBEDDER, OVERLAP, RETRIEVER, TOP_K
from rag.llm import call_llm

embedder = SentenceTransformer(EMBEDDER)


# ---------- Offline part: build the knowledge base ----------
def build_index(files, chunk_size, overlap):
    if not files:
        return None, "Please upload at least one document first."
    paths = [getattr(f, "name", f) for f in files]
    index = pipeline.build_index(paths, chunk_size, overlap, embedder)
    if index is None:
        return None, "No text could be extracted from the uploaded files."
    return (
        index,
        f"Knowledge base ready: {len(index['chunks'])} chunks from {len(files)} document(s).",
    )


# ---------- Online part: retrieve and generate ----------
def generate(prompt):
    """Call the model and turn failures into a message the user can read."""
    try:
        return call_llm(prompt)
    except requests.exceptions.ConnectionError:
        return "Could not reach Ollama. Is it running? (Start the Ollama app or run `ollama serve`.)"
    except Exception as e:
        return f"Model error: {e}"


def ask(question, state, top_k, use_docs, flag_conflicts=False):
    if not question.strip():
        return "Please type a question.", []
    if not use_docs:
        return generate(question), []
    if not state:
        return "Please upload documents and click 'Build knowledge base' first.", []

    order, scores = pipeline.search(question, state, embedder, retriever=RETRIEVER)
    top = order[: int(top_k)]
    chunks = [state["chunks"][i] for i in top]
    rows = [
        [rank, state["chunks"][i][0], round(float(scores[i]), 3), state["chunks"][i][1]]
        for rank, i in enumerate(top, start=1)
    ]
    return generate(pipeline.make_prompt(question, chunks, flag_conflicts)), rows


def ask_and_show(question, state, top_k, use_docs, flag_conflicts):
    """Run ask() and show the question above the answer, since the box is cleared afterwards."""
    answer, rows = ask(question, state, top_k, use_docs, flag_conflicts)
    if question.strip():
        answer = f"Question: {question.strip()}\n\n{answer}"
    return answer, rows


# ---------- UI ----------
with gr.Blocks(title="RAG Explorer") as demo:
    gr.Markdown(
        "# RAG Explorer\nUpload documents, build the knowledge base, then ask questions."
    )
    state = gr.State(None)

    with gr.Row():
        with gr.Column():
            files = gr.File(
                label="1. Upload documents (PDF, TXT, MD)",
                file_count="multiple",
                file_types=[".pdf", ".txt", ".md"],
            )
            with gr.Accordion("Advanced settings", open=False):
                chunk_size = gr.Slider(
                    50,
                    500,
                    value=CHUNK_SIZE,
                    step=10,
                    label="Chunk size (words) - rebuild after changing",
                )
                overlap = gr.Slider(
                    0,
                    100,
                    value=OVERLAP,
                    step=5,
                    label="Chunk overlap (words) - rebuild after changing",
                )
                top_k = gr.Slider(
                    1, 10, value=TOP_K, step=1, label="Chunks to retrieve (top-k)"
                )
                flag_conflicts = gr.Checkbox(
                    value=False, label="Ask the model to point out conflicting sources"
                )
            build_btn = gr.Button("2. Build knowledge base")
            status = gr.Textbox(label="Status", interactive=False)
        with gr.Column():
            question = gr.Textbox(label="3. Ask a question", lines=2)
            use_docs = gr.Checkbox(
                value=True,
                label="Use my documents (untick to see the model answer without them)",
            )
            ask_btn = gr.Button("Ask")
            answer = gr.Textbox(label="Answer", lines=8, interactive=False)

    gr.Markdown("### Retrieved chunks (what the model was given)")
    table = gr.Dataframe(
        headers=["Rank", "Source", "Cosine similarity", "Chunk text"],
        wrap=True,
        interactive=False,
    )

    build_btn.click(build_index, [files, chunk_size, overlap], [state, status])
    ask_btn.click(
        ask_and_show,
        [question, state, top_k, use_docs, flag_conflicts],
        [answer, table],
    ).then(lambda: "", None, question)
    question.submit(
        ask_and_show,
        [question, state, top_k, use_docs, flag_conflicts],
        [answer, table],
    ).then(lambda: "", None, question)

if __name__ == "__main__":
    demo.launch()

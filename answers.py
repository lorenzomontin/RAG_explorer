"""End-to-end evaluation: retrieval metrics AND generated answers, one run.

evaluate.py measures retrieval only and expects an `expected_snippet` column.
This script reads the richer eval format directly:

    id,question,ground_truth,pdf_pages,section,type,answerable

For every question it retrieves the top-k chunks (same pipeline as app.py),
finds the rank of the gold chunk, asks Ollama for an answer, and writes
answers.csv with question, model answer and ground truth side by side.
Retrieval metrics (hit@1, hit@k, MRR) are printed overall and per question
type, so you can see WHICH kind of question your pipeline fails on.

Gold matching, in order of preference:
    1. an `expected_snippet` column (verbatim phrase): exact match;
    2. keyword anchors derived from `ground_truth`: numbers, percentages,
       capitalized terms and words of length >= 7, with stopwords removed.
       A chunk counts as gold when it contains at least half of the anchors.
       A heuristic: a miss is a soft signal, not proof.

Rows with answerable=no are not scored for retrieval (there is no gold chunk
to find). Their model answers still land in answers.csv, so you can check
whether the app admits ignorance instead of hallucinating.

Examples:
    python answers.py --docs thesis.pdf --eval thesis_rag_eval.csv
    python answers.py --docs thesis.pdf --eval thesis_rag_eval.csv --no-llm
    python answers.py --docs thesis.pdf --eval thesis_rag_eval.csv --chunk-size 200 --top-k 4
    python answers.py --docs thesis.pdf --eval thesis_rag_eval.csv --retriever hybrid --no-llm

Requirements: pypdf, sentence-transformers, numpy, requests. Ollama with
`llama3.2:3b` pulled, unless you pass --no-llm (retrieval-only, fast).
"""
import argparse
import csv
import json
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import requests
from sentence_transformers import SentenceTransformer

from rag.chunking import chunk_text
from rag.evaluation import compute_metrics, extract_anchors, normalize, rank_of_gold
from rag.loading import read_file
from rag.retrieval import build_bm25, fuse_ranks, retrieve_bm25, retrieve_dense

OLLAMA_URL = "http://localhost:11434/api/chat"
DOCUMENT_EXTENSIONS = {".pdf", ".txt", ".md"}


# ---------- Documents and index ----------
def collect_documents(items):
    paths = []
    for item in items:
        p = Path(item)
        if p.is_dir():
            paths.extend(sorted(q for q in p.rglob("*") if q.suffix.lower() in DOCUMENT_EXTENSIONS))
        elif p.is_file():
            paths.append(p)
        else:
            sys.exit(f"Could not find: {item}")
    if not paths:
        sys.exit("No PDF, TXT or MD documents found in the given paths.")
    return paths


def build_index(paths, size, overlap, embedder):
    chunks = []  # (source, text)
    for p in paths:
        for c in chunk_text(read_file(str(p)), size, overlap):
            chunks.append((p.name, c))
    if not chunks:
        sys.exit("No text could be extracted from the given documents.")
    vectors = embedder.encode([t for _, t in chunks], normalize_embeddings=True)
    # Normalized copies of every chunk, for anchor matching.
    chunks_norm = [normalize(t) for _, t in chunks]
    return chunks, vectors, chunks_norm

# ---------- Generation ----------
def call_llm(prompt, model):
    try:
        r = requests.post(
            OLLAMA_URL,
            json={"model": model,
                  "messages": [{"role": "user", "content": prompt}],
                  "stream": False},
            timeout=300,
        )
        r.raise_for_status()
        return r.json()["message"]["content"]
    except Exception:
        return None


def make_prompt(question, rows, flag_conflicts=False):
    context = "\n\n".join(
        f"[{rank + 1}] (source: {source}) {text}" for rank, (source, text) in enumerate(rows)
    )
        #"Answer the question using only the context below. "
        #"If the context does not contain the answer, say you don't know.""
    instructions = (
        "Answer the question using only the context below. "
        "Quote numbers exactly as they appear in the context, digit for digit. "
        "If a specific fact is not stated in the context, say 'not stated in the context' for that fact. "
        "Do not guess. If the context does not contain the answer at all, say you don't know."
    )

    if flag_conflicts:
        instructions += (" If different sources give different answers, do not pick one "
                         "silently: mention both answers and name the source of each.")
    return f"{instructions}\n\nContext:\n{context}\n\nQuestion: {question}\nAnswer:"


# ---------- Report ----------
def print_metrics(scored, top_k):
    if not scored:
        print("\nNo scored questions (nothing answerable, or no anchors extracted).")
        return
    metrics = compute_metrics([r["rank"] for r in scored], top_k)
    print(f"\n=== Retrieval ({metrics['questions']} scored questions) ===")
    print(f"hit@1: {metrics['hit@1']:.0%}   hit@{top_k}: {metrics[f'hit@{top_k}']:.0%}   MRR: {metrics['mrr']:.3f}")
    by_type = defaultdict(list)
    for r in scored:
        by_type[r["type"]].append(r["rank"])
    print("per question type:")
    for qtype, ranks in sorted(by_type.items()):
        m = compute_metrics(ranks, top_k)
        print(f"  {qtype:<20} n={m['questions']}   hit@{top_k}: {m[f'hit@{top_k}']:.0%}   MRR: {m['mrr']:.3f}")
    return metrics


def append_history(json_path, entry):
    """Append this run's metrics to a JSON history file, so every pipeline
    change is a diff against previous runs instead of a memory exercise."""
    path = Path(json_path)
    history = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
    history.append(entry)
    path.write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"\nAppended this run to {path}.")


# ---------- Main ----------
def load_eval(path):
    with open(path, encoding="utf-8", errors="ignore") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        sys.exit(f"No rows in {path}.")
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--docs", nargs="+", required=True,
                    help="documents or directories (PDF, TXT, MD)")
    ap.add_argument("--eval", required=True,
                    help="CSV: id,question,ground_truth[,type,answerable,expected_snippet,...]")
    ap.add_argument("--out", default="answers.csv",
                    help="output CSV with question, model answer, ground truth")
    ap.add_argument("--chunk-size", type=int, default=150)
    ap.add_argument("--overlap", type=int, default=20)
    ap.add_argument("--top-k", type=int, default=3)
    ap.add_argument("--embedder", default="all-MiniLM-L6-v2")
    ap.add_argument("--query-prefix", default="",
                    help="prepended to each question before embedding, e.g. "
                         "'Represent this sentence for searching relevant passages: ' for bge models")
    ap.add_argument("--llm", default="llama3.2:3b", help="Ollama model for answers")
    ap.add_argument("--retriever", choices=["dense", "bm25", "hybrid"], default="dense",
                    help="dense: embeddings only; bm25: lexical only; "
                         "hybrid: both merged with reciprocal rank fusion")
    ap.add_argument("--no-llm", action="store_true",
                    help="skip generation: retrieval metrics only, no Ollama needed")
    ap.add_argument("--json",
                    help="append this run's metrics to a JSON history file")
    args = ap.parse_args()

    doc_paths = collect_documents(args.docs)
    eval_rows = load_eval(args.eval)
    embedder = SentenceTransformer(args.embedder)
    chunks, vectors, chunks_norm = build_index(doc_paths, args.chunk_size, args.overlap, embedder)
    print(f"Indexed {len(chunks)} chunks from {len(doc_paths)} document(s).")
    bm25_index = build_bm25(chunks)
    print(f"Retriever: {args.retriever}.")

    def get_order(question, depth=10):
        """Ranked chunk indices for a question, by the chosen retriever."""
        dense, _ = retrieve_dense(question, vectors, embedder, depth, args.query_prefix)
        if args.retriever == "dense":
            return list(dense)
        lexical = retrieve_bm25(question, bm25_index, depth)
        if args.retriever == "bm25":
            return list(lexical)
        return fuse_ranks(dense, lexical, depth)

    scored, traps, out_rows, llm_unreachable = [], [], [], False
    for idx, row in enumerate(eval_rows, start=1):
        question = (row.get("question") or "").strip()
        if not question:
            continue
        rid = (row.get("id") or str(idx)).strip()
        qtype = (row.get("type") or "general").strip()
        ground_truth = (row.get("ground_truth") or "").strip()
        answerable = (row.get("answerable") or "yes").strip().lower() != "no"
        snippet = (row.get("expected_snippet") or "").strip() or None
        gold = snippet if snippet else (extract_anchors(ground_truth) if ground_truth else [])
        if not answerable:
            gold = []

        order = get_order(question)
        rank = None
        if gold:
            rank = rank_of_gold(order, gold, chunks_norm)

        model_answer = ""
        if not args.no_llm:
            context_rows = [chunks[i] for i in order[:args.top_k]]
            answer = call_llm(make_prompt(question, context_rows), args.llm)
            if answer is None:
                llm_unreachable = True
                model_answer = "(Ollama unreachable: run `ollama serve`, or use --no-llm)"
            else:
                model_answer = answer

        out_rows.append({
            "id": rid, "question": question, "type": qtype,
            "answerable": "yes" if answerable else "no",
            "gold_rank": rank if rank is not None else "-",
            "model_answer": model_answer, "ground_truth": ground_truth,
            "pdf_pages": (row.get("pdf_pages") or "").strip(),
        })

        if not answerable:
            traps.append(rid)
        elif gold:
            scored.append({"type": qtype, "rank": rank})
        else:
            print(f"  note: question {rid} not scored: no expected_snippet and "
                  "no anchors could be derived from ground_truth.")

    if llm_unreachable:
        print("Warning: could not reach Ollama; answers left as placeholders. "
              "Metrics are unaffected.")

    metrics = print_metrics(scored, args.top_k)

    if traps:
        print(f"\n=== Traps (answerable=no): questions {', '.join(traps)} ===")
        print("Not scored for retrieval. Open answers.csv and check whether the "
              "model admitted ignorance instead of hallucinating an answer.")

    out_path = Path(args.out)
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        writer.writeheader()
        writer.writerows(out_rows)
    print(f"\nWrote {len(out_rows)} rows to {out_path} "
          "(question, model answer and ground truth side by side).")

    if args.json and metrics:
        append_history(args.json, {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "config": (f"chunk-size={args.chunk_size},overlap={args.overlap},"
                       f"top-k={args.top_k},embedder={args.embedder},"
                       f"retriever={args.retriever},"
                       f"llm={'off' if args.no_llm else args.llm},"
                       f"prefix={'on' if args.query_prefix else 'off'}"),
            **metrics,
        })


if __name__ == "__main__":
    main()
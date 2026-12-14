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

from rag.config import CHUNK_SIZE, EMBEDDER, LLM_MODEL, OVERLAP, TOP_K
from rag.evaluation import (
    compute_metrics,
    extract_anchors,
    normalize,
    parse_pages,
    precision_recall_at_k,
    rank_of_gold,
)
from rag.llm import call_llm
from rag.pipeline import build_index, make_prompt, search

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


# ---------- Report ----------
def print_metrics(scored, top_k):
    if not scored:
        print("\nNo scored questions (nothing answerable, or no anchors extracted).")
        return
    metrics = compute_metrics([r["rank"] for r in scored], top_k)
    print(f"\n=== Retrieval ({metrics['questions']} scored questions) ===")
    print(f"hit@1: {metrics['hit@1']:.0%}   hit@{top_k}: {metrics[f'hit@{top_k}']:.0%}   MRR: {metrics['mrr']:.3f}")
    paged = [r for r in scored if "precision" in r]
    if paged:
        metrics[f"precision@{top_k}"] = sum(r["precision"] for r in paged) / len(paged)
        metrics[f"recall@{top_k}"] = sum(r["recall"] for r in paged) / len(paged)
        print(f"by page ({len(paged)} questions): precision@{top_k}: {metrics[f'precision@{top_k}']:.0%}   "
              f"recall@{top_k}: {metrics[f'recall@{top_k}']:.0%}")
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
    ap.add_argument("--chunk-size", type=int, default=CHUNK_SIZE)
    ap.add_argument("--overlap", type=int, default=OVERLAP)
    ap.add_argument("--top-k", type=int, default=TOP_K)
    ap.add_argument("--embedder", default=EMBEDDER)
    ap.add_argument("--backend", choices=["ours", "langchain"], default="ours",
                    help="which implementation retrieves the chunks")
    ap.add_argument("--splitter", choices=["words", "recursive"], default="words",
                    help="langchain only: our word chunks, or LangChain's character splitter "
                         "(recursive ignores --chunk-size and --overlap)")
    ap.add_argument("--query-prefix", default="",
                    help="prepended to each question before embedding, e.g. "
                         "'Represent this sentence for searching relevant passages: ' for bge models")
    ap.add_argument("--llm", default=LLM_MODEL, help="Ollama model for answers")
    ap.add_argument("--retriever", choices=["dense", "bm25", "hybrid"], default="dense",
                    help="dense: embeddings only; bm25: lexical only; "
                         "hybrid: both merged with reciprocal rank fusion")
    ap.add_argument("--no-llm", action="store_true",
                    help="skip generation: retrieval metrics only, no Ollama needed")
    ap.add_argument("--json",
                    help="append this run's metrics to a JSON history file")
    args = ap.parse_args()
    use_langchain = args.backend == "langchain"
    if use_langchain and (args.retriever != "dense" or args.query_prefix):
        ap.error("--backend langchain supports plain dense retrieval only")
    if not use_langchain and args.splitter != "words":
        ap.error("--splitter recursive needs --backend langchain")

    doc_paths = collect_documents(args.docs)
    eval_rows = load_eval(args.eval)
    if use_langchain:
        # Imported here so the basic install works without LangChain.
        from langchain_huggingface import HuggingFaceEmbeddings

        from rag import langchain_backend
        embeddings = HuggingFaceEmbeddings(model_name=args.embedder,
                                           encode_kwargs={"normalize_embeddings": True})
        index = langchain_backend.build_index(
            doc_paths, args.chunk_size, args.overlap, embeddings, args.splitter)
    else:
        embedder = SentenceTransformer(args.embedder)
        index = build_index(doc_paths, args.chunk_size, args.overlap, embedder)
    if index is None:
        sys.exit("No text could be extracted from the given documents.")
    chunks = index["chunks"]
    # Normalized copies of every chunk, for anchor matching.
    chunks_norm = [normalize(text) for _, text in chunks]
    print(f"Indexed {len(chunks)} chunks from {len(doc_paths)} document(s).")
    print(f"Retriever: {args.retriever}. Backend: {args.backend}, splitter: {args.splitter}.")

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

        if use_langchain:
            order = langchain_backend.search(question, index)
        else:
            order, _ = search(question, index, embedder, args.retriever, prefix=args.query_prefix)
        rank = None
        if gold:
            rank = rank_of_gold(order, gold, chunks_norm)

        model_answer = ""
        if not args.no_llm:
            context_rows = [chunks[i] for i in order[:args.top_k]]
            try:
                model_answer = call_llm(make_prompt(question, context_rows), args.llm)
            except requests.exceptions.RequestException:
                llm_unreachable = True
                model_answer = "(Ollama unreachable: run `ollama serve`, or use --no-llm)"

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
            result = {"type": qtype, "rank": rank}
            gold_pages = parse_pages(row.get("pdf_pages") or "")
            if gold_pages:
                result["precision"], result["recall"] = precision_recall_at_k(
                    order, index["pages"], gold_pages, args.top_k)
            scored.append(result)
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
                       f"backend={args.backend},splitter={args.splitter},"
                       f"llm={'off' if args.no_llm else args.llm},"
                       f"prefix={'on' if args.query_prefix else 'off'}"),
            **metrics,
        })


if __name__ == "__main__":
    main()
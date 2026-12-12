import csv
from langchain_rag import (
    read_documents, 
    text_splitter, 
    create_embedding_model, 
    create_vector_store
)
import re
import numpy as np

def load_evaluation_questions(path):
    questions = []

    with open(path, newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        for row in reader:
            if row["answerable"].lower() == "yes":
                questions.append(row)
    return questions

def evaluate_retrieval(vector_store, questions, k=3):
    hits_1 = []
    hits_k = []
    reciprocal_ranks = []

    for question in questions:
        query = question["question"]
        ground_truth = question["ground_truth"]

        results = vector_store.similarity_search(query, k=k)

        relevant_ranks = []

        for rank, doc in enumerate(results, start=1):
            if is_relevant(doc.page_content, ground_truth):
                relevant_ranks.append(rank)

        first_rank = min(relevant_ranks) if relevant_ranks else None

        hits_1.append(1 if first_rank == 1 else 0)
        hits_k.append(1 if first_rank is not None else 0)
        reciprocal_ranks.append(1 / first_rank if first_rank else 0)

    print(f"Hit@1: {np.mean(hits_1) * 100:.1f}%")
    print(f"Hit@{k}: {np.mean(hits_k) * 100:.1f}%")
    print(f"MRR: {np.mean(reciprocal_ranks):.3f}")

def extract_anchors(text):
    numbers = re.findall(r"\b\d+(?:\.\d+)?%?\b", text)
    capitalized = re.findall(r"\b[A-Z][a-zA-Z]{2,}\b", text)
    long_words = re.findall(r"\b[a-zA-Z]{7,}\b", text)

    return set(numbers + capitalized + long_words)


def is_relevant(chunk_text, ground_truth):
    anchors = extract_anchors(ground_truth)

    if not anchors:
        return False

    chunk = chunk_text.lower()
    matches = sum(1 for anchor in anchors if anchor.lower() in chunk)

    return matches / len(anchors) >= 0.5

if __name__ == "__main__":
    documents = read_documents("Montin_thesis.pdf")
    chunks = text_splitter(documents)

    embedding_model = create_embedding_model()
    vector_store = create_vector_store(chunks, embedding_model)

    questions = load_evaluation_questions("thesis_rag_eval.csv")
    evaluate_retrieval(vector_store, questions, k=3)
    print("Answerable questions:", len(questions))
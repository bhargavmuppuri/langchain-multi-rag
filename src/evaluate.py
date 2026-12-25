
import csv
import json
from pathlib import Path

from retrieve import retriever as dense_retriever
from bm25_retrieve import retrieve_bm25
from hybrid import hybrid_search
from rerank import rerank_documents


# ==========================================
# STEP 1: Load evaluation dataset
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATASET_PATH = BASE_DIR / "data" / "test_questions.json"
RESULTS_DIR = BASE_DIR / "evaluation_results"

RESULTS_DIR.mkdir(exist_ok=True)

with open(DATASET_PATH, "r", encoding="utf-8") as file:
    test_cases = json.load(file)

assert isinstance(test_cases, list)
assert len(test_cases) > 0

print("\nTotal test questions:", len(test_cases))


# ==========================================
# STEP 2: Define four retrieval methods
# ==========================================

def dense_search(question):
    return dense_retriever.invoke(question)


def bm25_search(question):
    return [
        doc for doc, score in retrieve_bm25(question, k=5)
    ]


def hybrid_retrieve(question):
    return [
        doc for doc, score in hybrid_search(
            question, top_k=5
        )
    ]


def rerank_search(question):
    return [
        doc for doc, cosine, rrf
        in rerank_documents(question, top_k=5)
    ]


retrievers = {
    "Dense": dense_search,
    "BM25": bm25_search,
    "Hybrid": hybrid_retrieve,
    "Reranker": rerank_search
}


# ==========================================
# STEP 3: Check relevance
# ==========================================

def is_relevant(doc, test_case):

    expected_doc = test_case["expected_document"]
    relevant_pages = test_case["relevant_pages"]

    return (
        doc.metadata.get("document_name") == expected_doc
        and doc.metadata.get("page_number") in relevant_pages
    )


# ==========================================
# STEP 4: Calculate retrieval metrics
# ==========================================

def calculate_metrics(docs, test_case, k):

    top_docs = docs[:k]

    relevant_ranks = [
        rank
        for rank, doc in enumerate(top_docs, start=1)
        if is_relevant(doc, test_case)
    ]

    hit = int(len(relevant_ranks) > 0)

    reciprocal_rank = (
        1 / relevant_ranks[0]
        if relevant_ranks else 0.0
    )

    precision = len(relevant_ranks) / k

    return {
        "hit": hit,
        "rr": reciprocal_rank,
        "precision": precision
    }


# ==========================================
# STEP 5: Evaluate all questions
# ==========================================

detailed_results = []

for test in test_cases:

    print("\n" + "=" * 60)
    print("Question ID:", test["id"])
    print("Question:", test["question"])

    for method_name, search_function in retrievers.items():

        docs = search_function(test["question"])

        metrics3 = calculate_metrics(docs, test, k=3)
        metrics5 = calculate_metrics(docs, test, k=5)

        result = {
            "id": test["id"],
            "question": test["question"],
            "subject": test["subject"],
            "method": method_name,
            "hit_at_3": metrics3["hit"],
            "hit_at_5": metrics5["hit"],
            "rr_at_3": metrics3["rr"],
            "rr_at_5": metrics5["rr"],
            "precision_at_3": metrics3["precision"],
            "precision_at_5": metrics5["precision"],
            "retrieved": [
                {
                    "rank": rank,
                    "document": doc.metadata.get(
                        "document_name"
                    ),
                    "page": doc.metadata.get(
                        "page_number"
                    ),
                    "relevant": is_relevant(doc, test)
                }
                for rank, doc in enumerate(docs[:5], start=1)
            ]
        }

        detailed_results.append(result)

        print(
            f"{method_name:10} | "
            f"Hit@3: {metrics3['hit']} | "
            f"Hit@5: {metrics5['hit']} | "
            f"RR@5: {metrics5['rr']:.4f}"
        )


# ==========================================
# STEP 6: Calculate overall averages
# ==========================================

summary_results = []

for method_name in retrievers:

    method_results = [
        row for row in detailed_results
        if row["method"] == method_name
    ]

    total = len(method_results)

    summary = {
        "method": method_name,
        "questions": total,
        "hit_at_3": sum(
            r["hit_at_3"] for r in method_results
        ) / total,
        "hit_at_5": sum(
            r["hit_at_5"] for r in method_results
        ) / total,
        "mrr_at_3": sum(
            r["rr_at_3"] for r in method_results
        ) / total,
        "mrr_at_5": sum(
            r["rr_at_5"] for r in method_results
        ) / total,
        "precision_at_5": sum(
            r["precision_at_5"]
            for r in method_results
        ) / total
    }

    summary_results.append(summary)


# ==========================================
# STEP 7: Print summary
# ==========================================

print("\n" + "=" * 70)
print("FINAL RETRIEVAL EVALUATION")
print("=" * 70)

for summary in summary_results:

    print(f"\nMethod: {summary['method']}")
    print(f"Hit@3: {summary['hit_at_3']:.4f}")
    print(f"Hit@5: {summary['hit_at_5']:.4f}")
    print(f"MRR@3: {summary['mrr_at_3']:.4f}")
    print(f"MRR@5: {summary['mrr_at_5']:.4f}")
    print(
        f"Page Precision@5: "
        f"{summary['precision_at_5']:.4f}"
    )


# ==========================================
# STEP 8: Save evaluation reports
# ==========================================

with open(
    RESULTS_DIR / "detailed_results.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(detailed_results, file, indent=2)


with open(
    RESULTS_DIR / "summary_results.csv",
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=summary_results[0].keys()
    )

    writer.writeheader()
    writer.writerows(summary_results)


print("\nReports saved to:", RESULTS_DIR)
print("Evaluation completed successfully.")

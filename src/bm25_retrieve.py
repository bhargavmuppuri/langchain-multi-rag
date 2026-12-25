
import numpy as np

from rank_bm25 import BM25Okapi
from langchain_core.runnables import RunnableLambda

from chunk import chunks

# Step 1: Tokenize the text
def tokenize(text):
    return text.lower().split()


# Step 2: Prepare the corpus
tokenized_corpus = [
    tokenize(doc.page_content)
    for doc in chunks
]

# Step 3: Initialize BM25
bm25 = BM25Okapi(tokenized_corpus)


# Step 4: Define retrieval function
def retrieve_bm25(question, k=5):

    query_tokens = tokenize(question)

    # Calculate BM25 scores
    scores = bm25.get_scores(query_tokens)

    # Sort chunks by score (highest first)
    top_indices = np.argsort(scores)[::-1][:k]

    results = []

    for index in top_indices:
        doc = chunks[int(index)]
        score = float(scores[index])

        results.append((doc, score))

    return results


# Step 5: Make it LangChain-compatible
bm25_retriever = RunnableLambda(
    lambda question: [
        doc for doc, score in retrieve_bm25(question)
    ]
)


# Step 6: Test question
if __name__ == "__main__":

    question = (
        "What should a beginner study during the initial stage of learning Java?"
    )

    results = retrieve_bm25(question)

    print("\n========== BM25 RESULTS ==========")
    print("Question:", question)

    for rank, (doc, score) in enumerate(results, 1):

        print(f"\n========== RESULT {rank} ==========")

        print(
            "Document:",
            doc.metadata["document_name"]
        )

        print(
            "Page:",
            doc.metadata["page_number"]
        )

        print("BM25 Score:", round(score, 4))

        print("\nContent:")
        print(doc.page_content[:500])

    # Verify LangChain Runnable interface
    docs = bm25_retriever.invoke(question)

    print("\nLangChain retrieved:", len(docs))

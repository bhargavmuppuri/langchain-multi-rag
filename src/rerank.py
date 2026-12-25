
import numpy as np

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.runnables import RunnableLambda

from hybrid import hybrid_search

# Step 1: Initialize embedding model
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


# Step 2: Define cosine similarity
def cosine_similarity(vector_a, vector_b):

    a = np.asarray(vector_a, dtype=float)
    b = np.asarray(vector_b, dtype=float)

    denominator = np.linalg.norm(a) * np.linalg.norm(b)

    if denominator == 0:
        return 0.0

    return float(np.dot(a, b) / denominator)


# Step 3: Rerank hybrid retrieval results
def rerank_documents(question, top_k=3):

    # Retrieve 15 candidate chunks
    candidates = hybrid_search(question, top_k=15)

    if not candidates:
        return []

    # Embed the question
    query_vector = embeddings.embed_query(question)

    # Embed all candidate chunks
    documents = [doc for doc, rrf_score in candidates]

    document_vectors = embeddings.embed_documents(
        [doc.page_content for doc in documents]
    )

    scored_results = []

    # Calculate cosine similarity
    for (doc, rrf_score), doc_vector in zip(
        candidates, document_vectors
    ):

        similarity = cosine_similarity(
            query_vector,
            doc_vector
        )

        scored_results.append(
            (doc, similarity, rrf_score)
        )

    # Sort by cosine similarity (highest first)
    scored_results.sort(
        key=lambda item: item[1],
        reverse=True
    )

    return scored_results[:top_k]


# Step 4: LangChain-compatible reranker
rerank_retriever = RunnableLambda(
    lambda question: [
        doc for doc, score, rrf in rerank_documents(question)
    ]
)


# Step 5: Test questions
if __name__ == "__main__":

    questions = [
        "Why is value education important for human happiness and relationships?",
        "How does an algorithm's efficiency change as the amount of input increases?",
        "What should a beginner study during the initial stage of learning Java?"
    ]

    for question in questions:

        print("\n" + "=" * 60)
        print("QUESTION:", question)

        results = rerank_documents(question)

        for rank, (doc, similarity, rrf) in enumerate(
            results, start=1
        ):

            print(f"\nRank: {rank}")
            print("Document:", doc.metadata["document_name"])
            print("Page:", doc.metadata["page_number"])
            print("Cosine Similarity:", round(similarity, 4))
            print("Previous RRF Score:", round(rrf, 5))
            print("Content:", doc.page_content[:250])

    print("\nReranking completed.")

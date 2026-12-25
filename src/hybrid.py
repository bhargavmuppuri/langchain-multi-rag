
from pathlib import Path

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.runnables import RunnableLambda

from bm25_retrieve import retrieve_bm25

BASE_DIR = Path(__file__).resolve().parent.parent
DB_DIR = BASE_DIR / "chroma_db"

# Same embedding model as before
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Connect to existing database
vector_store = Chroma(
    collection_name="langchain_multi_rag",
    embedding_function=embeddings,
    persist_directory=str(DB_DIR),
    create_collection_if_not_exists=False
)

# Create dense retriever
dense_retriever = vector_store.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 10}
)


# Unique identity for each chunk
def chunk_id(doc):
    metadata = doc.metadata

    return (
        metadata.get("document_name"),
        metadata.get("page_number"),
        metadata.get("start_index"),
        doc.page_content
    )


# Reciprocal Rank Fusion
def hybrid_search(question, top_k=5, rrf_k=60):

    dense_docs = dense_retriever.invoke(question)

    bm25_results = retrieve_bm25(question, k=10)
    bm25_docs = [doc for doc, score in bm25_results]

    scores = {}
    documents = {}

    for results in [dense_docs, bm25_docs]:
        for rank, doc in enumerate(results, start=1):

            key = chunk_id(doc)

            documents[key] = doc

            scores[key] = scores.get(key, 0) + (
                1 / (rrf_k + rank)
            )

    ranked_keys = sorted(
        scores,
        key=lambda key: scores[key],
        reverse=True
    )

    return [
        (documents[key], scores[key])
        for key in ranked_keys[:top_k]
    ]


# LangChain-compatible runnable
hybrid_retriever = RunnableLambda(
    lambda question: [
        doc for doc, score in hybrid_search(question)
    ]
)


if __name__ == "__main__":

    questions = [
        "Why is value education important for human happiness and relationships?",
        "How does an algorithm's efficiency change as the amount of input increases?",
        "What should a beginner study during the initial stage of learning Java?"
    ]

    for question in questions:

        print("\n" + "=" * 60)
        print("QUESTION:", question)

        results = hybrid_search(question)

        for rank, (doc, score) in enumerate(results, 1):

            print(f"\nRank: {rank}")
            print("Document:", doc.metadata["document_name"])
            print("Page:", doc.metadata["page_number"])
            print("RRF Score:", round(score, 5))

            print("Content:", doc.page_content[:200])

    print("\nHybrid retrieval completed.")

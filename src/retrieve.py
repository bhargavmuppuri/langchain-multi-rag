
from pathlib import Path

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

# Step 1: Database configuration
BASE_DIR = Path(__file__).resolve().parent.parent
DB_DIR = BASE_DIR / "chroma_db"

COLLECTION_NAME = "langchain_multi_rag"

# Step 2: Load the same embedding model
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Step 3: Connect to existing ChromaDB
vector_store = Chroma(
    collection_name=COLLECTION_NAME,
    embedding_function=embeddings,
    persist_directory=str(DB_DIR),
    create_collection_if_not_exists=False
)

# Verify database
stored_count = vector_store._collection.count()

print("\nStored vectors:", stored_count)

assert stored_count == 131, (
    f"Expected 131 vectors, found {stored_count}"
)

# Step 4: Create the dense retriever
retriever = vector_store.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 5}
)

# Step 5: User question
question = (
    "How does an algorithm's efficiency change as the amount of input increases?"
)

# Step 6: Retrieve relevant chunks
retrieved_docs = retriever.invoke(question)

print("\n========== DENSE RETRIEVAL ==========")
print("Question:", question)
print("Retrieved chunks:", len(retrieved_docs))

for index, doc in enumerate(retrieved_docs, start=1):

    print(f"\n========== RESULT {index} ==========")

    print("Document:", doc.metadata.get("document_name"))
    print("Page:", doc.metadata.get("page_number"))
    print("Subject:", doc.metadata.get("subject"))

    print("\nContent:")
    print(doc.page_content[:700])



print("\n========== DISTANCE SCORES ==========")

results = vector_store.similarity_search_with_score(
    query=question,
    k=5
)

for rank, (doc, distance) in enumerate(results, start=1):

    print(f"\nRank: {rank}")
    print("Document:", doc.metadata.get("document_name"))
    print("Page:", doc.metadata.get("page_number"))
    print("Distance:", round(distance, 4))

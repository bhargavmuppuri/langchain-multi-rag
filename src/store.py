
from pathlib import Path
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

from chunk import chunks

BASE_DIR = Path(__file__).resolve().parent.parent
DB_DIR = BASE_DIR / "chroma_db"

COLLECTION_NAME = "langchain_multi_rag"

# Step 1: Initialize the same embedding model
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Step 2: Test embedding dimensions
test_vector = embeddings.embed_query(
    "What is artificial intelligence?"
)

print("\n========== EMBEDDING TEST ==========")
print("Embedding dimensions:", len(test_vector))
print("First 5 values:", test_vector[:5])

assert len(test_vector) == 384

# Step 3: Initialize the persistent vector store
vector_store = Chroma(
    collection_name=COLLECTION_NAME,
    embedding_function=embeddings,
    persist_directory=str(DB_DIR)
)

# Step 4: Store chunks if not already present
existing_count = vector_store._collection.count()

if existing_count == 0:
    print("\nGenerating and storing embeddings...")
    vector_store.add_documents(chunks)
else:
    print("\nExisting collection detected.")
    print("Skipping insertion to avoid duplicates.")

# Step 5: Verify stored vectors
stored_count = vector_store._collection.count()

print("\n========== DATABASE RESULTS ==========")
print("Collection:", COLLECTION_NAME)
print("Expected chunks:", len(chunks))
print("Stored vectors:", stored_count)
print("Database path:", DB_DIR)

if stored_count != len(chunks):
    print("WARNING: Stored count differs from chunk count.")
else:
    print("All chunks are stored successfully.")

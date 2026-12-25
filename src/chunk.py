
from ingest import all_documents
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Step 1: Initialize the text splitter
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=75,
    length_function=len,
    add_start_index=True
)

# Step 2: Split documents into chunks
chunks = text_splitter.split_documents(all_documents)

# Step 3: Display results
print("\n========== CHUNKING RESULTS ==========")

print("Total pages:", len(all_documents))
print("Total chunks:", len(chunks))

print("\nFirst chunk:")
print(chunks[0].page_content)

print("\nFirst chunk metadata:")
print(chunks[0].metadata)

print("\nFirst chunk size:")
print(len(chunks[0].page_content))

print("\n========== VALIDATION ==========")

# Check chunk sizes
max_size = max(len(chunk.page_content) for chunk in chunks)
min_size = min(len(chunk.page_content) for chunk in chunks)

print("Maximum chunk size:", max_size)
print("Minimum chunk size:", min_size)

assert all(
    len(chunk.page_content) <= 500
    for chunk in chunks
), "Found a chunk larger than 500 characters"

print("All chunks satisfy the size limit.")

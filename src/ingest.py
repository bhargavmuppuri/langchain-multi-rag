
from pathlib import Path
import pymupdf

from langchain_core.documents import Document

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

all_documents = []

pdf_files = sorted(DATA_DIR.glob("*.pdf"))

if not pdf_files:
    raise FileNotFoundError("No PDF files found")

for pdf_path in pdf_files:
    with pymupdf.open(pdf_path) as pdf:

        for page_index, page in enumerate(pdf):

            text = page.get_text("text")

            document = Document(
                page_content=text,
                metadata={
                    "document_name": pdf_path.name,
                    "page_number": page_index + 1,
                    "subject": pdf_path.stem,
                    "source": str(pdf_path)
                }
            )

            all_documents.append(document)

        print(f"Loaded: {pdf_path.name}")
        print(f"Pages: {len(pdf)}")

print("\nTotal PDFs:", len(pdf_files))
print("Total pages:", len(all_documents))

print(
    "Total characters:",
    sum(len(doc.page_content) for doc in all_documents)
)

print("\nFirst page metadata:")
print(all_documents[0].metadata)

print("\nFirst 300 characters:")
print(all_documents[0].page_content[:300])


print("\n========== EXTRACTION REPORT ==========")

for pdf_path in pdf_files:
    docs = [
        doc for doc in all_documents
        if doc.metadata["document_name"] == pdf_path.name
    ]

    total_chars = sum(
        len(doc.page_content) for doc in docs
    )

    print(f"\nDocument: {pdf_path.name}")
    print(f"Pages: {len(docs)}")
    print(f"Characters: {total_chars}")

    for doc in docs:
        page_num = doc.metadata["page_number"]
        count = len(doc.page_content)

        if count < 100:
            print(
                f"WARNING: Page {page_num} "
                f"has only {count} characters"
            )

print("\n=======================================")

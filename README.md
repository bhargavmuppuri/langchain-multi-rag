# LangChain Multi-RAG

A multi-document Retrieval-Augmented Generation (RAG) system built using Python and LangChain. This project explores different retrieval strategies, including Dense Retrieval, BM25, Hybrid Retrieval, and Reranking to improve the relevance of retrieved information before generating answers using Google's Gemini LLM.

## Overview

Traditional LLMs can generate answers that are not grounded in a user's private documents. This project addresses that limitation by implementing a RAG pipeline that retrieves relevant information from multiple PDF documents and uses it as context for answer generation.

The project focuses on understanding and experimenting with different retrieval techniques and evaluating their effectiveness.

## Features

- **Multi-document ingestion:** Extracts content from multiple PDF documents.
- **Document chunking:** Splits extracted text into manageable chunks with overlapping content.
- **Vector embeddings:** Converts text chunks into numerical representations.
- **Dense Retrieval:** Retrieves semantically relevant document chunks.
- **BM25 Retrieval:** Implements keyword-based retrieval.
- **Hybrid Retrieval:** Combines dense and sparse retrieval approaches.
- **Reranking:** Reorders retrieved chunks to improve relevance.
- **LLM Generation:** Uses Google Gemini to generate answers based on retrieved context.
- **Retrieval Evaluation:** Evaluates retrieval performance using metrics such as Hit@K and Mean Reciprocal Rank (MRR).

## Architecture

```text
        PDF Documents
              |
              v
      Document Ingestion
              |
              v
       Text Extraction
              |
              v
       Document Chunking
              |
              v
      Embedding Generation
              |
              v
        Vector Database
              |
       +------+------+
       |             |
       v             v
  Dense Retrieval  BM25 Retrieval
       |             |
       +------+------+
              |
              v
       Hybrid Retrieval
              |
              v
          Reranking
              |
              v
       Top Relevant Chunks
              |
              v
        Gemini LLM
              |
              v
        Final Answer
```

## Tech Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| LangChain | RAG application components |
| PyMuPDF | PDF text extraction |
| Hugging Face | Text embedding models |
| ChromaDB | Vector storage and retrieval |
| BM25 | Keyword-based retrieval |
| Reranker | Improving retrieval relevance |
| Google Gemini | Context-based answer generation |
| Google Colab | Development and experimentation |

## Project Structure

```text
LangChain-Multi-RAG/
│
├── data/
│   ├── DAA-Assignment.pdf
│   ├── document.pdf
│   ├── UHV (Unit 1).pdf
│   └── test_questions.json
│
├── src/
│   ├── ingest.py
│   ├── chunk.py
│   ├── store.py
│   ├── retrieve.py
│   ├── bm25_retrieve.py
│   ├── hybrid.py
│   ├── rerank.py
│   ├── generate.py
│   └── evaluate.py
│
├── .gitignore
├── requirements.txt
└── README.md
```

## Implementation Details

### 1. Document Ingestion
- Loads multiple PDF documents.
- Extracts text and maintains document metadata.
- Preserves source information for retrieval.

### 2. Chunking
- Splits documents into smaller text chunks.
- Uses a chunk size of 500 characters.
- Uses an overlap of 75 characters.
- Maintains document and page metadata.

### 3. Embedding and Vector Storage
- Generates embeddings using a Hugging Face sentence-transformer model.
- Uses ChromaDB for persistent vector storage.
- Stores document chunks and their associated metadata.

### 4. Retrieval Strategies

**Dense Retrieval**

Uses vector similarity to retrieve semantically relevant chunks.

**BM25 Retrieval**

Uses keyword-based ranking to retrieve documents based on query-term relevance.

**Hybrid Retrieval**

Combines dense and BM25 retrieval to leverage both semantic and keyword-based search.

**Reranking**

Reorders retrieved chunks using a reranking model to prioritize the most relevant information.

### 5. Answer Generation

The retrieved context is passed to Google Gemini, which generates answers grounded in the retrieved document content.

### 6. Evaluation

Uses a predefined set of test questions to examine retrieval performance.

Evaluation metrics include:
- Hit@K
- Mean Reciprocal Rank (MRR)

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/bhargavmuppuri/langchain-multi-rag.git
cd langchain-multi-rag
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Gemini API

Obtain a Gemini API key and configure it as an environment variable according to the variable name expected by the generation module.

Never commit API keys or `.env` files to GitHub.

### 5. Add your documents

Place your PDF documents inside the `data/` directory.

### 6. Run the project

Run the ingestion, indexing, retrieval, reranking, generation and evaluation modules according to their respective entry points and configuration.

## Learning Outcomes

Through this project, I explored:

- Building multi-document RAG pipelines.
- Understanding document ingestion and chunking.
- Working with embedding models and vector databases.
- Comparing semantic and keyword-based retrieval.
- Implementing hybrid retrieval.
- Understanding reranking and retrieval optimization.
- Connecting LLMs with external knowledge sources.
- Evaluating retrieval performance using quantitative metrics.

## Future Improvements

- Develop an interactive frontend for document-based question answering.
- Experiment with advanced chunking strategies.
- Improve retrieval quality through additional reranking techniques.
- Explore advanced RAG evaluation methods.
- Optimize retrieval latency and response quality.

## Author

**Bhargav Muppuri**

GitHub: https://github.com/bhargavmuppuri

---

*This project was developed as part of my hands-on learning journey in Retrieval-Augmented Generation (RAG), LangChain, and LLM application development.*

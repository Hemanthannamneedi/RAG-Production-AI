# Document Q&A System

An end-to-end Retrieval-Augmented Generation (RAG) application
that allows users to upload documents and retrieve relevant
information through natural-language questions.

## Features

- PDF, DOCX, TXT and Markdown support
- Automatic document extraction
- Recursive character chunking
- Sentence Transformer embeddings
- ChromaDB persistent vector storage
- Semantic similarity search
- Source citations with page and section metadata
- FastAPI backend
- Browser-based document upload and Q&A interface
- Low-similarity question rejection

## Technology Stack

- Python 3.9
- FastAPI
- Sentence Transformers
- all-MiniLM-L6-v2
- ChromaDB
- PyPDF
- python-docx
- HTML, CSS and JavaScript

## Installation

Create a virtual environment:

```bash
py -3.9 -m venv venv
```

Activate it on Windows:

```powershell
.\venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Run the Application

```bash
uvicorn main:app --host 127.0.0.1 --port 8000
```

Open:

http://127.0.0.1:8000

API documentation:

http://127.0.0.1:8000/docs

## Evaluation

Run the application first, upload your test document, and then run:

```bash
python evaluate.py
```

The evaluation script generates evaluation_results.csv.

## Architecture

Document Upload → Text Extraction → Chunking → Embeddings →
ChromaDB → Similarity Search → Source-Cited Response

## Important Note

This version uses extractive, document-grounded responses.
It does not currently use an external LLM for answer generation.

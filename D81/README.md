# Day 81 - Basic RAG System

## Project Overview

This project demonstrates Retrieval Augmented Generation
using Python and a pretrained FLAN-T5 Small model.

The application retrieves relevant information from
Python programming documents and generates answers
using the retrieved context.

## Technologies

- Python
- PyTorch
- Hugging Face Transformers
- Scikit-learn
- TF-IDF
- Cosine Similarity

## Architecture

1. Load documents.
2. Split documents into chunks.
3. Generate TF-IDF vectors.
4. Retrieve relevant chunks.
5. Build augmented prompts.
6. Generate answers using FLAN-T5.

## Project Structure

day81/

- knowledge_base/
- rag.py
- compare.py
- comparison_notes.md
- comparison_report.json
- requirements.txt
- README.md

## Installation

pip install -r requirements.txt

## Run RAG Assistant

python rag.py

## Compare Pure LLM vs RAG

python compare.py

## Evaluation

The project compares:

- Pure LLM responses.
- Context-grounded RAG responses.
- Retrieved source documents.
- Retrieval relevance.
- Unknown question handling.

## Model

google/flan-t5-small

## Retrieval Configuration

- Vectorization: TF-IDF
- Similarity: Cosine Similarity
- Top K: 3
- Chunk Size: 700 characters
- Chunk Overlap: 100 characters

## Limitations

- Uses lexical TF-IDF retrieval rather than
  dense semantic embeddings.
- Uses a small pretrained language model.
- Retrieval quality depends on the knowledge base.
- Generated answers require manual quality review.

## Learning Outcomes

- Understanding RAG architecture.
- Document loading and chunking.
- Vector representation.
- Similarity-based retrieval.
- Context-based generation.
- Pure LLM versus RAG comparison.

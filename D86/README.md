# Day 86 - Query Optimization and Expansion

## Overview

This project implements advanced RAG query optimization
techniques to improve semantic document retrieval.

## Techniques

1. Query Rewriting (Step-Back Method)
2. Multi-Query Retrieval
3. HyDE (Hypothetical Document Embeddings)
4. Semantic Retrieval
5. Duplicate Removal and Result Merging

## Technologies

- Python
- Sentence Transformers
- all-MiniLM-L6-v2
- Ollama
- Qwen 2.5 3B
- NumPy
- Pandas

## Setup

Create and activate a virtual environment:

    py -3.9 -m venv venv
    venv\Scripts\activate.bat

Install dependencies:

    python -m pip install -r requirements.txt

Make sure Ollama is running and the model is available:

    ollama pull qwen2.5:3b

## Run the Query Optimizer

    python query_optimizer.py

## Run the Evaluation

    python evaluate.py

## Evaluation Metrics

- Precision@5
- Recall@5

The evaluation compares original, rewritten,
multi-query and HyDE retrieval.

## Output

- evaluation_results.csv
- evaluation_summary.csv

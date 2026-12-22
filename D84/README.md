# Day 84 - Document Processing & Chunking

## Project Overview

This project implements a multi-format document
processing pipeline for Retrieval Augmented Generation.

It extracts text from PDF, DOCX, TXT and Markdown
documents and splits them into smaller meaningful chunks.

## Technologies Used

- Python 3.9
- PyPDF
- Python-docx
- Tiktoken
- Pandas
- Scikit-learn
- ReportLab

## Features

1. Multi-format document loading.
2. PDF page-wise extraction.
3. DOCX heading and paragraph extraction.
4. Markdown section extraction.
5. Recursive character splitting.
6. Token-based chunk size control.
7. Chunk overlap implementation.
8. Source metadata preservation.
9. Chunk size experiments.
10. Retrieval quality evaluation.

## Chunking Configurations

| Chunk Size  | Overlap    |
| ----------- | ---------- |
| 200 tokens  | 20 tokens  |
| 500 tokens  | 50 tokens  |
| 1000 tokens | 100 tokens |

## Installation

pip install -r requirements.txt

## Run

python main.py

## Output Files

- output/chunks.jsonl
- output/experiment_results.csv
- assignment_report.md

## Learning Outcomes

- Understanding document processing.
- Working with multiple document formats.
- Implementing recursive text splitting.
- Understanding chunk overlap.
- Preserving document metadata.
- Evaluating chunking configurations.

## Conclusion

This project demonstrates how document processing
and chunking prepare raw documents for embedding
generation and vector database storage in RAG systems.

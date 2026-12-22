# Day 85 – Document Q&A System Evaluation Report

## 1. Project Overview

Developed an end-to-end Document Q&A application using
FastAPI, Sentence Transformers and ChromaDB.

The system supports PDF, DOCX, TXT and Markdown documents.

## 2. Test Environment

- Python: 3.9.7
- Embedding Model: all-MiniLM-L6-v2
- Vector Database: ChromaDB
- Backend: FastAPI
- Chunk Size: 1200 characters
- Chunk Overlap: 200 characters
- Retrieval: Cosine Similarity
- Top-K: 4
- Hardware: CPU

## 3. Evaluation Metrics

| Metric             | Evaluation Method                            | Result             |
| ------------------ | -------------------------------------------- | ------------------ |
| Answer Accuracy    | Manual comparison with document              | Fill after testing |
| Response Time      | API measured response time                   | Fill after testing |
| Source Relevance   | Expected source appears in retrieved results | Fill after testing |
| Hallucination Rate | Manual review of unsupported claims          | Fill after testing |

## 4. Test Cases

Test the application with at least five questions.

| Test | Question                        | Expected Source   | Result  |
| ---- | ------------------------------- | ----------------- | ------- |
| 1    | What are the main topics?       | Uploaded document | Pending |
| 2    | What are the key objectives?    | Uploaded document | Pending |
| 3    | What findings are discussed?    | Uploaded document | Pending |
| 4    | What are the conclusions?       | Uploaded document | Pending |
| 5    | What are the important details? | Uploaded document | Pending |

## 5. Edge Case Testing

- Unsupported file extensions are rejected.
- Empty files are rejected.
- Scanned PDFs without extractable text are flagged.
- Questions without relevant document matches are rejected.
- Retrieval is limited to the top four chunks.
- Source filename, page and section are preserved where available.

## 6. Observations

- Sentence Transformer embeddings enable semantic retrieval.
- ChromaDB stores document chunks and their metadata.
- Source citations make retrieved evidence traceable.
- Similarity threshold helps reject unrelated questions.
- Extractive answers reduce unsupported answer generation.

## 7. Limitations

- The current version uses extractive answers instead of LLM-generated answers.
- Scanned PDF OCR is not implemented.
- DOCX page numbers are not extracted.
- Accuracy and hallucination measurements require manual evaluation.

## 8. Conclusion

The project successfully combines document ingestion, text extraction,
recursive chunking, embedding generation, vector storage, semantic
retrieval, source citations and a web interface into one application.

The system provides a practical foundation for building more advanced
RAG applications.

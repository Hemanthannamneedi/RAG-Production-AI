# Day 81 - Pure LLM vs RAG Comparison

## Project

Basic Retrieval Augmented Generation System

## 1. Pure LLM

A pure LLM generates responses using its pretrained
knowledge without retrieving external documents.

Advantages:

- Simple architecture.
- No document retrieval required.
- Fast setup.

Limitations:

- Knowledge may be outdated.
- Can hallucinate information.
- Cannot automatically access private documents.

## 2. Retrieval Augmented Generation

RAG retrieves relevant information from an external
knowledge base and provides it to the language model.

Advantages:

- Answers can use external documents.
- Knowledge can be updated without retraining.
- Retrieved source references can be displayed.
- Unknown questions can be rejected when retrieval
  finds no relevant context.

Limitations:

- Depends on document quality.
- Retrieval may return irrelevant information.
- Additional processing increases latency.

## 3. Implementation

Knowledge Base: Python programming documents

Chunking: Character-based text splitting

Embedding: TF-IDF vectorization

Retrieval: Cosine similarity

Generator: FLAN-T5 Small

Top K: 3

## 4. Comparison Results

See comparison_report.json.

Review the generated responses and record:

- Questions answered correctly by Pure LLM.
- Questions answered correctly by RAG.
- Questions with unsupported answers.
- Questions where retrieval failed.
- Whether source documents supported the answers.

## 5. Hallucination Reduction

RAG provides retrieved context and instructs the
generator to answer using the supplied information.

This can reduce unsupported answers when retrieval
is relevant and the generator follows the instructions.

RAG does not completely eliminate hallucinations.

## 6. Conclusion

RAG combines information retrieval with text generation.

It provides a practical way to build knowledge-based
AI assistants without retraining the base language model
whenever documents change.

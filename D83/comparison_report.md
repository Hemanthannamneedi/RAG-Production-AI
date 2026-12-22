# Day 83 Assignment

# FAISS vs ChromaDB Comparison

## 1. Introduction

Vector databases store and retrieve numerical
embeddings using similarity search.

This assignment compares two popular vector
search technologies: FAISS and ChromaDB.

## 2. FAISS

FAISS (Facebook AI Similarity Search) is a
vector similarity search library developed by Meta.

Features:

- Fast similarity search.
- Supports Flat L2 indexing.
- Supports IVF indexing.
- Supports Product Quantization.
- Suitable for large-scale vector retrieval.

Advantages:

- High search performance.
- Efficient memory management.
- Supports different indexing strategies.
- Suitable for large vector datasets.

Limitations:

- Requires additional document storage.
- More manual configuration.
- Index management requires technical knowledge.

## 3. ChromaDB

ChromaDB is an open-source vector database
designed for AI and RAG applications.

Features:

- Stores document embeddings.
- Stores original text.
- Stores metadata.
- Supports persistent storage.
- Provides similarity search.
- Supports collections.

Advantages:

- Easy to implement.
- Developer-friendly API.
- Stores text and embeddings together.
- Suitable for local RAG applications.

Limitations:

- More storage overhead than vector-only indexes.
- Less low-level indexing control than FAISS.
- Large-scale performance requires proper tuning.

## 4. FAISS vs ChromaDB

| Feature        | FAISS                      | ChromaDB                    |
| -------------- | -------------------------- | --------------------------- |
| Indexing Speed | Very fast                  | Convenient                  |
| Query Speed    | Highly optimized           | Fast for many RAG workloads |
| Memory Usage   | Efficient                  | Higher overhead             |
| Ease of Use    | Moderate to difficult      | Easy                        |
| Text Storage   | External storage needed    | Built-in                    |
| Metadata       | External management        | Built-in                    |
| Configuration  | Manual index selection     | Simpler defaults            |
| Best Use       | High-performance retrieval | RAG applications            |

## 5. Indexing Techniques

### FAISS Flat L2

- Performs exact nearest-neighbor search.
- Compares query against all stored vectors.
- Provides exact results for the selected distance metric.

### FAISS IVF

- Divides vector space into clusters.
- Searches selected clusters instead of every vector.
- Improves search speed with a possible recall trade-off.

### Product Quantization

- Compresses vector representations.
- Reduces memory consumption.
- Useful for very large vector collections.

### ChromaDB HNSW

- Uses approximate nearest-neighbor indexing.
- Builds a graph-based search structure.
- Provides efficient similarity retrieval.

## 6. Practical Implementation

For this project, ChromaDB was selected.

Implementation details:

- Generated 1,200 document chunks.
- Used Sentence Transformers.
- Generated 384-dimensional embeddings.
- Stored vectors and document text in ChromaDB.
- Implemented similarity search.
- Measured query performance.
- Saved benchmark results in CSV format.

## 7. Recommendation Guide

Choose FAISS when:

- High-performance vector retrieval is required.
- You need custom indexing strategies.
- You have a separate document storage system.
- Memory efficiency is a major priority.

Choose ChromaDB when:

- Developing RAG applications.
- Building local AI prototypes.
- You need document and metadata storage.
- You prefer simple implementation.

## 8. Conclusion

FAISS and ChromaDB are useful technologies
for vector similarity search.

FAISS provides greater control over indexing
and low-level performance optimization.

ChromaDB offers a simpler developer experience
with integrated document and metadata storage.

For this project, ChromaDB was selected because
it provides an easy way to implement persistent
vector storage and semantic retrieval.

It is a practical choice for learning and building
RAG-based applications.

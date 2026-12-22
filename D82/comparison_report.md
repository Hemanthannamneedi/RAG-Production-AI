# Day 82 Assignment

## Semantic Search vs Keyword Search

### Objective

Compare semantic search and keyword search using
the same queries and document dataset.

### 1. Keyword Search

Keyword search uses exact word matching and
TF-IDF vectorization to retrieve relevant documents.

Advantages:

- Simple to implement.
- Fast for exact keyword matching.
- Useful for searching specific terms.

Limitations:

- May miss synonyms.
- Does not fully understand contextual meaning.

### 2. Semantic Search

Semantic search uses Sentence Transformers to
convert text into numerical embeddings.

It calculates cosine similarity between query
embeddings and document embeddings.

Advantages:

- Understands contextual meaning.
- Retrieves documents with similar meanings.
- Useful for RAG applications.

Limitations:

- Requires an embedding model.
- Model inference requires computational resources.
- Results depend on the quality of embeddings.

### 3. Comparison

| Feature               | Keyword Search | Semantic Search |
| --------------------- | -------------- | --------------- |
| Method                | TF-IDF         | Embeddings      |
| Exact matching        | Yes            | Not required    |
| Context understanding | Limited        | Better          |
| Synonym matching      | Limited        | Better          |
| RAG suitability       | Useful         | Highly suitable |

### 4. Conclusion

Semantic search is more effective for understanding
the meaning and context of user queries.

Keyword search is useful for exact term matching.

For Retrieval Augmented Generation systems,
semantic search helps retrieve relevant information
even when the query and document use different words.

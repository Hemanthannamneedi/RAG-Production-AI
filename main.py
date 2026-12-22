
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ==========================================
# 1. DOCUMENT DATASET
# ==========================================

documents = [
    "Python is a popular programming language used in artificial intelligence and machine learning.",
    
    "Machine learning models learn patterns from data and make predictions.",
    
    "Deep learning uses neural networks to solve complex artificial intelligence problems.",
    
    "Natural Language Processing helps computers understand and process human language.",
    
    "Vector embeddings convert text into numerical representations that capture semantic meaning.",
    
    "Semantic search finds relevant information based on meaning rather than exact keyword matching.",
    
    "Dogs are friendly domestic animals and are commonly known as loyal pets.",
    
    "A puppy is a young dog that needs proper food, care, and training.",
    
    "Data analysts use SQL, Python, and Power BI to analyze business information.",
    
    "Retrieval Augmented Generation retrieves relevant documents before generating an AI response."
]


# ==========================================
# 2. LOAD SENTENCE TRANSFORMER MODEL
# ==========================================

print("\nLoading Sentence Transformer model...")

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

print("Model loaded successfully!")


# ==========================================
# 3. GENERATE DOCUMENT EMBEDDINGS
# ==========================================

print("\nGenerating document embeddings...")

document_embeddings = model.encode(
    documents,
    convert_to_numpy=True,
    normalize_embeddings=True
)

print("Document embeddings generated!")
print("Embedding shape:", document_embeddings.shape)


# ==========================================
# 4. KEYWORD SEARCH SETUP
# ==========================================

vectorizer = TfidfVectorizer()

tfidf_matrix = vectorizer.fit_transform(documents)


# ==========================================
# 5. SEMANTIC SEARCH FUNCTION
# ==========================================

def semantic_search(query, top_k=3):

    query_embedding = model.encode(
        query,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    # Cosine similarity using dot product
    similarities = np.dot(
        document_embeddings,
        query_embedding
    )

    top_indices = np.argsort(similarities)[::-1][:top_k]

    results = []

    for index in top_indices:
        results.append({
            "document": documents[index],
            "score": float(similarities[index])
        })

    return results


# ==========================================
# 6. KEYWORD SEARCH FUNCTION
# ==========================================

def keyword_search(query, top_k=3):

    query_vector = vectorizer.transform([query])

    similarities = cosine_similarity(
        query_vector,
        tfidf_matrix
    ).flatten()

    top_indices = np.argsort(similarities)[::-1][:top_k]

    results = []

    for index in top_indices:
        results.append({
            "document": documents[index],
            "score": float(similarities[index])
        })

    return results


# ==========================================
# 7. DISPLAY SEARCH RESULTS
# ==========================================

def display_results(title, results):

    print("\n" + "=" * 65)
    print(title)
    print("=" * 65)

    for rank, result in enumerate(results, start=1):

        print(f"\nRank {rank}")
        print("Document:", result["document"])
        print("Similarity Score:", round(result["score"], 4))


# ==========================================
# 8. INTERACTIVE SEARCH
# ==========================================

def run_search():

    print("\n========== SEMANTIC SEARCH SYSTEM ==========")

    query = input("\nEnter your search query: ").strip()

    if not query:
        print("Please enter a valid query.")
        return

    semantic_results = semantic_search(query)

    keyword_results = keyword_search(query)

    display_results(
        "SEMANTIC SEARCH RESULTS",
        semantic_results
    )

    display_results(
        "KEYWORD SEARCH RESULTS",
        keyword_results
    )


# ==========================================
# 9. SEMANTIC VS KEYWORD COMPARISON
# ==========================================

def compare_search_methods():

    test_queries = [
        "How do computers understand human language?",
        "Find information about young dogs",
        "How can AI find documents by meaning?",
        "Tools used for analyzing business data"
    ]

    print("\n========== SEARCH METHOD COMPARISON ==========")

    report = []

    for query in test_queries:

        semantic_results = semantic_search(query)
        keyword_results = keyword_search(query)

        print("\n\nQuery:", query)

        print("\nSemantic Search - Top Result:")
        print(semantic_results[0]["document"])
        print("Score:", round(semantic_results[0]["score"], 4))

        print("\nKeyword Search - Top Result:")
        print(keyword_results[0]["document"])
        print("Score:", round(keyword_results[0]["score"], 4))

        report.append(f"""
Query: {query}

Semantic Search:
{semantic_results[0]['document']}
Score: {semantic_results[0]['score']:.4f}

Keyword Search:
{keyword_results[0]['document']}
Score: {keyword_results[0]['score']:.4f}

""")

    with open("comparison_report.md", "w", encoding="utf-8") as file:

        file.write("# Semantic Search vs Keyword Search\n")
        file.write("\n".join(report))

        file.write("""
## Conclusion

Semantic search understands the contextual meaning of queries.
It can retrieve relevant documents even when the exact words
are different.

Keyword search depends on matching words and terms.
It performs well when the query contains exact document keywords.

Semantic search is useful for Retrieval Augmented Generation
because it retrieves information based on semantic similarity.
""")

    print("\nComparison report saved successfully!")


# ==========================================
# 10. MAIN PROGRAM
# ==========================================

if __name__ == "__main__":

    while True:

        print("\n\n========== DAY 82 PROJECT ==========")
        print("1. Generate and display embeddings")
        print("2. Semantic Search")
        print("3. Keyword Search")
        print("4. Compare both search methods")
        print("5. Exit")

        choice = input("\nEnter your choice: ").strip()

        if choice == "1":

            print("\nDocument Embeddings:")

            for i, embedding in enumerate(document_embeddings):

                print(f"\nDocument {i + 1}:")
                print(documents[i])
                print("Vector dimensions:", len(embedding))
                print("First 10 vector values:", embedding[:10])

        elif choice == "2":

            query = input("\nEnter search query: ").strip()

            if query:
                display_results(
                    "SEMANTIC SEARCH",
                    semantic_search(query)
                )
            else:
                print("Please enter a valid query.")

        elif choice == "3":

            query = input("\nEnter search query: ").strip()

            if query:
                display_results(
                    "KEYWORD SEARCH",
                    keyword_search(query)
                )
            else:
                print("Please enter a valid query.")

        elif choice == "4":

            compare_search_methods()

        elif choice == "5":

            print("\nThank you for using Day 82 Semantic Search!")
            break

        else:

            print("\nInvalid choice. Please try again.")

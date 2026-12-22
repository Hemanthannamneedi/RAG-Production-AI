
import os
import csv
import time
import statistics
import psutil
import chromadb
import numpy as np

from sentence_transformers import SentenceTransformer


# ============================================
# 1. CONFIGURATION
# ============================================

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

DB_PATH = "./chroma_db"

COLLECTION_NAME = "day83_documents"

TOTAL_DOCUMENTS = 1200

BATCH_SIZE = 100

TOP_K = 5


# ============================================
# 2. DOCUMENT DATASET GENERATION
# ============================================

topics = {
    "Python": [
        "Python is a programming language used for automation.",
        "Python supports object oriented programming and functions.",
        "Developers use Python to build backend applications.",
        "Python libraries simplify data processing and analysis."
    ],

    "Machine Learning": [
        "Machine learning models learn patterns from training data.",
        "Supervised learning uses labeled datasets.",
        "Classification predicts categories from input data.",
        "Regression predicts continuous numerical values."
    ],

    "Deep Learning": [
        "Deep learning uses artificial neural networks.",
        "Neural networks contain interconnected computational layers.",
        "CNN models are useful for image recognition.",
        "Transformers are widely used in modern AI applications."
    ],

    "Natural Language Processing": [
        "Natural Language Processing enables computers to understand text.",
        "Tokenization divides sentences into smaller text units.",
        "Text classification identifies categories in documents.",
        "Language models process human language using neural networks."
    ],

    "Vector Embeddings": [
        "Vector embeddings represent text as numerical vectors.",
        "Semantic embeddings capture contextual meaning.",
        "Similar sentences produce nearby vector representations.",
        "Embedding models convert documents into dense vectors."
    ],

    "Semantic Search": [
        "Semantic search retrieves information based on meaning.",
        "Cosine similarity measures similarity between vectors.",
        "Semantic retrieval can identify related concepts.",
        "Vector search finds documents beyond exact keyword matching."
    ],

    "Data Analytics": [
        "Data analysts transform raw data into useful insights.",
        "Power BI creates interactive business dashboards.",
        "SQL is used to retrieve information from databases.",
        "Python supports exploratory data analysis."
    ],

    "Databases": [
        "Databases organize and store structured information.",
        "SQL databases use tables and relationships.",
        "Database indexing improves query performance.",
        "Database management supports reliable data storage."
    ],

    "Retrieval Augmented Generation": [
        "RAG retrieves relevant documents before generating responses.",
        "Retrieval Augmented Generation combines search with language models.",
        "A retriever finds useful context for an AI system.",
        "RAG reduces reliance on model knowledge alone."
    ],

    "ChromaDB": [
        "ChromaDB stores embeddings and document metadata.",
        "ChromaDB provides persistent vector storage.",
        "Developers use ChromaDB to build RAG applications.",
        "ChromaDB supports similarity search through collections."
    ],

    "FAISS": [
        "FAISS is a library for efficient vector similarity search.",
        "FAISS supports large scale nearest neighbor retrieval.",
        "FAISS provides Flat and IVF indexing methods.",
        "Product Quantization helps compress vector representations."
    ],

    "Artificial Intelligence": [
        "Artificial intelligence enables machines to perform intelligent tasks.",
        "AI applications use machine learning and deep learning.",
        "Generative AI can produce text and other content.",
        "Large language models understand and generate natural language."
    ]
}


# ============================================
# 3. GENERATE 1200+ DOCUMENTS
# ============================================

def generate_documents():

    documents = []
    metadatas = []
    ids = []

    for topic, sentences in topics.items():

        for index in range(100):

            base_sentence = sentences[index % len(sentences)]

            document = (
                f"Category: {topic}. "
                f"{base_sentence} "
                f"This information is part of the "
                f"{topic} knowledge collection. "
                f"Document reference number is {index + 1}."
            )

            document_id = f"doc_{len(documents) + 1}"

            documents.append(document)

            ids.append(document_id)

            metadatas.append({
                "category": topic,
                "document_number": index + 1,
                "source": "Day 83 Knowledge Dataset"
            })

    return documents, metadatas, ids


# ============================================
# 4. INITIALIZE MODEL AND DATABASE
# ============================================

print("\nLoading Sentence Transformer model...")

model = SentenceTransformer(MODEL_NAME)

print("Embedding model loaded successfully!")

client = chromadb.PersistentClient(path=DB_PATH)

collection = client.get_or_create_collection(
    name=COLLECTION_NAME,
    metadata={"hnsw:space": "cosine"}
)

print("ChromaDB initialized successfully!")


# ============================================
# 5. CREATE VECTOR DATABASE
# ============================================

def index_documents():

    global collection

    print("\nGenerating document dataset...")

    documents, metadatas, ids = generate_documents()

    print("Total documents:", len(documents))

    print("\nGenerating embeddings...")

    start_time = time.perf_counter()

    embeddings = model.encode(
        documents,
        batch_size=32,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True
    )

    embedding_time = time.perf_counter() - start_time

    print("\nEmbedding generation completed!")

    print("Embedding shape:", embeddings.shape)

    # Remove old collection to avoid duplicate records
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass

    collection = client.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"}
    )

    # Insert documents in batches
    print("\nInserting documents into ChromaDB...")

    indexing_start = time.perf_counter()

    for start in range(0, len(documents), BATCH_SIZE):

        end = min(start + BATCH_SIZE, len(documents))

        collection.add(
            ids=ids[start:end],
            documents=documents[start:end],
            metadatas=metadatas[start:end],
            embeddings=embeddings[start:end].tolist()
        )

        print(f"Indexed {end}/{len(documents)} documents")

    indexing_time = time.perf_counter() - indexing_start

    print("\nVector database indexing completed!")

    print("Total indexed documents:", collection.count())

    print("Embedding generation time:",
          round(embedding_time, 3), "seconds")

    print("Database insertion time:",
          round(indexing_time, 3), "seconds")

    print("Vector dimensions:", embeddings.shape[1])

    return embeddings


# ============================================
# 6. SIMILARITY SEARCH
# ============================================

def similarity_search(query, top_k=TOP_K):

    if collection.count() == 0:

        print("\nNo documents indexed. Select option 1 first.")

        return None

    query_embedding = model.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    results = collection.query(
        query_embeddings=query_embedding.tolist(),
        n_results=min(top_k, collection.count()),
        include=["documents", "metadatas", "distances"]
    )

    print("\n========== SEARCH RESULTS ==========")

    for index in range(len(results["ids"][0])):

        document = results["documents"][0][index]

        metadata = results["metadatas"][0][index]

        distance = results["distances"][0][index]

        similarity = 1 - distance

        print(f"\nRank: {index + 1}")

        print("Document ID:", results["ids"][0][index])

        print("Category:", metadata["category"])

        print("Document:", document)

        print("Cosine Similarity:", round(similarity, 4))

    return results


# ============================================
# 7. QUERY PERFORMANCE BENCHMARK
# ============================================

def benchmark_search():

    if collection.count() == 0:

        print("\nPlease index documents first.")

        return

    test_queries = [
        "How do computers understand human language?",
        "Find information about vector representations",
        "How does AI retrieve relevant documents?",
        "What is used for database query optimization?",
        "Explain artificial intelligence applications."
    ]

    query_times = []

    print("\n========== QUERY BENCHMARK ==========")

    # Warm-up
    model.encode(
        ["warm up query"],
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    for query in test_queries:

        start = time.perf_counter()

        query_embedding = model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True
        )

        collection.query(
            query_embeddings=query_embedding.tolist(),
            n_results=TOP_K
        )

        elapsed = time.perf_counter() - start

        query_times.append(elapsed)

        print("\nQuery:", query)

        print("Query time:", round(elapsed * 1000, 3), "ms")

    average_time = statistics.mean(query_times)

    p95_time = float(np.percentile(query_times, 95))

    process = psutil.Process(os.getpid())

    memory_mb = process.memory_info().rss / (1024 * 1024)

    print("\n========== BENCHMARK SUMMARY ==========")

    print("Documents indexed:", collection.count())

    print("Average query time:",
          round(average_time * 1000, 3), "ms")

    print("P95 query time:",
          round(p95_time * 1000, 3), "ms")

    print("Process memory usage:",
          round(memory_mb, 2), "MB")

    # Save benchmark results
    with open(
        "benchmark_results.csv",
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "Query",
            "Query Time (ms)",
            "Documents Indexed"
        ])

        for query, elapsed in zip(test_queries, query_times):

            writer.writerow([
                query,
                round(elapsed * 1000, 3),
                collection.count()
            ])

        writer.writerow([
            "Average",
            round(average_time * 1000, 3),
            collection.count()
        ])

    print("\nBenchmark saved to benchmark_results.csv")


# ============================================
# 8. MAIN MENU
# ============================================

if __name__ == "__main__":

    while True:

        print("\n\n===================================")

        print("DAY 83 - VECTOR DATABASE SYSTEM")

        print("===================================")

        print("1. Generate and Index 1200 Documents")

        print("2. Search Similar Documents")

        print("3. Benchmark Query Performance")

        print("4. Display Database Information")

        print("5. Exit")

        choice = input("\nEnter your choice: ").strip()

        if choice == "1":

            index_documents()

        elif choice == "2":

            query = input("\nEnter search query: ").strip()

            if query:

                similarity_search(query)

            else:

                print("Please enter a valid query.")

        elif choice == "3":

            benchmark_search()

        elif choice == "4":

            print("\nDatabase Information")

            print("Database: ChromaDB")

            print("Collection:", COLLECTION_NAME)

            print("Stored documents:", collection.count())

            print("Embedding dimensions: 384")

            print("Storage location:", DB_PATH)

        elif choice == "5":

            print("\nThank you for using Day 83 Vector Database!")

            break

        else:

            print("\nInvalid choice. Please try again.")

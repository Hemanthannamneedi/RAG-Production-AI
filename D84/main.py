
import os
import csv
import time
import json
import statistics

from docx import Document
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from document_processor import (
    load_document,
    process_documents,
    display_chunks,
    save_chunks,
    count_tokens
)


# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

INPUT_DIR = "sample_documents"

OUTPUT_DIR = "output"

SUPPORTED_FORMATS = (
    ".pdf",
    ".docx",
    ".txt",
    ".md",
    ".markdown"
)


# ==========================================
# 2. SAMPLE CONTENT
# ==========================================

sample_content = """
# Introduction to Artificial Intelligence

Artificial Intelligence enables computers to perform
tasks that normally require human intelligence.

## Machine Learning

Machine learning allows computer systems to learn
patterns from historical data.

Supervised learning uses labeled datasets to train
predictive models.

Unsupervised learning discovers hidden structures
and patterns in datasets.

## Deep Learning

Deep learning uses neural networks with multiple
layers to process complex information.

Convolutional neural networks are commonly used
for image recognition applications.

Transformers are widely used in modern language
models and generative AI systems.

## Natural Language Processing

Natural Language Processing enables machines to
understand and process human language.

Tokenization divides text into smaller units.

Text embeddings convert sentences into numerical
vectors representing semantic meaning.

## Vector Databases

Vector databases store and retrieve numerical
representations of documents.

ChromaDB supports persistent vector storage.

FAISS provides efficient similarity search.

## Retrieval Augmented Generation

RAG combines information retrieval with language
generation.

A retriever searches relevant documents.

The language model uses retrieved context
to generate a response.

## Document Chunking

Document chunking divides large documents
into smaller meaningful text segments.

Recursive splitting respects paragraph,
sentence, and word boundaries.

Chunk overlap preserves context between
consecutive chunks.

## Data Analytics

Data analysts use SQL and Python to analyze
business information.

Power BI helps create interactive dashboards.

Data visualization communicates important
business insights.
"""


# ==========================================
# 3. GENERATE SAMPLE FILES
# ==========================================

def create_sample_files():

    os.makedirs(INPUT_DIR, exist_ok=True)

    # TXT file
    txt_path = os.path.join(
        INPUT_DIR,
        "sample.txt"
    )

    with open(
        txt_path,
        "w",
        encoding="utf-8"
    ) as file:

        file.write(sample_content * 8)

    # Markdown file
    md_path = os.path.join(
        INPUT_DIR,
        "sample.md"
    )

    with open(
        md_path,
        "w",
        encoding="utf-8"
    ) as file:

        file.write(sample_content * 8)

    # DOCX file
    docx_path = os.path.join(
        INPUT_DIR,
        "sample.docx"
    )

    doc = Document()

    doc.add_heading(
        "Introduction to Artificial Intelligence",
        level=1
    )

    sections = [
        ("Machine Learning",
         "Machine learning models learn patterns from data. "
         "Supervised learning uses labeled datasets."),

        ("Deep Learning",
         "Deep learning uses neural networks. "
         "Transformers support modern AI applications."),

        ("Natural Language Processing",
         "NLP enables machines to understand human language. "
         "Tokenization divides text into smaller units."),

        ("Vector Databases",
         "ChromaDB stores embeddings. "
         "FAISS provides efficient similarity search."),

        ("Retrieval Augmented Generation",
         "RAG retrieves relevant documents before generating responses."),

        ("Document Chunking",
         "Recursive splitting divides documents into meaningful chunks.")
    ]

    for heading, content in sections:

        doc.add_heading(heading, level=2)

        for index in range(8):

            doc.add_paragraph(
                content + " " + sample_content[:200]
            )

    doc.save(docx_path)

    # PDF file
    pdf_path = os.path.join(
        INPUT_DIR,
        "sample.pdf"
    )

    pdf = canvas.Canvas(
        pdf_path,
        pagesize=A4
    )

    page_width, page_height = A4

    y = page_height - 50

    pdf.setFont("Helvetica", 10)

    for line in sample_content.splitlines():

        if y < 50:

            pdf.showPage()

            pdf.setFont("Helvetica", 10)

            y = page_height - 50

        pdf.drawString(
            40,
            y,
            line[:110]
        )

        y -= 18

    pdf.save()

    print("\nSample documents created successfully!")

    print("TXT, DOCX, PDF and Markdown files are ready.")


# ==========================================
# 4. LOAD ALL DOCUMENTS
# ==========================================

def load_all_documents():

    documents = []

    for filename in os.listdir(INPUT_DIR):

        file_path = os.path.join(
            INPUT_DIR,
            filename
        )

        if not os.path.isfile(file_path):
            continue

        extension = os.path.splitext(filename)[1].lower()

        if extension not in SUPPORTED_FORMATS:
            continue

        print("\nLoading:", filename)

        try:

            loaded = load_document(file_path)

            documents.extend(loaded)

            print(
                "Successfully loaded:",
                len(loaded),
                "document sections/pages"
            )

        except Exception as error:

            print("Error loading", filename, ":", error)

    return documents


# ==========================================
# 5. PROCESS DOCUMENTS
# ==========================================

def run_document_processing(
    chunk_size=500,
    overlap=50
):

    documents = load_all_documents()

    if not documents:

        print("\nNo documents found!")

        return []

    print("\nTotal loaded sections/pages:", len(documents))

    start_time = time.perf_counter()

    chunks = process_documents(
        documents,
        chunk_size=chunk_size,
        overlap=overlap
    )

    processing_time = time.perf_counter() - start_time

    print("\n========== PROCESSING SUMMARY ==========")

    print("Original sections:", len(documents))

    print("Generated chunks:", len(chunks))

    print("Chunk size:", chunk_size, "tokens")

    print("Overlap:", overlap, "tokens")

    print("Processing time:",
          round(processing_time, 3), "seconds")

    if chunks:

        avg_tokens = statistics.mean(
            [chunk["token_count"] for chunk in chunks]
        )

        print("Average chunk tokens:", round(avg_tokens, 2))

        print("Maximum chunk tokens:",
              max(chunk["token_count"] for chunk in chunks))

    output_path = os.path.join(
        OUTPUT_DIR,
        "chunks.jsonl"
    )

    save_chunks(chunks, output_path)

    display_chunks(chunks, limit=5)

    return chunks


# ==========================================
# 6. RETRIEVAL QUALITY EVALUATION
# ==========================================

test_queries = [
    {
        "query": "How do machines understand human language?",
        "expected": ["language", "natural"]
    },
    {
        "query": "How are documents converted into vectors?",
        "expected": ["embedding", "vector"]
    },
    {
        "query": "How can AI retrieve relevant information?",
        "expected": ["retrieval", "rag"]
    },
    {
        "query": "What technique preserves context between chunks?",
        "expected": ["overlap", "chunk"]
    },
    {
        "query": "Which tools are used for business data analysis?",
        "expected": ["power bi", "sql", "analyst"]
    }
]


# ==========================================
# 7. SEARCH AND EVALUATE CHUNKS
# ==========================================

def evaluate_chunks(chunks):

    if not chunks:

        return 0, 0

    texts = [chunk["text"] for chunk in chunks]

    vectorizer = TfidfVectorizer()

    matrix = vectorizer.fit_transform(texts)

    successful_queries = 0

    scores = []

    for item in test_queries:

        query_vector = vectorizer.transform(
            [item["query"]]
        )

        similarities = cosine_similarity(
            query_vector,
            matrix
        ).flatten()

        top_indices = similarities.argsort()[::-1][:3]

        top_text = " ".join(
            texts[index].lower()
            for index in top_indices
        )

        hit = any(
            term in top_text
            for term in item["expected"]
        )

        if hit:

            successful_queries += 1

        scores.append(
            float(max(similarities))
        )

    hit_rate = (
        successful_queries / len(test_queries)
    ) * 100

    average_score = statistics.mean(scores)

    return hit_rate, average_score


# ==========================================
# 8. CHUNK SIZE AND OVERLAP EXPERIMENT
# ==========================================

def run_experiments():

    documents = load_all_documents()

    if not documents:

        print("\nNo documents available for experiments.")

        return

    configurations = [
        (200, 20),
        (500, 50),
        (1000, 100)
    ]

    results = []

    print("\n========== CHUNKING EXPERIMENT ==========")

    for chunk_size, overlap in configurations:

        print(
            "\nTesting:",
            chunk_size,
            "tokens | Overlap:",
            overlap
        )

        start_time = time.perf_counter()

        chunks = process_documents(
            documents,
            chunk_size=chunk_size,
            overlap=overlap
        )

        processing_time = time.perf_counter() - start_time

        hit_rate, avg_score = evaluate_chunks(chunks)

        avg_tokens = statistics.mean(
            [chunk["token_count"] for chunk in chunks]
        )

        result = {

            "chunk_size": chunk_size,

            "overlap": overlap,

            "total_chunks": len(chunks),

            "average_chunk_tokens": round(avg_tokens, 2),

            "processing_time_seconds": round(processing_time, 4),

            "retrieval_hit_rate_percent": round(hit_rate, 2),

            "average_tfidf_score": round(avg_score, 4)
        }

        results.append(result)

        print("Total chunks:", len(chunks))

        print("Average tokens:", round(avg_tokens, 2))

        print("Retrieval hit rate:", round(hit_rate, 2), "%")

        print("Average TF-IDF score:", round(avg_score, 4))

    # Save experiment results
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    csv_path = os.path.join(
        OUTPUT_DIR,
        "experiment_results.csv"
    )

    with open(
        csv_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(results[0].keys())
        )

        writer.writeheader()

        writer.writerows(results)

    # Save report
    report_path = "assignment_report.md"

    with open(
        report_path,
        "w",
        encoding="utf-8"
    ) as file:

        file.write("# Day 84 - Chunking Experiments\n\n")

        file.write(
            "| Chunk Size | Overlap | Chunks | Hit Rate | TF-IDF Score |\n"
        )

        file.write(
            "|---|---|---|---|---|\n"
        )

        for result in results:

            file.write(
                f"| {result['chunk_size']} "
                f"| {result['overlap']} "
                f"| {result['total_chunks']} "
                f"| {result['retrieval_hit_rate_percent']}% "
                f"| {result['average_tfidf_score']} |\n"
            )

        file.write("""

## Observations

- Smaller chunks provide focused information.
- Larger chunks preserve more surrounding context.
- Overlap helps retain context across boundaries.
- Chunk size affects the total number of retrieved chunks.
- Retrieval quality depends on document structure and query relevance.

## Conclusion

There is no universally optimal chunk size.
The best configuration should be selected based on
retrieval quality, context requirements and performance.
""")

    print("\nExperiment results saved!")

    print("CSV:", csv_path)

    print("Report:", report_path)


# ==========================================
# 9. MAIN MENU
# ==========================================

if __name__ == "__main__":

    create_sample_files()

    while True:

        print("\n========================================")

        print("DAY 84 - DOCUMENT PROCESSING SYSTEM")

        print("========================================")

        print("1. Load and Process All Documents")

        print("2. Test 200, 500 and 1000 Token Chunks")

        print("3. Display Document Information")

        print("4. Exit")

        choice = input("\nEnter your choice: ").strip()

        if choice == "1":

            try:

                size = int(
                    input("Enter chunk size (default 500): ") or "500"
                )

                overlap = int(
                    input("Enter overlap (default 50): ") or "50"
                )

                run_document_processing(
                    chunk_size=size,
                    overlap=overlap
                )

            except ValueError as error:

                print("Invalid input:", error)

        elif choice == "2":

            run_experiments()

        elif choice == "3":

            documents = load_all_documents()

            print("\nTotal source sections/pages:", len(documents))

            for item in documents:

                print(
                    item["metadata"]["source"],
                    "|",
                    item["metadata"]["file_type"],
                    "|",
                    item["metadata"]["section"]
                )

        elif choice == "4":

            print("\nDay 84 project completed!")

            break

        else:

            print("\nInvalid choice. Try again.")

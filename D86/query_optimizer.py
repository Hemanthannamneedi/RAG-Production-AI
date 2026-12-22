import json
import requests
import numpy as np
from sentence_transformers import SentenceTransformer


OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "qwen2.5:3b"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
TOP_K = 5


class QueryOptimizer:

    def __init__(self, documents_path="documents.json"):
        print("Loading documents...")

        with open(documents_path, "r", encoding="utf-8") as file:
            self.documents = json.load(file)

        print("Loading embedding model...")
        self.embedding_model = SentenceTransformer(EMBEDDING_MODEL)

        self.doc_texts = [doc["text"] for doc in self.documents]

        self.doc_embeddings = self.embedding_model.encode(
            self.doc_texts,
            convert_to_numpy=True,
            normalize_embeddings=True
        )

        print("Documents indexed successfully.")

    def generate_with_llm(self, prompt):
        """Generate text using the local Ollama LLM."""

        try:
            response = requests.post(
                OLLAMA_URL,
                json={
                    "model": OLLAMA_MODEL,
                    "prompt": prompt,
                    "stream": False
                },
                timeout=180
            )

            response.raise_for_status()
            return response.json()["response"].strip()

        except requests.exceptions.ConnectionError:
            raise RuntimeError(
                "Ollama is not running. Start Ollama and try again."
            )

        except requests.exceptions.RequestException as error:
            raise RuntimeError(f"Ollama request failed: {error}")

    def rewrite_query(self, question):
        """Convert a narrow question into a broader step-back query."""

        prompt = f"""
You are an expert RAG query optimizer.

Rewrite the following user question into one broader,
clear and retrieval-friendly question.

Preserve the main topic and intent.
Do not answer the question.
Return only the rewritten question.

User question: {question}
"""

        return self.generate_with_llm(prompt)

    def generate_multi_queries(self, question):
        """Generate different search variations for one question."""

        prompt = f"""
You are an expert search query expansion system.

Generate exactly 3 different search queries for the user question.

Each query should explore a different relevant aspect.
Do not answer the question.

Return only valid JSON in this format:
{{"queries": ["query one", "query two", "query three"]}}

User question: {question}
"""

        output = self.generate_with_llm(prompt)

        try:
            data = json.loads(output)
            queries = data.get("queries", [])

            queries = [
                str(query).strip()
                for query in queries
                if str(query).strip()
            ]

            return queries[:3]

        except (json.JSONDecodeError, AttributeError):
            print("Could not parse multi-query JSON. Using original query.")
            return [question]

    def generate_hyde_document(self, question):
        """Generate a hypothetical answer-like document."""

        prompt = f"""
You are generating a hypothetical document for a RAG search system.

Write a short, realistic passage that could answer the question.
Use relevant facts and terminology.
Do not mention that the passage is hypothetical.
Do not claim the information is verified.

Question: {question}

Hypothetical document:
"""

        return self.generate_with_llm(prompt)

    def retrieve(self, query, top_k=TOP_K):
        """Retrieve documents using semantic similarity."""

        query_embedding = self.embedding_model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True
        )[0]

        similarities = np.dot(
            self.doc_embeddings,
            query_embedding
        )

        ranked_indices = np.argsort(similarities)[::-1][:top_k]

        results = []

        for index in ranked_indices:
            results.append({
                "id": self.documents[index]["id"],
                "text": self.documents[index]["text"],
                "score": float(similarities[index])
            })

        return results

    def merge_results(self, result_groups, top_k=TOP_K):
        """Merge results and remove duplicate documents."""

        merged = {}

        for group in result_groups:
            for result in group:
                doc_id = result["id"]

                if (
                    doc_id not in merged
                    or result["score"] > merged[doc_id]["score"]
                ):
                    merged[doc_id] = result

        ranked = sorted(
            merged.values(),
            key=lambda item: item["score"],
            reverse=True
        )

        return ranked[:top_k]

    def optimize_and_retrieve(self, question):
        """Run original, rewrite, multi-query and HyDE retrieval."""

        print("\n" + "=" * 65)
        print("QUERY OPTIMIZATION")
        print("=" * 65)

        print("\nOriginal Question:")
        print(question)

        # 1. Original query retrieval
        original_results = self.retrieve(question)

        # 2. Step-back query rewriting
        rewritten_query = self.rewrite_query(question)

        print("\nRewritten Query:")
        print(rewritten_query)

        rewritten_results = self.retrieve(rewritten_query)

        # 3. Multi-query retrieval
        query_variations = self.generate_multi_queries(question)

        print("\nGenerated Query Variations:")

        for number, query in enumerate(query_variations, 1):
            print(f"{number}. {query}")

        multi_query_results = []

        for query in query_variations:
            multi_query_results.append(self.retrieve(query))

        merged_multi_results = self.merge_results(
            multi_query_results
        )

        # 4. HyDE retrieval
        hypothetical_document = self.generate_hyde_document(question)

        print("\nHyDE Hypothetical Document:")
        print(hypothetical_document)

        hyde_results = self.retrieve(hypothetical_document)

        # 5. Merge results from all optimization techniques
        final_results = self.merge_results([
            original_results,
            rewritten_results,
            merged_multi_results,
            hyde_results
        ])

        return {
            "original": original_results,
            "rewritten": rewritten_results,
            "multi_query": merged_multi_results,
            "hyde": hyde_results,
            "final": final_results,
            "rewritten_query": rewritten_query,
            "query_variations": query_variations,
            "hypothetical_document": hypothetical_document
        }


def display_results(title, results):
    print("\n" + "-" * 65)
    print(title)
    print("-" * 65)

    for rank, result in enumerate(results, 1):
        print(
            f"\nRank {rank} | {result['id']} "
            f"| Similarity: {result['score']:.4f}"
        )
        print(result["text"])


if __name__ == "__main__":

    optimizer = QueryOptimizer()

    question = input("\nEnter your question: ").strip()

    if not question:
        print("Please enter a valid question.")
    else:
        output = optimizer.optimize_and_retrieve(question)

        display_results("ORIGINAL QUERY RESULTS", output["original"])
        display_results("REWRITTEN QUERY RESULTS", output["rewritten"])
        display_results("MULTI-QUERY RESULTS", output["multi_query"])
        display_results("HYDE RESULTS", output["hyde"])
        display_results("FINAL MERGED RESULTS", output["final"])
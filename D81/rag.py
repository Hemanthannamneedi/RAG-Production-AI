
import os
import torch

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM
)


# Configuration
KNOWLEDGE_DIR = "knowledge_base"
MODEL_NAME = "google/flan-t5-small"

CHUNK_SIZE = 700
CHUNK_OVERLAP = 100

TOP_K = 3
SIMILARITY_THRESHOLD = 0.05

DEVICE = torch.device("cpu")


class RAGSystem:

    def __init__(self):

        self.documents = []
        self.chunks = []
        self.vectorizer = None
        self.chunk_vectors = None

        print("\nLoading knowledge base...")

        self.load_documents()

        print("\nSplitting documents into chunks...")

        self.create_chunks()

        print("\nGenerating TF-IDF embeddings...")

        self.create_embeddings()

        print("\nLoading FLAN-T5 model...")

        self.tokenizer = AutoTokenizer.from_pretrained(
            MODEL_NAME
        )

        self.model = AutoModelForSeq2SeqLM.from_pretrained(
            MODEL_NAME
        )

        self.model.to(DEVICE)
        self.model.eval()

        print("\nRAG system is ready!")

    # Step 1: Load documents
    def load_documents(self):

        if not os.path.isdir(KNOWLEDGE_DIR):
            raise FileNotFoundError(
                "Knowledge base folder not found."
            )

        for filename in os.listdir(KNOWLEDGE_DIR):

            if filename.endswith(".txt"):

                path = os.path.join(
                    KNOWLEDGE_DIR,
                    filename
                )

                with open(
                    path,
                    "r",
                    encoding="utf-8"
                ) as file:

                    content = file.read().strip()

                    if content:
                        self.documents.append({
                            "source": filename,
                            "content": content
                        })

        if not self.documents:
            raise ValueError(
                "No text documents found in knowledge_base."
            )

        print("Documents loaded:", len(self.documents))

    # Step 2: Split documents
    def create_chunks(self):

        for document in self.documents:

            text = document["content"]

            start = 0

            while start < len(text):

                end = start + CHUNK_SIZE

                chunk_text = text[start:end].strip()

                if chunk_text:

                    self.chunks.append({
                        "source": document["source"],
                        "content": chunk_text
                    })

                if end >= len(text):
                    break

                start = end - CHUNK_OVERLAP

        print("Total chunks:", len(self.chunks))

    # Step 3: Generate TF-IDF vectors
    def create_embeddings(self):

        texts = [
            chunk["content"]
            for chunk in self.chunks
        ]

        self.vectorizer = TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            ngram_range=(1, 2)
        )

        self.chunk_vectors = self.vectorizer.fit_transform(
            texts
        )

        print(
            "Vector matrix shape:",
            self.chunk_vectors.shape
        )

    # Step 4: Retrieve relevant chunks
    def retrieve(self, question):

        query_vector = self.vectorizer.transform([
            question
        ])

        scores = cosine_similarity(
            query_vector,
            self.chunk_vectors
        )[0]

        ranked_indices = scores.argsort()[::-1]

        retrieved = []

        for index in ranked_indices[:TOP_K]:

            score = float(scores[index])

            if score < SIMILARITY_THRESHOLD:
                continue

            chunk = self.chunks[index]

            retrieved.append({
                "source": chunk["source"],
                "content": chunk["content"],
                "score": round(score, 4)
            })

        return retrieved

    # Step 5: Generate answer
    def generate_answer(self, question, context=""):

        if context:

            prompt = (
                "Answer the question using only the "
                "provided context. "
                "If the answer is not available in the context, "
                "say: I don't know based on the available documents.\n\n"
                f"Context:\n{context}\n\n"
                f"Question: {question}\n\n"
                "Answer:"
            )

        else:

            prompt = (
                "Answer the following question using "
                "your general knowledge.\n"
                f"Question: {question}\n"
                "Answer:"
            )

        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            max_length=512,
            truncation=True
        )

        inputs = {
            key: value.to(DEVICE)
            for key, value in inputs.items()
        }

        with torch.no_grad():

            outputs = self.model.generate(
                **inputs,
                max_new_tokens=120,
                num_beams=2
            )

        answer = self.tokenizer.decode(
            outputs[0],
            skip_special_tokens=True
        )

        return answer.strip()

    # Complete RAG pipeline
    def ask(self, question):

        retrieved_chunks = self.retrieve(question)

        if not retrieved_chunks:

            return {
                "question": question,
                "answer": (
                    "I don't know based on the "
                    "available documents."
                ),
                "sources": [],
                "retrieved_chunks": 0
            }

        context = "\n\n".join(
            item["content"]
            for item in retrieved_chunks
        )

        answer = self.generate_answer(
            question,
            context
        )

        return {
            "question": question,
            "answer": answer,
            "sources": [
                item["source"]
                for item in retrieved_chunks
            ],
            "retrieved_chunks": len(retrieved_chunks)
        }


def main():

    rag = RAGSystem()

    print("\n" + "=" * 50)
    print("PYTHON KNOWLEDGE RAG ASSISTANT")
    print("=" * 50)

    print("Ask questions about Python.")
    print("Type 'exit' to stop.\n")

    while True:

        question = input("You: ").strip()

        if question.lower() in ["exit", "quit"]:
            print("Assistant: Goodbye!")
            break

        if not question:
            print("Please enter a question.")
            continue

        result = rag.ask(question)

        print("\nAssistant:", result["answer"])

        print("\nRetrieved Sources:")

        if result["sources"]:

            for source in sorted(set(result["sources"])):
                print("-", source)

        else:
            print("No relevant documents found.")

        print(
            "\nRetrieved Chunks:",
            result["retrieved_chunks"]
        )

        print("\n" + "-" * 50)


if __name__ == "__main__":
    main()

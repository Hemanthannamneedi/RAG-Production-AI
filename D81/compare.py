
import json

from rag import RAGSystem


def main():

    print("\nInitializing comparison system...")

    rag = RAGSystem()

    test_questions = [
        "What is the difference between a list and a tuple?",
        "What are the four principles of OOP?",
        "What is Pandas used for?",
        "What is FastAPI?",
        "What is the purpose of Uvicorn?",
        "What is the capital of Japan?"
    ]

    comparison_results = []

    print("\n" + "=" * 60)
    print("PURE LLM VS RAG COMPARISON")
    print("=" * 60)

    for index, question in enumerate(test_questions):

        print(f"\nTEST {index + 1}")
        print("Question:", question)

        # Pure LLM: No retrieved context
        pure_answer = rag.generate_answer(
            question,
            context=""
        )

        # RAG: Retrieve external context
        rag_result = rag.ask(question)

        rag_answer = rag_result["answer"]

        print("\nPURE LLM ANSWER:")
        print(pure_answer)

        print("\nRAG ANSWER:")
        print(rag_answer)

        print("\nRETRIEVED SOURCES:")
        print(rag_result["sources"])

        comparison_results.append({
            "question": question,
            "pure_llm_answer": pure_answer,
            "rag_answer": rag_answer,
            "retrieved_sources": rag_result["sources"],
            "retrieved_chunks": rag_result["retrieved_chunks"]
        })

        print("\n" + "-" * 60)

    report = {
        "comparison": "Pure LLM vs Retrieval Augmented Generation",
        "total_questions": len(test_questions),
        "results": comparison_results
    }

    with open(
        "comparison_report.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\nComparison report saved successfully!")


if __name__ == "__main__":
    main()

import pandas as pd

from query_optimizer import QueryOptimizer


TEST_CASES = [
    {
        "question": "How are sales trending from 2022 to 2024?",
        "relevant_ids": ["doc1", "doc2", "doc3", "doc4", "doc5"]
    },
    {
        "question": "What is Llama's education history?",
        "relevant_ids": ["doc6"]
    },
    {
        "question": "How does a RAG system retrieve information?",
        "relevant_ids": ["doc8", "doc9"]
    },
    {
        "question": "Which tools are used for machine learning?",
        "relevant_ids": ["doc7"]
    }
]


def calculate_metrics(results, relevant_ids, k=5):

    retrieved_ids = [
        result["id"]
        for result in results[:k]
    ]

    relevant_retrieved = set(retrieved_ids).intersection(
        set(relevant_ids)
    )

    precision = len(relevant_retrieved) / k

    recall = (
        len(relevant_retrieved) / len(relevant_ids)
        if relevant_ids else 0
    )

    return precision, recall


def main():

    optimizer = QueryOptimizer()

    methods = [
        "original",
        "rewritten",
        "multi_query",
        "hyde"
    ]

    evaluation_rows = []

    for case_number, test_case in enumerate(TEST_CASES, 1):

        question = test_case["question"]
        relevant_ids = test_case["relevant_ids"]

        print("\n" + "=" * 65)
        print(f"Evaluation {case_number}/{len(TEST_CASES)}")
        print("Question:", question)

        output = optimizer.optimize_and_retrieve(question)

        for method in methods:

            precision, recall = calculate_metrics(
                output[method],
                relevant_ids,
                k=5
            )

            evaluation_rows.append({
                "Question": question,
                "Method": method,
                "Precision@5": round(precision, 4),
                "Recall@5": round(recall, 4)
            })

            print(
                f"{method:12} | "
                f"Precision@5: {precision:.2f} | "
                f"Recall@5: {recall:.2f}"
            )

    df = pd.DataFrame(evaluation_rows)

    df.to_csv(
        "evaluation_results.csv",
        index=False
    )

    print("\n" + "=" * 65)
    print("AVERAGE EVALUATION RESULTS")
    print("=" * 65)

    summary = df.groupby("Method")[
        ["Precision@5", "Recall@5"]
    ].mean()

    print(summary.round(4))

    summary.to_csv("evaluation_summary.csv")

    print("\nEvaluation completed successfully.")
    print("Generated files:")
    print("1. evaluation_results.csv")
    print("2. evaluation_summary.csv")


if __name__ == "__main__":
    main()
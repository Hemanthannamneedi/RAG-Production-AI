
import csv
import requests
from statistics import mean


API_URL = "http://127.0.0.1:8000/api/ask"

# Upload your test document first.
# Replace expected_source with its exact uploaded filename.
TEST_CASES = [
    {
        "question": "What are the main topics covered in the document?",
        "expected_source": "sample.pdf"
    },
    {
        "question": "Explain the key objectives mentioned in the document.",
        "expected_source": "sample.pdf"
    },
    {
        "question": "What important findings are discussed?",
        "expected_source": "sample.pdf"
    },
    {
        "question": "What are the conclusions of the document?",
        "expected_source": "sample.pdf"
    },
    {
        "question": "Give the main details from the document.",
        "expected_source": "sample.pdf"
    }
]


def run_evaluation():

    results = []

    for case in TEST_CASES:

        print("\nQuestion:", case["question"])

        try:

            response = requests.post(
                API_URL,
                json={
                    "question": case["question"],
                    "top_k": 4
                },
                timeout=120
            )

            response.raise_for_status()
            data = response.json()

            sources = data.get("sources", [])

            expected_source = case["expected_source"]

            relevant = any(
                source["source"].lower() == expected_source.lower()
                for source in sources
            )

            row = {
                "question": case["question"],
                "expected_source": expected_source,
                "retrieved_sources": ", ".join(
                    sorted(set(s["source"] for s in sources))
                ),
                "source_relevant": int(relevant),
                "response_time_seconds": data["response_time"],
                "answer_available": int(bool(sources))
            }

            results.append(row)

            print("Retrieved sources:", row["retrieved_sources"])
            print("Source relevant:", relevant)
            print("Response time:", data["response_time"], "seconds")

        except Exception as error:

            print("Evaluation failed:", error)

    if not results:
        print("No evaluation results were generated.")
        return

    with open(
        "evaluation_results.csv",
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=results[0].keys()
        )

        writer.writeheader()
        writer.writerows(results)

    source_relevance = (
        sum(row["source_relevant"] for row in results)
        / len(results)
    ) * 100

    answer_availability = (
        sum(row["answer_available"] for row in results)
        / len(results)
    ) * 100

    avg_response_time = mean(
        row["response_time_seconds"]
        for row in results
    )

    print("\n========== EVALUATION SUMMARY ==========")
    print("Total questions:", len(results))
    print("Source relevance:", round(source_relevance, 2), "%")
    print("Answer availability:", round(answer_availability, 2), "%")
    print("Average response time:", round(avg_response_time, 3), "seconds")
    print("Saved: evaluation_results.csv")


if __name__ == "__main__":
    run_evaluation()

import json
from pathlib import Path
from collections import defaultdict

PROJECT_ROOT = Path(__file__).resolve().parents[1]

RESULTS_FILE = PROJECT_ROOT / "evaluation" / "results" / "evaluation_results.jsonl"


def load_results():
    results = []

    if not RESULTS_FILE.exists():
        raise FileNotFoundError(f"Results file not found: {RESULTS_FILE}")

    with open(RESULTS_FILE, "r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                results.append(json.loads(line))
            except json.JSONDecodeError:
                print(f"Skipping invalid line: {line_number}")

    return results


def analyze_errors(results):
    incorrect = []
    uncertain = []

    for result in results:

        if result.get("normalized_answer") is None:
            uncertain.append(result)

        elif result.get("is_correct") is False:
            incorrect.append(result)

    return incorrect, uncertain


def display_errors(title, errors):
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)

    if not errors:
        print("No records found.")
        return

    for index, result in enumerate(errors, start=1):

        print(f"\nRecord {index}")
        print("-" * 40)

        print("Run ID:", result.get("run_id", "Legacy record"))
        print("Image ID:", result.get("image_id"))
        print("Category:", result.get("category"))
        print("Question:", result.get("question"))
        print("Reference Answer:", result.get("reference_answer"))
        print("Gemini Answer:", result.get("model_answer"))
        print("Normalized Answer:", result.get("normalized_answer"))


def category_error_summary(incorrect, uncertain):
    category_stats = defaultdict(lambda: {"incorrect": 0, "uncertain": 0})

    for result in incorrect:
        category = result.get("category", "unknown")
        category_stats[category]["incorrect"] += 1

    for result in uncertain:
        category = result.get("category", "unknown")
        category_stats[category]["uncertain"] += 1

    print("\n" + "=" * 60)
    print("CATEGORY-WISE ERROR SUMMARY")
    print("=" * 60)

    for category, stats in category_stats.items():
        print(f"\nCategory: {category}")
        print("Incorrect predictions:", stats["incorrect"])
        print("Uncertain predictions:", stats["uncertain"])


if __name__ == "__main__":

    results = load_results()

    # Select the latest run when run IDs are available
    latest_run_id = next(
        (result.get("run_id") for result in reversed(results) if result.get("run_id")),
        None,
    )

    if latest_run_id:
        results = [
            result for result in results if result.get("run_id") == latest_run_id
        ]

        print("Analyzing latest run:", latest_run_id)
    else:
        print("Analyzing legacy evaluation records.")

    incorrect, uncertain = analyze_errors(results)

    print("\nTotal predictions:", len(results))
    print("Incorrect predictions:", len(incorrect))
    print("Uncertain predictions:", len(uncertain))

    display_errors("INCORRECT PREDICTIONS", incorrect)

    display_errors("UNCERTAIN PREDICTIONS", uncertain)

    category_error_summary(incorrect, uncertain)

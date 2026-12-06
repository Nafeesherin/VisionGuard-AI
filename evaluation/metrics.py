import json
from pathlib import Path
from collections import defaultdict

PROJECT_ROOT = Path(__file__).resolve().parents[1]

RESULTS_FILE = PROJECT_ROOT / "evaluation" / "results" / "evaluation_results.jsonl"


def load_results():
    results = []

    if not RESULTS_FILE.exists():
        raise FileNotFoundError(f"Evaluation results not found: {RESULTS_FILE}")

    with open(RESULTS_FILE, "r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                results.append(json.loads(line))
            except json.JSONDecodeError:
                print(f"Skipping invalid record at line {line_number}")

    return results


def calculate_metrics(results):
    total = len(results)
    correct = 0
    incorrect = 0
    uncertain = 0

    category_stats = defaultdict(
        lambda: {"total": 0, "correct": 0, "incorrect": 0, "uncertain": 0}
    )

    for result in results:
        category = result.get("category", "unknown")
        stats = category_stats[category]

        stats["total"] += 1

        if result.get("normalized_answer") is None:
            uncertain += 1
            stats["uncertain"] += 1

        elif result.get("is_correct") is True:
            correct += 1
            stats["correct"] += 1

        else:
            incorrect += 1
            stats["incorrect"] += 1

    answered = correct + incorrect

    strict_accuracy = correct / total * 100 if total else 0

    answered_accuracy = correct / answered * 100 if answered else 0

    coverage = answered / total * 100 if total else 0

    category_metrics = {}

    for category, stats in category_stats.items():
        category_total = stats["total"]
        category_answered = stats["correct"] + stats["incorrect"]

        category_metrics[category] = {
            **stats,
            "strict_accuracy": (
                round(stats["correct"] / category_total * 100, 2)
                if category_total
                else 0
            ),
            "answered_accuracy": (
                round(stats["correct"] / category_answered * 100, 2)
                if category_answered
                else 0
            ),
            "coverage": (
                round(category_answered / category_total * 100, 2)
                if category_total
                else 0
            ),
        }

    return {
        "total": total,
        "correct": correct,
        "incorrect": incorrect,
        "uncertain": uncertain,
        "strict_accuracy": round(strict_accuracy, 2),
        "answered_accuracy": round(answered_accuracy, 2),
        "coverage": round(coverage, 2),
        "category_metrics": category_metrics,
    }


def display_metrics(title, metrics):
    print("\n" + "=" * 50)
    print(title)
    print("=" * 50)

    print("Total predictions:", metrics["total"])
    print("Correct:", metrics["correct"])
    print("Incorrect:", metrics["incorrect"])
    print("Uncertain:", metrics["uncertain"])

    print(f"Strict accuracy: {metrics['strict_accuracy']}%")
    print(f"Answered-only accuracy: {metrics['answered_accuracy']}%")
    print(f"Prediction coverage: {metrics['coverage']}%")

    print("\nCATEGORY-WISE METRICS")
    print("-" * 50)

    for category, stats in metrics["category_metrics"].items():
        print(f"\nCategory: {category}")
        print("Total:", stats["total"])
        print("Correct:", stats["correct"])
        print("Incorrect:", stats["incorrect"])
        print("Uncertain:", stats["uncertain"])
        print(f"Strict accuracy: {stats['strict_accuracy']}%")
        print(f"Answered-only accuracy: {stats['answered_accuracy']}%")
        print(f"Coverage: {stats['coverage']}%")


if __name__ == "__main__":
    results = load_results()

    if not results:
        print("No evaluation results found.")
        raise SystemExit(0)

    # Cumulative metrics include all saved records
    cumulative_metrics = calculate_metrics(results)
    display_metrics("CUMULATIVE PERFORMANCE", cumulative_metrics)

    # Latest run is identified using the last record with a run_id
    latest_run_id = next(
        (result.get("run_id") for result in reversed(results) if result.get("run_id")),
        None,
    )

    if latest_run_id:
        latest_results = [
            result for result in results if result.get("run_id") == latest_run_id
        ]

        latest_metrics = calculate_metrics(latest_results)

        print("\nLatest Run ID:", latest_run_id)
        display_metrics("LATEST RUN PERFORMANCE", latest_metrics)

    else:
        print("\nNo run IDs found. Only cumulative legacy results are available.")

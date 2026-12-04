import json
from pathlib import Path
from datetime import datetime, timezone

PROJECT_ROOT = Path(__file__).resolve().parents[1]

RESULTS_DIR = PROJECT_ROOT / "evaluation" / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

RESULTS_FILE = RESULTS_DIR / "evaluation_results.jsonl"


def save_result(
    run_id,
    image_id,
    question,
    category,
    reference_answer,
    model_answer,
    normalized_answer,
    is_correct,
    model_name,
):
    result = {
        "run_id": run_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "image_id": image_id,
        "question": question,
        "category": category,
        "reference_answer": reference_answer,
        "model_answer": model_answer,
        "normalized_answer": normalized_answer,
        "is_correct": is_correct,
        "model_name": model_name,
    }

    with open(RESULTS_FILE, "a", encoding="utf-8") as file:
        file.write(json.dumps(result) + "\n")

    print("Evaluation result saved successfully!")

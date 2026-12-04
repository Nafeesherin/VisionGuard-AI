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
    pair_id=None,
    variant=None,
    question_style=None,
    evaluation_mode="visual",
):
    """Save one model prediction with optional counterfactual metadata."""

    result = {
        "run_id": run_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "image_id": image_id,
        "pair_id": pair_id,
        "variant": variant,
        "question": question,
        "category": category,
        "question_style": question_style,
        "evaluation_mode": evaluation_mode,
        "reference_answer": reference_answer,
        "model_answer": model_answer,
        "normalized_answer": normalized_answer,
        "is_correct": is_correct,
        "model_name": model_name,
    }

    with open(RESULTS_FILE, "a", encoding="utf-8") as file:
        file.write(json.dumps(result) + "\n")

    print("Evaluation result saved successfully!")

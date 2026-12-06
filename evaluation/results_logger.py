"""Evaluation result logging (JSONL, append-only).

Schema version 2 adds: suite, status, outcome, question_id/version, latency,
retry count and structured error fields. Old (schema-less) records are NEVER
rewritten; `normalize_record()` upgrades them in memory when they are read.

An API/network failure is stored with status="api_error" (and preflight/system
failures with status="preflight_error"), no prediction and is_correct=None.
They are never stored as a model answer and never count as an incorrect answer.
"""

import json
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

RESULTS_DIR = PROJECT_ROOT / "evaluation" / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

RESULTS_FILE = RESULTS_DIR / "evaluation_results.jsonl"

SCHEMA_VERSION = 2
STATUS_SUCCESS = "success"
STATUS_API_ERROR = "api_error"
STATUS_PREFLIGHT_ERROR = "preflight_error"


def compute_outcome(status, normalized_answer, is_correct):
    """correct | incorrect | uncertain | api_error | preflight_error"""
    if status == STATUS_PREFLIGHT_ERROR:
        return "preflight_error"
    if status != STATUS_SUCCESS:
        return "api_error"
    if normalized_answer is None:
        return "uncertain"
    return "correct" if is_correct is True else "incorrect"


def build_record(fields):
    """Return the full schema-2 record for `fields` (does not write)."""
    status = fields.get("status", STATUS_SUCCESS)
    failed = status != STATUS_SUCCESS

    record = {
        "schema_version": SCHEMA_VERSION,
        "run_id": fields.get("run_id"),
        "timestamp": fields.get("timestamp") or datetime.now(timezone.utc).isoformat(),
        "suite": fields.get("suite", "individual"),
        "status": status,
        "image_id": fields.get("image_id"),
        "pair_id": fields.get("pair_id"),
        "variant": fields.get("variant"),
        "question_id": fields.get("question_id"),
        "question_version": fields.get("question_version"),
        "question": fields.get("question"),
        "category": fields.get("category"),
        "question_style": fields.get("question_style"),
        "evaluation_mode": fields.get("evaluation_mode", "visual"),
        "reference_answer": fields.get("reference_answer"),
        "model_answer": None if failed else fields.get("model_answer"),
        "normalized_answer": None if failed else fields.get("normalized_answer"),
        "is_correct": None if failed else fields.get("is_correct"),
        "model_name": fields.get("model_name"),
        "latency_ms": fields.get("latency_ms"),
        "retry_count": fields.get("retry_count"),
        "http_status": fields.get("http_status"),
        "error_type": fields.get("error_type") if failed else None,
        "error_message": fields.get("error_message") if failed else None,
        "source": fields.get("source", "gemini_call"),
    }
    # Suite-specific / future fields (pair IDs, expected change, ...).
    for key, value in fields.items():
        if key not in record:
            record[key] = value

    record["outcome"] = compute_outcome(
        status, record["normalized_answer"], record["is_correct"]
    )
    return record


def save_attempt(fields, path=None):
    """Append one attempt (success OR failure) and return the saved record."""
    target = Path(path) if path else RESULTS_FILE
    target.parent.mkdir(parents=True, exist_ok=True)
    record = build_record(fields)
    line = json.dumps(record, default=str) + "\n"
    with open(target, "a", encoding="utf-8") as file:
        file.write(line)
        file.flush()
    return record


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
    **extra,
):
    """Backward-compatible wrapper: save one successful prediction."""
    return save_attempt(
        {
            "run_id": run_id,
            "image_id": image_id,
            "question": question,
            "category": category,
            "reference_answer": reference_answer,
            "model_answer": model_answer,
            "normalized_answer": normalized_answer,
            "is_correct": is_correct,
            "model_name": model_name,
            "pair_id": pair_id,
            "variant": variant,
            "question_style": question_style,
            "evaluation_mode": evaluation_mode,
            **extra,
        }
    )


# ---------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------
def normalize_record(raw):
    """Upgrade any stored record (old or new) to the schema-2 view."""
    record = dict(raw)

    status = record.get("status")
    if status is None:
        answer = record.get("model_answer")
        if isinstance(answer, str) and answer.startswith("ERROR:"):
            # Legacy runs that stored a failure message as a "prediction".
            status = STATUS_API_ERROR
            record.setdefault("error_type", "legacy_error")
            record["error_message"] = answer[len("ERROR:"):].strip()
        else:
            status = STATUS_SUCCESS
    record["status"] = status

    # Records written before schema 2 only ever came from the individual suite.
    record.setdefault("suite", "individual")
    record.setdefault("evaluation_mode", "visual")
    for key in (
        "question_id", "question_version", "latency_ms", "retry_count",
        "error_type", "error_message", "http_status", "pair_id", "variant",
    ):
        record.setdefault(key, None)
    record.setdefault("source", "gemini_call")

    if status != STATUS_SUCCESS:
        record["model_answer"] = None
        record["normalized_answer"] = None
        record["is_correct"] = None

    record["outcome"] = compute_outcome(
        status, record.get("normalized_answer"), record.get("is_correct")
    )
    return record


def load_results(path=None):
    """Return (normalized_records, skipped_line_count). Missing file -> ([], 0)."""
    path = Path(path) if path else RESULTS_FILE
    records, skipped = [], 0
    if not path.exists():
        return records, skipped
    with open(path, "r", encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                skipped += 1
                continue
            if isinstance(item, dict):
                records.append(normalize_record(item))
            else:
                skipped += 1
    return records, skipped


def compute_metrics(records):
    """Accuracy figures that never count API or preflight failures as model answers.

    Denominators:
      strict_accuracy   = correct / successful responses
      answered_accuracy = correct / (correct + incorrect)
      coverage          = (correct + incorrect) / successful responses
    A ratio is None (not 0) when its denominator is 0.
    """
    total = len(records)
    api_failures = sum(1 for r in records if r.get("outcome") == "api_error")
    preflight_errors = sum(1 for r in records if r.get("outcome") == "preflight_error")
    correct = sum(1 for r in records if r.get("outcome") == "correct")
    incorrect = sum(1 for r in records if r.get("outcome") == "incorrect")
    uncertain = sum(1 for r in records if r.get("outcome") == "uncertain")
    successful = correct + incorrect + uncertain
    answered = correct + incorrect

    def ratio(numerator, denominator):
        return numerator / denominator * 100 if denominator else None

    return {
        "attempts": total,
        "successful": successful,
        "correct": correct,
        "incorrect": incorrect,
        "uncertain": uncertain,
        "api_failures": api_failures,
        "preflight_errors": preflight_errors,
        "system_errors": api_failures + preflight_errors,
        "strict_accuracy": ratio(correct, successful),
        "answered_accuracy": ratio(correct, answered),
        "coverage": ratio(answered, successful),
        "api_failure_rate": ratio(api_failures, total),
    }


def split_records_by_suite(records):
    """Separate individual and counterfactual pair records without mixing denominators."""
    individual = [r for r in records if (r.get("suite") or "individual") == "individual"]
    paired = [r for r in records if r.get("suite") == "counterfactual_pair"]
    return {
        "individual": individual,
        "counterfactual_pair": paired,
        "individual_metrics": compute_metrics(individual),
        "paired_metrics": compute_metrics(paired),
    }

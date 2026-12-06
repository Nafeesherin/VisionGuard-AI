"""UI-independent logic for the individual-image evaluation suite.

Responsibilities
  * decide which images are eligible (approval + files + live validation);
  * plan the visual questions for the selected images (Stage 1 dynamic helper
    kept for regression compatibility; Stage 2 loads saved, approved,
    validated visual questions from SQLite via build_saved_evaluation_plan);
  * run them sequentially against a model function, logging EVERY attempt.

Nothing here imports Streamlit or the Gemini SDK, so it can be tested with
mocked model functions.
"""

from __future__ import annotations

import hashlib
import json
import time
import uuid
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from evaluation.answer_normalizer import normalize_answer
from evaluation.results_logger import (
    RESULTS_DIR,
    STATUS_API_ERROR,
    STATUS_SUCCESS,
    compute_metrics,
    save_attempt,
)

SUITE_INDIVIDUAL = "individual"
RUNS_FILE = RESULTS_DIR / "evaluation_runs.jsonl"
SYSTEMIC_FAILURE_LIMIT = 5  # abort a run after this many consecutive API failures

# Provisional fallback used only by the Stage 1 dynamic planner.
PROVISIONAL_QUESTION_VERSION = 1


# ---------------------------------------------------------------------
# Eligibility
# ---------------------------------------------------------------------
_VALIDATION_CACHE: dict[tuple, dict[str, Any]] = {}


def _mtime(path: Any) -> int | None:
    try:
        return Path(path).stat().st_mtime_ns
    except (OSError, TypeError):
        return None


def _default_validate_single(image_path: Path, json_path: Path) -> dict[str, Any]:
    from engine.scene_validator import validate_scene_pair  # image-generator/ on sys.path

    return validate_scene_pair(Path(image_path), Path(json_path))


def _default_validate_pair(pair_id: str, records: list[dict[str, Any]]) -> dict[str, Any]:
    from engine.scene_validator import validate_pair_group

    return validate_pair_group(pair_id, records, check_visual_consistency=True)


def _short_errors(report: dict[str, Any], limit: int = 2) -> str:
    errors = report.get("errors") or ["validator reported failure without details"]
    text = "; ".join(str(e) for e in errors[:limit])
    if len(errors) > limit:
        text += f" (+{len(errors) - limit} more)"
    return text


def _run_validator(fn: Callable, *args) -> dict[str, Any]:
    try:
        report = fn(*args)
        return report if isinstance(report, dict) else {"passed": False, "errors": ["validator returned no report"]}
    except Exception as exc:  # noqa: BLE001
        return {"passed": False, "errors": [f"validator raised {type(exc).__name__}: {exc}"]}


def check_individual_eligibility(
    metadata_rows: list[dict[str, Any]],
    approval_map: dict[str, dict[str, Any]],
    *,
    image_path_fn: Callable[[dict[str, Any]], Path | None],
    validate_single_fn: Callable | None = None,
    validate_pair_fn: Callable | None = None,
    force: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split scenes into (eligible, excluded). Every scene lands in exactly one.

    A scene is eligible only when ALL of these hold:
      * its image is human-approved;
      * its image file and metadata file exist;
      * automatic validation passes (live, not trusted from the database);
      * for counterfactual images: the complete pair exists, BOTH variants are
        approved and the pair validation passes.

    `force=True` bypasses the validation cache (used when a run starts).
    """
    single_fn = validate_single_fn or _default_validate_single
    pair_fn = validate_pair_fn or _default_validate_pair

    pairs: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for scene in metadata_rows:
        if scene.get("pair_id") and scene.get("variant"):
            pairs[scene["pair_id"]][scene["variant"]] = scene

    eligible: list[dict[str, Any]] = []
    excluded: list[dict[str, Any]] = []
    pair_reports: dict[str, tuple[bool, str]] = {}

    def exclude(scene: dict[str, Any], reason: str) -> None:
        excluded.append(
            {
                "image_id": str(scene.get("image_id") or "(none)"),
                "pair_id": scene.get("pair_id"),
                "variant": scene.get("variant"),
                "reason": reason,
            }
        )

    def approval_of(image_id: str) -> str | None:
        record = approval_map.get(image_id)
        return record["approval_status"] if record else None

    for scene in metadata_rows:
        image_id = str(scene.get("image_id") or "")
        pair_id = scene.get("pair_id")

        if not image_id:
            exclude(scene, "metadata has no image_id")
            continue

        status = approval_of(image_id)
        if status is None:
            exclude(scene, "not registered in the approval database")
            continue
        if status != "approved":
            exclude(scene, f"not human-approved (status: {status})")
            continue

        image_path = image_path_fn(scene)
        if image_path is None:
            exclude(scene, "image file missing")
            continue
        meta_file = scene.get("_metadata_file")
        if not meta_file or not Path(meta_file).is_file():
            exclude(scene, "metadata file missing")
            continue

        if pair_id:
            variants = pairs.get(pair_id, {})
            inside, outside = variants.get("inside"), variants.get("outside")
            if inside is None or outside is None:
                missing = "inside" if inside is None else "outside"
                exclude(scene, f"counterfactual pair incomplete (no '{missing}' variant)")
                continue
            if scene is not inside and scene is not outside:
                exclude(scene, f"unrecognised or duplicate pair variant '{scene.get('variant')}'")
                continue

            partner = outside if scene is inside else inside
            partner_id = str(partner.get("image_id") or "")
            partner_status = approval_of(partner_id)
            if partner_status != "approved":
                exclude(
                    scene,
                    f"counterfactual partner '{partner_id}' is not approved "
                    f"(status: {partner_status or 'not registered'})",
                )
                continue
            partner_image = image_path_fn(partner)
            partner_meta = partner.get("_metadata_file")
            if partner_image is None or not partner_meta or not Path(partner_meta).is_file():
                exclude(scene, f"counterfactual partner '{partner_id}' has a missing image or metadata file")
                continue

            if pair_id not in pair_reports:
                inside_image = image_path_fn(inside)
                outside_image = image_path_fn(outside)
                key = (
                    "pair", pair_id, id(pair_fn),
                    str(inside_image), _mtime(inside_image), str(inside["_metadata_file"]), _mtime(inside["_metadata_file"]),
                    str(outside_image), _mtime(outside_image), str(outside["_metadata_file"]), _mtime(outside["_metadata_file"]),
                )
                report = None if force else _VALIDATION_CACHE.get(key)
                if report is None:
                    report = _run_validator(
                        pair_fn,
                        pair_id,
                        [
                            {"json_path": Path(inside["_metadata_file"]), "image_path": Path(inside_image)},
                            {"json_path": Path(outside["_metadata_file"]), "image_path": Path(outside_image)},
                        ],
                    )
                    _VALIDATION_CACHE[key] = report
                pair_reports[pair_id] = (bool(report.get("passed")), _short_errors(report))
            passed, summary = pair_reports[pair_id]
            if not passed:
                exclude(scene, f"pair validation failed: {summary}")
                continue
        else:
            key = ("single", id(single_fn), str(image_path), _mtime(image_path), str(meta_file), _mtime(meta_file))
            report = None if force else _VALIDATION_CACHE.get(key)
            if report is None:
                report = _run_validator(single_fn, Path(image_path), Path(meta_file))
                _VALIDATION_CACHE[key] = report
            if not report.get("passed"):
                exclude(scene, f"image validation failed: {_short_errors(report)}")
                continue

        eligible.append(scene)

    return eligible, excluded


# ---------------------------------------------------------------------
# Question planning
# ---------------------------------------------------------------------
def make_question_id(task: dict[str, Any]) -> str:
    """Deterministic ID derived from what the question is about."""
    image_id = task["image_id"]
    category = task.get("category")
    if category == "object_counting":
        return f"{image_id}:count:{task.get('object_type')}"
    if category == "spatial_reasoning":
        return f"{image_id}:spatial:{task.get('object_id')}:{task.get('zone_id')}:{task.get('question_style')}"
    digest = hashlib.sha1(str(task.get("question")).encode("utf-8")).hexdigest()[:10]
    return f"{image_id}:{category}:{digest}"


def question_fingerprint(task: dict[str, Any]) -> str:
    payload = json.dumps({"q": task.get("question"), "a": task.get("answer")}, sort_keys=True, default=str)
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:12]


def plan_individual_questions(
    scenes: list[dict[str, Any]],
    *,
    load_scene_fn: Callable | None = None,
    generate_fn: Callable | None = None,
    validate_fn: Callable | None = None,
) -> dict[str, dict[str, Any]]:
    """Generate and validate the VISUAL questions for each scene (Stage 1 planner).

    Returns {image_id: {"scene", "tasks", "metadata_only_count", "error"}}.
    A scene whose questions cannot be generated or fail validation gets
    error=<reason> and no tasks; it is reported, not silently dropped.
    Metadata-only (ID-based) diagnostic questions are never planned for Gemini.
    """
    if load_scene_fn is None or generate_fn is None or validate_fn is None:
        from task_generator.answer_engine import load_scene
        from task_generator.question_validator import validate_questions
        from task_generator.questions import generate_questions

        load_scene_fn = load_scene_fn or load_scene
        generate_fn = generate_fn or generate_questions
        validate_fn = validate_fn or validate_questions

    plan: dict[str, dict[str, Any]] = {}
    for scene in scenes:
        image_id = str(scene.get("image_id") or "")
        entry = {"scene": scene, "tasks": [], "metadata_only_count": 0, "error": None}
        plan[image_id] = entry
        try:
            data = load_scene_fn(scene["_metadata_file"])
            questions = generate_fn(data)
            errors = validate_fn(questions, data)
            if errors:
                shown = "; ".join(errors[:3]) + (f" (+{len(errors) - 3} more)" if len(errors) > 3 else "")
                entry["error"] = f"question validation failed: {shown}"
                continue

            visual = [q for q in questions if q.get("evaluation_mode") == "visual"]
            entry["metadata_only_count"] = len(questions) - len(visual)
            if not visual:
                entry["error"] = "no visual questions were generated"
                continue

            tasks, seen_ids = [], set()
            for question in visual:
                task = dict(question)
                task["question_id"] = make_question_id(task)
                task["question_version"] = PROVISIONAL_QUESTION_VERSION
                task["question_fingerprint"] = question_fingerprint(task)
                if task["question_id"] in seen_ids:
                    raise ValueError(f"duplicate question ID {task['question_id']}")
                seen_ids.add(task["question_id"])
                tasks.append(task)
            entry["tasks"] = tasks
        except Exception as exc:  # noqa: BLE001
            entry["error"] = f"question generation failed: {type(exc).__name__}: {exc}"
            entry["tasks"] = []
    return plan


def plan_saved_questions(
    scenes: list[dict[str, Any]],
    *,
    get_questions_fn: Callable[..., list[dict[str, Any]]] | None = None,
) -> dict[str, dict[str, Any]]:
    """Stage 2 planner: load saved questions from SQLite without regenerating.

    Only questions with:
      * evaluation_mode == 'visual'
      * validation_status == 'passed'
      * approval_status == 'approved'
    are included in the evaluation plan. Metadata-only, unapproved, and invalid
    questions are counted and excluded.
    """
    if get_questions_fn is None:
        from data.benchmark_manager import get_questions

        get_questions_fn = get_questions

    plan: dict[str, dict[str, Any]] = {}
    for scene in scenes:
        image_id = str(scene.get("image_id") or "")
        entry = {
            "scene": scene,
            "tasks": [],
            "metadata_only_count": 0,
            "unapproved_count": 0,
            "invalid_count": 0,
            "error": None,
        }
        plan[image_id] = entry
        try:
            saved = list(get_questions_fn(image_id=image_id))
            tasks: list[dict[str, Any]] = []
            seen_keys: set[tuple[str, int]] = set()

            for q in saved:
                mode = q.get("evaluation_mode")
                val_status = q.get("validation_status")
                app_status = q.get("approval_status")

                if mode != "visual":
                    entry["metadata_only_count"] += 1
                    continue
                if val_status != "passed":
                    entry["invalid_count"] += 1
                    continue
                if app_status != "approved":
                    entry["unapproved_count"] += 1
                    continue

                question_id = str(q["question_id"])
                version = int(q["question_version"])
                key = (question_id, version)
                if key in seen_keys:
                    continue
                seen_keys.add(key)

                answer = q["answer"] if "answer" in q else q.get("reference_answer")
                question_text = q.get("question_text") if "question_text" in q else q.get("question")
                fp = q.get("question_fingerprint") or question_fingerprint(
                    {"question": question_text, "answer": answer}
                )
                tasks.append(
                    {
                        "question_id": question_id,
                        "question_version": version,
                        "question_fingerprint": fp,
                        "question": question_text,
                        "answer": answer,
                        "image_id": image_id,
                        "category": q.get("category"),
                        "question_style": q.get("question_style"),
                        "evaluation_mode": "visual",
                        "validation_status": "passed",
                        "approval_status": "approved",
                    }
                )

            if not tasks:
                if not saved:
                    entry["error"] = "no saved questions in Question Studio for this image"
                else:
                    entry["error"] = (
                        "no approved, validated visual questions available "
                        f"({entry['unapproved_count']} unapproved, "
                        f"{entry['invalid_count']} invalid, "
                        f"{entry['metadata_only_count']} metadata-only)"
                    )
                continue

            entry["tasks"] = tasks
        except Exception as exc:  # noqa: BLE001
            entry["error"] = f"loading saved questions failed: {type(exc).__name__}: {exc}"
            entry["tasks"] = []
    return plan


class PlanError(RuntimeError):
    """The plan about to be run differs from the plan that was previewed, or
    contains a question that must never be sent to Gemini. Raised BEFORE any
    API call is made."""


def plan_fingerprint(plan: dict[str, dict[str, Any]]) -> str:
    """Stable hash of exactly which questions would be sent (runnable only)."""
    items = sorted(
        (image_id, t["question_id"], t["question_version"], t.get("question_fingerprint"))
        for image_id, entry in plan.items()
        if entry.get("tasks") and not entry.get("error")
        for t in entry["tasks"]
    )
    return hashlib.sha1(json.dumps(items, default=str).encode("utf-8")).hexdigest()[:12]


def plan_breakdown(plan: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """One row per image: what is sent to Gemini and what is excluded."""
    rows = []
    for image_id, entry in plan.items():
        tasks = entry.get("tasks") or []
        scene = entry.get("scene") or {}
        by_category: dict[str, int] = defaultdict(int)
        for t in tasks:
            by_category[t.get("category") or "other"] += 1
        rows.append(
            {
                "image_id": image_id,
                "pair_id": scene.get("pair_id"),
                "variant": scene.get("variant"),
                "object_counting": by_category.get("object_counting", 0),
                "spatial_reasoning": by_category.get("spatial_reasoning", 0),
                "other_visual": len(tasks) - by_category.get("object_counting", 0) - by_category.get("spatial_reasoning", 0),
                "sent_to_gemini": 0 if entry.get("error") else len(tasks),
                "metadata_only_excluded": entry.get("metadata_only_count", 0),
                "unapproved_excluded": entry.get("unapproved_count", 0),
                "invalid_excluded": entry.get("invalid_count", 0),
                "problem": entry.get("error"),
            }
        )
    return rows


def planned_question_rows(plan: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """The exact list of questions that will be sent (for display/download)."""
    return [
        {
            "image_id": image_id,
            "question_id": t["question_id"],
            "question_version": t["question_version"],
            "category": t.get("category"),
            "question_style": t.get("question_style"),
            "evaluation_mode": t.get("evaluation_mode"),
            "question": t["question"],
            "reference_answer": t["answer"],
        }
        for image_id, entry in plan.items()
        if entry.get("tasks") and not entry.get("error")
        for t in entry["tasks"]
    ]


def build_evaluation_plan(scenes: list[dict[str, Any]], **injectables) -> dict[str, Any]:
    """Stage 1 single entry point used by dynamic-planning callers/tests.

    Returns {"plan", "expected_total", "fingerprint", "breakdown"}.
    """
    plan = plan_individual_questions(scenes, **injectables)
    return {
        "plan": plan,
        "expected_total": sum(len(e["tasks"]) for e in plan.values() if e.get("tasks") and not e.get("error")),
        "fingerprint": plan_fingerprint(plan),
        "breakdown": plan_breakdown(plan),
    }


def build_saved_evaluation_plan(
    scenes: list[dict[str, Any]],
    *,
    get_questions_fn: Callable[..., list[dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Stage 2 single entry point used by both preview and run from SQLite.

    Returns {"plan", "expected_total", "fingerprint", "breakdown"}.
    """
    plan = plan_saved_questions(scenes, get_questions_fn=get_questions_fn)
    return {
        "plan": plan,
        "expected_total": sum(len(e["tasks"]) for e in plan.values() if e.get("tasks") and not e.get("error")),
        "fingerprint": plan_fingerprint(plan),
        "breakdown": plan_breakdown(plan),
    }


# ---------------------------------------------------------------------
# Running
# ---------------------------------------------------------------------
def new_run_id() -> str:
    return uuid.uuid4().hex


def _is_correct(normalized: Any, reference: Any) -> bool:
    return normalized is not None and type(normalized) == type(reference) and normalized == reference


def run_individual_evaluation(
    plan: dict[str, dict[str, Any]],
    image_paths: dict[str, Path],
    *,
    model_name: str,
    ask_fn: Callable[[Path, str], dict[str, Any]],
    run_id: str | None = None,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
    inter_call_delay: float = 0.2,
    systemic_failure_limit: int = SYSTEMIC_FAILURE_LIMIT,
    log_fn: Callable[[dict[str, Any]], dict[str, Any]] = save_attempt,
    sleep_fn: Callable[[float], None] = time.sleep,
    expected_total: int | None = None,
    expected_fingerprint: str | None = None,
) -> dict[str, Any]:
    """Evaluate images sequentially; save EVERY attempt (success or failure).

    `ask_fn(image_path, question)` must return the structured dict produced by
    model_interface.ask_gemini_detailed (ok/text/error_type/...).
    Only plan entries without an error are run. Within one run each
    (image, question ID, version) is attempted at most once.
    """
    run_id = run_id or new_run_id()
    started_at = datetime.now(timezone.utc).isoformat()

    runnable = [(image_id, entry) for image_id, entry in plan.items() if entry.get("tasks") and not entry.get("error")]
    total = sum(len(entry["tasks"]) for _, entry in runnable)

    # Guards: nothing may be sent to Gemini unless it is a visual, validated,
    # approved question and the plan is the one the user was shown.
    not_visual = [
        f"{image_id}/{t.get('question_id')}"
        for image_id, entry in runnable
        for t in entry["tasks"]
        if t.get("evaluation_mode") != "visual"
    ]
    if not_visual:
        raise PlanError(
            f"{len(not_visual)} non-visual question(s) in the run plan, e.g. {not_visual[0]}. Nothing was sent."
        )
    not_approved = [
        f"{image_id}/{t.get('question_id')}"
        for image_id, entry in runnable
        for t in entry["tasks"]
        if t.get("approval_status") is not None and t.get("approval_status") != "approved"
    ]
    if not_approved:
        raise PlanError(
            f"{len(not_approved)} unapproved question(s) in the run plan, e.g. {not_approved[0]}. Nothing was sent."
        )
    not_validated = [
        f"{image_id}/{t.get('question_id')}"
        for image_id, entry in runnable
        for t in entry["tasks"]
        if t.get("validation_status") is not None and t.get("validation_status") != "passed"
    ]
    if not_validated:
        raise PlanError(
            f"{len(not_validated)} invalid/unvalidated question(s) in the run plan, e.g. {not_validated[0]}. Nothing was sent."
        )

    run_fingerprint = plan_fingerprint(plan)
    if expected_total is not None and expected_total != total:
        raise PlanError(
            f"The run plan has {total} question(s) but {expected_total} were previewed. Nothing was sent."
        )
    if expected_fingerprint is not None and expected_fingerprint != run_fingerprint:
        raise PlanError(
            "The run plan contains different questions than the previewed plan "
            "(scene metadata or saved questions changed). Nothing was sent."
        )

    records: list[dict[str, Any]] = []
    attempted_keys: set[tuple] = set()
    duplicates_skipped = 0
    log_failures: list[str] = []
    consecutive_failures = 0
    aborted, abort_reason = False, None
    done = 0

    def emit(event: dict[str, Any]) -> None:
        if progress_callback:
            progress_callback(event)

    for image_index, (image_id, entry) in enumerate(runnable, start=1):
        scene = entry["scene"]
        tasks = entry["tasks"]
        emit({"type": "image_start", "image_id": image_id, "image_index": image_index,
              "n_images": len(runnable), "n_questions": len(tasks), "done": done, "total": total})

        for question_index, task in enumerate(tasks, start=1):
            key = (image_id, task["question_id"], task["question_version"])
            if key in attempted_keys:
                duplicates_skipped += 1
                continue
            attempted_keys.add(key)

            result = ask_fn(image_paths[image_id], task["question"])

            fields: dict[str, Any] = {
                "run_id": run_id,
                "suite": SUITE_INDIVIDUAL,
                "image_id": image_id,
                "pair_id": scene.get("pair_id"),   # context only; suite stays "individual"
                "variant": scene.get("variant"),
                "question_id": task["question_id"],
                "question_version": task["question_version"],
                "question_fingerprint": task.get("question_fingerprint"),
                "question": task["question"],
                "category": task.get("category"),
                "question_style": task.get("question_style"),
                "evaluation_mode": task.get("evaluation_mode", "visual"),
                "reference_answer": task["answer"],
                "model_name": result.get("model_name") or model_name,
                "latency_ms": result.get("latency_ms"),
                "retry_count": result.get("retry_count"),
                "http_status": result.get("http_status"),
                "source": "gemini_call",
            }
            if result.get("ok"):
                normalized = normalize_answer(result["text"], task["answer"])
                fields.update(
                    status=STATUS_SUCCESS,
                    model_answer=result["text"],
                    normalized_answer=normalized,
                    is_correct=_is_correct(normalized, task["answer"]),
                )
                consecutive_failures = 0
            else:
                fields.update(
                    status=STATUS_API_ERROR,
                    error_type=result.get("error_type") or "unknown",
                    error_message=result.get("error_message") or "",
                )
                consecutive_failures += 1

            try:
                record = log_fn(fields)
            except Exception as exc:  # noqa: BLE001 - never lose the run because of one bad write
                log_failures.append(f"{image_id}/{task['question_id']}: {exc}")
                from evaluation.results_logger import build_record
                record = build_record(fields)

            records.append(record)
            done += 1
            emit({"type": "question_done", "image_id": image_id, "image_index": image_index,
                  "n_images": len(runnable), "question_index": question_index,
                  "n_questions": len(tasks), "done": done, "total": total, "record": record})

            if consecutive_failures >= systemic_failure_limit:
                aborted = True
                abort_reason = (
                    f"{consecutive_failures} consecutive API failures "
                    f"(last: {fields.get('error_type')}: {fields.get('error_message')})"
                )
                break
            if inter_call_delay:
                sleep_fn(inter_call_delay)
        if aborted:
            break

    per_image: dict[str, dict[str, Any]] = {}
    for image_id, _ in runnable:
        per_image[image_id] = compute_metrics([r for r in records if r["image_id"] == image_id])

    summary = {
        "run_id": run_id,
        "suite": SUITE_INDIVIDUAL,
        "model_name": model_name,
        "started_at": started_at,
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "images_run": [image_id for image_id, _ in runnable],
        "images_not_run": {iid: e["error"] for iid, e in plan.items() if e.get("error")},
        "planned_questions": total,
        "previewed_questions": expected_total,
        "plan_fingerprint": run_fingerprint,
        "attempted": len(records),
        "duplicates_skipped": duplicates_skipped,
        "aborted": aborted,
        "abort_reason": abort_reason,
        "log_failures": log_failures,
        "metrics": compute_metrics(records),
        "per_image": per_image,
    }
    # Planned questions that were never sent (run aborted); skipped duplicates excluded.
    summary["not_attempted"] = max(0, total - len(records) - duplicates_skipped)

    try:
        RUNS_FILE.parent.mkdir(parents=True, exist_ok=True)
        with open(RUNS_FILE, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(summary, default=str) + "\n")
    except OSError as exc:
        summary["log_failures"].append(f"run manifest: {exc}")

    summary["records"] = records
    return summary
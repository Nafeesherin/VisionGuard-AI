"""Stage 3 paired counterfactual question storage and evaluation.

A pair is evaluated in ONE model call with both images supplied together in
explicit order (1: inside, 2: outside). This module is UI/SDK independent; pass
an ask_pair_fn that accepts (inside_path, outside_path, question_text) and
returns the model response text or a structured {ok, text, ...} result.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

PAIR_QUESTION = (
    "How does the worker's relationship to the highlighted safety zone "
    "change from the inside image to the outside image?"
)
EXPECTED_TRANSITION = "fully_inside->outside"
VALID_STATUSES = {"needs_review", "approved", "rejected"}
VALID_STATES = {"fully_inside", "partially_inside", "outside"}
PREFLIGHT_ERROR_TYPES = {
    "preflight_error",
    "missing_image",
    "invalid_image",
    "config_error",
    "missing_api_key",
    "ineligible_pair",
    "ineligible_question",
}

_STATE_ALIASES = {
    "fully_inside": "fully_inside",
    "fullyinside": "fully_inside",
    "inside": "fully_inside",
    "partially_inside": "partially_inside",
    "partiallyinside": "partially_inside",
    "partial": "partially_inside",
    "outside": "outside",
}

_KEY_PATTERNS = (
    re.compile(r"AIza[0-9A-Za-z_\-]{20,}"),
    re.compile(r"([?&](?:api_)?key=)[^&\s\"']+"),
    re.compile(r"(Bearer\s+)[A-Za-z0-9\-._~+/]+=*"),
)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _redact_error(text: Any) -> str | None:
    if text is None:
        return None
    cleaned = str(text)
    env_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if env_key and len(env_key) >= 8:
        cleaned = cleaned.replace(env_key, "[REDACTED]")
    for idx, pattern in enumerate(_KEY_PATTERNS):
        if idx == 0:
            cleaned = pattern.sub("[REDACTED]", cleaned)
        else:
            cleaned = pattern.sub(r"\1[REDACTED]", cleaned)
    return cleaned


def _safe_json_list(raw: Any) -> list[str]:
    if isinstance(raw, list):
        return [str(x) for x in raw]
    if not raw:
        return []
    try:
        parsed = json.loads(str(raw))
        return [str(x) for x in parsed] if isinstance(parsed, list) else [str(parsed)]
    except (TypeError, ValueError):
        return [str(raw)]


def _compute_fingerprint(payload: dict[str, Any]) -> str:
    canonical = {
        "pair_question_id": payload.get("pair_question_id"),
        "pair_id": payload.get("pair_id"),
        "inside_image_id": payload.get("inside_image_id"),
        "outside_image_id": payload.get("outside_image_id"),
        "worker_id": payload.get("worker_id"),
        "zone_id": payload.get("zone_id"),
        "question_text": payload.get("question_text"),
        "inside_reference_answer": payload.get("inside_reference_answer"),
        "outside_reference_answer": payload.get("outside_reference_answer"),
        "expected_transition": payload.get("expected_transition"),
        "validation_status": "passed",
        "approval_status": "needs_review",
    }
    return hashlib.sha256(
        json.dumps(canonical, sort_keys=True).encode("utf-8")
    ).hexdigest()


def classify_pair_transition(inside_answer: str, outside_answer: str) -> str:
    return f"{inside_answer}->{outside_answer}"


def validate_pair_question(
    task: dict[str, Any],
    inside_scene: dict[str, Any] | None = None,
    outside_scene: dict[str, Any] | None = None,
    *,
    worker_zone_status_fn: Callable[[dict[str, Any]], list[dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Automatically validate a generated/edited pair counterfactual question."""
    errors: list[str] = []
    if not isinstance(task, dict):
        return {"passed": False, "errors": ["Pair question payload must be a dictionary."]}

    required_fields = (
        "pair_question_id",
        "pair_id",
        "inside_image_id",
        "outside_image_id",
        "worker_id",
        "zone_id",
        "question_text",
        "inside_reference_answer",
        "outside_reference_answer",
        "expected_transition",
    )
    for field in required_fields:
        value = task.get(field)
        if not isinstance(value, str) or not value.strip():
            errors.append(f"Missing or empty required field: {field}")

    inside_img_id = str(task.get("inside_image_id") or "").strip()
    outside_img_id = str(task.get("outside_image_id") or "").strip()
    if inside_img_id and outside_img_id and inside_img_id == outside_img_id:
        errors.append("inside_image_id and outside_image_id must be distinct.")

    inside_ref = str(task.get("inside_reference_answer") or "").strip()
    outside_ref = str(task.get("outside_reference_answer") or "").strip()
    expected_transition = str(task.get("expected_transition") or "").strip()

    if inside_ref and inside_ref != "fully_inside":
        errors.append(
            f"Inside reference answer must be 'fully_inside' (got '{inside_ref}')."
        )
    if outside_ref and outside_ref != "outside":
        errors.append(
            f"Outside reference answer must be 'outside' (got '{outside_ref}')."
        )
    if inside_ref and outside_ref:
        derived = classify_pair_transition(inside_ref, outside_ref)
        if expected_transition != derived:
            errors.append(
                f"expected_transition '{expected_transition}' does not match '{derived}'."
            )
    if expected_transition and expected_transition != EXPECTED_TRANSITION:
        errors.append(
            f"expected_transition must be '{EXPECTED_TRANSITION}' (got '{expected_transition}')."
        )

    q_text = str(task.get("question_text") or "").strip()
    q_lower = q_text.lower()
    if q_text:
        if "worker" not in q_lower or "safety zone" not in q_lower:
            errors.append(
                "question_text must reference both the worker and the safety zone."
            )
        if "inside" not in q_lower or "outside" not in q_lower:
            errors.append(
                "question_text must compare the inside image and outside image."
            )
        for leak_field in ("worker_id", "zone_id", "inside_image_id", "outside_image_id", "pair_id"):
            leak_val = str(task.get(leak_field) or "").strip()
            if leak_val and leak_val.lower() in q_lower:
                errors.append(f"question_text must not leak internal identifier '{leak_val}'.")

    if inside_scene is not None and outside_scene is not None:
        pair_id = task.get("pair_id")
        if inside_scene.get("pair_id") != pair_id or outside_scene.get("pair_id") != pair_id:
            errors.append("Both scenes must belong to the task pair_id.")
        if inside_scene.get("variant") != "inside" or outside_scene.get("variant") != "outside":
            errors.append("Expected inside_scene variant='inside' and outside_scene variant='outside'.")
        if inside_scene.get("image_id") != inside_img_id:
            errors.append("inside_scene image_id does not match inside_image_id.")
        if outside_scene.get("image_id") != outside_img_id:
            errors.append("outside_scene image_id does not match outside_image_id.")

        if worker_zone_status_fn is None:
            from task_generator.answer_engine import get_worker_zone_status
            status_fn = get_worker_zone_status
        else:
            status_fn = worker_zone_status_fn

        inside_statuses = status_fn(inside_scene)
        outside_statuses = status_fn(outside_scene)
        inside_map = {(x["worker_id"], x["zone_id"]): x["relationship"] for x in inside_statuses}
        outside_map = {(x["worker_id"], x["zone_id"]): x["relationship"] for x in outside_statuses}

        target_key = (task.get("worker_id"), task.get("zone_id"))
        if target_key not in inside_map or target_key not in outside_map:
            errors.append(f"Worker-zone pair {target_key} was not found in both scenes.")
        else:
            if inside_map[target_key] != inside_ref:
                errors.append(
                    f"Inside scene status for {target_key} is '{inside_map[target_key]}', "
                    f"expected '{inside_ref}'."
                )
            if outside_map[target_key] != outside_ref:
                errors.append(
                    f"Outside scene status for {target_key} is '{outside_map[target_key]}', "
                    f"expected '{outside_ref}'."
                )

    return {"passed": len(errors) == 0, "errors": errors}


def build_pair_question(
    pair_id: str,
    inside_scene: dict[str, Any],
    outside_scene: dict[str, Any],
    *,
    worker_zone_status_fn: Callable[[dict[str, Any]], list[dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Create and validate one canonical comparison task for matching worker/zone entities."""
    if inside_scene.get("pair_id") != pair_id or outside_scene.get("pair_id") != pair_id:
        raise ValueError("Both scenes must belong to the requested pair_id")
    if inside_scene.get("variant") != "inside" or outside_scene.get("variant") != "outside":
        raise ValueError("Expected one inside scene and one outside scene")
    if not inside_scene.get("image_id") or not outside_scene.get("image_id"):
        raise ValueError("Both scenes must define image_id")

    if worker_zone_status_fn is None:
        from task_generator.answer_engine import get_worker_zone_status
        status_fn = get_worker_zone_status
    else:
        status_fn = worker_zone_status_fn

    inside = status_fn(inside_scene)
    outside = status_fn(outside_scene)
    inside_map = {(x["worker_id"], x["zone_id"]): x["relationship"] for x in inside}
    outside_map = {(x["worker_id"], x["zone_id"]): x["relationship"] for x in outside}
    common = sorted(set(inside_map) & set(outside_map))
    transitions = [
        (worker_id, zone_id, inside_map[(worker_id, zone_id)], outside_map[(worker_id, zone_id)])
        for worker_id, zone_id in common
        if inside_map[(worker_id, zone_id)] == "fully_inside"
        and outside_map[(worker_id, zone_id)] == "outside"
    ]
    if len(transitions) != 1:
        raise ValueError(
            "Pair must contain exactly one matched worker-zone transition "
            "from fully_inside to outside; found " + str(len(transitions))
        )
    worker_id, zone_id, inside_answer, outside_answer = transitions[0]
    payload: dict[str, Any] = {
        "pair_question_id": f"{pair_id}:worker_zone:{worker_id}:{zone_id}",
        "pair_id": pair_id,
        "inside_image_id": inside_scene["image_id"],
        "outside_image_id": outside_scene["image_id"],
        "worker_id": worker_id,
        "zone_id": zone_id,
        "question_text": PAIR_QUESTION,
        "inside_reference_answer": inside_answer,
        "outside_reference_answer": outside_answer,
        "expected_transition": classify_pair_transition(inside_answer, outside_answer),
        "validation_status": "passed",
        "validation_errors": [],
        "approval_status": "needs_review",
    }
    report = validate_pair_question(
        payload,
        inside_scene,
        outside_scene,
        worker_zone_status_fn=status_fn,
    )
    payload["validation_status"] = "passed" if report["passed"] else "failed"
    payload["validation_errors"] = list(report["errors"])
    payload["fingerprint"] = _compute_fingerprint(payload)
    return payload


def _row_to_pair_question(row: sqlite3.Row | dict[str, Any]) -> dict[str, Any]:
    d = dict(row)
    d["question_version"] = int(d.get("question_version") or 1)
    d["validation_errors"] = _safe_json_list(d.get("validation_errors"))
    return d


def initialize_pair_schema(connection: sqlite3.Connection) -> None:
    connection.execute("""
        CREATE TABLE IF NOT EXISTS pair_questions (
            pair_question_id TEXT PRIMARY KEY,
            pair_id TEXT NOT NULL,
            inside_image_id TEXT NOT NULL,
            outside_image_id TEXT NOT NULL,
            worker_id TEXT NOT NULL,
            zone_id TEXT NOT NULL,
            question_text TEXT NOT NULL,
            inside_reference_answer TEXT NOT NULL,
            outside_reference_answer TEXT NOT NULL,
            expected_transition TEXT NOT NULL,
            validation_status TEXT NOT NULL DEFAULT 'pending',
            validation_errors TEXT DEFAULT '[]',
            approval_status TEXT NOT NULL DEFAULT 'needs_review',
            review_notes TEXT,
            question_version INTEGER NOT NULL DEFAULT 1,
            fingerprint TEXT NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
    """)

    # Safe backward-compatible column migrations for existing Stage 3 DBs.
    pq_cols = {
        row["name"]
        for row in connection.execute("PRAGMA table_info(pair_questions)").fetchall()
    }
    pq_migrated = False
    for col_name, col_def in (
        ("validation_errors", "TEXT DEFAULT '[]'"),
        ("review_notes", "TEXT"),
    ):
        if col_name not in pq_cols:
            connection.execute(
                f"ALTER TABLE pair_questions ADD COLUMN {col_name} {col_def}"
            )
            pq_migrated = True

    pqv_exists = connection.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='pair_question_versions'"
    ).fetchone()
    if pqv_exists is None:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS pair_question_versions (
                pair_question_id TEXT NOT NULL,
                question_version INTEGER NOT NULL,
                pair_id TEXT NOT NULL,
                inside_image_id TEXT NOT NULL,
                outside_image_id TEXT NOT NULL,
                worker_id TEXT NOT NULL,
                zone_id TEXT NOT NULL,
                question_text TEXT NOT NULL,
                inside_reference_answer TEXT NOT NULL,
                outside_reference_answer TEXT NOT NULL,
                expected_transition TEXT NOT NULL,
                validation_status TEXT NOT NULL DEFAULT 'pending',
                validation_errors TEXT DEFAULT '[]',
                approval_status TEXT NOT NULL DEFAULT 'needs_review',
                review_notes TEXT,
                fingerprint TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                PRIMARY KEY (pair_question_id, question_version),
                FOREIGN KEY (pair_question_id) REFERENCES pair_questions(pair_question_id)
            )
        """)
        pq_migrated = True

    if pq_migrated:
        # Non-destructively backfill any pre-existing pair_questions rows into history.
        connection.execute("""
            INSERT OR IGNORE INTO pair_question_versions (
                pair_question_id, question_version, pair_id, inside_image_id, outside_image_id,
                worker_id, zone_id, question_text, inside_reference_answer, outside_reference_answer,
                expected_transition, validation_status, validation_errors, approval_status,
                review_notes, fingerprint, created_at, updated_at
            )
            SELECT
                pair_question_id, question_version, pair_id, inside_image_id, outside_image_id,
                worker_id, zone_id, question_text, inside_reference_answer, outside_reference_answer,
                expected_transition, validation_status, COALESCE(validation_errors, '[]'),
                approval_status, review_notes, fingerprint, created_at, updated_at
            FROM pair_questions
        """)

    connection.execute("""
        CREATE TABLE IF NOT EXISTS pair_evaluation_results (
            result_id TEXT PRIMARY KEY,
            run_id TEXT NOT NULL,
            pair_question_id TEXT NOT NULL,
            question_version INTEGER NOT NULL,
            pair_id TEXT NOT NULL,
            inside_image_id TEXT NOT NULL,
            outside_image_id TEXT NOT NULL,
            question_text TEXT NOT NULL,
            expected_transition TEXT NOT NULL,
            inside_reference_answer TEXT,
            outside_reference_answer TEXT,
            model_answer TEXT,
            normalized_transition TEXT,
            is_correct INTEGER,
            outcome TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'success',
            model_name TEXT,
            latency_ms REAL,
            retry_count INTEGER DEFAULT 0,
            attempts INTEGER DEFAULT 1,
            http_status INTEGER,
            error_type TEXT,
            error_message TEXT,
            created_at TEXT NOT NULL
        )
    """)

    per_cols = {
        row["name"]
        for row in connection.execute("PRAGMA table_info(pair_evaluation_results)").fetchall()
    }
    per_migrated = False
    for col_name, col_def in (
        ("inside_reference_answer", "TEXT"),
        ("outside_reference_answer", "TEXT"),
        ("status", "TEXT"),
        ("retry_count", "INTEGER DEFAULT 0"),
        ("attempts", "INTEGER DEFAULT 1"),
        ("http_status", "INTEGER"),
        ("error_type", "TEXT"),
    ):
        if col_name not in per_cols:
            connection.execute(
                f"ALTER TABLE pair_evaluation_results ADD COLUMN {col_name} {col_def}"
            )
            per_migrated = True

    if per_migrated:
        connection.execute("""
            UPDATE pair_evaluation_results
            SET status = CASE
                WHEN outcome = 'api_error' THEN 'api_error'
                WHEN outcome = 'preflight_error' THEN 'preflight_error'
                ELSE 'success'
            END
            WHERE status IS NULL
               OR (outcome IN ('api_error', 'preflight_error') AND status != outcome)
        """)

    try:
        connection.execute("""
            CREATE UNIQUE INDEX IF NOT EXISTS idx_pair_results_run_question_version
            ON pair_evaluation_results(run_id, pair_question_id, question_version)
        """)
    except sqlite3.IntegrityError:
        pass


def save_pair_question(
    connection: sqlite3.Connection,
    task: dict[str, Any],
    *,
    inside_scene: dict[str, Any] | None = None,
    outside_scene: dict[str, Any] | None = None,
    worker_zone_status_fn: Callable[[dict[str, Any]], list[dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Insert or version a generated pair task.

    Automatically validates the task, preserves previous versions in
    `pair_question_versions`, and resets approval to `needs_review` whenever
    content changes.
    """
    initialize_pair_schema(connection)
    report = validate_pair_question(
        task,
        inside_scene=inside_scene,
        outside_scene=outside_scene,
        worker_zone_status_fn=worker_zone_status_fn,
    )
    existing_errors = _safe_json_list(task.get("validation_errors"))
    combined_errors = list(dict.fromkeys(existing_errors + list(report["errors"])))
    explicitly_failed = task.get("validation_status") == "failed"
    validation_status = "passed" if (report["passed"] and not explicitly_failed) else "failed"
    errors_json = json.dumps(combined_errors)
    fingerprint = task.get("fingerprint") or _compute_fingerprint(task)

    row = connection.execute(
        "SELECT * FROM pair_questions WHERE pair_question_id=?",
        (task["pair_question_id"],),
    ).fetchone()
    now = _now()

    if row is None:
        version = 1
        connection.execute("""
            INSERT INTO pair_questions (
                pair_question_id,pair_id,inside_image_id,outside_image_id,worker_id,zone_id,
                question_text,inside_reference_answer,outside_reference_answer,expected_transition,
                validation_status,validation_errors,approval_status,review_notes,
                question_version,fingerprint,created_at,updated_at
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,'needs_review',NULL,?,?,?,?)
        """, (
            task["pair_question_id"], task["pair_id"], task["inside_image_id"], task["outside_image_id"],
            task["worker_id"], task["zone_id"], task["question_text"], task["inside_reference_answer"],
            task["outside_reference_answer"], task["expected_transition"], validation_status,
            errors_json, version, fingerprint, now, now,
        ))
        connection.execute("""
            INSERT INTO pair_question_versions (
                pair_question_id,question_version,pair_id,inside_image_id,outside_image_id,worker_id,zone_id,
                question_text,inside_reference_answer,outside_reference_answer,expected_transition,
                validation_status,validation_errors,approval_status,review_notes,fingerprint,created_at,updated_at
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,'needs_review',NULL,?,?,?)
        """, (
            task["pair_question_id"], version, task["pair_id"], task["inside_image_id"], task["outside_image_id"],
            task["worker_id"], task["zone_id"], task["question_text"], task["inside_reference_answer"],
            task["outside_reference_answer"], task["expected_transition"], validation_status,
            errors_json, fingerprint, now, now,
        ))
        saved = connection.execute(
            "SELECT * FROM pair_questions WHERE pair_question_id=?", (task["pair_question_id"],)
        ).fetchone()
        return _row_to_pair_question(saved)

    row_dict = dict(row)
    existing_version = int(row_dict.get("question_version") or 1)
    same_content = row_dict["fingerprint"] == fingerprint
    same_validation = (
        row_dict["validation_status"] == validation_status
        and _safe_json_list(row_dict.get("validation_errors")) == combined_errors
    )

    if same_content and same_validation:
        return _row_to_pair_question(row)

    # Archive existing version before updating or bumping.
    connection.execute("""
        INSERT OR IGNORE INTO pair_question_versions (
            pair_question_id,question_version,pair_id,inside_image_id,outside_image_id,worker_id,zone_id,
            question_text,inside_reference_answer,outside_reference_answer,expected_transition,
            validation_status,validation_errors,approval_status,review_notes,fingerprint,created_at,updated_at
        ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
    """, (
        row_dict["pair_question_id"], existing_version, row_dict["pair_id"],
        row_dict["inside_image_id"], row_dict["outside_image_id"], row_dict["worker_id"], row_dict["zone_id"],
        row_dict["question_text"], row_dict["inside_reference_answer"], row_dict["outside_reference_answer"],
        row_dict["expected_transition"], row_dict["validation_status"],
        row_dict.get("validation_errors") or "[]", row_dict["approval_status"],
        row_dict.get("review_notes"), row_dict["fingerprint"],
        row_dict["created_at"], row_dict["updated_at"],
    ))

    # If only validation changed and we wouldn't keep an invalid approved question, update validation in place.
    if same_content and not (row_dict["approval_status"] == "approved" and validation_status != "passed"):
        connection.execute("""
            UPDATE pair_questions
            SET validation_status=?, validation_errors=?, updated_at=?
            WHERE pair_question_id=?
        """, (validation_status, errors_json, now, task["pair_question_id"]))
        connection.execute("""
            UPDATE pair_question_versions
            SET validation_status=?, validation_errors=?, updated_at=?
            WHERE pair_question_id=? AND question_version=?
        """, (validation_status, errors_json, now, task["pair_question_id"], existing_version))
        saved = connection.execute(
            "SELECT * FROM pair_questions WHERE pair_question_id=?", (task["pair_question_id"],)
        ).fetchone()
        return _row_to_pair_question(saved)

    new_version = existing_version + 1
    connection.execute("""
        UPDATE pair_questions SET
            inside_image_id=?, outside_image_id=?, worker_id=?, zone_id=?,
            question_text=?, inside_reference_answer=?, outside_reference_answer=?,
            expected_transition=?, validation_status=?, validation_errors=?,
            approval_status='needs_review', review_notes=NULL,
            question_version=?, fingerprint=?, updated_at=?
        WHERE pair_question_id=?
    """, (
        task["inside_image_id"], task["outside_image_id"], task["worker_id"], task["zone_id"],
        task["question_text"], task["inside_reference_answer"], task["outside_reference_answer"],
        task["expected_transition"], validation_status, errors_json,
        new_version, fingerprint, now, task["pair_question_id"],
    ))
    connection.execute("""
        INSERT INTO pair_question_versions (
            pair_question_id,question_version,pair_id,inside_image_id,outside_image_id,worker_id,zone_id,
            question_text,inside_reference_answer,outside_reference_answer,expected_transition,
            validation_status,validation_errors,approval_status,review_notes,fingerprint,created_at,updated_at
        ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,'needs_review',NULL,?,?,?)
    """, (
        task["pair_question_id"], new_version, task["pair_id"],
        task["inside_image_id"], task["outside_image_id"], task["worker_id"], task["zone_id"],
        task["question_text"], task["inside_reference_answer"], task["outside_reference_answer"],
        task["expected_transition"], validation_status, errors_json,
        fingerprint, now, now,
    ))
    saved = connection.execute(
        "SELECT * FROM pair_questions WHERE pair_question_id=?", (task["pair_question_id"],)
    ).fetchone()
    return _row_to_pair_question(saved)


def update_pair_question_content(
    connection: sqlite3.Connection,
    pair_question_id: str,
    *,
    question_text: str | None = None,
    inside_reference_answer: str | None = None,
    outside_reference_answer: str | None = None,
    expected_transition: str | None = None,
    inside_scene: dict[str, Any] | None = None,
    outside_scene: dict[str, Any] | None = None,
    worker_zone_status_fn: Callable[[dict[str, Any]], list[dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Revise a pair question while preserving previous reviewed versions."""
    initialize_pair_schema(connection)
    row = connection.execute(
        "SELECT * FROM pair_questions WHERE pair_question_id=?",
        (pair_question_id,),
    ).fetchone()
    if row is None:
        raise ValueError(f"Pair question not found: {pair_question_id}")

    current = _row_to_pair_question(row)
    updated_task = dict(current)
    if question_text is not None:
        updated_task["question_text"] = str(question_text)
    if inside_reference_answer is not None:
        updated_task["inside_reference_answer"] = str(inside_reference_answer)
    if outside_reference_answer is not None:
        updated_task["outside_reference_answer"] = str(outside_reference_answer)
    if expected_transition is not None:
        updated_task["expected_transition"] = str(expected_transition)
    elif inside_reference_answer is not None or outside_reference_answer is not None:
        updated_task["expected_transition"] = classify_pair_transition(
            updated_task["inside_reference_answer"],
            updated_task["outside_reference_answer"],
        )

    updated_task.pop("validation_errors", None)
    updated_task.pop("validation_status", None)
    updated_task["fingerprint"] = _compute_fingerprint(updated_task)

    previous_version = current["question_version"]
    saved = save_pair_question(
        connection,
        updated_task,
        inside_scene=inside_scene,
        outside_scene=outside_scene,
        worker_zone_status_fn=worker_zone_status_fn,
    )
    action = "versioned" if saved["question_version"] > previous_version else "unchanged"
    return {"action": action, "previous_version": previous_version, "question": saved}


def set_pair_question_approval(
    connection: sqlite3.Connection,
    question_id: str,
    status: str,
    review_notes: str | None = None,
    expected_version: int | None = None,
) -> None:
    if status not in VALID_STATUSES:
        raise ValueError(f"Invalid pair-question approval status: {status}")
    initialize_pair_schema(connection)
    row = connection.execute(
        "SELECT validation_status, question_version, review_notes FROM pair_questions WHERE pair_question_id=?",
        (question_id,),
    ).fetchone()
    if row is None:
        raise ValueError("Pair question not found")
    current_version = int(row["question_version"] or 1)
    if expected_version is not None and current_version != int(expected_version):
        raise ValueError(
            f"Pair question '{question_id}' version mismatch: "
            f"expected v{expected_version}, found v{current_version}"
        )
    if status == "approved" and row["validation_status"] != "passed":
        raise ValueError("Cannot approve a pair question that has not passed validation")

    notes = row["review_notes"] if review_notes is None else review_notes
    now = _now()
    connection.execute(
        "UPDATE pair_questions SET approval_status=?, review_notes=?, updated_at=? WHERE pair_question_id=?",
        (status, notes, now, question_id),
    )
    connection.execute(
        """
        UPDATE pair_question_versions
        SET approval_status=?, review_notes=?, updated_at=?
        WHERE pair_question_id=? AND question_version=?
        """,
        (status, notes, now, question_id, current_version),
    )


def list_pair_questions(connection: sqlite3.Connection, pair_id: str | None = None) -> list[dict[str, Any]]:
    initialize_pair_schema(connection)
    if pair_id:
        rows = connection.execute(
            "SELECT * FROM pair_questions WHERE pair_id=? ORDER BY pair_id, pair_question_id",
            (pair_id,),
        ).fetchall()
    else:
        rows = connection.execute(
            "SELECT * FROM pair_questions ORDER BY pair_id, pair_question_id"
        ).fetchall()
    return [_row_to_pair_question(r) for r in rows]


def get_pair_question_versions(
    connection: sqlite3.Connection,
    pair_question_id: str,
) -> list[dict[str, Any]]:
    """Return full version & review history for one pair question, oldest to newest."""
    initialize_pair_schema(connection)
    rows = connection.execute(
        """
        SELECT * FROM pair_question_versions
        WHERE pair_question_id=?
        ORDER BY question_version ASC
        """,
        (pair_question_id,),
    ).fetchall()
    return [_row_to_pair_question(r) for r in rows]


def normalize_transition(text: str | None) -> str | None:
    """Normalize a model's transition response into `<state1>-><state2>` or None."""
    if text is None:
        return None
    raw = str(text).strip().lower()
    if not raw:
        return None
    raw = raw.strip("`\"'.,;:! ")
    if not raw or raw == "uncertain" or "uncertain" in raw:
        return None

    raw = raw.replace("â†’", "->").replace("→", "->")
    raw = re.sub(r"\s*_to_\s*", "->", raw)
    raw = re.sub(r"\s+to\s+", "->", raw)
    raw = raw.replace(" ", "")

    parts = raw.split("->")
    if len(parts) != 2:
        return None

    left = _STATE_ALIASES.get(parts[0])
    right = _STATE_ALIASES.get(parts[1])
    if left in VALID_STATES and right in VALID_STATES:
        return f"{left}->{right}"
    return None


def check_pair_eligibility(
    connection: sqlite3.Connection,
    task: dict[str, Any],
    image_paths: dict[str, Path | str],
) -> tuple[bool, str | None]:
    """Perform a fresh pre-evaluation eligibility check against DB and filesystem."""
    qid = task.get("pair_question_id")
    if not qid:
        return False, "Missing pair_question_id"

    q_row = connection.execute(
        "SELECT * FROM pair_questions WHERE pair_question_id=?",
        (qid,),
    ).fetchone()
    if q_row is None:
        return False, f"Pair question '{qid}' no longer exists in database"
    if q_row["approval_status"] != "approved":
        return False, f"Pair question '{qid}' is not approved (status: {q_row['approval_status']})"
    if q_row["validation_status"] != "passed":
        return False, f"Pair question '{qid}' has not passed validation (status: {q_row['validation_status']})"
    if task.get("question_version") is not None and int(q_row["question_version"]) != int(task["question_version"]):
        return (
            False,
            f"Pair question '{qid}' version mismatch (task v{task['question_version']}, DB v{q_row['question_version']})",
        )

    inside_id = q_row["inside_image_id"]
    outside_id = q_row["outside_image_id"]
    if inside_id == outside_id:
        return False, "Inside and outside image IDs must be distinct"

    has_images_table = connection.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name='images'"
    ).fetchone()
    if has_images_table is None:
        return False, "Images table is missing from benchmark database"

    img_cols = {
        r["name"] for r in connection.execute("PRAGMA table_info(images)").fetchall()
    }
    for label, img_id in (("inside", inside_id), ("outside", outside_id)):
        img_row = connection.execute(
            "SELECT * FROM images WHERE image_id=?",
            (img_id,),
        ).fetchone()
        if img_row is None:
            return False, f"{label.title()} image '{img_id}' is not registered in database"
        if img_row["validation_status"] != "passed":
            return (
                False,
                f"{label.title()} image '{img_id}' failed or is pending validation ({img_row['validation_status']})",
            )
        if img_row["approval_status"] != "approved":
            return (
                False,
                f"{label.title()} image '{img_id}' is not approved ({img_row['approval_status']})",
            )
        if "pair_id" in img_cols and img_row["pair_id"] and img_row["pair_id"] != q_row["pair_id"]:
            return (
                False,
                f"{label.title()} image '{img_id}' belongs to pair '{img_row['pair_id']}', expected '{q_row['pair_id']}'",
            )
        raw_path = image_paths.get(img_id) or img_row["image_path"]
        if not raw_path or not Path(raw_path).is_file():
            return False, f"Missing {label} image file for '{img_id}'"

    return True, None


def save_pair_evaluation_results(
    connection: sqlite3.Connection,
    records: list[dict[str, Any]],
) -> int:
    """Persist paired evaluation records inside the caller's transaction/connection."""
    initialize_pair_schema(connection)
    saved = 0
    for record in records:
        connection.execute(
            """
            INSERT OR IGNORE INTO pair_evaluation_results (
                result_id, run_id, pair_question_id, question_version, pair_id,
                inside_image_id, outside_image_id, question_text, expected_transition,
                inside_reference_answer, outside_reference_answer,
                model_answer, normalized_transition, is_correct, outcome, status,
                model_name, latency_ms, retry_count, attempts, http_status,
                error_type, error_message, created_at
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            """,
            (
                record["result_id"],
                record["run_id"],
                record["pair_question_id"],
                int(record["question_version"]),
                record["pair_id"],
                record["inside_image_id"],
                record["outside_image_id"],
                record["question_text"],
                record["expected_transition"],
                record.get("inside_reference_answer"),
                record.get("outside_reference_answer"),
                record.get("model_answer"),
                record.get("normalized_transition"),
                None if record.get("is_correct") is None else (1 if record["is_correct"] else 0),
                record["outcome"],
                record.get("status", "success"),
                record.get("model_name"),
                record.get("latency_ms"),
                int(record.get("retry_count") or 0),
                int(record.get("attempts") or 1),
                record.get("http_status"),
                record.get("error_type"),
                _redact_error(record.get("error_message")),
                record["created_at"],
            ),
        )
        saved += 1
    return saved


def load_pair_evaluation_results(
    connection: sqlite3.Connection,
    pair_id: str | None = None,
) -> list[dict[str, Any]]:
    """Read paired evaluation results in chronological reverse order."""
    initialize_pair_schema(connection)
    if pair_id:
        rows = connection.execute(
            "SELECT * FROM pair_evaluation_results WHERE pair_id=? ORDER BY created_at DESC",
            (pair_id,),
        ).fetchall()
    else:
        rows = connection.execute(
            "SELECT * FROM pair_evaluation_results ORDER BY created_at DESC"
        ).fetchall()
    results = []
    for row in rows:
        item = dict(row)
        if item.get("status") is None:
            item["status"] = (
                "api_error" if item.get("outcome") == "api_error"
                else ("preflight_error" if item.get("outcome") == "preflight_error" else "success")
            )
        if item.get("is_correct") is not None:
            item["is_correct"] = bool(item["is_correct"])
        results.append(item)
    return results


def compute_pair_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute paired evaluation metrics keeping API and preflight errors out of accuracy."""
    total = len(records)
    correct = sum(1 for r in records if r.get("outcome") == "correct")
    incorrect = sum(1 for r in records if r.get("outcome") == "incorrect")
    uncertain = sum(1 for r in records if r.get("outcome") == "uncertain")
    api_errors = sum(1 for r in records if r.get("outcome") == "api_error")
    preflight_errors = sum(1 for r in records if r.get("outcome") == "preflight_error")
    successful = correct + incorrect + uncertain
    answered = correct + incorrect

    def pct(num: int, den: int) -> float | None:
        return (num / den * 100.0) if den else None

    return {
        "attempts": total,
        "successful": successful,
        "correct": correct,
        "incorrect": incorrect,
        "uncertain": uncertain,
        "api_failures": api_errors,
        "preflight_errors": preflight_errors,
        "system_errors": api_errors + preflight_errors,
        "strict_accuracy": pct(correct, successful),
        "answered_accuracy": pct(correct, answered),
        "coverage": pct(answered, successful),
        "api_failure_rate": pct(api_errors, total),
    }


def run_pair_evaluation(
    tasks: list[dict[str, Any]],
    image_paths: dict[str, Path | str],
    *,
    ask_pair_fn: Callable[[Path, Path, str], Any],
    model_name: str = "unknown",
    log_fn: Callable[[dict[str, Any]], Any] | None = None,
    inter_call_delay: float = 0.2,
    connection: sqlite3.Connection | None = None,
    eligibility_check_fn: Callable[[dict[str, Any]], tuple[bool, str | None]] | None = None,
    strict_preflight: bool = True,
) -> dict[str, Any]:
    """Run approved, validated tasks; one multimodal model call per pair."""
    run_id = uuid.uuid4().hex
    records: list[dict[str, Any]] = []
    seen_task_versions: set[tuple[str, int]] = set()

    for task in tasks:
        if (
            task.get("approval_status") != "approved"
            or task.get("validation_status") != "passed"
        ):
            raise ValueError(
                "Only approved and validated pair questions can be evaluated"
            )

        qid = str(task.get("pair_question_id") or "")
        qver = int(task.get("question_version") or 1)
        dedup_key = (qid, qver)
        if dedup_key in seen_task_versions:
            raise ValueError(
                f"Duplicate pair evaluation attempt in run for '{qid}' v{qver}"
            )
        seen_task_versions.add(dedup_key)

        inside_id = task["inside_image_id"]
        outside_id = task["outside_image_id"]
        inside_raw = image_paths.get(inside_id)
        outside_raw = image_paths.get(outside_id)
        inside_path = Path(inside_raw) if inside_raw is not None else Path("")
        outside_path = Path(outside_raw) if outside_raw is not None else Path("")

        preflight_reason: str | None = None
        if connection is not None:
            eligible, reason = check_pair_eligibility(connection, task, image_paths)
            if not eligible:
                preflight_reason = reason or f"Pair '{task['pair_id']}' failed eligibility check"
        if preflight_reason is None and eligibility_check_fn is not None:
            eligible, reason = eligibility_check_fn(task)
            if not eligible:
                preflight_reason = reason or f"Pair '{task['pair_id']}' failed eligibility check"
        if preflight_reason is None and (
            inside_raw is None
            or outside_raw is None
            or not inside_path.is_file()
            or not outside_path.is_file()
        ):
            preflight_reason = f"Missing image for pair {task['pair_id']}"

        if preflight_reason is not None:
            if strict_preflight:
                if "Missing image" in preflight_reason or "image file" in preflight_reason:
                    raise FileNotFoundError(preflight_reason)
                raise ValueError(preflight_reason)
            record = {
                "result_id": uuid.uuid4().hex,
                "run_id": run_id,
                "pair_question_id": qid,
                "question_version": qver,
                "pair_id": task["pair_id"],
                "inside_image_id": inside_id,
                "outside_image_id": outside_id,
                "question_text": task["question_text"],
                "expected_transition": task["expected_transition"],
                "inside_reference_answer": task.get("inside_reference_answer"),
                "outside_reference_answer": task.get("outside_reference_answer"),
                "model_answer": None,
                "normalized_transition": None,
                "is_correct": None,
                "outcome": "preflight_error",
                "status": "preflight_error",
                "model_name": model_name,
                "latency_ms": 0.0,
                "retry_count": 0,
                "attempts": 0,
                "http_status": None,
                "error_type": "preflight_error",
                "error_message": _redact_error(preflight_reason),
                "created_at": _now(),
            }
            records.append(record)
            if log_fn:
                log_fn(record)
            continue

        started = time.perf_counter()

        try:
            response = ask_pair_fn(
                inside_path, outside_path, task["question_text"]
            )
            measured_latency = (time.perf_counter() - started) * 1000

            if isinstance(response, dict):
                actual_model = response.get("model_name") or model_name
                latency = (
                    float(response["latency_ms"])
                    if response.get("latency_ms") is not None
                    else measured_latency
                )
                retry_count = int(response.get("retry_count") or 0)
                attempts = int(response.get("attempts") or (retry_count + 1))
                http_status = response.get("http_status")

                if not response.get("ok", True):
                    err_type = str(response.get("error_type") or "api_error")
                    err_msg = _redact_error(
                        response.get("error_message") or "Pair model call failed"
                    )
                    is_preflight = err_type in PREFLIGHT_ERROR_TYPES
                    status = "preflight_error" if is_preflight else "api_error"
                    record = {
                        "result_id": uuid.uuid4().hex,
                        "run_id": run_id,
                        "pair_question_id": qid,
                        "question_version": qver,
                        "pair_id": task["pair_id"],
                        "inside_image_id": inside_id,
                        "outside_image_id": outside_id,
                        "question_text": task["question_text"],
                        "expected_transition": task["expected_transition"],
                        "inside_reference_answer": task.get("inside_reference_answer"),
                        "outside_reference_answer": task.get("outside_reference_answer"),
                        "model_answer": None,
                        "normalized_transition": None,
                        "is_correct": None,
                        "outcome": status,
                        "status": status,
                        "model_name": actual_model,
                        "latency_ms": latency,
                        "retry_count": retry_count,
                        "attempts": attempts,
                        "http_status": http_status,
                        "error_type": err_type,
                        "error_message": err_msg,
                        "created_at": _now(),
                    }
                    records.append(record)
                    if log_fn:
                        log_fn(record)
                    if inter_call_delay:
                        time.sleep(inter_call_delay)
                    continue

                answer = str(response.get("text") or "")
            else:
                answer = str(response)
                actual_model = model_name
                latency = measured_latency
                retry_count = 0
                attempts = 1
                http_status = None

            normalized = normalize_transition(answer)
            if normalized == task["expected_transition"]:
                outcome = "correct"
                is_correct: bool | None = True
            elif normalized is not None:
                outcome = "incorrect"
                is_correct = False
            else:
                outcome = "uncertain"
                is_correct = None

            record = {
                "result_id": uuid.uuid4().hex,
                "run_id": run_id,
                "pair_question_id": qid,
                "question_version": qver,
                "pair_id": task["pair_id"],
                "inside_image_id": inside_id,
                "outside_image_id": outside_id,
                "question_text": task["question_text"],
                "expected_transition": task["expected_transition"],
                "inside_reference_answer": task.get("inside_reference_answer"),
                "outside_reference_answer": task.get("outside_reference_answer"),
                "model_answer": answer,
                "normalized_transition": normalized,
                "is_correct": is_correct,
                "outcome": outcome,
                "status": "success",
                "model_name": actual_model,
                "latency_ms": latency,
                "retry_count": retry_count,
                "attempts": attempts,
                "http_status": http_status,
                "error_type": None,
                "error_message": None,
                "created_at": _now(),
            }

        except (FileNotFoundError, ValueError) as exc:
            record = {
                "result_id": uuid.uuid4().hex,
                "run_id": run_id,
                "pair_question_id": qid,
                "question_version": qver,
                "pair_id": task["pair_id"],
                "inside_image_id": inside_id,
                "outside_image_id": outside_id,
                "question_text": task["question_text"],
                "expected_transition": task["expected_transition"],
                "inside_reference_answer": task.get("inside_reference_answer"),
                "outside_reference_answer": task.get("outside_reference_answer"),
                "model_answer": None,
                "normalized_transition": None,
                "is_correct": None,
                "outcome": "preflight_error",
                "status": "preflight_error",
                "model_name": model_name,
                "latency_ms": (time.perf_counter() - started) * 1000,
                "retry_count": 0,
                "attempts": 0,
                "http_status": None,
                "error_type": "preflight_error",
                "error_message": _redact_error(exc),
                "created_at": _now(),
            }

        except Exception as exc:
            record = {
                "result_id": uuid.uuid4().hex,
                "run_id": run_id,
                "pair_question_id": qid,
                "question_version": qver,
                "pair_id": task["pair_id"],
                "inside_image_id": inside_id,
                "outside_image_id": outside_id,
                "question_text": task["question_text"],
                "expected_transition": task["expected_transition"],
                "inside_reference_answer": task.get("inside_reference_answer"),
                "outside_reference_answer": task.get("outside_reference_answer"),
                "model_answer": None,
                "normalized_transition": None,
                "is_correct": None,
                "outcome": "api_error",
                "status": "api_error",
                "model_name": model_name,
                "latency_ms": (time.perf_counter() - started) * 1000,
                "retry_count": 0,
                "attempts": 1,
                "http_status": None,
                "error_type": type(exc).__name__,
                "error_message": _redact_error(exc),
                "created_at": _now(),
            }

        records.append(record)

        if log_fn:
            log_fn(record)

        if inter_call_delay:
            time.sleep(inter_call_delay)

    metrics = compute_pair_metrics(records)
    evaluated_count = metrics["correct"] + metrics["incorrect"]

    return {
        "run_id": run_id,
        "suite": "counterfactual_pair",
        "model_name": model_name,
        "records": records,
        "planned": len(tasks),
        "attempted": len(records),
        "successful": metrics["successful"],
        "correct": metrics["correct"],
        "incorrect": metrics["incorrect"],
        "uncertain": metrics["uncertain"],
        "api_errors": metrics["api_failures"],
        "preflight_errors": metrics["preflight_errors"],
        "accuracy": (
            metrics["correct"] / evaluated_count if evaluated_count else None
        ),
        "strict_accuracy": metrics["strict_accuracy"],
        "answered_accuracy": metrics["answered_accuracy"],
        "coverage": metrics["coverage"],
    }

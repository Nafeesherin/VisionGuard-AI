import hashlib
import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATABASE_PATH = PROJECT_ROOT / "data" / "benchmark_registry.db"

IMAGE_APPROVAL_STATUSES = frozenset({
    "approved",
    "rejected",
    "needs_review",
    "regeneration_requested",
})

IMAGE_VALIDATION_STATUSES = frozenset({
    "pending",
    "passed",
    "failed",
})

QUESTION_APPROVAL_STATUSES = frozenset({
    "approved",
    "rejected",
    "needs_review",
})

QUESTION_VALIDATION_STATUSES = frozenset({
    "pending",
    "passed",
    "failed",
})

VALID_EVALUATION_MODES = frozenset({
    "visual",
    "metadata_only",
})


def get_connection():
    """Create a connection to the benchmark database."""
    DATABASE_PATH.parent.mkdir(parents=True, exist_ok=True)

    connection = sqlite3.connect(DATABASE_PATH, timeout=30.0)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")

    return connection


@contextmanager
def _transaction():
    """Open a connection, commit on success, roll back on error, always close."""
    connection = get_connection()
    try:
        with connection:
            yield connection
    finally:
        connection.close()


def _safe_json_loads(raw_text, default=None):
    if raw_text is None:
        return default
    if isinstance(raw_text, (dict, list)):
        return raw_text
    try:
        return json.loads(raw_text)
    except (TypeError, ValueError):
        return default


def make_question_id(task):
    """Deterministic stable ID derived from what the question is about."""
    image_id = task["image_id"]
    category = task.get("category")

    if category == "object_counting":
        return f"{image_id}:count:{task.get('object_type')}"

    if category == "spatial_reasoning":
        return (
            f"{image_id}:spatial:{task.get('object_id')}:"
            f"{task.get('zone_id')}:{task.get('question_style')}"
        )

    digest = hashlib.sha1(
        str(task.get("question")).encode("utf-8")
    ).hexdigest()[:10]

    return f"{image_id}:{category}:{digest}"


def compute_question_fingerprint(
    question_text,
    reference_answer,
    category=None,
    question_style=None,
    evaluation_mode=None,
    object_id=None,
    zone_id=None,
    object_type=None,
):
    """Stable content digest used for duplicate detection and version bumps."""
    payload = json.dumps(
        {
            "question": question_text,
            "answer": reference_answer,
            "category": category,
            "question_style": question_style,
            "evaluation_mode": evaluation_mode,
            "object_id": object_id,
            "zone_id": zone_id,
            "object_type": object_type,
        },
        sort_keys=True,
        default=str,
    )

    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:16]


def _normalize_question_payload(
    question_id,
    image_id,
    question_text,
    question_data,
    *,
    reference_answer=None,
    category=None,
    question_style=None,
    evaluation_mode=None,
):
    """Normalize question fields and build canonical JSON storage payload."""
    if isinstance(question_data, str):
        parsed = _safe_json_loads(question_data, default={})
        if not isinstance(parsed, dict):
            parsed = {"raw": question_data}
    elif isinstance(question_data, dict):
        parsed = dict(question_data)
    else:
        raise ValueError("question_data must be a dict or JSON string")

    resolved_text = (
        str(question_text)
        if question_text is not None
        else str(parsed.get("question") or "")
    )
    resolved_answer = (
        reference_answer
        if reference_answer is not None
        else parsed.get("answer")
    )
    resolved_category = (
        category if category is not None else parsed.get("category")
    )
    resolved_style = (
        question_style
        if question_style is not None
        else parsed.get("question_style")
    )
    resolved_mode = (
        evaluation_mode
        if evaluation_mode is not None
        else parsed.get("evaluation_mode")
    )

    if resolved_mode is None:
        resolved_mode = (
            "metadata_only" if resolved_style == "id_based" else "visual"
        )

    if resolved_mode not in VALID_EVALUATION_MODES:
        raise ValueError(f"Invalid evaluation_mode: {resolved_mode}")

    parsed["question_id"] = question_id
    parsed["image_id"] = image_id
    parsed["question"] = resolved_text

    if resolved_answer is not None or "answer" in parsed:
        parsed["answer"] = resolved_answer
    if resolved_category is not None:
        parsed["category"] = resolved_category
    if resolved_style is not None:
        parsed["question_style"] = resolved_style

    parsed["evaluation_mode"] = resolved_mode

    fingerprint = compute_question_fingerprint(
        resolved_text,
        resolved_answer,
        category=resolved_category,
        question_style=resolved_style,
        evaluation_mode=resolved_mode,
        object_id=parsed.get("object_id"),
        zone_id=parsed.get("zone_id"),
        object_type=parsed.get("object_type"),
    )

    ref_text = (
        None if resolved_answer is None else str(resolved_answer)
    )

    return {
        "question_text": resolved_text,
        "reference_answer_text": ref_text,
        "reference_answer_value": resolved_answer,
        "category": resolved_category,
        "question_style": resolved_style,
        "evaluation_mode": resolved_mode,
        "question_data_json": json.dumps(
            parsed, sort_keys=True, default=str
        ),
        "question_fingerprint": fingerprint,
    }


def _row_to_question_dict(row):
    """Convert a SQLite row from `questions` or `question_versions` to dict."""
    record = dict(row)

    parsed = _safe_json_loads(
        record.get("question_data"),
        default={},
    )
    if not isinstance(parsed, dict):
        parsed = {}

    errors = _safe_json_loads(
        record.get("validation_errors"),
        default=[],
    )
    if not isinstance(errors, list):
        errors = [str(errors)] if errors else []

    typed_answer = (
        parsed["answer"]
        if "answer" in parsed
        else record.get("reference_answer")
    )

    record["parsed_data"] = parsed
    record["answer"] = typed_answer
    record["reference_answer"] = typed_answer
    record["reference_answer_text"] = (
        None if typed_answer is None else str(typed_answer)
    )
    record["validation_errors"] = [str(e) for e in errors]
    record["question_version"] = int(
        record.get("question_version") or 1
    )

    if not record.get("category"):
        record["category"] = parsed.get("category")
    if not record.get("question_style"):
        record["question_style"] = parsed.get("question_style")
    if not record.get("evaluation_mode"):
        record["evaluation_mode"] = (
            parsed.get("evaluation_mode") or "visual"
        )

    return record


def _migrate_images_schema(connection):
    """Safely migrate `images` table to Stage 3 without losing existing rows."""
    columns = {
        row["name"]
        for row in connection.execute(
            "PRAGMA table_info(images)"
        ).fetchall()
    }

    required_columns = [
        ("pair_id", "TEXT"),
        ("variant", "TEXT"),
        ("validation_errors", "TEXT DEFAULT '[]'"),
    ]

    for column_name, column_def in required_columns:
        if column_name not in columns:
            connection.execute(
                f"ALTER TABLE images ADD COLUMN {column_name} {column_def}"
            )

    connection.execute("""
        CREATE INDEX IF NOT EXISTS idx_images_pair_id
        ON images(pair_id)
    """)

    # Backfill pair_id/variant from metadata_path when available and unset.
    rows = connection.execute(
        "SELECT image_id, metadata_path, pair_id, variant FROM images"
    ).fetchall()
    for row in rows:
        if row["pair_id"] is not None or not row["metadata_path"]:
            continue
        meta_path = Path(str(row["metadata_path"]))
        if not meta_path.is_file():
            continue
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(meta, dict) and (meta.get("pair_id") or meta.get("variant")):
            connection.execute(
                """
                UPDATE images
                SET pair_id = COALESCE(pair_id, ?),
                    variant = COALESCE(variant, ?)
                WHERE image_id = ?
                """,
                (meta.get("pair_id"), meta.get("variant"), row["image_id"]),
            )


def _migrate_questions_schema(connection):
    """Safely migrate an existing Stage 1 database to Stage 2 without data loss."""
    columns = {
        row["name"]
        for row in connection.execute(
            "PRAGMA table_info(questions)"
        ).fetchall()
    }

    required_columns = [
        ("reference_answer", "TEXT"),
        ("category", "TEXT"),
        ("question_style", "TEXT"),
        ("question_version", "INTEGER DEFAULT 1"),
        ("evaluation_mode", "TEXT DEFAULT 'visual'"),
        ("question_fingerprint", "TEXT"),
        ("validation_errors", "TEXT DEFAULT '[]'"),
        ("created_at", "TEXT"),
    ]

    for column_name, column_def in required_columns:
        if column_name not in columns:
            connection.execute(
                f"ALTER TABLE questions ADD COLUMN {column_name} {column_def}"
            )

    connection.execute("""
        CREATE TABLE IF NOT EXISTS question_versions (
            question_id TEXT NOT NULL,
            question_version INTEGER NOT NULL,
            image_id TEXT NOT NULL,
            question_text TEXT NOT NULL,
            reference_answer TEXT,
            category TEXT,
            question_style TEXT,
            evaluation_mode TEXT NOT NULL DEFAULT 'visual',
            question_data TEXT NOT NULL,
            question_fingerprint TEXT NOT NULL,
            validation_status TEXT NOT NULL DEFAULT 'pending',
            validation_errors TEXT DEFAULT '[]',
            approval_status TEXT NOT NULL DEFAULT 'needs_review',
            review_notes TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            PRIMARY KEY (question_id, question_version),
            FOREIGN KEY (question_id) REFERENCES questions(question_id),
            FOREIGN KEY (image_id) REFERENCES images(image_id)
        )
    """)

    connection.execute("""
        CREATE INDEX IF NOT EXISTS idx_questions_image_id
        ON questions(image_id)
    """)

    connection.execute("""
        CREATE INDEX IF NOT EXISTS idx_questions_filters
        ON questions(approval_status, validation_status, evaluation_mode)
    """)

    connection.execute("""
        CREATE INDEX IF NOT EXISTS idx_question_versions_qid
        ON question_versions(question_id, question_version)
    """)

    # Backfill any pre-existing Stage 1 question rows non-destructively.
    existing_rows = connection.execute(
        "SELECT * FROM questions"
    ).fetchall()

    for row in existing_rows:
        row_dict = dict(row)
        parsed = _safe_json_loads(
            row_dict.get("question_data"),
            default={},
        )
        if not isinstance(parsed, dict):
            parsed = {}

        ref_val = parsed.get("answer")
        ref_text = row_dict.get("reference_answer")
        if ref_text is None and ref_val is not None:
            ref_text = str(ref_val)

        category = row_dict.get("category") or parsed.get("category")
        style = row_dict.get("question_style") or parsed.get("question_style")
        mode = (
            row_dict.get("evaluation_mode")
            or parsed.get("evaluation_mode")
            or ("metadata_only" if style == "id_based" else "visual")
        )

        fingerprint = row_dict.get("question_fingerprint") or (
            compute_question_fingerprint(
                row_dict["question_text"],
                ref_val if ref_val is not None else ref_text,
                category=category,
                question_style=style,
                evaluation_mode=mode,
                object_id=parsed.get("object_id"),
                zone_id=parsed.get("zone_id"),
                object_type=parsed.get("object_type"),
            )
        )

        created_at = (
            row_dict.get("created_at") or row_dict["updated_at"]
        )
        val_errors = row_dict.get("validation_errors") or "[]"
        version = int(row_dict.get("question_version") or 1)

        needs_update = (
            row_dict.get("question_fingerprint") is None
            or row_dict.get("created_at") is None
            or row_dict.get("evaluation_mode") is None
            or (
                row_dict.get("reference_answer") is None
                and ref_text is not None
            )
            or (
                row_dict.get("category") is None
                and category is not None
            )
            or (
                row_dict.get("question_style") is None
                and style is not None
            )
        )

        if needs_update:
            connection.execute("""
                UPDATE questions
                SET reference_answer = COALESCE(reference_answer, ?),
                    category = COALESCE(category, ?),
                    question_style = COALESCE(question_style, ?),
                    evaluation_mode = COALESCE(evaluation_mode, ?),
                    question_fingerprint = COALESCE(question_fingerprint, ?),
                    validation_errors = COALESCE(validation_errors, ?),
                    created_at = COALESCE(created_at, ?)
                WHERE question_id = ?
            """, (
                ref_text,
                category,
                style,
                mode,
                fingerprint,
                val_errors,
                created_at,
                row_dict["question_id"],
            ))

        connection.execute("""
            INSERT OR IGNORE INTO question_versions (
                question_id,
                question_version,
                image_id,
                question_text,
                reference_answer,
                category,
                question_style,
                evaluation_mode,
                question_data,
                question_fingerprint,
                validation_status,
                validation_errors,
                approval_status,
                review_notes,
                created_at,
                updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            row_dict["question_id"],
            version,
            row_dict["image_id"],
            row_dict["question_text"],
            ref_text,
            category,
            style,
            mode,
            row_dict["question_data"],
            fingerprint,
            row_dict.get("validation_status") or "pending",
            val_errors,
            row_dict.get("approval_status") or "needs_review",
            row_dict.get("review_notes"),
            created_at,
            row_dict["updated_at"],
        ))


def migrate_database():
    """Run non-destructive schema migrations on the existing SQLite database."""
    with _transaction() as connection:
        _migrate_images_schema(connection)
        _migrate_questions_schema(connection)


def initialize_database():
    """Create the database tables if they do not already exist and run migrations."""
    with _transaction() as connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS images (
                image_id TEXT PRIMARY KEY,
                image_path TEXT NOT NULL,
                metadata_path TEXT,
                image_version INTEGER DEFAULT 1,
                validation_status TEXT DEFAULT 'pending',
                approval_status TEXT DEFAULT 'needs_review',
                review_notes TEXT,
                updated_at TEXT NOT NULL
            )
        """)

        connection.execute("""
            CREATE TABLE IF NOT EXISTS questions (
                question_id TEXT PRIMARY KEY,
                image_id TEXT NOT NULL,
                question_text TEXT NOT NULL,
                question_data TEXT NOT NULL,
                question_version INTEGER DEFAULT 1,
                validation_status TEXT DEFAULT 'pending',
                approval_status TEXT DEFAULT 'needs_review',
                review_notes TEXT,
                updated_at TEXT NOT NULL,
                FOREIGN KEY (image_id) REFERENCES images(image_id)
            )
        """)

        connection.execute("""
            CREATE TABLE IF NOT EXISTS evaluation_runs (
                run_id TEXT PRIMARY KEY,
                model_name TEXT,
                started_at TEXT NOT NULL,
                completed_at TEXT,
                status TEXT DEFAULT 'running'
            )
        """)

        _migrate_images_schema(connection)
        _migrate_questions_schema(connection)


def register_image(
    image_id,
    image_path,
    metadata_path=None,
    validation_status="pending",
    pair_id=None,
    variant=None,
    validation_errors=None,
):
    """Register a generated image for human review.

    Registering an image that already exists resets its approval to
    'needs_review'. Callers that only want to add missing images must
    check get_images() first.
    """
    if validation_status not in IMAGE_VALIDATION_STATUSES:
        raise ValueError(f"Invalid image validation status: {validation_status}")

    errors_json = json.dumps([str(e) for e in (validation_errors or [])])
    now = datetime.now(timezone.utc).isoformat()

    with _transaction() as connection:
        connection.execute("""
            INSERT INTO images (
                image_id,
                image_path,
                metadata_path,
                pair_id,
                variant,
                validation_status,
                validation_errors,
                approval_status,
                updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, 'needs_review', ?)

            ON CONFLICT(image_id) DO UPDATE SET
                image_path = excluded.image_path,
                metadata_path = excluded.metadata_path,
                pair_id = COALESCE(excluded.pair_id, images.pair_id),
                variant = COALESCE(excluded.variant, images.variant),
                validation_status = excluded.validation_status,
                validation_errors = excluded.validation_errors,
                approval_status = 'needs_review',
                updated_at = excluded.updated_at
        """, (
            image_id,
            str(image_path),
            str(metadata_path) if metadata_path else None,
            pair_id,
            variant,
            validation_status,
            errors_json,
            now,
        ))


def update_image_validation(image_id, validation_status, validation_errors=None):
    """Update automatic validation status for one registered image.

    If an image no longer passes validation, any prior approval is cleared
    back to 'needs_review' so unvalidated/failed images cannot be evaluated.
    """
    if validation_status not in IMAGE_VALIDATION_STATUSES:
        raise ValueError(f"Invalid image validation status: {validation_status}")

    errors_json = json.dumps([str(e) for e in (validation_errors or [])])
    now = datetime.now(timezone.utc).isoformat()

    with _transaction() as connection:
        row = connection.execute(
            "SELECT approval_status FROM images WHERE image_id = ?",
            (image_id,),
        ).fetchone()
        if row is None:
            raise ValueError(f"Image not found: {image_id}")

        next_approval = row["approval_status"]
        if validation_status != "passed" and next_approval == "approved":
            next_approval = "needs_review"

        connection.execute(
            """
            UPDATE images
            SET validation_status = ?,
                validation_errors = ?,
                approval_status = ?,
                updated_at = ?
            WHERE image_id = ?
            """,
            (validation_status, errors_json, next_approval, now, image_id),
        )


def update_images_validation(updates):
    """Batch-update validation statuses in one transaction.

    `updates` may be a mapping {image_id: status_or_dict} or iterable of dicts
    with keys `image_id`, `validation_status`, and optional `validation_errors`.
    """
    normalized = []
    if isinstance(updates, dict):
        for image_id, value in updates.items():
            if isinstance(value, dict):
                normalized.append({
                    "image_id": image_id,
                    "validation_status": value.get("validation_status", "pending"),
                    "validation_errors": value.get("validation_errors") or [],
                })
            else:
                normalized.append({
                    "image_id": image_id,
                    "validation_status": value,
                    "validation_errors": [],
                })
    else:
        for item in updates:
            normalized.append({
                "image_id": item["image_id"],
                "validation_status": item["validation_status"],
                "validation_errors": item.get("validation_errors") or [],
            })

    if not normalized:
        return 0

    now = datetime.now(timezone.utc).isoformat()
    updated = 0
    with _transaction() as connection:
        for item in normalized:
            status = item["validation_status"]
            if status not in IMAGE_VALIDATION_STATUSES:
                raise ValueError(f"Invalid image validation status: {status}")
            row = connection.execute(
                "SELECT approval_status FROM images WHERE image_id = ?",
                (item["image_id"],),
            ).fetchone()
            if row is None:
                continue
            next_approval = row["approval_status"]
            if status != "passed" and next_approval == "approved":
                next_approval = "needs_review"
            errors_json = json.dumps([str(e) for e in item["validation_errors"]])
            connection.execute(
                """
                UPDATE images
                SET validation_status = ?,
                    validation_errors = ?,
                    approval_status = ?,
                    updated_at = ?
                WHERE image_id = ?
                """,
                (status, errors_json, next_approval, now, item["image_id"]),
            )
            updated += 1
    return updated


def update_image_approval(image_id, status, review_notes=None):
    """Approve or reject a generated image.

    Approving requires automatic validation to have passed (`validation_status == 'passed'`).
    Images registered with a `pair_id` must be approved together via
    `update_images_approval` or `approve_image_pair`.
    """
    if status not in IMAGE_APPROVAL_STATUSES:
        raise ValueError(f"Invalid image approval status: {status}")

    now = datetime.now(timezone.utc).isoformat()

    with _transaction() as connection:
        row = connection.execute(
            "SELECT * FROM images WHERE image_id = ?",
            (image_id,),
        ).fetchone()
        if row is None:
            raise ValueError(f"Image not found: {image_id}")

        if status == "approved":
            if row["validation_status"] != "passed":
                raise ValueError(
                    f"Cannot approve image '{image_id}' because automatic validation "
                    f"has not passed (validation_status: {row['validation_status']})"
                )
            if row["pair_id"]:
                raise ValueError(
                    f"Image '{image_id}' belongs to counterfactual pair '{row['pair_id']}' "
                    "and must be approved together with its partner."
                )

        notes = row["review_notes"] if review_notes is None else review_notes
        connection.execute("""
            UPDATE images
            SET approval_status = ?,
                review_notes = ?,
                updated_at = ?
            WHERE image_id = ?
        """, (status, notes, now, image_id))


def update_images_approval(image_ids, status, review_notes=None):
    """Set the same approval status on several images in one transaction.

    When `status == 'approved'`:
    - Every image must have passed automatic validation (`validation_status == 'passed'`).
    - For any paired image (`pair_id` set), the complete pair (both inside and
      outside variants) must exist and be included in `image_ids`.
    """
    if status not in IMAGE_APPROVAL_STATUSES:
        raise ValueError(f"Invalid image approval status: {status}")

    unique_ids = list(dict.fromkeys(image_ids))
    if not unique_ids:
        raise ValueError("No image IDs were provided.")

    now = datetime.now(timezone.utc).isoformat()
    placeholders = ",".join("?" for _ in unique_ids)

    with _transaction() as connection:
        rows = connection.execute(
            f"SELECT * FROM images WHERE image_id IN ({placeholders})",
            unique_ids,
        ).fetchall()

        by_id = {row["image_id"]: dict(row) for row in rows}
        missing = [
            image_id for image_id in unique_ids
            if image_id not in by_id
        ]
        if missing:
            raise ValueError(f"Image not found: {', '.join(missing)}")

        if status == "approved":
            unvalidated = [
                f"{iid} ({by_id[iid]['validation_status']})"
                for iid in unique_ids
                if by_id[iid]["validation_status"] != "passed"
            ]
            if unvalidated:
                raise ValueError(
                    "Cannot approve images because automatic validation has not passed for: "
                    + ", ".join(unvalidated)
                )

            pair_ids = {
                by_id[iid]["pair_id"]
                for iid in unique_ids
                if by_id[iid].get("pair_id")
            }
            for pair_id in sorted(pair_ids):
                pair_rows = connection.execute(
                    "SELECT image_id, variant, validation_status FROM images WHERE pair_id = ?",
                    (pair_id,),
                ).fetchall()
                variants = {r["variant"] for r in pair_rows}
                if "inside" not in variants or "outside" not in variants:
                    raise ValueError(
                        f"Cannot approve incomplete counterfactual pair '{pair_id}': "
                        "both inside and outside variants must be registered."
                    )
                missing_from_batch = [
                    r["image_id"] for r in pair_rows if r["image_id"] not in by_id
                ]
                if missing_from_batch:
                    raise ValueError(
                        f"All images in pair '{pair_id}' must be approved together "
                        f"(missing: {', '.join(missing_from_batch)})."
                    )
                failed_partner = [
                    f"{r['image_id']} ({r['validation_status']})"
                    for r in pair_rows
                    if r["validation_status"] != "passed"
                ]
                if failed_partner:
                    raise ValueError(
                        f"Cannot approve pair '{pair_id}' because validation failed for: "
                        + ", ".join(failed_partner)
                    )

        for iid in unique_ids:
            notes = by_id[iid]["review_notes"] if review_notes is None else review_notes
            connection.execute(
                """
                UPDATE images
                SET approval_status = ?,
                    review_notes = ?,
                    updated_at = ?
                WHERE image_id = ?
                """,
                (status, notes, now, iid),
            )


def approve_image_pair(
    pair_id,
    inside_image_id,
    outside_image_id,
    *,
    status="approved",
    review_notes=None,
):
    """Atomically validate and update approval for a matched inside/outside pair."""
    if not pair_id:
        raise ValueError("pair_id is required")
    if not inside_image_id or not outside_image_id:
        raise ValueError("Both inside_image_id and outside_image_id are required")
    if inside_image_id == outside_image_id:
        raise ValueError("inside_image_id and outside_image_id must be distinct")
    if status not in IMAGE_APPROVAL_STATUSES:
        raise ValueError(f"Invalid image approval status: {status}")

    now = datetime.now(timezone.utc).isoformat()
    with _transaction() as connection:
        inside_row = connection.execute(
            "SELECT * FROM images WHERE image_id = ?",
            (inside_image_id,),
        ).fetchone()
        outside_row = connection.execute(
            "SELECT * FROM images WHERE image_id = ?",
            (outside_image_id,),
        ).fetchone()

        if inside_row is None or outside_row is None:
            missing = []
            if inside_row is None:
                missing.append(inside_image_id)
            if outside_row is None:
                missing.append(outside_image_id)
            raise ValueError(f"Incomplete pair '{pair_id}': missing image(s) {', '.join(missing)}")

        for expected_variant, row in (("inside", inside_row), ("outside", outside_row)):
            if row["pair_id"] and row["pair_id"] != pair_id:
                raise ValueError(
                    f"Image '{row['image_id']}' belongs to pair '{row['pair_id']}', not '{pair_id}'"
                )
            if row["variant"] and row["variant"] != expected_variant:
                raise ValueError(
                    f"Image '{row['image_id']}' has variant '{row['variant']}', expected '{expected_variant}'"
                )

        if status == "approved":
            for label, row in (("inside", inside_row), ("outside", outside_row)):
                if row["validation_status"] != "passed":
                    raise ValueError(
                        f"Cannot approve pair '{pair_id}': {label} image '{row['image_id']}' "
                        f"has validation_status '{row['validation_status']}'"
                    )
                if not Path(str(row["image_path"])).is_file():
                    raise FileNotFoundError(
                        f"Cannot approve pair '{pair_id}': {label} image file not found at {row['image_path']}"
                    )

        for row in (inside_row, outside_row):
            notes = row["review_notes"] if review_notes is None else review_notes
            connection.execute(
                """
                UPDATE images
                SET approval_status = ?,
                    review_notes = ?,
                    pair_id = COALESCE(pair_id, ?),
                    updated_at = ?
                WHERE image_id = ?
                """,
                (status, notes, pair_id, now, row["image_id"]),
            )


def get_image(image_id):
    """Retrieve one registered image record by ID, or None."""
    with _transaction() as connection:
        row = connection.execute(
            "SELECT * FROM images WHERE image_id = ?",
            (image_id,),
        ).fetchone()
    if row is None:
        return None
    record = dict(row)
    errors = _safe_json_loads(record.get("validation_errors"), default=[])
    record["validation_errors"] = errors if isinstance(errors, list) else []
    return record


def get_images(approval_status=None):
    """Retrieve registered images, optionally filtered by approval."""
    with _transaction() as connection:
        if approval_status:
            rows = connection.execute("""
                SELECT * FROM images
                WHERE approval_status = ?
                ORDER BY updated_at DESC
            """, (approval_status,)).fetchall()
        else:
            rows = connection.execute("""
                SELECT * FROM images
                ORDER BY updated_at DESC
            """).fetchall()

    records = []
    for row in rows:
        record = dict(row)
        errors = _safe_json_loads(record.get("validation_errors"), default=[])
        record["validation_errors"] = errors if isinstance(errors, list) else []
        records.append(record)
    return records


def _ensure_image_registered_in_tx(
    connection,
    image_id,
    *,
    require_approved=True,
):
    row = connection.execute(
        """
        SELECT image_id, approval_status, validation_status
        FROM images
        WHERE image_id = ?
        """,
        (image_id,),
    ).fetchone()

    if row is None:
        raise ValueError(f"Image not found in database: {image_id}")

    if require_approved and row["approval_status"] != "approved":
        raise ValueError(
            f"Image '{image_id}' must be approved before registering questions "
            f"(status: {row['approval_status']})"
        )

    return dict(row)


def _upsert_question_in_tx(
    connection,
    question_id,
    image_id,
    question_text,
    question_data,
    *,
    reference_answer=None,
    category=None,
    question_style=None,
    evaluation_mode=None,
    validation_status="pending",
    validation_errors=None,
    require_approved_image=True,
):
    if validation_status not in QUESTION_VALIDATION_STATUSES:
        raise ValueError(
            f"Invalid question validation status: {validation_status}"
        )

    _ensure_image_registered_in_tx(
        connection,
        image_id,
        require_approved=require_approved_image,
    )

    errors_list = [str(e) for e in (validation_errors or [])]
    errors_json = json.dumps(errors_list)

    normalized = _normalize_question_payload(
        question_id,
        image_id,
        question_text,
        question_data,
        reference_answer=reference_answer,
        category=category,
        question_style=question_style,
        evaluation_mode=evaluation_mode,
    )

    now = datetime.now(timezone.utc).isoformat()

    existing = connection.execute(
        "SELECT * FROM questions WHERE question_id = ?",
        (question_id,),
    ).fetchone()

    if existing is None:
        connection.execute("""
            INSERT INTO questions (
                question_id,
                image_id,
                question_text,
                reference_answer,
                category,
                question_style,
                evaluation_mode,
                question_data,
                question_fingerprint,
                question_version,
                validation_status,
                validation_errors,
                approval_status,
                review_notes,
                created_at,
                updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?, 'needs_review', NULL, ?, ?)
        """, (
            question_id,
            image_id,
            normalized["question_text"],
            normalized["reference_answer_text"],
            normalized["category"],
            normalized["question_style"],
            normalized["evaluation_mode"],
            normalized["question_data_json"],
            normalized["question_fingerprint"],
            validation_status,
            errors_json,
            now,
            now,
        ))

        connection.execute("""
            INSERT INTO question_versions (
                question_id,
                question_version,
                image_id,
                question_text,
                reference_answer,
                category,
                question_style,
                evaluation_mode,
                question_data,
                question_fingerprint,
                validation_status,
                validation_errors,
                approval_status,
                review_notes,
                created_at,
                updated_at
            )
            VALUES (?, 1, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'needs_review', NULL, ?, ?)
        """, (
            question_id,
            image_id,
            normalized["question_text"],
            normalized["reference_answer_text"],
            normalized["category"],
            normalized["question_style"],
            normalized["evaluation_mode"],
            normalized["question_data_json"],
            normalized["question_fingerprint"],
            validation_status,
            errors_json,
            now,
            now,
        ))

        row = connection.execute(
            "SELECT * FROM questions WHERE question_id = ?",
            (question_id,),
        ).fetchone()

        return {
            "action": "created",
            "question": _row_to_question_dict(row),
        }

    existing_dict = dict(existing)
    existing_version = int(existing_dict.get("question_version") or 1)

    existing_errors = _safe_json_loads(
        existing_dict.get("validation_errors"),
        default=[],
    )

    same_content = (
        existing_dict.get("image_id") == image_id
        and existing_dict.get("question_fingerprint")
        == normalized["question_fingerprint"]
    )

    same_validation = (
        existing_dict.get("validation_status") == validation_status
        and existing_errors == errors_list
    )

    # Identical content and validation: preserve the existing approval.
    if same_content and same_validation:
        return {
            "action": "unchanged",
            "question": _row_to_question_dict(existing),
        }

    # Archive the existing version before updating it.
    connection.execute("""
        INSERT OR IGNORE INTO question_versions (
            question_id,
            question_version,
            image_id,
            question_text,
            reference_answer,
            category,
            question_style,
            evaluation_mode,
            question_data,
            question_fingerprint,
            validation_status,
            validation_errors,
            approval_status,
            review_notes,
            created_at,
            updated_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        existing_dict["question_id"],
        existing_version,
        existing_dict["image_id"],
        existing_dict["question_text"],
        existing_dict.get("reference_answer"),
        existing_dict.get("category"),
        existing_dict.get("question_style"),
        existing_dict.get("evaluation_mode") or "visual",
        existing_dict["question_data"],
        existing_dict.get("question_fingerprint") or "",
        existing_dict.get("validation_status") or "pending",
        existing_dict.get("validation_errors") or "[]",
        existing_dict.get("approval_status") or "needs_review",
        existing_dict.get("review_notes"),
        existing_dict.get("created_at") or existing_dict["updated_at"],
        existing_dict["updated_at"],
    ))

    # If only validation changed, update the current version.
    if same_content and not (
        existing_dict.get("approval_status") == "approved"
        and validation_status != "passed"
    ):
        connection.execute("""
            UPDATE questions
            SET validation_status = ?,
                validation_errors = ?,
                updated_at = ?
            WHERE question_id = ?
        """, (
            validation_status,
            errors_json,
            now,
            question_id,
        ))

        connection.execute("""
            UPDATE question_versions
            SET validation_status = ?,
                validation_errors = ?,
                updated_at = ?
            WHERE question_id = ? AND question_version = ?
        """, (
            validation_status,
            errors_json,
            now,
            question_id,
            existing_version,
        ))

        row = connection.execute(
            "SELECT * FROM questions WHERE question_id = ?",
            (question_id,),
        ).fetchone()

        return {
            "action": "revalidated",
            "question": _row_to_question_dict(row),
        }

    # Substantive changes create a new version and require fresh approval.
    new_version = existing_version + 1

    connection.execute("""
        UPDATE questions
        SET image_id = ?,
            question_text = ?,
            reference_answer = ?,
            category = ?,
            question_style = ?,
            evaluation_mode = ?,
            question_data = ?,
            question_fingerprint = ?,
            question_version = ?,
            validation_status = ?,
            validation_errors = ?,
            approval_status = 'needs_review',
            review_notes = NULL,
            updated_at = ?
        WHERE question_id = ?
    """, (
        image_id,
        normalized["question_text"],
        normalized["reference_answer_text"],
        normalized["category"],
        normalized["question_style"],
        normalized["evaluation_mode"],
        normalized["question_data_json"],
        normalized["question_fingerprint"],
        new_version,
        validation_status,
        errors_json,
        now,
        question_id,
    ))

    connection.execute("""
        INSERT INTO question_versions (
            question_id,
            question_version,
            image_id,
            question_text,
            reference_answer,
            category,
            question_style,
            evaluation_mode,
            question_data,
            question_fingerprint,
            validation_status,
            validation_errors,
            approval_status,
            review_notes,
            created_at,
            updated_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'needs_review', NULL, ?, ?)
    """, (
        question_id,
        new_version,
        image_id,
        normalized["question_text"],
        normalized["reference_answer_text"],
        normalized["category"],
        normalized["question_style"],
        normalized["evaluation_mode"],
        normalized["question_data_json"],
        normalized["question_fingerprint"],
        validation_status,
        errors_json,
        now,
        now,
    ))

    row = connection.execute(
        "SELECT * FROM questions WHERE question_id = ?",
        (question_id,),
    ).fetchone()

    return {
        "action": "versioned",
        "previous_version": existing_version,
        "question": _row_to_question_dict(row),
    }


def register_question(
    question_id,
    image_id,
    question_text,
    question_data,
    *,
    reference_answer=None,
    category=None,
    question_style=None,
    evaluation_mode=None,
    validation_status="pending",
    validation_errors=None,
    require_approved_image=True,
):
    """Register or version a question for human review without silent overwrites."""
    with _transaction() as connection:
        outcome = _upsert_question_in_tx(
            connection,
            question_id,
            image_id,
            question_text,
            question_data,
            reference_answer=reference_answer,
            category=category,
            question_style=question_style,
            evaluation_mode=evaluation_mode,
            validation_status=validation_status,
            validation_errors=validation_errors,
            require_approved_image=require_approved_image,
        )

    return outcome["question"]


def save_generated_questions(
    image_id,
    questions,
    scene,
    *,
    validate_fn=None,
    make_id_fn=None,
    is_image_validated=True,
):
    """Validate and persist generated questions for an approved image."""
    if not is_image_validated:
        raise ValueError(
            f"Image '{image_id}' has not passed validation. "
            "Questions can only be saved for approved, validated images."
        )

    if scene.get("image_id") != image_id:
        raise ValueError(
            f"Scene image_id '{scene.get('image_id')}' does not match '{image_id}'."
        )

    if validate_fn is None:
        from task_generator.question_validator import validate_question
        validate_fn = validate_question

    id_fn = make_id_fn or make_question_id

    prepared = []
    seen_ids = set()
    valid_count = 0
    invalid_count = 0

    for task in questions:
        task_copy = dict(task)
        task_copy.setdefault("image_id", image_id)
        question_id = task_copy.get("question_id") or id_fn(task_copy)

        if question_id in seen_ids:
            continue
        seen_ids.add(question_id)

        report = validate_fn(task_copy, scene)
        passed = bool(report.get("passed"))
        errors = list(report.get("errors") or [])

        if passed:
            valid_count += 1
        else:
            invalid_count += 1

        prepared.append({
            "question_id": question_id,
            "task": task_copy,
            "validation_status": "passed" if passed else "failed",
            "validation_errors": errors,
        })

    created = 0
    versioned = 0
    unchanged = 0
    revalidated = 0
    saved_questions = []

    with _transaction() as connection:
        _ensure_image_registered_in_tx(
            connection,
            image_id,
            require_approved=True,
        )

        for item in prepared:
            task = item["task"]

            outcome = _upsert_question_in_tx(
                connection,
                item["question_id"],
                image_id,
                task.get("question"),
                task,
                reference_answer=task.get("answer"),
                category=task.get("category"),
                question_style=task.get("question_style"),
                evaluation_mode=task.get("evaluation_mode"),
                validation_status=item["validation_status"],
                validation_errors=item["validation_errors"],
                require_approved_image=True,
            )

            action = outcome["action"]

            if action == "created":
                created += 1
            elif action == "versioned":
                versioned += 1
            elif action == "unchanged":
                unchanged += 1
            elif action == "revalidated":
                revalidated += 1

            saved_questions.append(outcome["question"])

    return {
        "image_id": image_id,
        "total": len(saved_questions),
        "created": created,
        "versioned": versioned,
        "unchanged": unchanged,
        "revalidated": revalidated,
        "valid_count": valid_count,
        "invalid_count": invalid_count,
        "questions": saved_questions,
    }


def update_question_content(
    question_id,
    *,
    question_text=None,
    reference_answer=None,
    scene=None,
    validate_fn=None,
):
    """Revise question text or answer, creating a new version if changed."""
    with _transaction() as connection:
        existing = connection.execute(
            "SELECT * FROM questions WHERE question_id = ?",
            (question_id,),
        ).fetchone()

        if existing is None:
            raise ValueError(f"Question not found: {question_id}")

        current = _row_to_question_dict(existing)
        updated_data = dict(current["parsed_data"])

        new_text = (
            current["question_text"]
            if question_text is None
            else str(question_text)
        )
        new_answer = (
            current["answer"]
            if reference_answer is None
            else reference_answer
        )

        updated_data["question"] = new_text
        updated_data["answer"] = new_answer
        updated_data["image_id"] = current["image_id"]

        if current.get("category"):
            updated_data["category"] = current["category"]
        if current.get("question_style"):
            updated_data["question_style"] = current["question_style"]
        if current.get("evaluation_mode"):
            updated_data["evaluation_mode"] = current["evaluation_mode"]

        if scene is not None:
            if validate_fn is None:
                from task_generator.question_validator import validate_question
                validate_fn = validate_question

            report = validate_fn(updated_data, scene)
            val_status = "passed" if report.get("passed") else "failed"
            val_errors = list(report.get("errors") or [])
        else:
            val_status = "pending"
            val_errors = []

        outcome = _upsert_question_in_tx(
            connection,
            question_id,
            current["image_id"],
            new_text,
            updated_data,
            reference_answer=new_answer,
            category=current.get("category"),
            question_style=current.get("question_style"),
            evaluation_mode=current.get("evaluation_mode"),
            validation_status=val_status,
            validation_errors=val_errors,
            require_approved_image=False,
        )

    return outcome


def update_question_approval(
    question_id,
    status,
    review_notes=None,
    expected_version=None,
):
    """Approve, reject, or return a question for review."""
    if status not in QUESTION_APPROVAL_STATUSES:
        raise ValueError(f"Invalid question approval status: {status}")

    now = datetime.now(timezone.utc).isoformat()

    with _transaction() as connection:
        row = connection.execute(
            "SELECT * FROM questions WHERE question_id = ?",
            (question_id,),
        ).fetchone()

        if row is None:
            raise ValueError(f"Question not found: {question_id}")

        current_version = int(row["question_version"] or 1)

        if (
            expected_version is not None
            and current_version != int(expected_version)
        ):
            raise ValueError(
                f"Question '{question_id}' version mismatch: "
                f"expected v{expected_version}, found v{current_version}"
            )

        if status == "approved" and row["validation_status"] != "passed":
            raise ValueError(
                f"Cannot approve invalid or unvalidated question '{question_id}' "
                f"(validation_status: {row['validation_status']})"
            )

        notes = (
            row["review_notes"]
            if review_notes is None
            else review_notes
        )

        connection.execute("""
            UPDATE questions
            SET approval_status = ?,
                review_notes = ?,
                updated_at = ?
            WHERE question_id = ?
        """, (status, notes, now, question_id))

        connection.execute("""
            UPDATE question_versions
            SET approval_status = ?,
                review_notes = ?,
                updated_at = ?
            WHERE question_id = ? AND question_version = ?
        """, (
            status,
            notes,
            now,
            question_id,
            current_version,
        ))


def approve_valid_questions_for_image(
    image_id,
    *,
    visual_only=False,
    review_notes=None,
):
    """Approve all valid questions for an image in one transaction."""
    now = datetime.now(timezone.utc).isoformat()
    approved_count = 0
    skipped_invalid = 0
    already_approved = 0

    with _transaction() as connection:
        _ensure_image_registered_in_tx(
            connection,
            image_id,
            require_approved=True,
        )

        rows = connection.execute(
            "SELECT * FROM questions WHERE image_id = ?",
            (image_id,),
        ).fetchall()

        for row in rows:
            if visual_only and row["evaluation_mode"] != "visual":
                continue

            if row["validation_status"] != "passed":
                skipped_invalid += 1
                continue

            if row["approval_status"] == "approved":
                already_approved += 1
                continue

            version = int(row["question_version"] or 1)
            notes = (
                row["review_notes"]
                if review_notes is None
                else review_notes
            )

            connection.execute("""
                UPDATE questions
                SET approval_status = 'approved',
                    review_notes = ?,
                    updated_at = ?
                WHERE question_id = ?
            """, (notes, now, row["question_id"]))

            connection.execute("""
                UPDATE question_versions
                SET approval_status = 'approved',
                    review_notes = ?,
                    updated_at = ?
                WHERE question_id = ? AND question_version = ?
            """, (
                notes,
                now,
                row["question_id"],
                version,
            ))

            approved_count += 1

    return {
        "approved": approved_count,
        "skipped_invalid": skipped_invalid,
        "already_approved": already_approved,
    }


def get_questions(
    image_id=None,
    approval_status=None,
    validation_status=None,
    evaluation_mode=None,
    category=None,
):
    """Retrieve saved questions with optional filters."""
    query = "SELECT * FROM questions WHERE 1=1"
    parameters = []

    if image_id:
        query += " AND image_id = ?"
        parameters.append(image_id)

    if approval_status:
        query += " AND approval_status = ?"
        parameters.append(approval_status)

    if validation_status:
        query += " AND validation_status = ?"
        parameters.append(validation_status)

    if evaluation_mode:
        query += " AND evaluation_mode = ?"
        parameters.append(evaluation_mode)

    if category:
        query += " AND category = ?"
        parameters.append(category)

    query += " ORDER BY image_id ASC, question_id ASC"

    with _transaction() as connection:
        rows = connection.execute(query, parameters).fetchall()

    return [_row_to_question_dict(row) for row in rows]


def get_question(question_id):
    """Retrieve one saved question by ID, or None if not found."""
    with _transaction() as connection:
        row = connection.execute(
            "SELECT * FROM questions WHERE question_id = ?",
            (question_id,),
        ).fetchone()

    return _row_to_question_dict(row) if row is not None else None


def get_question_versions(question_id):
    """Retrieve all recorded versions of a question, oldest to newest."""
    with _transaction() as connection:
        rows = connection.execute("""
            SELECT * FROM question_versions
            WHERE question_id = ?
            ORDER BY question_version ASC
        """, (question_id,)).fetchall()

    return [_row_to_question_dict(row) for row in rows]


def get_approved_visual_questions(image_ids=None):
    """Return only approved, validated visual questions for approved images."""
    query = """
        SELECT q.*
        FROM questions q
        INNER JOIN images i ON i.image_id = q.image_id
        WHERE q.approval_status = 'approved'
          AND q.validation_status = 'passed'
          AND q.evaluation_mode = 'visual'
          AND i.approval_status = 'approved'
          AND i.validation_status != 'failed'
    """
    parameters = []

    if image_ids is not None:
        unique_ids = list(dict.fromkeys(image_ids))

        if not unique_ids:
            return []

        placeholders = ",".join("?" for _ in unique_ids)
        query += f" AND q.image_id IN ({placeholders})"
        parameters.extend(unique_ids)

    query += " ORDER BY q.image_id ASC, q.question_id ASC"

    with _transaction() as connection:
        rows = connection.execute(query, parameters).fetchall()

    return [_row_to_question_dict(row) for row in rows]


def get_question_approval_summary(image_id=None):
    """Return counts across approval, validation, and evaluation modes."""
    questions = get_questions(image_id=image_id)

    summary = {
        "total": len(questions),
        "approved": 0,
        "needs_review": 0,
        "rejected": 0,
        "validation_passed": 0,
        "validation_failed": 0,
        "validation_pending": 0,
        "visual": 0,
        "metadata_only": 0,
        "ready_for_evaluation": 0,
    }

    for q in questions:
        app_status = q.get("approval_status")
        val_status = q.get("validation_status")
        mode = q.get("evaluation_mode")

        if app_status == "approved":
            summary["approved"] += 1
        elif app_status == "rejected":
            summary["rejected"] += 1
        else:
            summary["needs_review"] += 1

        if val_status == "passed":
            summary["validation_passed"] += 1
        elif val_status == "failed":
            summary["validation_failed"] += 1
        else:
            summary["validation_pending"] += 1

        if mode == "metadata_only":
            summary["metadata_only"] += 1
        else:
            summary["visual"] += 1

        if (
            app_status == "approved"
            and val_status == "passed"
            and mode == "visual"
        ):
            summary["ready_for_evaluation"] += 1

    return summary


# Initialize tables and run safe migrations when this module is imported.
initialize_database()

from __future__ import annotations

import html
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

# ---------------------------------------------------------------------
# Project paths and backend imports
# ---------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
IMAGE_GENERATOR_DIR = ROOT / "image-generator"
# sys.path must be prepared BEFORE importing project packages such as `data`.
sys.path.insert(0, str(IMAGE_GENERATOR_DIR))
sys.path.insert(0, str(ROOT))

IMAGES_DIR = IMAGE_GENERATOR_DIR / "generated_images_v2"
METADATA_DIR = IMAGE_GENERATOR_DIR / "scene_metadata_v2"
ASSETS_DIR = IMAGE_GENERATOR_DIR / "assets"
RESULTS_FILE = ROOT / "evaluation" / "results" / "evaluation_results.jsonl"

try:
    from data.benchmark_manager import (
        get_connection,
        register_image,
        get_images,
        update_image_approval,
        update_image_validation,
        update_images_validation,
        save_generated_questions,
        update_question_approval,
        update_question_content,
        approve_valid_questions_for_image,
        get_questions,
        get_question_versions,
        get_question_approval_summary,
    )
    APPROVAL_DB_READY = True
    APPROVAL_DB_ERROR = ""
except Exception as exc:
    APPROVAL_DB_READY = False
    APPROVAL_DB_ERROR = str(exc)

try:
    from data.benchmark_manager import update_images_approval, approve_image_pair
    ATOMIC_PAIR_UPDATE_READY = True
except Exception:
    ATOMIC_PAIR_UPDATE_READY = False

try:
    from scene_builder import (
        generate_dataset,
        generate_paired_dataset,
        run_dataset_validation,
        run_paired_dataset_validation,
    )
    GENERATOR_READY = True
    GENERATOR_ERROR = ""
except Exception as exc:
    GENERATOR_READY = False
    GENERATOR_ERROR = str(exc)

try:
    from task_generator.answer_engine import load_scene
    from task_generator.questions import generate_questions
    from task_generator.question_validator import (
        validate_question,
        validate_questions,
    )
    QUESTIONS_READY = True
    QUESTIONS_ERROR = ""
except Exception as exc:
    QUESTIONS_READY = False
    QUESTIONS_ERROR = str(exc)

try:
    from evaluation.answer_normalizer import normalize_answer
    from evaluation.results_logger import (
        compute_metrics,
        load_results,
        save_result,
    )
    from evaluation.evaluation_runner import (
        check_individual_eligibility,
        new_run_id,
        build_evaluation_plan,
        build_saved_evaluation_plan,
        PlanError,
        plan_fingerprint,
        planned_question_rows,
        plan_individual_questions,
        run_individual_evaluation,
    )
    LOGGING_READY = True
    LOGGING_ERROR = ""
except Exception as exc:
    LOGGING_READY = False
    LOGGING_ERROR = str(exc)

try:
    from evaluation.model_interface import (
        MODEL_NAME,
        ask_gemini_detailed,
        diagnose_connection,
    )
    MODEL_READY = True
    MODEL_ERROR = ""
except Exception as exc:
    MODEL_NAME = "gemini"
    MODEL_READY = False
    MODEL_ERROR = str(exc)

try:
    from evaluation.pair_evaluation import (
        build_pair_question,
        check_pair_eligibility,
        compute_pair_metrics,
        get_pair_question_versions,
        initialize_pair_schema,
        list_pair_questions,
        load_pair_evaluation_results,
        run_pair_evaluation,
        save_pair_evaluation_results,
        save_pair_question,
        set_pair_question_approval,
        update_pair_question_content,
        validate_pair_question,
    )
    PAIR_EVAL_READY = True
    PAIR_EVAL_ERROR = ""
except Exception as exc:
    PAIR_EVAL_READY = False
    PAIR_EVAL_ERROR = str(exc)

try:
    from evaluation.pair_model_interface import ask_gemini_pair_detailed
    PAIR_MODEL_READY = True
    PAIR_MODEL_ERROR = ""
except Exception as exc:
    PAIR_MODEL_READY = False
    PAIR_MODEL_ERROR = str(exc)

EVALUATION_READY = LOGGING_READY and MODEL_READY
EVALUATION_ERROR = "\n".join(e for e in (LOGGING_ERROR, MODEL_ERROR) if e)

# Approval-status filter labels -> database values (None = no filter).
STATUS_FILTER_OPTIONS: dict[str, str | None] = {
    "All images": None,
    "Needs review": "needs_review",
    "Approved": "approved",
    "Rejected": "rejected",
    "Regeneration requested": "regeneration_requested",
}
SCENE_FILTER_OPTIONS = ["All scenes", "Independent", "Counterfactual pairs"]

# ---------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------
st.set_page_config(
    page_title="VisionGuard AI | Warehouse Safety Benchmark",
    page_icon="🏭",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------
# Global visual system + Counterfactual review card polish
# ---------------------------------------------------------------------
st.markdown(
    """
    <style>
    :root {
        --vg-navy: #101D35;
        --vg-navy-2: #172844;
        --vg-bg: #F4F7FB;
        --vg-card: #FFFFFF;
        --vg-text: #172B4D;
        --vg-muted: #64748B;
        --vg-blue: #2478D4;
        --vg-blue-soft: #EAF3FE;
        --vg-border: #E2E8F0;
        --vg-green: #16865B;
        --vg-amber: #B7791F;
        --vg-red: #D83A52;
    }

    html, body, [data-testid="stAppViewContainer"] {
        background: var(--vg-bg) !important;
        color: var(--vg-text) !important;
        font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    }

    [data-testid="stHeader"] {
        background: rgba(244,247,251,.94) !important;
        border-bottom: 1px solid var(--vg-border);
    }

    [data-testid="stMain"] {
        background: var(--vg-bg) !important;
    }

    .block-container {
        max-width: 1500px;
        padding-top: 2rem !important;
        padding-bottom: 3rem !important;
    }

    [data-testid="stMarkdownContainer"],
    [data-testid="stMarkdownContainer"] p,
    [data-testid="stMarkdownContainer"] li,
    [data-testid="stMarkdownContainer"] span,
    [data-testid="stWidgetLabel"],
    [data-testid="stWidgetLabel"] p,
    label,
    .stCaption,
    [data-testid="stMetricLabel"],
    [data-testid="stMetricValue"],
    [data-testid="stMetricDelta"] {
        color: var(--vg-text) !important;
        opacity: 1 !important;
    }

    h1, h2, h3, h4, h5, h6 {
        color: var(--vg-text) !important;
        font-weight: 750 !important;
        letter-spacing: -0.025em;
        opacity: 1 !important;
    }

    h1 { font-size: clamp(1.8rem, 3vw, 2.35rem) !important; }
    h2 { font-size: 1.45rem !important; }
    h3 { font-size: 1.12rem !important; }

    [data-testid="stSidebar"] {
        background: var(--vg-navy) !important;
        border-right: 1px solid rgba(255,255,255,.08);
    }

    [data-testid="stSidebar"] * {
        color: #E8EEF8 !important;
    }

    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
        color: #B8C5D8 !important;
    }

    [data-testid="stSidebar"] [data-testid="stRadio"] label {
        border-radius: 9px;
        padding: 7px 9px;
    }

    [data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
        background: rgba(255,255,255,.08);
    }

    [data-testid="stSidebar"] hr {
        border-color: rgba(255,255,255,.15);
    }

    .vg-brand {
        font-size: 1.22rem;
        font-weight: 800;
        color: #FFFFFF;
        letter-spacing: -.02em;
        margin: .35rem 0 .15rem;
    }

    .vg-brand-sub {
        color: #AAB9CE;
        font-size: .78rem;
        line-height: 1.45;
    }

    .vg-eyebrow {
        color: var(--vg-blue);
        font-size: .72rem;
        font-weight: 800;
        letter-spacing: .12em;
        text-transform: uppercase;
        margin-bottom: .35rem;
    }

    .vg-subtitle {
        color: var(--vg-muted) !important;
        font-size: .98rem;
        margin-top: -.35rem;
        margin-bottom: 1.25rem;
    }

    .vg-card {
        background: var(--vg-card);
        border: 1px solid var(--vg-border);
        border-radius: 15px;
        padding: 18px 20px;
        box-shadow: 0 3px 14px rgba(16,29,53,.045);
        min-height: 116px;
    }

    .vg-kpi-label {
        color: var(--vg-muted);
        font-size: .82rem;
        font-weight: 650;
        margin-bottom: 10px;
    }

    .vg-kpi-value {
        color: var(--vg-text);
        font-size: 1.9rem;
        line-height: 1.1;
        font-weight: 800;
    }

    .vg-kpi-note {
        color: var(--vg-muted);
        font-size: .75rem;
        margin-top: 8px;
    }

    .vg-panel {
        background: #FFFFFF;
        border: 1px solid var(--vg-border);
        border-radius: 15px;
        padding: 18px 20px;
        box-shadow: 0 3px 14px rgba(16,29,53,.035);
        margin-bottom: 14px;
    }

    .vg-panel-blue {
        background: var(--vg-blue-soft);
        border: 1px solid #D5E7FC;
        border-radius: 13px;
        padding: 15px 17px;
    }

    .vg-muted { color: var(--vg-muted) !important; }
    .vg-small { font-size: .82rem; color: var(--vg-muted) !important; }

    .stButton > button, .stDownloadButton > button {
        border-radius: 9px !important;
        min-height: 2.55rem;
        font-weight: 650 !important;
        border: 1px solid #D7E0EB !important;
        transition: all .15s ease;
    }

    .stButton > button[kind="primary"] {
        background: var(--vg-blue) !important;
        color: #FFFFFF !important;
        border-color: var(--vg-blue) !important;
    }

    .stButton > button:hover, .stDownloadButton > button:hover {
        transform: translateY(-1px);
        box-shadow: 0 5px 14px rgba(36,120,212,.14);
    }

    input, textarea, [data-baseweb="select"] > div {
        border-radius: 8px !important;
    }

    [data-testid="stDataFrame"], [data-testid="stTable"] {
        border: 1px solid var(--vg-border);
        border-radius: 10px;
        overflow: hidden;
    }

    div[data-testid="stAlert"] {
        border-radius: 10px;
    }

    .vg-status {
        display: inline-block;
        padding: 4px 10px;
        border-radius: 999px;
        font-size: .74rem;
        font-weight: 700;
        line-height: 1.3;
        white-space: nowrap;
    }
    .vg-pass { background: #E7F6EF !important; color: #13764F !important; border: 1px solid #BCE3CE; }
    .vg-fail { background: #FDECEF !important; color: #B4233C !important; border: 1px solid #F7C7D0; }
    .vg-warn { background: #FFF4DE !important; color: #946200 !important; border: 1px solid #F5DDA8; }
    .vg-info { background: #EAF3FE !important; color: #175A9E !important; border: 1px solid #C6DDFB; }

    /* Scoped Counterfactual Testing review card styling */
    .vg-cf-head {
        display: flex;
        flex-wrap: wrap;
        justify-content: space-between;
        align-items: flex-start;
        gap: 12px;
        padding-bottom: 12px;
        border-bottom: 1px solid var(--vg-border);
        margin-bottom: 14px;
    }
    .vg-cf-title {
        font-size: 1.02rem;
        font-weight: 750;
        color: var(--vg-text);
        line-height: 1.3;
        margin: 0;
    }
    .vg-cf-meta {
        font-size: .8rem;
        color: var(--vg-muted);
        margin-top: 4px;
        line-height: 1.4;
    }
    .vg-cf-badges {
        display: flex;
        flex-wrap: wrap;
        gap: 8px;
        align-items: center;
    }
    .vg-cf-qbox {
        background: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-left: 3px solid var(--vg-blue);
        border-radius: 10px;
        padding: 13px 15px;
        margin-bottom: 14px;
    }
    .vg-cf-label {
        font-size: .7rem;
        font-weight: 750;
        letter-spacing: .08em;
        text-transform: uppercase;
        color: var(--vg-muted);
        margin-bottom: 5px;
    }
    .vg-cf-qtext {
        font-size: 1.0rem;
        font-weight: 600;
        color: var(--vg-text);
        line-height: 1.5;
        margin: 0;
    }
    .vg-cf-grid {
        display: grid;
        grid-template-columns: repeat(3, minmax(0, 1fr));
        gap: 10px;
        margin-bottom: 14px;
    }
    .vg-cf-cell {
        background: #FFFFFF;
        border: 1px solid var(--vg-border);
        border-radius: 9px;
        padding: 10px 12px;
    }
    .vg-cf-cell-label {
        font-size: .72rem;
        font-weight: 650;
        color: var(--vg-muted);
        margin-bottom: 4px;
    }
    .vg-cf-cell-val {
        font-size: .88rem;
        font-weight: 700;
        color: var(--vg-text);
        font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
        word-break: break-word;
    }

    @media (max-width: 900px) {
        .block-container { padding: 1.1rem 1rem 2rem !important; }
        .vg-card { min-height: 100px; padding: 14px; }
        .vg-cf-grid { grid-template-columns: 1fr; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------
def read_metadata() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not METADATA_DIR.exists():
        return rows
    for path in sorted(METADATA_DIR.glob("*.json")):
        try:
            item = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(item, dict):
            continue
        item["_metadata_file"] = str(path)
        rows.append(item)
    return rows


def read_results() -> list[dict[str, Any]]:
    """Read saved individual/JSONL results in schema-2 normalized view."""
    if LOGGING_READY:
        rows, _skipped = load_results(RESULTS_FILE)
        return rows
    rows: list[dict[str, Any]] = []
    if not RESULTS_FILE.exists():
        return rows
    with RESULTS_FILE.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def read_pair_results() -> list[dict[str, Any]]:
    """Read paired evaluation results from SQLite cleanly without raising."""
    if not (APPROVAL_DB_READY and PAIR_EVAL_READY):
        return []
    connection = None
    try:
        connection = get_connection()
        return load_pair_evaluation_results(connection)
    except Exception:
        return []
    finally:
        if connection is not None:
            try:
                connection.close()
            except Exception:
                pass


def read_pair_questions_all() -> list[dict[str, Any]]:
    """Read all saved pair questions from SQLite cleanly."""
    if not (APPROVAL_DB_READY and PAIR_EVAL_READY):
        return []
    connection = None
    try:
        connection = get_connection()
        return list_pair_questions(connection)
    except Exception:
        return []
    finally:
        if connection is not None:
            try:
                connection.close()
            except Exception:
                pass


def image_path_for(metadata: dict[str, Any]) -> Path | None:
    image_id = metadata.get("image_id") or ""
    raw_path = metadata.get("image_path") or ""
    candidates = []
    if image_id:
        candidates.append(IMAGES_DIR / f"{image_id}.png")
    if raw_path:
        candidates.append(IMAGE_GENERATOR_DIR / str(raw_path))
        candidates.append(ROOT / str(raw_path))
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def image_id_of(scene: dict[str, Any]) -> str:
    value = scene.get("image_id")
    return str(value) if value else ""


def scene_key(scene: dict[str, Any]) -> str:
    stem = Path(str(scene.get("_metadata_file", ""))).stem
    return stem or image_id_of(scene) or "unknown"


def n_items(scene: dict[str, Any], field: str) -> int:
    return len(scene.get(field) or [])


# ---------------------------------------------------------------------
# Approval & validation database helpers
# ---------------------------------------------------------------------
def load_approval_map() -> dict[str, dict[str, Any]]:
    return {item["image_id"]: item for item in get_images()}


def sync_images_with_approval_database(
    metadata_rows: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Register generated images that are not yet in the approval database."""
    approval_map = load_approval_map()
    registered_any = False
    seen: set[str] = set()

    for scene in metadata_rows:
        image_id = image_id_of(scene)
        if not image_id or image_id in approval_map or image_id in seen:
            continue
        seen.add(image_id)

        image_path = image_path_for(scene)
        if image_path is None:
            continue

        register_image(
            image_id=image_id,
            image_path=image_path,
            metadata_path=scene.get("_metadata_file"),
            validation_status="pending",
            pair_id=scene.get("pair_id"),
            variant=scene.get("variant"),
        )
        registered_any = True

    if registered_any:
        approval_map = load_approval_map()
    return approval_map


def validate_scene_record(
    scene: dict[str, Any],
    pairs: dict[str, dict[str, dict[str, Any]]],
) -> tuple[str, list[str]]:
    """Run deterministic local validation for a scene and its pair partner if paired."""
    errors: list[str] = []
    image_id = image_id_of(scene)
    if not image_id:
        errors.append("Missing image_id in scene metadata.")
    if image_path_for(scene) is None:
        errors.append(f"Image file missing for '{image_id or 'unknown'}'.")
    if not isinstance(scene.get("objects"), list):
        errors.append("Scene metadata 'objects' must be a list.")
    if not isinstance(scene.get("safety_zones"), list):
        errors.append("Scene metadata 'safety_zones' must be a list.")

    pair_id = scene.get("pair_id")
    variant = scene.get("variant")
    if pair_id:
        if variant not in ("inside", "outside"):
            errors.append(f"Paired scene '{image_id}' has invalid variant '{variant}'.")
        variants = pairs.get(pair_id, {})
        if "inside" not in variants or "outside" not in variants:
            errors.append(f"Counterfactual pair '{pair_id}' is incomplete (missing partner).")
        elif PAIR_EVAL_READY:
            try:
                task = build_pair_question(pair_id, variants["inside"], variants["outside"])
                if task.get("validation_status") != "passed":
                    errors.extend(task.get("validation_errors") or ["Pair transition check failed."])
            except Exception as exc:
                errors.append(str(exc))

    return ("passed" if not errors else "failed"), errors


def _extract_failed_ids_from_report(report: dict[str, Any] | None) -> set[str]:
    """Best-effort extraction of failing image IDs from scene_builder reports."""
    failed: set[str] = set()
    if not isinstance(report, dict):
        return failed
    for key in ("failed_images", "invalid_images", "errors", "issues", "details", "results", "items"):
        val = report.get(key)
        if isinstance(val, list):
            for entry in val:
                if isinstance(entry, dict):
                    if entry.get("passed") is False or key in ("failed_images", "invalid_images", "errors", "issues"):
                        if entry.get("image_id"):
                            failed.add(str(entry["image_id"]))
                        if entry.get("inside_image_id"):
                            failed.add(str(entry["inside_image_id"]))
                        if entry.get("outside_image_id"):
                            failed.add(str(entry["outside_image_id"]))
                elif isinstance(entry, str) and key in ("failed_images", "invalid_images"):
                    failed.add(entry)
    return failed


def sync_validation_status_from_report(
    metadata_rows: list[dict[str, Any]],
    report: dict[str, Any] | None = None,
    *,
    paired_only: bool = False,
) -> dict[str, int]:
    """Persist automatic validation results into `images.validation_status`."""
    pairs = build_pairs(metadata_rows)
    reported_failed = _extract_failed_ids_from_report(report)
    report_passed = bool(report.get("passed")) if isinstance(report, dict) and "passed" in report else True

    updates: dict[str, dict[str, Any]] = {}
    passed_count = 0
    failed_count = 0

    for scene in metadata_rows:
        image_id = image_id_of(scene)
        if not image_id:
            continue
        if paired_only and not scene.get("pair_id"):
            continue

        local_status, local_errors = validate_scene_record(scene, pairs)
        if image_id in reported_failed:
            local_status = "failed"
            local_errors.append("Flagged by dataset validation report.")
        elif not report_passed and not reported_failed and local_status == "passed":
            local_status = "failed"
            local_errors.append("Dataset validation report did not pass.")

        updates[image_id] = {
            "validation_status": local_status,
            "validation_errors": local_errors,
        }
        if local_status == "passed":
            passed_count += 1
        else:
            failed_count += 1

    updated = update_images_validation(updates) if updates else 0
    return {"updated": updated, "passed": passed_count, "failed": failed_count}


def status_of(scene: dict[str, Any], approval_map: dict[str, dict[str, Any]]) -> str | None:
    record = approval_map.get(image_id_of(scene))
    return record["approval_status"] if record else None


def validation_status_of(scene: dict[str, Any], approval_map: dict[str, dict[str, Any]]) -> str:
    record = approval_map.get(image_id_of(scene))
    return (record.get("validation_status") or "pending") if record else "pending"


def status_label(status: str | None) -> str:
    if status is None or status == "not_registered":
        return "Not registered"
    if status == "mixed":
        return "Split decision"
    return status.replace("_", " ").title()


def filter_bucket(status: str) -> str:
    if status in ("approved", "rejected", "regeneration_requested"):
        return status
    return "needs_review"


def _status_badge_html(label: str, state: str) -> str:
    css = "vg-warn"
    if state in ("approved", "passed", "correct"):
        css = "vg-pass"
    elif state in ("rejected", "failed", "incorrect", "api_error", "preflight_error"):
        css = "vg-fail"
    elif state in ("info",):
        css = "vg-info"
    return f'<span class="vg-status {css}">{html.escape(label)}</span>'


# ---------------------------------------------------------------------
# Counterfactual pair helpers
# ---------------------------------------------------------------------
def build_pairs(metadata_rows: list[dict[str, Any]]) -> dict[str, dict[str, dict[str, Any]]]:
    pairs: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for scene in metadata_rows:
        pair_id = scene.get("pair_id")
        variant = scene.get("variant")
        if pair_id and variant:
            pairs[pair_id][variant] = scene
    return pairs


def pair_status(
    inside: dict[str, Any],
    outside: dict[str, Any],
    approval_map: dict[str, dict[str, Any]],
) -> str:
    statuses = {
        status_of(inside, approval_map) or "not_registered",
        status_of(outside, approval_map) or "not_registered",
    }
    return statuses.pop() if len(statuses) == 1 else "mixed"


def pair_validation_status(
    inside: dict[str, Any],
    outside: dict[str, Any],
    approval_map: dict[str, dict[str, Any]],
) -> str:
    s_in = validation_status_of(inside, approval_map)
    s_out = validation_status_of(outside, approval_map)
    if s_in == "passed" and s_out == "passed":
        return "passed"
    if "failed" in (s_in, s_out):
        return "failed"
    return "pending"


def build_gallery_units(metadata_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    pairs = build_pairs(metadata_rows)
    units: list[dict[str, Any]] = []
    emitted: set[Any] = set()

    for scene in metadata_rows:
        pair_id = scene.get("pair_id")
        if pair_id:
            variants = pairs.get(pair_id, {})
            inside = variants.get("inside")
            outside = variants.get("outside")
            in_pair = (
                inside is not None
                and outside is not None
                and (scene is inside or scene is outside)
            )
            if in_pair:
                if pair_id in emitted:
                    continue
                emitted.add(pair_id)
                units.append({
                    "kind": "pair",
                    "pair_id": pair_id,
                    "inside": inside,
                    "outside": outside,
                    "scenes": [inside, outside],
                })
                continue
        units.append({
            "kind": "single",
            "pair_id": pair_id,
            "scene": scene,
            "scenes": [scene],
        })
    return units


def unit_status(unit: dict[str, Any], approval_map: dict[str, dict[str, Any]]) -> str:
    if unit["kind"] == "pair":
        return pair_status(unit["inside"], unit["outside"], approval_map)
    return status_of(unit["scene"], approval_map) or "not_registered"


def change_image_status(image_id: str, status: str) -> bool:
    try:
        update_image_approval(image_id, status)
        return True
    except Exception as exc:
        st.error(f"Could not update {image_id}: {exc}")
        return False


def change_pair_status(
    pair_id: str,
    image_ids: list[str],
    status: str,
    approval_map: dict[str, dict[str, Any]],
) -> bool:
    """Apply one approval status atomically to both variants of a pair."""
    if len(image_ids) != 2:
        st.error("Both inside and outside images must exist to update the pair.")
        return False
    if any(approval_map.get(image_id) is None for image_id in image_ids):
        st.error("Both variants must be registered in the approval database before the pair can be updated.")
        return False

    try:
        if ATOMIC_PAIR_UPDATE_READY:
            approve_image_pair(pair_id, image_ids[0], image_ids[1], status=status)
        else:
            update_images_approval(image_ids, status)
        return True
    except Exception as exc:
        st.error(f"Could not update pair '{pair_id}': {exc}")
        return False


def go_to_page(page: str) -> None:
    st.session_state["sidebar_page"] = page


def count_types(metadata_rows: list[dict[str, Any]]) -> Counter:
    counts: Counter = Counter()
    for scene in metadata_rows:
        for obj in scene.get("objects", []):
            counts[obj.get("type", "unknown")] += 1
    return counts


def get_pair_count(metadata_rows: list[dict[str, Any]]) -> int:
    return len({m.get("pair_id") for m in metadata_rows if m.get("pair_id")})


# ---------------------------------------------------------------------
# Workflow guidance helper
# ---------------------------------------------------------------------
def compute_workflow_guidance(
    metadata_rows: list[dict[str, Any]],
    approval_map: dict[str, dict[str, Any]],
    individual_results: list[dict[str, Any]],
    pair_results: list[dict[str, Any]],
    *,
    question_summary: dict[str, Any] | None = None,
    pair_questions: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Return clear next-step guidance based on live dataset/review/evaluation state."""
    if not metadata_rows:
        return {
            "stage": "Generate dataset",
            "title": "Start by generating warehouse scenes",
            "message": "No generated scenes were found. Create independent scenes or counterfactual pairs in Dataset Studio.",
            "target_page": "Dataset Studio",
            "button_label": "Open Dataset Studio",
        }

    pending_validation = sum(
        1 for m in metadata_rows if validation_status_of(m, approval_map) != "passed"
    )
    needs_image_review = sum(
        1 for m in metadata_rows
        if filter_bucket(status_of(m, approval_map) or "needs_review") == "needs_review"
    )
    approved_images = sum(
        1 for m in metadata_rows if status_of(m, approval_map) == "approved"
    )

    if approved_images == 0 and pending_validation > 0:
        return {
            "stage": "Validate images",
            "title": "Run automatic image validation",
            "message": (
                f"{pending_validation} scene(s) have not passed automatic validation yet. "
                "Validate them in Dataset Studio before approving images."
            ),
            "target_page": "Dataset Studio",
            "button_label": "Go to Dataset Studio",
        }

    if needs_image_review > 0 and approved_images == 0:
        return {
            "stage": "Review images",
            "title": "Approve validated images",
            "message": f"{needs_image_review} validated scene(s) are awaiting human approval in Dataset Studio.",
            "target_page": "Dataset Studio",
            "button_label": "Review images in Dataset Studio",
        }

    pairs = build_pairs(metadata_rows)
    complete_pairs = {
        pid: v for pid, v in pairs.items() if "inside" in v and "outside" in v
    }
    approved_pairs = [
        pid for pid, v in complete_pairs.items()
        if pair_status(v["inside"], v["outside"], approval_map) == "approved"
        and pair_validation_status(v["inside"], v["outside"], approval_map) == "passed"
    ]

    p_questions = pair_questions if pair_questions is not None else []
    q_sum = question_summary or {}

    if approved_pairs and not p_questions:
        return {
            "stage": "Author counterfactual questions",
            "title": "Generate paired counterfactual questions",
            "message": (
                f"{len(approved_pairs)} approved counterfactual pair(s) are ready. "
                "Generate and validate paired questions in Counterfactual Testing."
            ),
            "target_page": "Counterfactual Testing",
            "button_label": "Open Counterfactual Testing",
        }

    pair_q_review = sum(1 for q in p_questions if q.get("approval_status") == "needs_review")
    pair_q_approved = [q for q in p_questions if q.get("approval_status") == "approved" and q.get("validation_status") == "passed"]
    evaluated_pair_keys = {
        (r.get("pair_question_id"), int(r.get("question_version") or 1))
        for r in pair_results
        if r.get("outcome") in ("correct", "incorrect", "uncertain")
    }
    unevaluated_pair_q = [
        q for q in pair_q_approved
        if (q.get("pair_question_id"), int(q.get("question_version") or 1)) not in evaluated_pair_keys
    ]

    if pair_q_review > 0:
        return {
            "stage": "Review pair questions",
            "title": "Approve or revise counterfactual pair questions",
            "message": f"{pair_q_review} counterfactual pair question(s) are awaiting human review.",
            "target_page": "Counterfactual Testing",
            "button_label": "Review Pair Questions",
        }

    if unevaluated_pair_q:
        return {
            "stage": "Run counterfactual evaluation",
            "title": "Evaluate approved counterfactual pairs",
            "message": (
                f"{len(unevaluated_pair_q)} approved and validated pair question(s) are ready "
                "for two-image Gemini evaluation."
            ),
            "target_page": "Counterfactual Testing",
            "button_label": "Run Counterfactual Evaluation",
        }

    approved_independent = sum(
        1 for m in metadata_rows
        if not m.get("pair_id") and status_of(m, approval_map) == "approved"
    )

    if approved_independent > 0 and q_sum.get("total", 0) == 0:
        return {
            "stage": "Author individual questions",
            "title": "Generate individual benchmark questions",
            "message": "Approved images are ready. Generate and validate benchmark questions in Question Studio.",
            "target_page": "Question Studio",
            "button_label": "Open Question Studio",
        }

    if q_sum.get("needs_review", 0) > 0:
        return {
            "stage": "Review individual questions",
            "title": "Approve or reject individual questions",
            "message": f"{q_sum['needs_review']} individual question(s) are awaiting review in Question Studio.",
            "target_page": "Question Studio",
            "button_label": "Review Questions",
        }

    if q_sum.get("ready_for_evaluation", 0) > 0 and not individual_results:
        return {
            "stage": "Run individual evaluation",
            "title": "Run Gemini evaluation on approved questions",
            "message": f"{q_sum['ready_for_evaluation']} approved visual question(s) are ready in Model Evaluation.",
            "target_page": "Model Evaluation",
            "button_label": "Open Model Evaluation",
        }

    if individual_results or pair_results:
        return {
            "stage": "Inspect analytics & errors",
            "title": "Review benchmark analytics and error analysis",
            "message": (
                f"Saved results available ({len(individual_results)} individual, {len(pair_results)} paired). "
                "Inspect accuracy, coverage, pair breakdowns, and error reports."
            ),
            "target_page": "Performance Analytics",
            "button_label": "Open Performance Analytics",
        }

    if approved_images > 0 and q_sum.get("total", 0) == 0:
        return {
            "stage": "Author individual questions",
            "title": "Generate individual benchmark questions",
            "message": "Approved images are ready. Generate and validate benchmark questions in Question Studio.",
            "target_page": "Question Studio",
            "button_label": "Open Question Studio",
        }

    return {
        "stage": "Review workspace",
        "title": "Approve remaining images or pairs",
        "message": "Continue reviewing images in Dataset Studio or managing questions in Question Studio.",
        "target_page": "Dataset Studio",
        "button_label": "Open Dataset Studio",
    }


def render_workflow_guidance(
    guidance: dict[str, Any],
    *,
    key_prefix: str = "wf",
) -> None:
    st.markdown(
        f"""
        <div class="vg-panel-blue" style="margin-bottom:16px">
          <div class="vg-eyebrow" style="margin-bottom:4px">NEXT RECOMMENDED STEP · {html.escape(guidance['stage'])}</div>
          <strong style="color:#175A9E;font-size:1.0rem">{html.escape(guidance['title'])}</strong>
          <p style="color:#334E68;margin:.3rem 0 0;font-size:.9rem">{html.escape(guidance['message'])}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    cols = st.columns([1.4, 2.6])
    with cols[0]:
        st.button(
            guidance["button_label"],
            type="primary",
            use_container_width=True,
            key=f"{key_prefix}_nav_{guidance['target_page']}",
            on_click=go_to_page,
            args=(guidance["target_page"],),
        )


def kpi(label: str, value: Any, note: str = "") -> None:
    st.markdown(
        f"""
        <div class="vg-card">
            <div class="vg-kpi-label">{label}</div>
            <div class="vg-kpi-value">{value}</div>
            <div class="vg-kpi-note">{note}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def page_header(title: str, subtitle: str, eyebrow: str = "VISIONGUARD AI") -> None:
    st.markdown(f'<div class="vg-eyebrow">{eyebrow}</div>', unsafe_allow_html=True)
    st.title(title)
    st.markdown(f'<div class="vg-subtitle">{subtitle}</div>', unsafe_allow_html=True)


def show_backend_warning() -> None:
    if not GENERATOR_READY:
        st.warning(
            "Dataset generator could not be imported. Check image-generator dependencies "
            "and the image-generator folder structure."
        )
        with st.expander("Technical details"):
            st.code(GENERATOR_ERROR)


def show_status_message(status: str | None, noun: str = "Image") -> None:
    if status == "approved":
        st.success(f"{noun} approved")
    elif status == "rejected":
        st.error(f"{noun} rejected")
    elif status == "regeneration_requested":
        st.info("Regeneration requested")
    elif status is None:
        st.warning("Not registered for review (image file missing)")
    else:
        st.warning("Human review required")


def show_pair_status_message(status: str, validation_status: str = "passed") -> None:
    if validation_status != "passed":
        if validation_status == "failed":
            st.error("Automatic pair validation failed · cannot approve")
        else:
            st.warning("Automatic pair validation pending · validate before approval")
        return
    if status == "approved":
        st.success("Pair approved · eligible for paired evaluation")
    elif status == "rejected":
        st.error("Pair rejected")
    elif status == "regeneration_requested":
        st.info("Regeneration requested for this pair")
    elif status == "mixed":
        st.warning(
            "Split decision · the two variants have different statuses. "
            "Approve or reject the pair together before evaluation."
        )
    elif status == "not_registered":
        st.warning("Pair cannot be reviewed because an image file is missing.")
    else:
        st.warning("Human review required for the pair")


def render_image_card(scene: dict[str, Any], approval_map: dict[str, dict[str, Any]]) -> None:
    image_id = image_id_of(scene)
    key = scene_key(scene)
    record = approval_map.get(image_id)
    status = record["approval_status"] if record else None
    val_status = (record.get("validation_status") or "pending") if record else "pending"
    path = image_path_for(scene)
    is_paired_stray = bool(scene.get("pair_id"))

    with st.container(border=True):
        if path:
            st.image(str(path), use_container_width=True)
        else:
            st.warning("Image file missing")
        st.markdown(f"**{image_id or 'Unknown image'}**")
        st.caption(
            f"{n_items(scene, 'objects')} objects · "
            f"{n_items(scene, 'safety_zones')} safety zones"
        )
        if is_paired_stray:
            st.caption(f"{scene['pair_id']} · {scene.get('variant', 'variant')}")
            st.warning(
                "Incomplete counterfactual pair: the partner variant was not found, "
                "so this image cannot be approved or evaluated."
            )

        st.markdown(
            f"{_status_badge_html('Validation: ' + status_label(val_status), val_status)} "
            f"{_status_badge_html('Review: ' + status_label(status), status or 'needs_review')}",
            unsafe_allow_html=True,
        )
        show_status_message(status, "Image")
        if val_status != "passed":
            st.caption("Automatic validation must pass before this image can be approved.")
        if record and record.get("validation_errors"):
            for err in record["validation_errors"][:2]:
                st.caption(f"• {err}")
        if record and record.get("review_notes"):
            st.caption(f"Review notes: {record['review_notes']}")

        col_approve, col_reject = st.columns(2)
        with col_approve:
            if st.button(
                "Approve",
                key=f"approve-{key}",
                use_container_width=True,
                disabled=(
                    record is None
                    or path is None
                    or val_status != "passed"
                    or is_paired_stray
                    or status == "approved"
                ),
            ):
                if change_image_status(image_id, "approved"):
                    st.rerun()
        with col_reject:
            if st.button(
                "Reject",
                key=f"reject-{key}",
                use_container_width=True,
                disabled=record is None or status == "rejected",
            ):
                if change_image_status(image_id, "rejected"):
                    st.rerun()

        with st.expander("More review actions"):
            if st.button(
                "Request regeneration",
                key=f"regen-{key}",
                use_container_width=True,
                disabled=record is None or status == "regeneration_requested",
            ):
                if change_image_status(image_id, "regeneration_requested"):
                    st.rerun()
            if st.button(
                "Return to review",
                key=f"review-{key}",
                use_container_width=True,
                disabled=record is None or status == "needs_review",
            ):
                if change_image_status(image_id, "needs_review"):
                    st.rerun()

        with st.expander("Inspect metadata"):
            clean_scene = {k: v for k, v in scene.items() if not k.startswith("_")}
            st.json(clean_scene)
            if path:
                st.download_button(
                    "Download image metadata",
                    data=json.dumps(clean_scene, indent=2),
                    file_name=f"{image_id or 'scene'}.json",
                    mime="application/json",
                    key=f"metadata-{key}",
                )


def render_pair_card(unit: dict[str, Any], approval_map: dict[str, dict[str, Any]]) -> None:
    inside = unit["inside"]
    outside = unit["outside"]
    pair_id = unit["pair_id"]
    inside_id = image_id_of(inside)
    outside_id = image_id_of(outside)
    inside_path = image_path_for(inside)
    outside_path = image_path_for(outside)
    status = pair_status(inside, outside, approval_map)
    val_status = pair_validation_status(inside, outside, approval_map)

    registered = inside_id in approval_map and outside_id in approval_map
    files_present = inside_path is not None and outside_path is not None
    can_approve_pair = registered and files_present and val_status == "passed"
    pair_ids = [inside_id, outside_id]

    with st.container(border=True):
        st.markdown(f"**Counterfactual pair · {pair_id}**")

        col_in, col_out, col_review = st.columns(3, gap="medium")
        for col, scene, label, path in (
            (col_in, inside, "Inside variant", inside_path),
            (col_out, outside, "Outside variant", outside_path),
        ):
            with col:
                st.markdown(f"**{label}**")
                if path:
                    st.image(str(path), use_container_width=True)
                else:
                    st.warning("Image file missing")
                st.caption(image_id_of(scene) or "Unknown image")
                st.caption(
                    f"{n_items(scene, 'objects')} objects · "
                    f"{n_items(scene, 'safety_zones')} safety zones"
                )
                v_stat = validation_status_of(scene, approval_map)
                st.caption(
                    f"Validation: {status_label(v_stat)} · "
                    f"Approval: {status_label(status_of(scene, approval_map))}"
                )

        with col_review:
            st.markdown("**Pair review**")
            st.markdown(
                f"{_status_badge_html('Validation: ' + status_label(val_status), val_status)} "
                f"{_status_badge_html('Approval: ' + status_label(status), status)}",
                unsafe_allow_html=True,
            )
            show_pair_status_message(status, val_status)

            if st.button(
                "Approve pair",
                key=f"pair-approve-{pair_id}",
                use_container_width=True,
                type="primary",
                disabled=(not can_approve_pair) or status == "approved",
            ):
                if change_pair_status(pair_id, pair_ids, "approved", approval_map):
                    st.rerun()
            if st.button(
                "Reject pair",
                key=f"pair-reject-{pair_id}",
                use_container_width=True,
                disabled=not registered or status == "rejected",
            ):
                if change_pair_status(pair_id, pair_ids, "rejected", approval_map):
                    st.rerun()

            with st.expander("More review actions"):
                st.caption("Paired images are always approved or updated together atomically.")
                if st.button(
                    "Request pair regeneration",
                    key=f"pair-regen-{pair_id}",
                    use_container_width=True,
                    disabled=not registered or status == "regeneration_requested",
                ):
                    if change_pair_status(pair_id, pair_ids, "regeneration_requested", approval_map):
                        st.rerun()
                if st.button(
                    "Return pair to review",
                    key=f"pair-review-{pair_id}",
                    use_container_width=True,
                    disabled=not registered or status == "needs_review",
                ):
                    if change_pair_status(pair_id, pair_ids, "needs_review", approval_map):
                        st.rerun()

            with st.expander("Inspect pair metadata"):
                st.markdown("**Inside metadata**")
                st.json({k: v for k, v in inside.items() if not k.startswith("_")})
                st.markdown("**Outside metadata**")
                st.json({k: v for k, v in outside.items() if not k.startswith("_")})


def render_overview(
    metadata_rows: list[dict[str, Any]],
    approval_map: dict[str, dict[str, Any]],
    results: list[dict[str, Any]],
    pair_results: list[dict[str, Any]],
) -> None:
    """Show a factual project dashboard; opening this page never runs work."""
    page_header(
        "VisionGuard AI",
        "Warehouse-safety visual benchmark · project status at a glance",
        "PROJECT DASHBOARD",
    )

    # Dataset status is read from saved metadata and the approval database.
    total_images = len(metadata_rows)
    approved_images = sum(
        1 for scene in metadata_rows if status_of(scene, approval_map) == "approved"
    )
    review_images = sum(
        1 for scene in metadata_rows
        if filter_bucket(status_of(scene, approval_map) or "needs_review") == "needs_review"
    )
    validated_images = sum(
        1 for scene in metadata_rows
        if validation_status_of(scene, approval_map) == "passed"
    )
    pairs = build_pairs(metadata_rows)
    complete_pairs = {
        pid: variants for pid, variants in pairs.items()
        if "inside" in variants and "outside" in variants
    }
    approved_pairs = sum(
        1 for variants in complete_pairs.values()
        if pair_status(variants["inside"], variants["outside"], approval_map) == "approved"
        and pair_validation_status(variants["inside"], variants["outside"], approval_map) == "passed"
    )

    question_summary = get_question_approval_summary() if APPROVAL_DB_READY else {}
    if not isinstance(question_summary, dict):
        question_summary = {}
    pair_questions = read_pair_questions_all()
    individual_results = [
        row for row in results if (row.get("suite") or "individual") == "individual"
    ]
    actual_individual_attempts = len(individual_results)
    actual_pair_attempts = len(pair_results)

    st.markdown(
        """
        <div class="vg-panel-blue" style="margin-bottom:18px">
          <div class="vg-eyebrow">PROJECT PURPOSE</div>
          <div style="font-size:.98rem;line-height:1.65;color:#172B4D">
            VisionGuard AI organizes synthetic warehouse scenes, validates and reviews
            benchmark questions, and evaluates visual responses. Counterfactual testing
            checks whether a model recognizes the difference between paired inside/outside
            safety-zone scenes.
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("### Dataset status")
    metric_cols = st.columns(4, gap="medium")
    dataset_metrics = [
        ("Saved images", total_images, "Existing scene records"),
        ("Validated images", validated_images, "Automatic validation passed"),
        ("Approved images", approved_images, "Human-approved records"),
        ("Complete pairs", len(complete_pairs), f"{approved_pairs} approved and validated"),
    ]
    for col, (label, value, note) in zip(metric_cols, dataset_metrics):
        with col:
            kpi(label, value, note)

    st.markdown("### Benchmark progress")
    q_total = int(question_summary.get("total", 0) or 0)
    q_approved = int(question_summary.get("approved", 0) or 0)
    q_review = int(question_summary.get("needs_review", 0) or 0)
    pair_q_total = len(pair_questions)
    pair_q_approved = sum(
        1 for q in pair_questions
        if q.get("approval_status") == "approved" and q.get("validation_status") == "passed"
    )
    pair_q_review = sum(1 for q in pair_questions if q.get("approval_status") == "needs_review")

    def progress_state(done: bool, active: bool, detail: str) -> str:
        if done:
            return f"<span class='vg-status vg-pass'>Ready / complete</span><div class='vg-small'>{html.escape(detail)}</div>"
        if active:
            return f"<span class='vg-status vg-warn'>In progress</span><div class='vg-small'>{html.escape(detail)}</div>"
        return f"<span class='vg-status vg-info'>Not started / pending</span><div class='vg-small'>{html.escape(detail)}</div>"

    stage_rows = [
        ("1 · Dataset", progress_state(
            total_images > 0 and validated_images == total_images and approved_images > 0 and review_images == 0,
            total_images > 0,
            f"{total_images} saved · {validated_images} validated · {approved_images} approved · {review_images} awaiting review",
        )),
        ("2 · Individual questions", progress_state(
            q_total > 0 and q_approved == q_total and q_review == 0,
            q_total > 0,
            f"{q_total} saved · {q_approved} approved · {q_review} awaiting review",
        )),
        ("3 · Counterfactual questions", progress_state(
            pair_q_approved > 0 and pair_q_review == 0,
            pair_q_total > 0,
            f"{pair_q_total} saved · {pair_q_approved} approved and validated · {pair_q_review} awaiting review",
        )),
        ("4 · Gemini evaluation", progress_state(
            actual_individual_attempts > 0 or actual_pair_attempts > 0,
            False,
            f"{actual_individual_attempts} individual attempts · {actual_pair_attempts} paired attempts",
        )),
    ]
    for label, status_html in stage_rows:
        left, right = st.columns([1, 3])
        with left:
            st.markdown(f"**{label}**")
        with right:
            st.markdown(status_html, unsafe_allow_html=True)

    st.markdown("### Evaluation activity")
    eval_cols = st.columns(2, gap="medium")
    with eval_cols[0]:
        if actual_individual_attempts and LOGGING_READY:
            metrics = compute_metrics(individual_results)
            kpi("Individual evaluation", f"{metrics['attempts']} attempts", f"Successful: {metrics['successful']} · API errors: {metrics['api_failures']}")
        else:
            kpi("Individual evaluation", "Not run yet", "No individual Gemini results recorded")
    with eval_cols[1]:
        if actual_pair_attempts and PAIR_EVAL_READY:
            metrics = compute_pair_metrics(pair_results)
            kpi("Counterfactual evaluation", f"{metrics['attempts']} attempts", f"Successful: {metrics['successful']} · System errors: {metrics['system_errors']}")
        else:
            kpi("Counterfactual evaluation", "Not run yet", "No paired Gemini results recorded")

    st.caption(
        "These figures describe records already saved in the project database. "
        "Opening the Overview does not generate images, create questions, or call Gemini."
    )

    with st.expander("Open a workspace", expanded=False):
        st.caption("Choose a workspace from the sidebar, or use one of these shortcuts.")
        nav_cols = st.columns(4, gap="small")
        shortcuts = [
            ("Dataset Studio", "Dataset Studio"),
            ("Question Studio", "Question Studio"),
            ("Model Evaluation", "Model Evaluation"),
            ("Counterfactual Testing", "Counterfactual Testing"),
        ]
        for col, (label, page) in zip(nav_cols, shortcuts):
            with col:
                st.button(
                    label,
                    use_container_width=True,
                    key=f"overview_shortcut_{page}",
                    on_click=go_to_page,
                    args=(page,),
                )


def render_dataset_studio(
    metadata_rows: list[dict[str, Any]],
    approval_map: dict[str, dict[str, Any]],
) -> None:
    page_header(
        "Dataset Studio",
        "Generate, validate and explore synthetic warehouse scenes.",
        "DATA ENGINE",
    )
    show_backend_warning()

    type_counts = count_types(metadata_rows)
    cols = st.columns(4, gap="medium")
    metrics = [
        ("Total images", len(metadata_rows)),
        ("Workers", type_counts["worker"]),
        ("Forklifts", type_counts["forklift"]),
        ("Counterfactual pairs", get_pair_count(metadata_rows)),
    ]
    for col, (label, value) in zip(cols, metrics):
        with col:
            kpi(label, value)

    st.markdown("### Generate warehouse scenes")
    with st.container(border=True):
        generation_type = st.radio(
            "Generation type",
            ["Independent scenes", "Counterfactual pairs"],
            horizontal=True,
            key="generation_type",
        )
        c1, c2, c3 = st.columns([1, 1, 1])
        with c1:
            count = st.number_input(
                "Number of scenes / pairs",
                min_value=1,
                max_value=100,
                value=5,
                step=1,
                key="generation_count",
            )
        with c2:
            seed = st.number_input(
                "Random seed",
                min_value=0,
                max_value=2_000_000_000,
                value=100,
                step=1,
                key="generation_seed",
            )
        with c3:
            st.markdown("<div style='height:1.8rem'></div>", unsafe_allow_html=True)
            st.caption("Existing image IDs are preserved; new IDs are allocated by the generator.")

        generate_label = (
            "Generate counterfactual pairs" if generation_type == "Counterfactual pairs"
            else "Generate independent scenes"
        )
        if st.button(
            generate_label,
            type="primary",
            use_container_width=True,
            disabled=not GENERATOR_READY,
            key="generate_dataset_button",
        ):
            progress = st.progress(0, text="Preparing dataset generation…")
            generation_done = False
            try:
                if generation_type == "Independent scenes":
                    generated, report = generate_dataset(count=int(count), seed=int(seed))
                    progress.progress(85, text="Syncing validation status…")
                    fresh_meta = read_metadata()
                    sync_images_with_approval_database(fresh_meta)
                    sync_validation_status_from_report(fresh_meta, report, paired_only=False)
                    progress.progress(100, text="Generation and validation completed.")
                    if report.get("passed"):
                        notice = {
                            "level": "success",
                            "message": f"Generated {generated} scene(s). Dataset validation passed.",
                            "title": "Validation report",
                            "details": report,
                        }
                    else:
                        notice = {
                            "level": "error",
                            "message": f"Generated {generated} scene(s), but validation reported issues.",
                            "title": "Validation report",
                            "details": report,
                        }
                else:
                    result = generate_paired_dataset(pair_count=int(count), seed=int(seed))
                    progress.progress(85, text="Syncing paired validation status…")
                    fresh_meta = read_metadata()
                    sync_images_with_approval_database(fresh_meta)
                    paired_report = run_paired_dataset_validation()
                    sync_validation_status_from_report(fresh_meta, paired_report, paired_only=True)
                    progress.progress(100, text="Paired generation and validation completed.")
                    generated_pairs = result.get("pairs_generated", 0)
                    notice = {
                        "level": "success" if paired_report.get("passed") else "error",
                        "message": (
                            f"Generated {generated_pairs} counterfactual pair(s). "
                            + ("Paired validation passed." if paired_report.get("passed") else "Paired validation found issues.")
                        ),
                        "title": "Paired generation report",
                        "details": {"generation": result, "validation": paired_report},
                    }
                st.session_state["last_generation_notice"] = notice
                generation_done = True
            except Exception as exc:
                progress.empty()
                st.error(f"Generation failed: {exc}")
                with st.expander("Troubleshooting"):
                    st.write("Confirm that generated PNG assets exist in image-generator/assets.")
                    st.code("python test_renderer.py", language="powershell")
            if generation_done:
                st.rerun()

        notice = st.session_state.get("last_generation_notice")
        if notice:
            if notice["level"] == "success":
                st.success(notice["message"])
            else:
                st.error(notice["message"])
            st.caption("New images are registered as 'Needs review' and appear in the gallery below.")
            with st.expander(notice["title"], expanded=True):
                st.json(notice["details"])
            if st.button("Dismiss generation report", key="dismiss_generation_notice"):
                st.session_state.pop("last_generation_notice", None)
                st.rerun()

    st.markdown("### Dataset validation")
    v1, v2 = st.columns(2, gap="medium")
    with v1:
        with st.container(border=True):
            st.markdown("**Validate all images**")
            st.caption("Checks generated images against their JSON metadata and updates approval eligibility.")
            if st.button(
                "Run image and metadata validation",
                use_container_width=True,
                disabled=not GENERATOR_READY,
                key="run_dataset_validation",
            ):
                try:
                    report = run_dataset_validation()
                    sync_summary = sync_validation_status_from_report(metadata_rows, report, paired_only=False)
                    st.session_state["last_validation_notice"] = {
                        "level": "success" if report.get("passed") else "error",
                        "message": (
                            f"Dataset validation {'passed' if report.get('passed') else 'found issues'}. "
                            f"DB synced: {sync_summary['passed']} passed, {sync_summary['failed']} failed."
                        ),
                        "details": report,
                    }
                    st.rerun()
                except Exception as exc:
                    st.error(f"Validation failed: {exc}")
    with v2:
        with st.container(border=True):
            st.markdown("**Validate counterfactual pairs**")
            st.caption("Checks inside/outside pair structure, worker-zone transitions, and approval eligibility.")
            if st.button(
                "Run paired validation",
                use_container_width=True,
                disabled=not GENERATOR_READY,
                key="run_paired_validation",
            ):
                try:
                    report = run_paired_dataset_validation()
                    sync_summary = sync_validation_status_from_report(metadata_rows, report, paired_only=True)
                    st.session_state["last_validation_notice"] = {
                        "level": "success" if report.get("passed") else "error",
                        "message": (
                            f"Paired validation {'passed' if report.get('passed') else 'found issues'}. "
                            f"DB synced: {sync_summary['passed']} passed, {sync_summary['failed']} failed."
                        ),
                        "details": report,
                    }
                    st.rerun()
                except Exception as exc:
                    st.error(f"Paired validation failed: {exc}")

    val_notice = st.session_state.get("last_validation_notice")
    if val_notice:
        if val_notice["level"] == "success":
            st.success(val_notice["message"])
        else:
            st.error(val_notice["message"])
        with st.expander("Latest validation details", expanded=False):
            st.json(val_notice["details"])

    st.markdown("### Generated image gallery")
    if not metadata_rows:
        st.info("No generated images found yet. Generate a dataset above to populate the gallery.")
        return

    status_counts = Counter(
        (approval_map.get(image_id_of(m)) or {}).get("approval_status", "not_registered")
        for m in metadata_rows
    )
    val_counts = Counter(validation_status_of(m, approval_map) for m in metadata_rows)

    summary_parts = [
        f"Needs review: {status_counts['needs_review']}",
        f"Approved: {status_counts['approved']}",
        f"Rejected: {status_counts['rejected']}",
        f"Regeneration requested: {status_counts['regeneration_requested']}",
        f"Validated: {val_counts['passed']}/{len(metadata_rows)}",
    ]
    if status_counts["not_registered"]:
        summary_parts.append(f"Not registered (image file missing): {status_counts['not_registered']}")
    st.caption(" · ".join(summary_parts))

    if val_counts["pending"] > 0:
        b_col1, b_col2 = st.columns([2, 1])
        with b_col1:
            st.info(
                f"{val_counts['pending']} image(s) still have 'pending' validation status and cannot be approved until validated."
            )
        with b_col2:
            if st.button("Validate & sync pending images", use_container_width=True, key="sync_pending_validation"):
                report = run_dataset_validation() if GENERATOR_READY else {"passed": True}
                sync_summary = sync_validation_status_from_report(metadata_rows, report, paired_only=False)
                st.session_state["last_validation_notice"] = {
                    "level": "success" if sync_summary["failed"] == 0 else "error",
                    "message": f"Validation synced: {sync_summary['passed']} passed, {sync_summary['failed']} failed.",
                    "details": report,
                }
                st.rerun()

    f1, f2, f3 = st.columns([2, 1, 1], gap="medium")
    with f1:
        filter_text = st.text_input(
            "Search image ID or pair ID",
            placeholder="e.g. warehouse_012",
            key="gallery_search",
        )
    with f2:
        status_choice = st.selectbox(
            "Approval status",
            list(STATUS_FILTER_OPTIONS),
            index=1,
            key="gallery_status_filter",
        )
    with f3:
        mode = st.selectbox("Scene type", SCENE_FILTER_OPTIONS, key="gallery_scene_type")

    wanted_status = STATUS_FILTER_OPTIONS[status_choice]
    needle = filter_text.strip().lower()

    filtered_units: list[dict[str, Any]] = []
    for unit in build_gallery_units(metadata_rows):
        has_pair_id = bool(unit["pair_id"])
        if mode == "Independent" and has_pair_id:
            continue
        if mode == "Counterfactual pairs" and not has_pair_id:
            continue
        if needle:
            haystack = [str(unit["pair_id"] or "")] + [image_id_of(s) for s in unit["scenes"]]
            if not any(needle in text.lower() for text in haystack):
                continue
        if wanted_status is not None:
            if filter_bucket(unit_status(unit, approval_map)) != wanted_status:
                continue
        filtered_units.append(unit)

    shown_scenes = sum(len(unit["scenes"]) for unit in filtered_units)
    st.caption(f"Showing {shown_scenes} of {len(metadata_rows)} scenes")

    if not filtered_units:
        if wanted_status == "needs_review" and not needle and mode == "All scenes":
            st.info(
                "No images are waiting for review. Choose another approval status, "
                "or 'All images', to browse the full dataset."
            )
        else:
            st.info("No images match the selected filters. Adjust the search text, approval status or scene type.")
        return

    single_units = [u for u in filtered_units if u["kind"] == "single"]
    pair_units = [u for u in filtered_units if u["kind"] == "pair"]

    if single_units:
        if pair_units:
            st.markdown("#### Individual scenes")
        gallery_cols = st.columns(3, gap="medium")
        for idx, unit in enumerate(single_units):
            with gallery_cols[idx % 3]:
                render_image_card(unit["scene"], approval_map)

    if pair_units:
        if single_units:
            st.markdown("#### Counterfactual pairs")
        for unit in pair_units:
            render_pair_card(unit, approval_map)

    # Clear next-step guidance after Dataset Studio
    approved_pairs_ready = [
        u for u in build_gallery_units(metadata_rows)
        if u["kind"] == "pair"
        and unit_status(u, approval_map) == "approved"
        and pair_validation_status(u["inside"], u["outside"], approval_map) == "passed"
    ]
    if approved_pairs_ready or status_counts["approved"] > 0:
        st.markdown("---")
        n1, n2 = st.columns(2, gap="medium")
        with n1:
            if status_counts["approved"] > 0:
                st.button(
                    "Next: Author questions in Question Studio",
                    use_container_width=True,
                    key="ds_next_qs",
                    on_click=go_to_page,
                    args=("Question Studio",),
                )
        with n2:
            if approved_pairs_ready:
                st.button(
                    f"Next: Counterfactual Testing ({len(approved_pairs_ready)} approved pair(s))",
                    type="primary",
                    use_container_width=True,
                    key="ds_next_cf",
                    on_click=go_to_page,
                    args=("Counterfactual Testing",),
                )


QUESTION_APPROVAL_FILTERS: dict[str, str | None] = {
    "All": None,
    "Needs review": "needs_review",
    "Approved": "approved",
    "Rejected": "rejected",
}
QUESTION_VALIDATION_FILTERS: dict[str, str | None] = {
    "All": None,
    "Passed": "passed",
    "Failed": "failed",
    "Pending": "pending",
}
QUESTION_MODE_FILTERS: dict[str, str | None] = {
    "All": None,
    "Visual (Gemini)": "visual",
    "Metadata-only (diagnostic)": "metadata_only",
}


def render_question_studio(
    metadata_rows: list[dict[str, Any]],
    approval_map: dict[str, dict[str, Any]] | None = None,
) -> None:
    page_header(
        "Question Studio",
        "Generate, automatically validate, version, and review persistent benchmark questions.",
        "BENCHMARK AUTHORING",
    )
    if not QUESTIONS_READY or not LOGGING_READY:
        st.error("Question-generation or validation modules could not be imported.")
        if QUESTIONS_ERROR:
            st.code(QUESTIONS_ERROR)
        if LOGGING_ERROR:
            st.code(LOGGING_ERROR)
        return

    if not metadata_rows:
        st.info("No generated warehouse scenes found yet. Create scenes in Dataset Studio first.")
        return

    try:
        fresh_map = load_approval_map()
    except Exception as exc:
        st.error(f"Could not read the approval database: {exc}")
        fresh_map = approval_map or {}

    with st.spinner("Checking approved and validated images…"):
        try:
            eligible, excluded = check_individual_eligibility(
                metadata_rows,
                fresh_map,
                image_path_fn=image_path_for,
            )
        except Exception as exc:
            st.error(f"Image eligibility check failed: {exc}")
            return

    if excluded:
        with st.expander(f"Excluded images ({len(excluded)}) — must be approved and validated"):
            st.dataframe(
                pd.DataFrame(excluded).rename(
                    columns={
                        "image_id": "Image",
                        "pair_id": "Pair",
                        "variant": "Variant",
                        "reason": "Reason",
                    }
                ),
                use_container_width=True,
                hide_index=True,
            )

    if not eligible:
        st.warning(
            "No approved and validated images are available. "
            "Approve valid images in Dataset Studio before generating questions."
        )
        return

    scenes_by_id = {image_id_of(m): m for m in metadata_rows if image_id_of(m)}
    eligible_ids = [image_id_of(m) for m in eligible]

    try:
        bank_summary = get_question_approval_summary()
    except Exception as exc:
        st.error(f"Could not read question database: {exc}")
        return

    st.caption(
        f"Question bank (all images): {bank_summary['total']} total · "
        f"{bank_summary['approved']} approved · "
        f"{bank_summary['needs_review']} needs review · "
        f"{bank_summary['rejected']} rejected · "
        f"{bank_summary['validation_failed']} failed validation · "
        f"{bank_summary['ready_for_evaluation']} ready for Gemini evaluation"
    )

    selected = st.selectbox(
        "Select approved & validated image",
        eligible_ids,
        key="question_scene_select",
    )
    scene_meta = next(m for m in eligible if image_id_of(m) == selected)
    image_path = image_path_for(scene_meta)

    col_preview, col_gen = st.columns([1.2, 1.8], gap="large")
    with col_preview:
        if image_path:
            st.image(str(image_path), caption=selected, use_container_width=True)
        else:
            st.warning("Image file missing for this scene.")
    with col_gen:
        st.markdown("**Generate & validate questions**")
        st.caption(
            "Generates object-counting and spatial questions (keeping metadata-only "
            "diagnostic questions separate), validates them automatically, and saves "
            "them to SQLite. Unchanged approved questions are preserved; changed "
            "questions create a new version and return to review."
        )
        g1, g2 = st.columns(2, gap="small")
        with g1:
            if st.button(
                "Generate & save questions",
                type="primary",
                use_container_width=True,
                key="generate_save_questions_one",
            ):
                try:
                    scene = load_scene(Path(scene_meta["_metadata_file"]))
                    generated = generate_questions(scene)
                    report = save_generated_questions(
                        selected,
                        generated,
                        scene,
                        is_image_validated=True,
                    )
                    st.session_state["last_question_gen_notice"] = {
                        "level": "warning" if report["invalid_count"] else "success",
                        "message": (
                            f"{selected}: {report['total']} question(s) processed — "
                            f"{report['created']} created, {report['versioned']} new version(s), "
                            f"{report['unchanged']} unchanged. "
                            f"Validation: {report['valid_count']} passed, {report['invalid_count']} failed."
                        ),
                    }
                except Exception as exc:
                    st.session_state["last_question_gen_notice"] = {
                        "level": "error",
                        "message": f"Question generation failed for {selected}: {exc}",
                    }
                st.rerun()
        with g2:
            if st.button(
                "Generate for all eligible images",
                use_container_width=True,
                key="generate_save_questions_all",
            ):
                totals = {"created": 0, "versioned": 0, "unchanged": 0, "valid": 0, "invalid": 0, "errors": []}
                for item in eligible:
                    iid = image_id_of(item)
                    try:
                        sc = load_scene(Path(item["_metadata_file"]))
                        gen = generate_questions(sc)
                        rep = save_generated_questions(iid, gen, sc, is_image_validated=True)
                        totals["created"] += rep["created"]
                        totals["versioned"] += rep["versioned"]
                        totals["unchanged"] += rep["unchanged"]
                        totals["valid"] += rep["valid_count"]
                        totals["invalid"] += rep["invalid_count"]
                    except Exception as exc:
                        totals["errors"].append(f"{iid}: {exc}")
                msg = (
                    f"Processed {len(eligible)} eligible image(s): "
                    f"{totals['created']} created, {totals['versioned']} new version(s), "
                    f"{totals['unchanged']} unchanged "
                    f"({totals['valid']} passed validation, {totals['invalid']} failed)."
                )
                if totals["errors"]:
                    msg += f" Errors: {'; '.join(totals['errors'][:3])}"
                st.session_state["last_question_gen_notice"] = {
                    "level": "warning" if totals["errors"] or totals["invalid"] else "success",
                    "message": msg,
                }
                st.rerun()

        q_notice = st.session_state.get("last_question_gen_notice")
        if q_notice:
            level = q_notice.get("level", "info")
            if level == "success":
                st.success(q_notice["message"])
            elif level == "warning":
                st.warning(q_notice["message"])
            else:
                st.error(q_notice["message"])

    st.markdown("### Saved questions & review")
    scope = st.radio(
        "Scope",
        ["Selected image", "All saved questions"],
        horizontal=True,
        key="qs_scope",
    )
    scope_image_id = selected if scope == "Selected image" else None
    summary = get_question_approval_summary(image_id=scope_image_id)

    k1, k2, k3, k4 = st.columns(4, gap="medium")
    with k1:
        kpi("Saved questions", summary["total"], f"Visual: {summary['visual']} · Metadata-only: {summary['metadata_only']}")
    with k2:
        kpi("Ready for evaluation", summary["ready_for_evaluation"], "Approved + valid + visual")
    with k3:
        kpi("Needs review", summary["needs_review"], f"Approved: {summary['approved']} · Rejected: {summary['rejected']}")
    with k4:
        kpi("Failed validation", summary["validation_failed"], f"Passed: {summary['validation_passed']} · Pending: {summary['validation_pending']}")

    if summary["total"] == 0:
        st.info("No saved questions yet for this selection. Click 'Generate & save questions' above.")
        return

    if summary["validation_failed"] > 0:
        st.error(
            f"{summary['validation_failed']} question(s) failed automatic validation. "
            "Invalid questions cannot be approved."
        )
    elif summary["validation_passed"] == summary["total"]:
        st.success("All saved questions in this scope passed automatic validation.")

    if scope == "Selected image":
        if st.button(
            f"Approve all valid visual questions for {selected}",
            key="qs_approve_all_valid_visual",
            disabled=summary["validation_passed"] == 0,
        ):
            try:
                res = approve_valid_questions_for_image(selected, visual_only=True)
                st.session_state["last_question_gen_notice"] = {
                    "level": "success",
                    "message": (
                        f"Approved {res['approved']} valid visual question(s) for {selected} "
                        f"({res['already_approved']} already approved, {res['skipped_invalid']} invalid skipped)."
                    ),
                }
            except Exception as exc:
                st.session_state["last_question_gen_notice"] = {
                    "level": "error",
                    "message": f"Bulk approval failed: {exc}",
                }
            st.rerun()

    f1, f2, f3 = st.columns(3, gap="medium")
    with f1:
        approval_choice = st.selectbox(
            "Filter by approval status",
            list(QUESTION_APPROVAL_FILTERS),
            key="qs_filter_approval",
        )
    with f2:
        validation_choice = st.selectbox(
            "Filter by validation status",
            list(QUESTION_VALIDATION_FILTERS),
            key="qs_filter_validation",
        )
    with f3:
        mode_choice = st.selectbox(
            "Filter by evaluation mode",
            list(QUESTION_MODE_FILTERS),
            key="qs_filter_mode",
        )

    filtered_questions = get_questions(
        image_id=scope_image_id,
        approval_status=QUESTION_APPROVAL_FILTERS[approval_choice],
        validation_status=QUESTION_VALIDATION_FILTERS[validation_choice],
        evaluation_mode=QUESTION_MODE_FILTERS[mode_choice],
    )

    st.caption(f"Showing {len(filtered_questions)} of {summary['total']} saved question(s)")

    if not filtered_questions:
        st.info("No saved questions match the selected filters.")
        return

    table_df = pd.DataFrame(
        [
            {
                "Question ID": q["question_id"],
                "Image ID": q["image_id"],
                "Version": f"v{q['question_version']}",
                "Question": q["question_text"],
                "Reference Answer": str(q["answer"]),
                "Category": q.get("category"),
                "Style": q.get("question_style"),
                "Mode": q.get("evaluation_mode"),
                "Validation": q.get("validation_status"),
                "Approval": q.get("approval_status"),
                "Updated": str(q.get("updated_at") or "")[:19].replace("T", " "),
            }
            for q in filtered_questions
        ]
    )
    st.dataframe(table_df, use_container_width=True, hide_index=True)
    st.download_button(
        "Download filtered questions as JSON",
        data=json.dumps(
            [
                {k: v for k, v in q.items() if k != "parsed_data"}
                for q in filtered_questions
            ],
            indent=2,
            default=str,
        ),
        file_name=f"{selected if scope_image_id else 'all'}_questions.json",
        mime="application/json",
        key="download_questions_json",
    )

    st.markdown("### Question review cards")
    for q in filtered_questions:
        qid = q["question_id"]
        q_ver = q["question_version"]
        val_status = q.get("validation_status", "pending")
        app_status = q.get("approval_status", "needs_review")
        mode = q.get("evaluation_mode", "visual")
        is_valid = val_status == "passed"
        q_key = f"{qid}_v{q_ver}"

        with st.container(border=True):
            top_left, top_right = st.columns([3, 1.4])
            with top_left:
                mode_label = (
                    "Visual (sent to Gemini)"
                    if mode == "visual"
                    else "Metadata-only (diagnostic · never sent to Gemini)"
                )
                st.markdown(f"**{qid}** · `v{q_ver}`")
                st.caption(
                    f"Image: {q['image_id']} · Category: {q.get('category')} · "
                    f"Style: {q.get('question_style')} · Mode: {mode_label}"
                )
            with top_right:
                st.caption(f"Updated: {str(q.get('updated_at') or '')[:19].replace('T', ' ')} UTC")

            st.markdown(f"**Question:** {q['question_text']}")
            st.markdown(f"**Reference answer:** `{q['answer']}`")

            b_val, b_app = st.columns(2)
            with b_val:
                if val_status == "passed":
                    st.success("Validation: Passed")
                elif val_status == "failed":
                    st.error("Validation: Failed")
                else:
                    st.warning("Validation: Pending")
                if q.get("validation_errors"):
                    for err in q["validation_errors"]:
                        st.caption(f"• {err}")
            with b_app:
                if app_status == "approved":
                    st.success("Approval: Approved")
                elif app_status == "rejected":
                    st.error("Approval: Rejected")
                else:
                    st.warning("Approval: Needs review")
                if q.get("review_notes"):
                    st.caption(f"Notes: {q['review_notes']}")

            if not is_valid:
                st.caption("Invalid or unvalidated questions cannot be approved.")

            a1, a2, a3 = st.columns(3, gap="small")
            with a1:
                if st.button(
                    "Approve",
                    key=f"q-approve-{q_key}",
                    type="primary",
                    use_container_width=True,
                    disabled=(not is_valid) or (app_status == "approved"),
                ):
                    try:
                        update_question_approval(qid, "approved", expected_version=q_ver)
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Could not approve question: {exc}")
            with a2:
                if st.button(
                    "Reject",
                    key=f"q-reject-{q_key}",
                    use_container_width=True,
                    disabled=(app_status == "rejected"),
                ):
                    try:
                        update_question_approval(qid, "rejected", expected_version=q_ver)
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Could not reject question: {exc}")
            with a3:
                if st.button(
                    "Return for review",
                    key=f"q-review-{q_key}",
                    use_container_width=True,
                    disabled=(app_status == "needs_review"),
                ):
                    try:
                        update_question_approval(qid, "needs_review", expected_version=q_ver)
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Could not return question for review: {exc}")

            with st.expander("Edit & create new version"):
                st.caption(
                    "Editing creates a new version, re-validates against scene metadata, "
                    "and resets approval to 'Needs review' (never overwriting an approved version)."
                )
                edited_text = st.text_input(
                    "Question text",
                    value=q["question_text"],
                    key=f"q-edit-text-{q_key}",
                )
                edited_answer_raw = st.text_input(
                    "Reference answer",
                    value="" if q.get("answer") is None else str(q.get("answer")),
                    key=f"q-edit-ans-{q_key}",
                )
                if st.button("Save as new version", key=f"q-save-ver-{q_key}"):
                    parsed_answer: Any = edited_answer_raw.strip()
                    if q.get("category") == "object_counting":
                        try:
                            parsed_answer = int(parsed_answer)
                        except ValueError:
                            pass
                    q_scene_meta = scenes_by_id.get(q["image_id"])
                    loaded_scene = None
                    if q_scene_meta and q_scene_meta.get("_metadata_file"):
                        loaded_scene = load_scene(Path(q_scene_meta["_metadata_file"]))
                    try:
                        outcome = update_question_content(
                            qid,
                            question_text=edited_text,
                            reference_answer=parsed_answer,
                            scene=loaded_scene,
                        )
                        if outcome["action"] == "unchanged":
                            st.info("No changes detected; existing version preserved.")
                        else:
                            st.rerun()
                    except Exception as exc:
                        st.error(f"Could not save new version: {exc}")

            with st.expander("Version history"):
                versions = get_question_versions(qid)
                if versions:
                    st.dataframe(
                        pd.DataFrame(
                            [
                                {
                                    "Version": f"v{v['question_version']}",
                                    "Question": v["question_text"],
                                    "Answer": str(v["answer"]),
                                    "Validation": v["validation_status"],
                                    "Approval": v["approval_status"],
                                    "Updated": str(v["updated_at"])[:19].replace("T", " "),
                                }
                                for v in versions
                            ]
                        ),
                        use_container_width=True,
                        hide_index=True,
                    )

    if bank_summary.get("ready_for_evaluation", 0) > 0:
        st.markdown("---")
        st.button(
            f"Next: Evaluate {bank_summary['ready_for_evaluation']} approved visual question(s) in Model Evaluation",
            type="primary",
            key="qs_next_eval",
            on_click=go_to_page,
            args=("Model Evaluation",),
        )


def _reason_group(reason: str) -> str:
    import re
    text = re.sub(r"'[^']*'", "'…'", reason)
    return text.split(":")[0].split("(")[0].strip()


def _clear_eval_selection() -> None:
    st.session_state["eval_selected_ids"] = []


def _select_all_eval(option_ids: list[str]) -> None:
    st.session_state["eval_selected_ids"] = list(option_ids)


def _metric_text(value: float | None) -> str:
    return "—" if value is None else f"{value:.1f}%"


def render_run_metrics(metrics: dict[str, Any]) -> None:
    row1 = st.columns(4, gap="medium")
    for col, (label, value, note) in zip(row1, [
        ("Attempted", metrics["attempts"], "Questions sent"),
        ("Correct", metrics["correct"], ""),
        ("Incorrect", metrics["incorrect"], ""),
        ("Uncertain", metrics["uncertain"], "Model gave no usable answer"),
    ]):
        with col:
            kpi(label, value, note)
    row2 = st.columns(4, gap="medium")
    for col, (label, value, note) in zip(row2, [
        ("API failures", metrics["api_failures"], "System errors, not model mistakes"),
        ("Strict accuracy", _metric_text(metrics["strict_accuracy"]), "Correct / successful responses"),
        ("Answered accuracy", _metric_text(metrics["answered_accuracy"]), "Correct / (correct + incorrect)"),
        ("Coverage", _metric_text(metrics["coverage"]), "Usable answers / successful responses"),
    ]):
        with col:
            kpi(label, value, note)


RESULT_TABLE_COLUMNS = [
    "timestamp", "image_id", "question_id", "question_version", "category",
    "question", "reference_answer", "model_answer", "normalized_answer",
    "question_style", "evaluation_mode",
    "outcome", "error_type", "error_message", "retry_count", "latency_ms", "model_name",
]


def render_result_inspector(results: list[dict[str, Any]], default_run_id: str | None) -> None:
    individual = [r for r in results if (r.get("suite") or "individual") == "individual"]
    if not individual:
        st.info("No saved individual evaluation results yet.")
        return

    runs: dict[str, str] = {}
    for record in individual:
        run = record.get("run_id") or "(no run id)"
        stamp = str(record.get("timestamp") or "")
        runs[run] = max(runs.get(run, ""), stamp)
    run_ids = sorted(runs, key=lambda r: runs[r], reverse=True)
    if default_run_id in run_ids:
        run_ids.remove(default_run_id)
        run_ids.insert(0, default_run_id)

    c1, c2, c3 = st.columns([2, 1, 1], gap="medium")
    with c1:
        run_id = st.selectbox(
            "Evaluation run",
            run_ids,
            format_func=lambda r: f"{r[:8]}… · {runs[r][:19].replace('T', ' ')} UTC" if len(r) > 12 else r,
            key="inspect_run_id",
        )
    run_rows = [r for r in individual if (r.get("run_id") or "(no run id)") == run_id]
    with c2:
        image_choice = st.selectbox(
            "Image", ["All images"] + sorted({str(r.get("image_id")) for r in run_rows}),
            key="inspect_image_id",
        )
    with c3:
        outcome_choice = st.selectbox(
            "Outcome", ["All", "correct", "incorrect", "uncertain", "api_error"],
            key="inspect_outcome",
        )

    shown = [
        r for r in run_rows
        if (image_choice == "All images" or str(r.get("image_id")) == image_choice)
        and (outcome_choice == "All" or r.get("outcome") == outcome_choice)
    ]
    render_run_metrics(compute_metrics([r for r in run_rows if image_choice in ("All images", str(r.get("image_id")))]))

    df = pd.DataFrame(shown)
    if df.empty:
        st.info("No records match the selected filters.")
        return
    columns = [c for c in RESULT_TABLE_COLUMNS if c in df.columns]
    st.dataframe(df[columns], use_container_width=True, hide_index=True)

    st.markdown("**Per-image summary (this run)**")
    per_image = []
    for image_id in sorted({str(r.get("image_id")) for r in run_rows}):
        m = compute_metrics([r for r in run_rows if str(r.get("image_id")) == image_id])
        per_image.append({
            "Image": image_id, "Attempted": m["attempts"], "Correct": m["correct"],
            "Incorrect": m["incorrect"], "Uncertain": m["uncertain"], "API failures": m["api_failures"],
            "Strict accuracy (%)": None if m["strict_accuracy"] is None else round(m["strict_accuracy"], 1),
        })
    st.dataframe(pd.DataFrame(per_image), use_container_width=True, hide_index=True)


def render_model_evaluation(metadata_rows: list[dict[str, Any]]) -> None:
    page_header(
        "Model Evaluation",
        "Run visual benchmark questions against Gemini for one or many approved images.",
        "MODEL BENCHMARKING",
    )
    if not EVALUATION_READY or not QUESTIONS_READY:
        st.error("Evaluation components are not ready. Check the dependencies and API key.")
        if not EVALUATION_READY:
            st.code(EVALUATION_ERROR)
        if not QUESTIONS_READY:
            st.code(QUESTIONS_ERROR)
        return
    if not metadata_rows:
        st.info("Generate scenes before running model evaluation.")
        return

    with st.spinner("Checking eligibility (approval, files and live automatic validation)…"):
        try:
            fresh_map = load_approval_map()
            eligible, excluded = check_individual_eligibility(
                metadata_rows, fresh_map, image_path_fn=image_path_for,
            )
        except Exception as exc:
            st.error(f"Eligibility check failed: {exc}")
            return

    eligible_ids = [image_id_of(s) for s in eligible]
    scenes_by_id = {image_id_of(s): s for s in eligible}

    k1, k2, k3 = st.columns(3, gap="medium")
    with k1:
        kpi("Eligible images", len(eligible_ids), "Approved, validated, file present")
    with k2:
        kpi("Excluded images", len(excluded), "Listed below with reasons")
    with k3:
        kpi("Model", MODEL_NAME, "Gemini")

    if excluded:
        reason_counts = Counter(_reason_group(e["reason"]) for e in excluded)
        with st.expander(f"Excluded images ({len(excluded)}) and reasons"):
            st.dataframe(
                pd.DataFrame(
                    [{"Reason": reason, "Images": count} for reason, count in reason_counts.most_common()]
                ),
                use_container_width=True, hide_index=True,
            )
            st.dataframe(
                pd.DataFrame(excluded).rename(columns={
                    "image_id": "Image", "pair_id": "Pair", "variant": "Variant", "reason": "Reason",
                }),
                use_container_width=True, hide_index=True,
            )

    if not eligible_ids:
        st.warning(
            "No images are eligible for evaluation yet. Approve validated images in "
            "Dataset Studio (both variants for counterfactual pairs)."
        )
        render_result_inspector(
            [r for r in read_results()], st.session_state.get("last_eval_run_id")
        )
        return

    current = st.session_state.get("eval_selected_ids", [])
    st.session_state["eval_selected_ids"] = [i for i in current if i in scenes_by_id]

    b1, b2, _ = st.columns([1, 1, 3])
    with b1:
        st.button("Select all eligible images", on_click=_select_all_eval,
                  args=(eligible_ids,), use_container_width=True, key="eval_select_all")
    with b2:
        st.button("Clear selection", on_click=_clear_eval_selection,
                  use_container_width=True, key="eval_clear")

    selected_ids = st.multiselect(
        "Images to evaluate", eligible_ids, key="eval_selected_ids",
        help="Only approved, validated images appear here.",
    )

    plan: dict[str, dict[str, Any]] = {}
    plan_info: dict[str, Any] = {"expected_total": 0, "fingerprint": "", "breakdown": []}
    if selected_ids:
        plan_info = build_saved_evaluation_plan([scenes_by_id[i] for i in selected_ids])
        plan = plan_info["plan"]
    expected_questions = plan_info["expected_total"]

    s1, s2, s3, s4 = st.columns(4, gap="medium")
    with s1:
        kpi("Selected images", len(selected_ids))
    with s2:
        kpi("Expected questions", expected_questions, "Approved, valid visual only")
    with s3:
        kpi(
            "Unapproved / invalid skipped",
            sum(e.get("unapproved_count", 0) + e.get("invalid_count", 0) for e in plan.values()),
            "Approve in Question Studio",
        )
    with s4:
        kpi("Metadata-only questions", sum(e["metadata_only_count"] for e in plan.values()),
            "Excluded; never sent to Gemini")

    plan_problems = {i: e["error"] for i, e in plan.items() if e["error"]}
    if plan_problems:
        st.warning(
            f"{len(plan_problems)} selected image(s) have no runnable saved questions "
            "(generate and approve visual questions in Question Studio):"
        )
        st.dataframe(
            pd.DataFrame([{"Image": i, "Problem": p} for i, p in plan_problems.items()]),
            use_container_width=True, hide_index=True,
        )

    if selected_ids:
        with st.expander("Question breakdown per selected image", expanded=True):
            breakdown = pd.DataFrame(plan_info["breakdown"])
            if not breakdown.empty:
                shown = breakdown.rename(columns={
                    "image_id": "Image", "pair_id": "Pair", "variant": "Variant",
                    "object_counting": "Counting", "spatial_reasoning": "Spatial (visual)",
                    "other_visual": "Other visual", "sent_to_gemini": "Sent to Gemini",
                    "metadata_only_excluded": "Metadata-only (excluded)",
                    "unapproved_excluded": "Unapproved (excluded)",
                    "invalid_excluded": "Invalid (excluded)",
                    "problem": "Problem",
                })
                totals = {"Image": "TOTAL"}
                for column in (
                    "Counting",
                    "Spatial (visual)",
                    "Other visual",
                    "Sent to Gemini",
                    "Metadata-only (excluded)",
                    "Unapproved (excluded)",
                    "Invalid (excluded)",
                ):
                    if column in shown.columns:
                        totals[column] = int(shown[column].sum())
                st.dataframe(pd.concat([shown, pd.DataFrame([totals])], ignore_index=True),
                             use_container_width=True, hide_index=True)
                st.caption(f"Plan fingerprint {plan_info['fingerprint']} — the run is refused if its plan differs from this one.")
            question_rows = pd.DataFrame(planned_question_rows(plan))
            if not question_rows.empty:
                st.markdown("**Exact questions that will be sent**")
                st.dataframe(question_rows, use_container_width=True, hide_index=True)
                st.download_button(
                    "Download planned questions CSV",
                    data=question_rows.to_csv(index=False).encode("utf-8"),
                    file_name="visionguard_planned_questions.csv", mime="text/csv",
                )

        PREVIEW_LIMIT = 24
        with st.expander(f"Preview of selected images ({min(len(selected_ids), PREVIEW_LIMIT)} of {len(selected_ids)})",
                         expanded=len(selected_ids) <= 6):
            preview_cols = st.columns(4)
            for n, image_id in enumerate(selected_ids[:PREVIEW_LIMIT]):
                path = image_path_for(scenes_by_id[image_id])
                with preview_cols[n % 4]:
                    if path:
                        st.image(str(path), caption=image_id, use_container_width=True)
            if len(selected_ids) > PREVIEW_LIMIT:
                st.caption(f"Preview limited to the first {PREVIEW_LIMIT} images; all {len(selected_ids)} will be evaluated.")

    st.caption(
        "Evaluation loads saved, automatically validated, human-approved visual questions from "
        "SQLite (Question Studio) and never regenerates questions when a run starts. Keep this "
        "page open while a run is in progress; clicking other widgets restarts the page and interrupts the run."
    )

    with st.expander("Connection diagnostics (no secrets shown)"):
        st.caption("Checks DNS and TCP from the Python process that runs Streamlit.")
        if st.button("Run connection check", key="run_connection_check"):
            st.json(diagnose_connection())

    start = st.button(
        "Start Evaluation", type="primary", use_container_width=True,
        disabled=not selected_ids or expected_questions == 0, key="start_gemini_evaluation",
    )
    if start:
        try:
            fresh_map = load_approval_map()
            still_eligible, now_excluded = check_individual_eligibility(
                metadata_rows, fresh_map, image_path_fn=image_path_for, force=True,
            )
        except Exception as exc:
            st.error(f"Eligibility recheck failed. Evaluation was not started: {exc}")
            return
        still_ids = {image_id_of(s) for s in still_eligible}
        dropped = [i for i in selected_ids if i not in still_ids]
        if dropped:
            reasons = {e["image_id"]: e["reason"] for e in now_excluded}
            st.error(f"{len(dropped)} selected image(s) are no longer eligible and will NOT be evaluated:")
            st.dataframe(
                pd.DataFrame([{"Image": i, "Reason": reasons.get(i, "no longer eligible")} for i in dropped]),
                use_container_width=True, hide_index=True,
            )
        run_ids_final = [i for i in selected_ids if i in still_ids]
        fresh_info = build_saved_evaluation_plan([scenes_by_id[i] for i in run_ids_final])
        run_plan = fresh_info["plan"]
        previewed_subset = {i: plan[i] for i in run_ids_final if i in plan}
        expected_for_run = sum(len(e["tasks"]) for e in previewed_subset.values() if e.get("tasks") and not e.get("error"))
        expected_fp_for_run = plan_fingerprint(previewed_subset)
        image_paths = {i: image_path_for(scenes_by_id[i]) for i in run_ids_final}
        if not any(e["tasks"] and not e.get("error") for e in run_plan.values()):
            st.error("Nothing to evaluate after the eligibility recheck.")
            return

        run_id = new_run_id()
        st.session_state["last_eval_run_id"] = run_id
        overall = st.progress(0.0, text="Starting evaluation…")
        per_image_bar = st.progress(0.0, text="Waiting for the first image…")
        status_line = st.empty()

        def on_progress(event: dict[str, Any]) -> None:
            total = max(event["total"], 1)
            if event["type"] == "image_start":
                status_line.info(
                    f"Image {event['image_index']}/{event['n_images']} · {event['image_id']} "
                    f"({event['n_questions']} questions)"
                )
                per_image_bar.progress(0.0, text=f"{event['image_id']}: 0/{event['n_questions']} questions")
                overall.progress(event["done"] / total, text=f"Overall: {event['done']}/{event['total']} questions")
            else:
                per_image_bar.progress(
                    event["question_index"] / event["n_questions"],
                    text=f"{event['image_id']}: {event['question_index']}/{event['n_questions']} questions",
                )
                overall.progress(event["done"] / total, text=f"Overall: {event['done']}/{event['total']} questions")

        def ask(image_path: Path, question: str) -> dict[str, Any]:
            return ask_gemini_detailed(image_path, question)

        try:
            summary = run_individual_evaluation(
                run_plan, image_paths, model_name=MODEL_NAME, ask_fn=ask,
                run_id=run_id, progress_callback=on_progress,
                expected_total=expected_for_run, expected_fingerprint=expected_fp_for_run,
            )
        except PlanError as exc:
            st.error(f"Evaluation was NOT started: {exc} Review the updated breakdown above and start again.")
            return
        except Exception as exc:
            st.error(f"Evaluation stopped unexpectedly: {exc}. Attempts already made were saved.")
            return

        status_line.empty()
        st.session_state["last_eval_summary"] = {k: v for k, v in summary.items() if k != "records"}
        if summary["aborted"]:
            st.error(
                f"Run stopped early: {summary['abort_reason']}. "
                f"{summary['not_attempted']} question(s) were not attempted. "
                "Use the diagnostics above, then start a new run."
            )
        else:
            st.success(f"Evaluation completed. Run ID: {run_id}")
        if summary["log_failures"]:
            st.error(f"{len(summary['log_failures'])} result(s) could not be written to disk: "
                     + "; ".join(summary["log_failures"][:3]))

    summary = st.session_state.get("last_eval_summary")
    if summary:
        st.markdown("### Latest run")
        st.caption(
            f"Run ID: {summary['run_id']} · {summary['model_name']} · "
            f"{len(summary['images_run'])} image(s) · previewed {summary.get('previewed_questions')} · "
            f"planned {summary['planned_questions']} · "
            f"attempted {summary['attempted']}"
        )
        if summary["aborted"]:
            st.warning(f"This run stopped early: {summary['abort_reason']}.")
        render_run_metrics(summary["metrics"])

    st.markdown("### Inspect saved results")
    render_result_inspector(read_results(), st.session_state.get("last_eval_run_id"))


# ---------------------------------------------------------------------
# Stage 3: Counterfactual Testing (redesigned review cards + full workflow)
# ---------------------------------------------------------------------
def _render_pair_question_review_card(
    task: dict[str, Any],
    *,
    connection: Any,
    pair_id: str,
    inside_path: Path | None,
    outside_path: Path | None,
    pair_eligible: bool,
    pair_ineligible_reason: str | None,
    inside_scene: dict[str, Any],
    outside_scene: dict[str, Any],
    existing_history_for_q: list[dict[str, Any]],
) -> None:
    """Render one clean, well-aligned counterfactual question review card."""
    qid = task["pair_question_id"]
    q_ver = int(task.get("question_version") or 1)
    val_status = task.get("validation_status", "pending")
    app_status = task.get("approval_status", "needs_review")
    val_errors = task.get("validation_errors") or []
    updated_str = str(task.get("updated_at") or "")[:19].replace("T", " ")

    val_badge = _status_badge_html(f"Validation: {status_label(val_status)}", val_status)
    app_badge = _status_badge_html(f"Review: {status_label(app_status)}", app_status)

    with st.container(border=True):
        st.markdown(
            f"""
            <div class="vg-cf-head">
              <div>
                <div class="vg-cf-title">Pair Question · v{q_ver}</div>
                <div class="vg-cf-meta">
                  Pair: <code>{html.escape(pair_id)}</code> ·
                  Worker: <code>{html.escape(str(task.get('worker_id', '')))}</code> ·
                  Zone: <code>{html.escape(str(task.get('zone_id', '')))}</code> ·
                  Updated: {html.escape(updated_str)} UTC
                </div>
              </div>
              <div class="vg-cf-badges">
                {val_badge}
                {app_badge}
              </div>
            </div>
            <div class="vg-cf-qbox">
              <div class="vg-cf-label">Counterfactual Comparison Question</div>
              <p class="vg-cf-qtext">{html.escape(str(task.get('question_text', '')))}</p>
            </div>
            <div class="vg-cf-grid">
              <div class="vg-cf-cell">
                <div class="vg-cf-cell-label">Inside Reference</div>
                <div class="vg-cf-cell-val">{html.escape(str(task.get('inside_reference_answer', '')))}</div>
              </div>
              <div class="vg-cf-cell">
                <div class="vg-cf-cell-label">Outside Reference</div>
                <div class="vg-cf-cell-val">{html.escape(str(task.get('outside_reference_answer', '')))}</div>
              </div>
              <div class="vg-cf-cell">
                <div class="vg-cf-cell-label">Expected Transition</div>
                <div class="vg-cf-cell-val">{html.escape(str(task.get('expected_transition', '')))}</div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if val_errors:
            st.error("Validation issues: " + "; ".join(val_errors))
        if task.get("review_notes"):
            st.caption(f"Reviewer notes: {task['review_notes']}")
        if val_status != "passed":
            st.caption("Automatic validation must pass before this question can be approved or evaluated.")
        elif not pair_eligible and pair_ineligible_reason:
            st.caption(f"Approval / evaluation blocked: {pair_ineligible_reason}")

        # Aligned action bar: Approve | Reject | Return for Revision
        a1, a2, a3 = st.columns(3, gap="small")
        with a1:
            if st.button(
                "Approve",
                key=f"cf_approve_{qid}_v{q_ver}",
                type="primary",
                use_container_width=True,
                disabled=(
                    app_status == "approved"
                    or val_status != "passed"
                    or not pair_eligible
                ),
            ):
                try:
                    set_pair_question_approval(
                        connection, qid, "approved", expected_version=q_ver
                    )
                    connection.commit()
                    st.rerun()
                except Exception as exc:
                    connection.rollback()
                    st.error(f"Could not approve question: {exc}")
        with a2:
            if st.button(
                "Reject",
                key=f"cf_reject_{qid}_v{q_ver}",
                use_container_width=True,
                disabled=app_status == "rejected",
            ):
                try:
                    set_pair_question_approval(
                        connection, qid, "rejected", expected_version=q_ver
                    )
                    connection.commit()
                    st.rerun()
                except Exception as exc:
                    connection.rollback()
                    st.error(f"Could not reject question: {exc}")
        with a3:
            if st.button(
                "Return for Revision",
                key=f"cf_revision_{qid}_v{q_ver}",
                use_container_width=True,
                disabled=app_status == "needs_review",
            ):
                try:
                    set_pair_question_approval(
                        connection, qid, "needs_review", expected_version=q_ver
                    )
                    connection.commit()
                    st.rerun()
                except Exception as exc:
                    connection.rollback()
                    st.error(f"Could not return question for revision: {exc}")

        with st.expander("Details, revise version & version history"):
            d_tab1, d_tab2, d_tab3 = st.tabs(["Ground-truth metadata", "Edit / new version", "Version history"])
            with d_tab1:
                st.json({
                    "pair_question_id": qid,
                    "question_version": q_ver,
                    "inside_image_id": task["inside_image_id"],
                    "outside_image_id": task["outside_image_id"],
                    "worker_id": task["worker_id"],
                    "zone_id": task["zone_id"],
                    "inside_reference_answer": task["inside_reference_answer"],
                    "outside_reference_answer": task["outside_reference_answer"],
                    "expected_transition": task["expected_transition"],
                    "validation_status": val_status,
                    "approval_status": app_status,
                    "fingerprint": task.get("fingerprint"),
                })
            with d_tab2:
                st.caption(
                    "Saving changes creates a new version, preserves previous review history, "
                    "re-validates automatically, and sets the new version to 'Needs review'."
                )
                new_q_text = st.text_input(
                    "Question text",
                    value=task["question_text"],
                    key=f"cf_edit_text_{qid}_v{q_ver}",
                )
                review_note_input = st.text_input(
                    "Optional reviewer note (saved on current version)",
                    value=task.get("review_notes") or "",
                    key=f"cf_note_{qid}_v{q_ver}",
                )
                eb1, eb2 = st.columns(2, gap="small")
                with eb1:
                    if st.button(
                        "Save as new question version",
                        key=f"cf_save_ver_{qid}_v{q_ver}",
                        use_container_width=True,
                    ):
                        try:
                            out = update_pair_question_content(
                                connection,
                                qid,
                                question_text=new_q_text,
                                inside_scene=inside_scene,
                                outside_scene=outside_scene,
                            )
                            connection.commit()
                            if out["action"] == "unchanged":
                                st.info("No substantive changes detected; version preserved.")
                            else:
                                st.rerun()
                        except Exception as exc:
                            connection.rollback()
                            st.error(f"Could not save new version: {exc}")
                with eb2:
                    if st.button(
                        "Save reviewer note",
                        key=f"cf_save_note_{qid}_v{q_ver}",
                        use_container_width=True,
                    ):
                        try:
                            set_pair_question_approval(
                                connection,
                                qid,
                                app_status,
                                review_notes=review_note_input.strip() or None,
                                expected_version=q_ver,
                            )
                            connection.commit()
                            st.rerun()
                        except Exception as exc:
                            connection.rollback()
                            st.error(f"Could not save reviewer note: {exc}")
            with d_tab3:
                versions = get_pair_question_versions(connection, qid)
                if versions:
                    st.dataframe(
                        pd.DataFrame(
                            [
                                {
                                    "Version": f"v{v['question_version']}",
                                    "Question": v["question_text"],
                                    "Expected": v["expected_transition"],
                                    "Validation": v["validation_status"],
                                    "Approval": v["approval_status"],
                                    "Notes": v.get("review_notes") or "",
                                    "Updated": str(v.get("updated_at") or "")[:19].replace("T", " "),
                                }
                                for v in versions
                            ]
                        ),
                        use_container_width=True,
                        hide_index=True,
                    )

        # Evaluation panel inside card only when question is approved & validated
        if app_status == "approved" and val_status == "passed":
            st.markdown("---")
            prior_success = [
                h for h in existing_history_for_q
                if int(h.get("question_version") or 1) == q_ver
                and h.get("outcome") in ("correct", "incorrect", "uncertain")
            ]
            if prior_success:
                st.caption(
                    f"Already evaluated cleanly {len(prior_success)} time(s) for v{q_ver} "
                    f"(latest outcome: {prior_success[0].get('outcome')})."
                )
            if not PAIR_MODEL_READY:
                st.warning(f"Gemini pair model interface is not ready: {PAIR_MODEL_ERROR}")
            else:
                eval_col1, eval_col2 = st.columns([2.2, 1.3], gap="medium")
                with eval_col1:
                    st.caption(
                        "Single Gemini multimodal request · Image 1: Inside · Image 2: Outside. "
                        "Image and question eligibility are rechecked immediately before execution."
                    )
                with eval_col2:
                    if st.button(
                        "Run Paired Gemini Evaluation",
                        type="primary",
                        key=f"run_pair_{qid}_v{q_ver}",
                        disabled=not pair_eligible,
                        use_container_width=True,
                    ):
                        image_paths = {
                            task["inside_image_id"]: inside_path,
                            task["outside_image_id"]: outside_path,
                        }
                        # Fresh DB & file eligibility check immediately before running
                        ok_elig, reason_elig = check_pair_eligibility(connection, task, image_paths)
                        if not ok_elig:
                            st.error(f"Evaluation blocked by fresh eligibility check: {reason_elig}")
                        else:
                            try:
                                with st.spinner("Sending both images together to Gemini…"):
                                    summary = run_pair_evaluation(
                                        [task],
                                        image_paths,
                                        ask_pair_fn=ask_gemini_pair_detailed,
                                        model_name=MODEL_NAME,
                                        inter_call_delay=0,
                                        connection=connection,
                                        strict_preflight=False,
                                    )
                                save_pair_evaluation_results(connection, summary["records"])
                                connection.commit()
                                st.session_state["last_pair_run_summary"] = {
                                    k: v for k, v in summary.items() if k != "records"
                                }
                                st.rerun()
                            except Exception as exc:
                                connection.rollback()
                                st.error(f"Paired evaluation failed: {exc}")


def render_counterfactual(
    metadata_rows: list[dict[str, Any]],
    approval_map: dict[str, dict[str, Any]],
) -> None:
    """Stage 3: review matched counterfactual pairs and evaluate them together."""
    page_header(
        "Counterfactual Testing",
        "Compare matched warehouse scenes, approve pair questions and evaluate both images in one Gemini request.",
        "ROBUSTNESS TESTING",
    )

    if not PAIR_EVAL_READY:
        st.error(f"Stage 3 pair-evaluation module is not ready: {PAIR_EVAL_ERROR}")
        return

    pairs = build_pairs(metadata_rows)
    complete = {
        pair_id: variants
        for pair_id, variants in pairs.items()
        if "inside" in variants and "outside" in variants
    }
    if not complete:
        st.info("No complete counterfactual pairs found. Generate counterfactual pairs in Dataset Studio.")
        return

    connection = None
    try:
        connection = get_connection()
        initialize_pair_schema(connection)
        connection.commit()

        history_rows = load_pair_evaluation_results(connection)
        all_questions = list_pair_questions(connection)

        approved_pair_count = sum(
            1 for pid, variants in complete.items()
            if pair_status(variants["inside"], variants["outside"], approval_map) == "approved"
            and pair_validation_status(variants["inside"], variants["outside"], approval_map) == "passed"
        )
        q_approved = [
            q for q in all_questions
            if q.get("approval_status") == "approved" and q.get("validation_status") == "passed"
        ]
        pm = compute_pair_metrics(history_rows)

        k1, k2, k3, k4 = st.columns(4, gap="medium")
        with k1:
            kpi("Complete pairs", len(complete), "Inside + outside variants")
        with k2:
            kpi("Approved pairs", approved_pair_count, "Validated & human-approved together")
        with k3:
            kpi("Approved pair questions", len(q_approved), "Passed validation + human review")
        with k4:
            kpi(
                "Paired answered accuracy",
                _metric_text(pm["answered_accuracy"]),
                f"{pm['correct']}/{pm['correct'] + pm['incorrect']} answered · {pm['api_failures']} API err",
            )

        st.markdown("### Select a counterfactual pair")
        pair_ids = sorted(complete)
        pair_id = st.selectbox(
            "Pair ID",
            pair_ids,
            key="counterfactual_pair_select",
        )
        variants = complete[pair_id]
        inside, outside = variants["inside"], variants["outside"]
        inside_id, outside_id = image_id_of(inside), image_id_of(outside)
        inside_path, outside_path = image_path_for(inside), image_path_for(outside)

        # Fresh DB check for pair images
        fresh_map = load_approval_map()
        current_status = pair_status(inside, outside, fresh_map)
        current_val_status = pair_validation_status(inside, outside, fresh_map)
        files_present = (
            inside_path is not None and inside_path.is_file()
            and outside_path is not None and outside_path.is_file()
        )
        pair_eligible = (
            current_status == "approved"
            and current_val_status == "passed"
            and files_present
        )

        ineligible_reason = None
        if not files_present:
            ineligible_reason = "One or both image files are missing from disk."
        elif current_val_status != "passed":
            ineligible_reason = (
                f"Both images must pass automatic validation before approval or evaluation "
                f"(current validation: {status_label(current_val_status)})."
            )
        elif current_status == "mixed":
            ineligible_reason = "Split approval decision; approve both variants together in Dataset Studio."
        elif current_status != "approved":
            ineligible_reason = f"Pair approval status is '{status_label(current_status)}' (must be Approved)."

        st.markdown("### Side-by-side visual comparison")
        st.caption(
            f"Pair: {pair_id} · Pair validation: {status_label(current_val_status)} · "
            f"Pair approval: {status_label(current_status)} · "
            "Gemini receives Image 1 (inside) and Image 2 (outside) together in one request."
        )
        left, right = st.columns(2, gap="large")
        for col, scene, label, path, expected in (
            (left, inside, "1. Inside image", inside_path, "fully_inside"),
            (right, outside, "2. Outside image", outside_path, "outside"),
        ):
            with col:
                with st.container(border=True):
                    st.markdown(f"**{label}**")
                    if path and path.is_file():
                        st.image(str(path), use_container_width=True)
                    else:
                        st.error("Image file missing")
                    st.caption(f"Image ID: {image_id_of(scene)}")
                    st.caption(f"Expected worker-zone relationship: **{expected}**")
                    st.caption(
                        f"Validation: {status_label(validation_status_of(scene, fresh_map))} · "
                        f"Approval: {status_label(status_of(scene, fresh_map))}"
                    )

        if not pair_eligible and ineligible_reason:
            st.warning(ineligible_reason)

        st.markdown("### Pair question authoring and review")
        st.write(
            "Generates and automatically validates the counterfactual comparison question checking "
            "whether the same worker transitions from **fully inside** the highlighted safety zone "
            "to **outside** it."
        )
        gen_c1, gen_c2 = st.columns([1.4, 2.6], gap="medium")
        with gen_c1:
            if st.button(
                "Generate / refresh pair question",
                type="primary",
                disabled=not pair_eligible,
                key="generate_pair_question",
                use_container_width=True,
                help="Creates a validated version and sends it to human review.",
            ):
                try:
                    task = build_pair_question(pair_id, inside, outside)
                    saved = save_pair_question(
                        connection,
                        task,
                        inside_scene=inside,
                        outside_scene=outside,
                    )
                    connection.commit()
                    st.session_state["last_pair_q_notice"] = (
                        f"Pair question saved as v{saved['question_version']} "
                        f"(validation: {saved['validation_status']}, approval: {saved['approval_status']})."
                    )
                    st.rerun()
                except Exception as exc:
                    connection.rollback()
                    st.error(f"Pair question generation/validation failed: {exc}")

        pq_notice = st.session_state.pop("last_pair_q_notice", None)
        if pq_notice:
            st.success(pq_notice)

        pair_questions = list_pair_questions(connection, pair_id)
        if not pair_questions:
            st.info("No saved pair question yet for this pair. Approve both validated images, then click 'Generate / refresh pair question'.")
        else:
            question_filter = st.selectbox(
                "Filter pair questions by review status",
                ["All", "Needs review", "Approved", "Rejected"],
                key="pair_question_status_filter",
            )
            status_values = {
                "Needs review": "needs_review",
                "Approved": "approved",
                "Rejected": "rejected",
            }
            visible_questions = [
                q for q in pair_questions
                if question_filter == "All"
                or q.get("approval_status") == status_values[question_filter]
            ]

            if not visible_questions:
                st.info("No pair questions match the selected filter.")
            for task in visible_questions:
                q_hist = [
                    r for r in history_rows
                    if r.get("pair_question_id") == task["pair_question_id"]
                ]
                _render_pair_question_review_card(
                    task,
                    connection=connection,
                    pair_id=pair_id,
                    inside_path=inside_path,
                    outside_path=outside_path,
                    pair_eligible=pair_eligible,
                    pair_ineligible_reason=ineligible_reason,
                    inside_scene=inside,
                    outside_scene=outside,
                    existing_history_for_q=q_hist,
                )

        latest_summary = st.session_state.get("last_pair_run_summary")
        if latest_summary and latest_summary.get("run_id"):
            st.markdown("### Latest paired run")
            st.caption(
                f"Run ID: {latest_summary['run_id']} · Model: {latest_summary.get('model_name', MODEL_NAME)}"
            )
            r1, r2, r3, r4, r5 = st.columns(5, gap="small")
            for col, label, value in (
                (r1, "Correct", latest_summary.get("correct", 0)),
                (r2, "Incorrect", latest_summary.get("incorrect", 0)),
                (r3, "Uncertain", latest_summary.get("uncertain", 0)),
                (r4, "API errors", latest_summary.get("api_errors", 0)),
                (r5, "Preflight errors", latest_summary.get("preflight_errors", 0)),
            ):
                with col:
                    kpi(label, value)

        st.markdown("### Paired evaluation history (this pair)")
        pair_history = [row for row in history_rows if row.get("pair_id") == pair_id]
        if pair_history:
            history_df = pd.DataFrame(pair_history)
            preferred = [
                "created_at", "run_id", "question_version", "model_answer",
                "normalized_transition", "expected_transition", "outcome", "status",
                "is_correct", "latency_ms", "retry_count", "error_type", "error_message",
            ]
            columns = [c for c in preferred if c in history_df.columns]
            st.dataframe(history_df[columns], use_container_width=True, hide_index=True)
            st.download_button(
                "Download this pair's evaluation history (CSV)",
                data=history_df.to_csv(index=False).encode("utf-8"),
                file_name=f"{pair_id}_paired_evaluation_history.csv",
                mime="text/csv",
                key=f"download_pair_history_{pair_id}",
            )
        else:
            st.info("No paired evaluation attempts have been saved for this pair yet.")

        st.markdown("### All-pair evaluation log")
        if history_rows:
            all_df = pd.DataFrame(history_rows)
            st.dataframe(all_df, use_container_width=True, hide_index=True)
            st.download_button(
                "Export all paired evaluation results (CSV)",
                data=all_df.to_csv(index=False).encode("utf-8"),
                file_name="visionguard_paired_evaluation_results.csv",
                mime="text/csv",
                key="download_all_pair_results",
            )
        else:
            st.info("Run an approved pair question to start building paired evaluation analytics.")

        if history_rows:
            st.markdown("---")
            a_col1, a_col2 = st.columns(2, gap="medium")
            with a_col1:
                st.button(
                    "Open Performance Analytics",
                    use_container_width=True,
                    key="cf_next_analytics",
                    on_click=go_to_page,
                    args=("Performance Analytics",),
                )
            with a_col2:
                st.button(
                    "Open Error Analysis & Reports",
                    use_container_width=True,
                    key="cf_next_errors",
                    on_click=go_to_page,
                    args=("Error Analysis & Reports",),
                )

    except Exception as exc:
        if connection is not None:
            try:
                connection.rollback()
            except Exception:
                pass
        st.error(f"Could not load or update paired evaluation data: {exc}")
        with st.expander("Technical details"):
            st.code(str(exc))
    finally:
        if connection is not None:
            try:
                connection.close()
            except Exception:
                pass


# ---------------------------------------------------------------------
# Performance Analytics (Stage 1 Individual + Stage 3 Paired, separated)
# ---------------------------------------------------------------------
def _render_individual_analytics_tab(indiv_results: list[dict[str, Any]]) -> None:
    if not indiv_results:
        st.info("No individual-image evaluation records yet. Run Model Evaluation to populate this view.")
        return

    df = pd.DataFrame(indiv_results)
    if "normalized_answer" not in df:
        st.warning("Evaluation records do not contain normalized_answer.")
        return
    if "outcome" in df:
        failed_calls = int(df["outcome"].isin(["api_error", "preflight_error"]).sum())
        df = df[~df["outcome"].isin(["api_error", "preflight_error"])]
        if failed_calls:
            st.caption(f"{failed_calls} failed API/system call(s) are excluded from all accuracy figures below.")
    if df.empty:
        st.info("No successful individual model responses yet.")
        return

    df["outcome_label"] = df.apply(
        lambda r: "Uncertain" if pd.isna(r.get("normalized_answer"))
        else ("Correct" if r.get("is_correct") == True else "Incorrect"),  # noqa: E712
        axis=1,
    )
    total = len(df)
    correct = int((df["outcome_label"] == "Correct").sum())
    incorrect = int((df["outcome_label"] == "Incorrect").sum())
    uncertain = int((df["outcome_label"] == "Uncertain").sum())
    answered = correct + incorrect
    strict = correct / total * 100 if total else 0
    answered_acc = correct / answered * 100 if answered else 0
    coverage = answered / total * 100 if total else 0

    cols = st.columns(4)
    for col, (label, value) in zip(cols, [
        ("Strict accuracy", f"{strict:.1f}%"),
        ("Answered accuracy", f"{answered_acc:.1f}%"),
        ("Prediction coverage", f"{coverage:.1f}%"),
        ("Successful responses", total),
    ]):
        with col:
            kpi(label, value)

    st.markdown("### Individual prediction outcomes")
    outcome_df = pd.DataFrame({"Outcome": ["Correct", "Incorrect", "Uncertain"], "Count": [correct, incorrect, uncertain]})
    st.bar_chart(outcome_df.set_index("Outcome"))

    if "category" in df:
        st.markdown("### Performance by question category")
        category_rows = []
        for category, group in df.groupby("category", dropna=False):
            n = len(group)
            c = int((group["outcome_label"] == "Correct").sum())
            a = int((group["outcome_label"] != "Uncertain").sum())
            category_rows.append({
                "Category": category,
                "Total": n,
                "Correct": c,
                "Incorrect": int((group["outcome_label"] == "Incorrect").sum()),
                "Uncertain": int((group["outcome_label"] == "Uncertain").sum()),
                "Strict accuracy (%)": round(c / n * 100, 2) if n else 0,
                "Answered accuracy (%)": round(c / a * 100, 2) if a else 0,
                "Coverage (%)": round(a / n * 100, 2) if n else 0,
            })
        category_df = pd.DataFrame(category_rows)
        st.dataframe(category_df, use_container_width=True, hide_index=True)
        if not category_df.empty:
            st.bar_chart(category_df.set_index("Category")[["Strict accuracy (%)", "Answered accuracy (%)", "Coverage (%)"]])


def build_pair_breakdown_rows(pair_results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Aggregate paired evaluation metrics per pair_id."""
    by_pair: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in pair_results:
        by_pair[str(row.get("pair_id") or "unknown")].append(row)

    rows: list[dict[str, Any]] = []
    for pid in sorted(by_pair):
        items = by_pair[pid]
        m = compute_pair_metrics(items)
        latencies = [float(r["latency_ms"]) for r in items if r.get("latency_ms") is not None]
        avg_lat = round(sum(latencies) / len(latencies), 1) if latencies else None
        rows.append({
            "Pair ID": pid,
            "Attempts": m["attempts"],
            "Successful": m["successful"],
            "Correct": m["correct"],
            "Incorrect": m["incorrect"],
            "Uncertain": m["uncertain"],
            "API Failures": m["api_failures"],
            "Preflight Errors": m["preflight_errors"],
            "Strict Accuracy (%)": None if m["strict_accuracy"] is None else round(m["strict_accuracy"], 1),
            "Answered Accuracy (%)": None if m["answered_accuracy"] is None else round(m["answered_accuracy"], 1),
            "Coverage (%)": None if m["coverage"] is None else round(m["coverage"], 1),
            "Avg Latency (ms)": avg_lat,
        })
    return rows


def _render_paired_analytics_tab(pair_results: list[dict[str, Any]]) -> None:
    if not pair_results:
        st.info("No counterfactual paired evaluation results yet. Run paired evaluations in Counterfactual Testing.")
        return

    pm = compute_pair_metrics(pair_results)
    r1 = st.columns(4, gap="medium")
    for col, (label, value, note) in zip(r1, [
        ("Total attempts", pm["attempts"], f"Successful: {pm['successful']}"),
        ("Correct", pm["correct"], "Expected transition matched"),
        ("Incorrect", pm["incorrect"], "Wrong transition predicted"),
        ("Uncertain", pm["uncertain"], "No usable transition token"),
    ]):
        with col:
            kpi(label, value, note)

    r2 = st.columns(4, gap="medium")
    for col, (label, value, note) in zip(r2, [
        ("API / system errors", pm["system_errors"], f"API: {pm['api_failures']} · Preflight: {pm['preflight_errors']}"),
        ("Strict accuracy", _metric_text(pm["strict_accuracy"]), "Correct / successful"),
        ("Answered accuracy", _metric_text(pm["answered_accuracy"]), "Correct / (correct + incorrect)"),
        ("Coverage", _metric_text(pm["coverage"]), "Answered / successful"),
    ]):
        with col:
            kpi(label, value, note)

    st.markdown("### Paired outcome distribution")
    dist_df = pd.DataFrame({
        "Outcome": ["Correct", "Incorrect", "Uncertain", "API Error", "Preflight Error"],
        "Count": [
            pm["correct"],
            pm["incorrect"],
            pm["uncertain"],
            pm["api_failures"],
            pm["preflight_errors"],
        ],
    })
    st.bar_chart(dist_df.set_index("Outcome"))

    st.markdown("### Pair-level performance breakdown")
    breakdown_df = pd.DataFrame(build_pair_breakdown_rows(pair_results))
    st.dataframe(breakdown_df, use_container_width=True, hide_index=True)

    raw_df = pd.DataFrame(pair_results)
    c1, c2 = st.columns(2, gap="medium")
    with c1:
        st.download_button(
            "Export paired evaluation results (CSV)",
            data=raw_df.to_csv(index=False).encode("utf-8"),
            file_name="visionguard_paired_analytics_results.csv",
            mime="text/csv",
            key="analytics_export_paired_raw",
            use_container_width=True,
        )
    with c2:
        st.download_button(
            "Export pair-level breakdown (CSV)",
            data=breakdown_df.to_csv(index=False).encode("utf-8"),
            file_name="visionguard_paired_breakdown.csv",
            mime="text/csv",
            key="analytics_export_paired_breakdown",
            use_container_width=True,
        )


def render_analytics(
    results: list[dict[str, Any]],
    pair_results: list[dict[str, Any]] | None = None,
) -> None:
    page_header(
        "Performance Analytics",
        "Explore individual and counterfactual paired accuracy, coverage and category/pair breakdowns.",
        "MODEL INSIGHTS",
    )
    indiv_results = [r for r in results if (r.get("suite") or "individual") == "individual"]
    paired_rows = pair_results if pair_results is not None else []

    if not indiv_results and not paired_rows:
        st.info("No evaluation records yet. Run an individual or counterfactual evaluation to populate analytics.")
        return

    st.markdown("### Combined suite overview (independent denominators)")
    st.caption(
        "Individual single-image metrics and counterfactual paired metrics are computed and displayed "
        "separately so their denominators are never mixed."
    )
    c_ind, c_pair = st.columns(2, gap="large")
    with c_ind:
        with st.container(border=True):
            st.markdown("**Individual-image suite**")
            if indiv_results and LOGGING_READY:
                im = compute_metrics(indiv_results)
                st.dataframe(
                    pd.DataFrame([{
                        "Attempts": im["attempts"],
                        "Successful": im["successful"],
                        "Correct": im["correct"],
                        "Incorrect": im["incorrect"],
                        "Uncertain": im["uncertain"],
                        "API Failures": im["api_failures"],
                        "Strict Acc": _metric_text(im["strict_accuracy"]),
                        "Answered Acc": _metric_text(im["answered_accuracy"]),
                        "Coverage": _metric_text(im["coverage"]),
                    }]),
                    use_container_width=True,
                    hide_index=True,
                )
            else:
                st.info("No individual evaluation records yet.")

    with c_pair:
        with st.container(border=True):
            st.markdown("**Counterfactual paired suite**")
            if paired_rows and PAIR_EVAL_READY:
                pm = compute_pair_metrics(paired_rows)
                st.dataframe(
                    pd.DataFrame([{
                        "Attempts": pm["attempts"],
                        "Successful": pm["successful"],
                        "Correct": pm["correct"],
                        "Incorrect": pm["incorrect"],
                        "Uncertain": pm["uncertain"],
                        "API Failures": pm["api_failures"],
                        "Preflight Errors": pm["preflight_errors"],
                        "Strict Acc": _metric_text(pm["strict_accuracy"]),
                        "Answered Acc": _metric_text(pm["answered_accuracy"]),
                        "Coverage": _metric_text(pm["coverage"]),
                    }]),
                    use_container_width=True,
                    hide_index=True,
                )
            else:
                st.info("No paired counterfactual evaluation records yet.")

    tab_indiv, tab_pair = st.tabs(["Individual Evaluation Analytics", "Counterfactual Paired Analytics"])
    with tab_indiv:
        _render_individual_analytics_tab(indiv_results)
    with tab_pair:
        _render_paired_analytics_tab(paired_rows)


# ---------------------------------------------------------------------
# Error Analysis & Reports (Stage 1 Individual + Stage 3 Paired)
# ---------------------------------------------------------------------
def render_error_analysis(
    results: list[dict[str, Any]],
    pair_results: list[dict[str, Any]] | None = None,
) -> None:
    page_header(
        "Error Analysis & Reports",
        "Inspect model errors vs API/system errors and export individual or paired evaluation records.",
        "QUALITY REVIEW",
    )
    indiv_results = [r for r in results if (r.get("suite") or "individual") == "individual"]
    paired_rows = pair_results if pair_results is not None else []

    if not indiv_results and not paired_rows:
        st.info("No evaluation results are available for error analysis.")
        return

    suite_tab_indiv, suite_tab_pair = st.tabs([
        f"Individual Suite ({len(indiv_results)})",
        f"Counterfactual Paired Suite ({len(paired_rows)})",
    ])

    with suite_tab_indiv:
        if not indiv_results:
            st.info("No individual evaluation results available yet.")
        else:
            df = pd.DataFrame(indiv_results)
            outcome = df["outcome"] if "outcome" in df else pd.Series("", index=df.index)
            uncertain = df[outcome == "uncertain"]
            incorrect = df[outcome == "incorrect"]
            api_failures = df[outcome == "api_error"]

            c1, c2, c3 = st.columns(3)
            with c1:
                kpi("Incorrect predictions", len(incorrect), "Model mistakes")
            with c2:
                kpi("Uncertain predictions", len(uncertain), "No usable answer")
            with c3:
                kpi("API failures", len(api_failures), "System errors, not model mistakes")

            tab1, tab2, tab3, tab4 = st.tabs(["Incorrect", "Uncertain", "All results", "API failures"])
            display_columns = [
                c for c in [
                    "timestamp", "run_id", "image_id", "category", "question",
                    "reference_answer", "model_answer", "normalized_answer", "is_correct",
                    "outcome", "error_type", "error_message", "retry_count",
                ] if c in df.columns
            ]
            with tab1:
                st.dataframe(incorrect.reindex(columns=display_columns), use_container_width=True, hide_index=True)
                st.download_button(
                    "Download incorrect predictions CSV",
                    data=incorrect.to_csv(index=False).encode("utf-8"),
                    file_name="visionguard_incorrect_predictions.csv",
                    mime="text/csv",
                )
            with tab2:
                st.dataframe(uncertain.reindex(columns=display_columns), use_container_width=True, hide_index=True)
                st.download_button(
                    "Download uncertain predictions CSV",
                    data=uncertain.to_csv(index=False).encode("utf-8"),
                    file_name="visionguard_uncertain_predictions.csv",
                    mime="text/csv",
                )
            with tab3:
                st.dataframe(df[display_columns], use_container_width=True, hide_index=True)
                st.download_button(
                    "Download all evaluation results CSV",
                    data=df.to_csv(index=False).encode("utf-8"),
                    file_name="visionguard_evaluation_results.csv",
                    mime="text/csv",
                )
            with tab4:
                st.dataframe(api_failures.reindex(columns=display_columns), use_container_width=True, hide_index=True)
                st.download_button(
                    "Download API failures CSV",
                    data=api_failures.to_csv(index=False).encode("utf-8"),
                    file_name="visionguard_api_failures.csv",
                    mime="text/csv",
                )

    with suite_tab_pair:
        if not paired_rows:
            st.info("No paired counterfactual evaluation results available yet.")
        else:
            pdf = pd.DataFrame(paired_rows)
            p_outcome = pdf["outcome"] if "outcome" in pdf else pd.Series("", index=pdf.index)
            p_incorrect = pdf[p_outcome == "incorrect"]
            p_uncertain = pdf[p_outcome == "uncertain"]
            p_api_err = pdf[p_outcome == "api_error"]
            p_pre_err = pdf[p_outcome == "preflight_error"]
            p_model_errors = pdf[p_outcome.isin(["incorrect", "uncertain"])]
            p_system_errors = pdf[p_outcome.isin(["api_error", "preflight_error"])]

            e1, e2, e3, e4 = st.columns(4, gap="medium")
            with e1:
                kpi("Paired incorrect", len(p_incorrect), "Model transition errors")
            with e2:
                kpi("Paired uncertain", len(p_uncertain), "Unclassifiable responses")
            with e3:
                kpi("Paired API failures", len(p_api_err), "Excluded from model accuracy")
            with e4:
                kpi("Preflight / system errors", len(p_pre_err), "Blocked before/at Gemini call")

            ptab1, ptab2, ptab3 = st.tabs([
                f"Model Errors ({len(p_model_errors)})",
                f"API & System Errors ({len(p_system_errors)})",
                f"All Paired Results ({len(pdf)})",
            ])
            pair_cols = [
                c for c in [
                    "created_at", "run_id", "pair_id", "pair_question_id", "question_version",
                    "expected_transition", "model_answer", "normalized_transition", "is_correct",
                    "outcome", "status", "error_type", "error_message",
                    "retry_count", "http_status", "latency_ms", "model_name",
                ] if c in pdf.columns
            ]
            with ptab1:
                st.dataframe(p_model_errors.reindex(columns=pair_cols), use_container_width=True, hide_index=True)
                st.download_button(
                    "Download paired model errors CSV",
                    data=p_model_errors.to_csv(index=False).encode("utf-8"),
                    file_name="visionguard_paired_model_errors.csv",
                    mime="text/csv",
                    key="dl_pair_model_err",
                )
            with ptab2:
                st.dataframe(p_system_errors.reindex(columns=pair_cols), use_container_width=True, hide_index=True)
                st.download_button(
                    "Download paired API & system errors CSV",
                    data=p_system_errors.to_csv(index=False).encode("utf-8"),
                    file_name="visionguard_paired_system_errors.csv",
                    mime="text/csv",
                    key="dl_pair_sys_err",
                )
            with ptab3:
                st.dataframe(pdf.reindex(columns=pair_cols), use_container_width=True, hide_index=True)
                st.download_button(
                    "Download all paired evaluation results CSV",
                    data=pdf.to_csv(index=False).encode("utf-8"),
                    file_name="visionguard_paired_evaluation_results.csv",
                    mime="text/csv",
                    key="dl_pair_all",
                )


# ---------------------------------------------------------------------
# Sidebar navigation and routing
# ---------------------------------------------------------------------
with st.sidebar:
    st.markdown('<div class="vg-brand">🏭 VisionGuard AI</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="vg-brand-sub">Synthetic Warehouse Safety Benchmark</div>',
        unsafe_allow_html=True,
    )
    st.markdown("---")
    st.markdown("**WORKSPACE NAVIGATION**")

    pages = [
        "Overview",
        "Dataset Studio",
        "Question Studio",
        "Model Evaluation",
        "Counterfactual Testing",
        "Performance Analytics",
        "Error Analysis & Reports",
    ]
    if st.session_state.get("sidebar_page") not in pages:
        st.session_state["sidebar_page"] = "Overview"
    selected_page = st.radio(
        "Navigation",
        pages,
        label_visibility="collapsed",
        key="sidebar_page",
    )
    st.markdown("---")
    st.markdown("**AI SAFETY BENCHMARK PLATFORM**")
    st.caption("Version 1.2 · Stage 3 Counterfactual Ready")

if not APPROVAL_DB_READY:
    st.error("The approval database module could not be imported.")
    st.code(APPROVAL_DB_ERROR)
    st.stop()

metadata_rows = read_metadata()
try:
    approval_map = sync_images_with_approval_database(metadata_rows)
except Exception as exc:
    st.error(f"Approval database error: {exc}")
    approval_map = {}
evaluation_rows = read_results()
pair_evaluation_rows = read_pair_results()

if selected_page == "Overview":
    render_overview(metadata_rows, approval_map, evaluation_rows, pair_evaluation_rows)
elif selected_page == "Dataset Studio":
    render_dataset_studio(metadata_rows, approval_map)
elif selected_page == "Question Studio":
    render_question_studio(metadata_rows, approval_map)
elif selected_page == "Model Evaluation":
    render_model_evaluation(metadata_rows)
elif selected_page == "Counterfactual Testing":
    render_counterfactual(metadata_rows, approval_map)
elif selected_page == "Performance Analytics":
    render_analytics(evaluation_rows, pair_evaluation_rows)
elif selected_page == "Error Analysis & Reports":
    render_error_analysis(evaluation_rows, pair_evaluation_rows)

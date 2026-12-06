"""Comprehensive tests for Stage 3 counterfactual safeguards, Gemini pair interface,
analytics separation, and Stage 1/2 regression protection.

Uses temporary directories, temporary SQLite databases, and mocked Gemini /
scene-validator functions. No real API calls are made.
"""
from __future__ import annotations

import ast
import importlib
import json
import os
import sqlite3
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import data.benchmark_manager as bm
from evaluation import pair_evaluation as pe
from evaluation import results_logger as rl


def _fake_png(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Minimal PNG header bytes for file existence + byte-read tests
    path.write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR")
    return path


def _make_pair_scenes(pair_id: str = "pair_001") -> tuple[dict, dict]:
    inside = {
        "image_id": f"{pair_id}_inside",
        "pair_id": pair_id,
        "variant": "inside",
        "objects": [{"id": "w1", "type": "worker"}],
        "safety_zones": [{"id": "z1"}],
    }
    outside = {
        "image_id": f"{pair_id}_outside",
        "pair_id": pair_id,
        "variant": "outside",
        "objects": [{"id": "w1", "type": "worker"}],
        "safety_zones": [{"id": "z1"}],
    }
    return inside, outside


def _mock_worker_zone_status(scene: dict) -> list[dict]:
    if scene.get("variant") == "inside":
        return [{"worker_id": "w1", "zone_id": "z1", "relationship": "fully_inside"}]
    return [{"worker_id": "w1", "zone_id": "z1", "relationship": "outside"}]


class Stage3CounterfactualTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmpdir.name)
        self.db_path = self.tmp / "test_benchmark.db"
        self.results_path = self.tmp / "evaluation_results.jsonl"

        self._orig_db_path = bm.DATABASE_PATH
        self._orig_results_file = rl.RESULTS_FILE
        bm.DATABASE_PATH = self.db_path
        rl.RESULTS_FILE = self.results_path
        bm.initialize_database()

    def tearDown(self) -> None:
        bm.DATABASE_PATH = self._orig_db_path
        rl.RESULTS_FILE = self._orig_results_file
        self._tmpdir.cleanup()

    # -----------------------------------------------------------------
    # 1. Image validation before approval
    # -----------------------------------------------------------------
    def test_image_validation_required_before_approval(self) -> None:
        img = _fake_png(self.tmp / "img_1.png")
        bm.register_image("img_1", img, validation_status="pending")

        with self.assertRaises(ValueError):
            bm.update_image_approval("img_1", "approved")

        bm.update_image_validation("img_1", "failed", ["missing zone"])
        with self.assertRaises(ValueError):
            bm.update_image_approval("img_1", "approved")

        bm.update_image_validation("img_1", "passed")
        bm.update_image_approval("img_1", "approved")
        self.assertEqual(bm.get_image("img_1")["approval_status"], "approved")

        # If validation later fails, approval is cleared automatically.
        bm.update_image_validation("img_1", "failed", ["corrupted metadata"])
        rec = bm.get_image("img_1")
        self.assertEqual(rec["validation_status"], "failed")
        self.assertEqual(rec["approval_status"], "needs_review")

    # -----------------------------------------------------------------
    # 2 & 3. Atomic paired image approval & incomplete pair rejection
    # -----------------------------------------------------------------
    def test_atomic_paired_image_approval_and_incomplete_pair_rejection(self) -> None:
        in_path = _fake_png(self.tmp / "p1_in.png")
        out_path = _fake_png(self.tmp / "p1_out.png")

        bm.register_image("p1_in", in_path, validation_status="passed", pair_id="pair_001", variant="inside")
        # Partner missing -> incomplete pair must be rejected
        with self.assertRaises(ValueError):
            bm.update_images_approval(["p1_in"], "approved")
        with self.assertRaises(ValueError):
            bm.approve_image_pair("pair_001", "p1_in", "p1_out", status="approved")

        # Register outside as failed validation -> pair approval must fail atomically
        bm.register_image("p1_out", out_path, validation_status="failed", pair_id="pair_001", variant="outside")
        with self.assertRaises(ValueError):
            bm.approve_image_pair("pair_001", "p1_in", "p1_out", status="approved")
        self.assertEqual(bm.get_image("p1_in")["approval_status"], "needs_review")
        self.assertEqual(bm.get_image("p1_out")["approval_status"], "needs_review")

        # Single-image approval of a paired image is blocked
        with self.assertRaises(ValueError):
            bm.update_image_approval("p1_in", "approved")

        # Once outside passes validation, both approve atomically
        bm.update_image_validation("p1_out", "passed")
        bm.approve_image_pair("pair_001", "p1_in", "p1_out", status="approved")
        self.assertEqual(bm.get_image("p1_in")["approval_status"], "approved")
        self.assertEqual(bm.get_image("p1_out")["approval_status"], "approved")

    # -----------------------------------------------------------------
    # 4, 5, 6. Invalid pair question rejection, approval workflow & version history
    # -----------------------------------------------------------------
    def test_pair_question_validation_approval_and_version_history(self) -> None:
        inside, outside = _make_pair_scenes("pair_002")
        task = pe.build_pair_question(
            "pair_002", inside, outside, worker_zone_status_fn=_mock_worker_zone_status
        )
        self.assertEqual(task["validation_status"], "passed")
        self.assertEqual(task["expected_transition"], "fully_inside->outside")

        # Invalid pair question is saved with failed validation and cannot be approved
        bad_task = dict(task)
        bad_task["pair_question_id"] = "pair_002:bad"
        bad_task["expected_transition"] = "outside->fully_inside"
        bad_task.pop("validation_status", None)

        conn = bm.get_connection()
        try:
            pe.initialize_pair_schema(conn)
            saved_bad = pe.save_pair_question(conn, bad_task)
            self.assertEqual(saved_bad["validation_status"], "failed")
            with self.assertRaises(ValueError):
                pe.set_pair_question_approval(conn, "pair_002:bad", "approved")

            # Save valid v1, approve it with review note
            saved_v1 = pe.save_pair_question(
                conn, task, inside_scene=inside, outside_scene=outside,
                worker_zone_status_fn=_mock_worker_zone_status,
            )
            self.assertEqual(saved_v1["question_version"], 1)
            pe.set_pair_question_approval(conn, saved_v1["pair_question_id"], "approved", review_notes="Looks clear")

            # Revise question text -> creates v2, preserves v1 approved history, sets v2 to needs_review
            rev = pe.update_pair_question_content(
                conn,
                saved_v1["pair_question_id"],
                question_text="Compare the inside image and outside image: how does the worker's relationship to the highlighted safety zone differ?",
                inside_scene=inside,
                outside_scene=outside,
                worker_zone_status_fn=_mock_worker_zone_status,
            )
            self.assertEqual(rev["action"], "versioned")
            self.assertEqual(rev["question"]["question_version"], 2)
            self.assertEqual(rev["question"]["approval_status"], "needs_review")
            self.assertEqual(rev["question"]["validation_status"], "passed")

            versions = pe.get_pair_question_versions(conn, saved_v1["pair_question_id"])
            self.assertEqual(len(versions), 2)
            self.assertEqual(versions[0]["question_version"], 1)
            self.assertEqual(versions[0]["approval_status"], "approved")
            self.assertEqual(versions[0]["review_notes"], "Looks clear")
            self.assertEqual(versions[1]["question_version"], 2)
            self.assertEqual(versions[1]["approval_status"], "needs_review")

            # Approve -> Reject -> Return for revision
            pe.set_pair_question_approval(conn, saved_v1["pair_question_id"], "rejected", expected_version=2)
            pe.set_pair_question_approval(conn, saved_v1["pair_question_id"], "needs_review", expected_version=2)
            pe.set_pair_question_approval(conn, saved_v1["pair_question_id"], "approved", expected_version=2)
            conn.commit()
        finally:
            conn.close()

    # -----------------------------------------------------------------
    # 7. Fresh eligibility checks before evaluation
    # -----------------------------------------------------------------
    def test_fresh_eligibility_check_blocks_ineligible_pairs(self) -> None:
        in_path = _fake_png(self.tmp / "p3_in.png")
        out_path = _fake_png(self.tmp / "p3_out.png")
        bm.register_image("pair_003_inside", in_path, validation_status="passed", pair_id="pair_003", variant="inside")
        bm.register_image("pair_003_outside", out_path, validation_status="passed", pair_id="pair_003", variant="outside")
        bm.approve_image_pair("pair_003", "pair_003_inside", "pair_003_outside", status="approved")

        inside, outside = _make_pair_scenes("pair_003")
        task = pe.build_pair_question(
            "pair_003", inside, outside, worker_zone_status_fn=_mock_worker_zone_status
        )
        conn = bm.get_connection()
        try:
            saved = pe.save_pair_question(
                conn, task, inside_scene=inside, outside_scene=outside,
                worker_zone_status_fn=_mock_worker_zone_status,
            )
            pe.set_pair_question_approval(conn, saved["pair_question_id"], "approved")
            conn.commit()
            approved_task = pe.list_pair_questions(conn, "pair_003")[0]

            # 1) Eligible now -> passes
            ok, reason = pe.check_pair_eligibility(
                conn, approved_task, {"pair_003_inside": in_path, "pair_003_outside": out_path}
            )
            self.assertTrue(ok, reason)

            # 2) Reject one image -> blocked
            bm.update_image_approval("pair_003_outside", "rejected")
            with self.assertRaises(ValueError):
                pe.run_pair_evaluation(
                    [approved_task],
                    {"pair_003_inside": in_path, "pair_003_outside": out_path},
                    ask_pair_fn=lambda a, b, q: "fully_inside->outside",
                    connection=conn,
                    inter_call_delay=0,
                )
            conn.commit()

            # Re-approve pair, then delete outside file -> blocked
            bm.approve_image_pair("pair_003", "pair_003_inside", "pair_003_outside", status="approved")
            out_path.unlink()
            with self.assertRaises(FileNotFoundError):
                pe.run_pair_evaluation(
                    [approved_task],
                    {"pair_003_inside": in_path, "pair_003_outside": out_path},
                    ask_pair_fn=lambda a, b, q: "fully_inside->outside",
                    connection=conn,
                    inter_call_delay=0,
                )

            # With strict_preflight=False, records preflight_error without calling model
            called = []
            res = pe.run_pair_evaluation(
                [approved_task],
                {"pair_003_inside": in_path, "pair_003_outside": out_path},
                ask_pair_fn=lambda a, b, q: called.append(1) or "fully_inside->outside",
                connection=conn,
                strict_preflight=False,
                inter_call_delay=0,
            )
            self.assertEqual(called, [])
            self.assertEqual(res["preflight_errors"], 1)
            self.assertEqual(res["incorrect"], 0)
            self.assertIsNone(res["accuracy"])
        finally:
            conn.close()

    # -----------------------------------------------------------------
    # 8. Both images sent in ONE Gemini request in explicit order
    # -----------------------------------------------------------------
    def test_both_images_sent_in_single_gemini_request_in_order(self) -> None:
        in_path = _fake_png(self.tmp / "inside.png")
        out_path = _fake_png(self.tmp / "outside.png")
        captured_calls: list[list] = []

        fake_google = types.ModuleType("google")
        fake_genai = types.ModuleType("google.genai")

        class FakePart:
            @staticmethod
            def from_bytes(*, data: bytes, mime_type: str):
                return {"data": data, "mime_type": mime_type}

        fake_types = types.ModuleType("google.genai.types")
        fake_types.Part = FakePart
        fake_genai.types = fake_types
        fake_google.genai = fake_genai

        fake_model_iface = types.ModuleType("evaluation.model_interface")
        fake_model_iface.MODEL_NAME = "gemini-test-model"

        def fake_call_gemini(contents):
            captured_calls.append(contents)
            return {
                "ok": True,
                "text": "fully_inside->outside",
                "error_type": None,
                "error_message": None,
                "attempts": 1,
                "retry_count": 0,
                "latency_ms": 42.0,
                "model_name": "gemini-test-model",
            }

        fake_model_iface.call_gemini = fake_call_gemini

        with patch.dict(
            sys.modules,
            {
                "google": fake_google,
                "google.genai": fake_genai,
                "google.genai.types": fake_types,
                "evaluation.model_interface": fake_model_iface,
            },
        ):
            sys.modules.pop("evaluation.pair_model_interface", None)
            pmi = importlib.import_module("evaluation.pair_model_interface")
            result = pmi.ask_gemini_pair_detailed(in_path, out_path, pe.PAIR_QUESTION)

        self.assertTrue(result["ok"])
        self.assertEqual(result["text"], "fully_inside->outside")
        self.assertEqual(len(captured_calls), 1)
        contents = captured_calls[0]
        self.assertEqual(len(contents), 5)
        self.assertIn("1. Image 1 (INSIDE IMAGE)", contents[0])
        self.assertIn("2. Image 2 (OUTSIDE IMAGE)", contents[0])
        self.assertEqual(contents[1], "Image 1 (INSIDE IMAGE):")
        self.assertEqual(contents[2]["data"], in_path.read_bytes())
        self.assertEqual(contents[3], "Image 2 (OUTSIDE IMAGE):")
        self.assertEqual(contents[4]["data"], out_path.read_bytes())

        # Verify secret redaction
        redacted = pmi.redact_secrets("Request failed for key=AIzaSyDummySecretKeyValue1234567890")
        self.assertNotIn("AIzaSyDummySecretKeyValue1234567890", redacted)
        self.assertIn("[REDACTED]", redacted)

    # -----------------------------------------------------------------
    # 9, 10, 11, 12. Outcomes, error separation, persistence, analytics
    # -----------------------------------------------------------------
    def test_outcomes_api_errors_not_incorrect_and_persistence(self) -> None:
        tasks = []
        image_paths = {}
        conn = bm.get_connection()
        try:
            pe.initialize_pair_schema(conn)
            conn.commit()
            for idx in range(1, 6):
                pid = f"pair_0{idx}"
                in_p = _fake_png(self.tmp / f"{pid}_in.png")
                out_p = _fake_png(self.tmp / f"{pid}_out.png")
                inside, outside = _make_pair_scenes(pid)
                bm.register_image(inside["image_id"], in_p, validation_status="passed", pair_id=pid, variant="inside")
                bm.register_image(outside["image_id"], out_p, validation_status="passed", pair_id=pid, variant="outside")
                bm.approve_image_pair(pid, inside["image_id"], outside["image_id"], status="approved")
                t = pe.build_pair_question(pid, inside, outside, worker_zone_status_fn=_mock_worker_zone_status)
                saved = pe.save_pair_question(conn, t, inside_scene=inside, outside_scene=outside, worker_zone_status_fn=_mock_worker_zone_status)
                pe.set_pair_question_approval(conn, saved["pair_question_id"], "approved")
                conn.commit()
                tasks.append(pe.list_pair_questions(conn, pid)[0])
                image_paths[inside["image_id"]] = in_p
                image_paths[outside["image_id"]] = out_p
            conn.commit()

            responses = [
                {"ok": True, "text": "fully_inside->outside", "latency_ms": 20.0, "retry_count": 0, "attempts": 1},
                {"ok": True, "text": "outside->fully_inside", "latency_ms": 25.0, "retry_count": 0, "attempts": 1},
                {"ok": True, "text": "Uncertain", "latency_ms": 30.0, "retry_count": 0, "attempts": 1},
                {"ok": False, "error_type": "timeout", "error_message": "Deadline exceeded key=AIzaFakeKey123456789012345", "latency_ms": 5000.0, "retry_count": 2, "attempts": 3, "http_status": 504},
                {"ok": False, "error_type": "preflight_error", "error_message": "Bad image header", "latency_ms": 1.0, "retry_count": 0, "attempts": 0},
            ]
            idx_iter = iter(responses)

            summary = pe.run_pair_evaluation(
                tasks,
                image_paths,
                ask_pair_fn=lambda _a, _b, _q: next(idx_iter),
                model_name="gemini-test",
                connection=conn,
                inter_call_delay=0,
            )

            self.assertEqual(summary["attempted"], 5)
            self.assertEqual(summary["correct"], 1)
            self.assertEqual(summary["incorrect"], 1)
            self.assertEqual(summary["uncertain"], 1)
            self.assertEqual(summary["api_errors"], 1)
            self.assertEqual(summary["preflight_errors"], 1)
            # Answered accuracy = 1 / (1 + 1) = 50%, NOT 1 / 4 or 1 / 5!
            self.assertAlmostEqual(summary["answered_accuracy"], 50.0)
            self.assertAlmostEqual(summary["strict_accuracy"], 100.0 / 3.0)
            self.assertAlmostEqual(summary["coverage"], 200.0 / 3.0)

            pe.save_pair_evaluation_results(conn, summary["records"])
            conn.commit()

            loaded = pe.load_pair_evaluation_results(conn)
            self.assertEqual(len(loaded), 5)
            api_err_row = next(r for r in loaded if r["outcome"] == "api_error")
            self.assertIsNone(api_err_row["is_correct"])
            self.assertIsNone(api_err_row["model_answer"])
            self.assertEqual(api_err_row["retry_count"], 2)
            self.assertEqual(api_err_row["http_status"], 504)
            self.assertNotIn("AIzaFakeKey123456789012345", api_err_row["error_message"])
        finally:
            conn.close()

    # -----------------------------------------------------------------
    # 13. Stage 1 and Stage 2 regression protection + legacy DB migration
    # -----------------------------------------------------------------
    def test_stage1_and_stage2_regression_and_legacy_migration(self) -> None:
        # Individual results_logger regression: API errors separated, suite split
        rl.save_result(
            run_id="r1",
            image_id="ind_1",
            question="How many workers?",
            category="object_counting",
            reference_answer=2,
            model_answer="2",
            normalized_answer=2,
            is_correct=True,
            model_name="gemini-test",
        )
        rl.save_attempt({
            "run_id": "r1",
            "suite": "individual",
            "status": "api_error",
            "image_id": "ind_1",
            "question": "How many forklifts?",
            "error_type": "rate_limit",
            "error_message": "429",
        })
        rl.save_attempt({
            "run_id": "r2",
            "suite": "individual",
            "status": "preflight_error",
            "image_id": "ind_2",
            "question": "Q",
            "error_type": "preflight_error",
            "error_message": "Missing file",
        })
        rows, skipped = rl.load_results(self.results_path)
        self.assertEqual(skipped, 0)
        self.assertEqual(len(rows), 3)
        metrics = rl.compute_metrics(rows)
        self.assertEqual(metrics["correct"], 1)
        self.assertEqual(metrics["incorrect"], 0)
        self.assertEqual(metrics["api_failures"], 1)
        self.assertEqual(metrics["preflight_errors"], 1)
        self.assertAlmostEqual(metrics["strict_accuracy"], 100.0)

        # Stage 2 question versioning regression
        img = _fake_png(self.tmp / "ind_1.png")
        bm.register_image("ind_1", img, validation_status="passed")
        bm.update_image_approval("ind_1", "approved")
        scene = {"image_id": "ind_1", "objects": [], "safety_zones": []}
        q = {"image_id": "ind_1", "category": "object_counting", "object_type": "worker", "question": "How many workers?", "answer": 2}
        rep = bm.save_generated_questions(
            "ind_1", [q], scene,
            validate_fn=lambda _t, _s: {"passed": True, "errors": []},
            is_image_validated=True,
        )
        self.assertEqual(rep["created"], 1)
        qid = rep["questions"][0]["question_id"]
        bm.update_question_approval(qid, "approved")
        bm.update_question_content(
            qid, question_text="How many workers are visible?", scene=scene,
            validate_fn=lambda _t, _s: {"passed": True, "errors": []},
        )
        q_versions = bm.get_question_versions(qid)
        self.assertEqual(len(q_versions), 2)
        self.assertEqual(q_versions[0]["approval_status"], "approved")
        self.assertEqual(q_versions[1]["approval_status"], "needs_review")

        # Legacy Stage 3 schema migration test (table without validation_errors/review_notes/status)
        legacy_db = self.tmp / "legacy.db"
        lconn = sqlite3.connect(legacy_db)
        lconn.row_factory = sqlite3.Row
        lconn.execute("""
            CREATE TABLE pair_questions (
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
                validation_status TEXT NOT NULL,
                approval_status TEXT NOT NULL,
                question_version INTEGER NOT NULL,
                fingerprint TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
        """)
        lconn.execute("""
            INSERT INTO pair_questions VALUES (
                'p9:worker_zone:w1:z1','p9','p9_in','p9_out','w1','z1',
                'How does the worker''s relationship to the highlighted safety zone change from the inside image to the outside image?',
                'fully_inside','outside','fully_inside->outside','passed','approved',1,'fp1','2026-01-01','2026-01-01'
            )
        """)
        lconn.execute("""
            CREATE TABLE pair_evaluation_results (
                result_id TEXT PRIMARY KEY, run_id TEXT NOT NULL, pair_question_id TEXT NOT NULL,
                question_version INTEGER NOT NULL, pair_id TEXT NOT NULL,
                inside_image_id TEXT NOT NULL, outside_image_id TEXT NOT NULL,
                question_text TEXT NOT NULL, expected_transition TEXT NOT NULL,
                model_answer TEXT, normalized_transition TEXT, is_correct INTEGER,
                outcome TEXT NOT NULL, model_name TEXT, latency_ms REAL,
                error_message TEXT, created_at TEXT NOT NULL
            )
        """)
        lconn.execute("""
            INSERT INTO pair_evaluation_results VALUES (
                'res1','run1','p9:worker_zone:w1:z1',1,'p9','p9_in','p9_out',
                'Q','fully_inside->outside',NULL,NULL,NULL,'api_error','gemini',12.0,'timeout','2026-01-01'
            )
        """)
        pe.initialize_pair_schema(lconn)
        versions = pe.get_pair_question_versions(lconn, "p9:worker_zone:w1:z1")
        self.assertEqual(len(versions), 1)
        self.assertEqual(versions[0]["approval_status"], "approved")
        results = pe.load_pair_evaluation_results(lconn)
        self.assertEqual(results[0]["status"], "api_error")
        lconn.close()

    # -----------------------------------------------------------------
    # 14. app.py syntax check, pair analytics breakdown & workflow guidance
    # -----------------------------------------------------------------
    def test_app_syntax_and_workflow_helpers(self) -> None:
        source = (ROOT / "app.py").read_text(encoding="utf-8")
        ast.parse(source)
        self.assertEqual(pe.normalize_transition("fully_inside -> outside."), "fully_inside->outside")
        self.assertEqual(pe.normalize_transition("partially_inside → outside"), "partially_inside->outside")
        self.assertEqual(pe.normalize_transition("outside to fully_inside"), "outside->fully_inside")
        self.assertIsNone(pe.normalize_transition("Uncertain"))

        # Stub streamlit & pandas to exercise app.py pure helper logic in-process
        class DummyCtx:
            def __enter__(self): return self
            def __exit__(self, *args): return False

        class DummySt(types.ModuleType):
            session_state: dict = {}
            sidebar = DummyCtx()
            def __getattr__(self, name):
                if name == "columns":
                    return lambda spec, **_kw: [DummyCtx() for _ in range(spec if isinstance(spec, int) else len(spec))]
                if name in ("container", "expander"):
                    return lambda *_a, **_kw: DummyCtx()
                if name == "tabs":
                    return lambda labels: [DummyCtx() for _ in labels]
                if name == "radio":
                    return lambda _label, opts, **_kw: opts[0]
                return lambda *_a, **_kw: None

        fake_st = DummySt("streamlit")
        fake_pd = types.ModuleType("pandas")
        fake_pd.DataFrame = lambda data=None, **_kw: data or []
        fake_pd.isna = lambda x: x is None

        with patch.dict(sys.modules, {"streamlit": fake_st, "pandas": fake_pd}):
            sys.modules.pop("app", None)
            app_mod = importlib.import_module("app")

            # Workflow guidance transitions
            g0 = app_mod.compute_workflow_guidance([], {}, [], [])
            self.assertEqual(g0["target_page"], "Dataset Studio")

            inside, outside = _make_pair_scenes("pair_g1")
            amap_pending = {
                inside["image_id"]: {"approval_status": "needs_review", "validation_status": "pending"},
                outside["image_id"]: {"approval_status": "needs_review", "validation_status": "pending"},
            }
            g1 = app_mod.compute_workflow_guidance([inside, outside], amap_pending, [], [])
            self.assertEqual(g1["target_page"], "Dataset Studio")

            amap_approved = {
                inside["image_id"]: {"approval_status": "approved", "validation_status": "passed"},
                outside["image_id"]: {"approval_status": "approved", "validation_status": "passed"},
            }
            g2 = app_mod.compute_workflow_guidance([inside, outside], amap_approved, [], [])
            self.assertEqual(g2["target_page"], "Counterfactual Testing")

            g3 = app_mod.compute_workflow_guidance(
                [inside, outside],
                amap_approved,
                [],
                [],
                pair_questions=[{"pair_question_id": "pq1", "question_version": 1, "approval_status": "approved", "validation_status": "passed"}],
            )
            self.assertEqual(g3["target_page"], "Counterfactual Testing")
            self.assertIn("Evaluate", g3["title"])

            g4 = app_mod.compute_workflow_guidance(
                [inside, outside],
                amap_approved,
                [],
                [{"pair_question_id": "pq1", "question_version": 1, "outcome": "correct"}],
                pair_questions=[{"pair_question_id": "pq1", "question_version": 1, "approval_status": "approved", "validation_status": "passed"}],
            )
            self.assertEqual(g4["target_page"], "Performance Analytics")

            # Pair breakdown rows keep API errors out of accuracy
            breakdown = app_mod.build_pair_breakdown_rows([
                {"pair_id": "p1", "outcome": "correct", "latency_ms": 100.0},
                {"pair_id": "p1", "outcome": "incorrect", "latency_ms": 200.0},
                {"pair_id": "p1", "outcome": "api_error", "latency_ms": 500.0},
            ])
            self.assertEqual(len(breakdown), 1)
            self.assertEqual(breakdown[0]["Attempts"], 3)
            self.assertEqual(breakdown[0]["Successful"], 2)
            self.assertEqual(breakdown[0]["API Failures"], 1)
            self.assertEqual(breakdown[0]["Answered Accuracy (%)"], 50.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)

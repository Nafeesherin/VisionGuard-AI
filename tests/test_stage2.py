"""Stage 2 tests: Question Studio persistence, validation, approval, versioning,
metadata-only exclusion, saved-question evaluation, and Stage 1 regression.

Run from the project root:
    python -m unittest tests.test_stage2 -v
"""

import json
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from data import benchmark_manager as bm               # noqa: E402
from evaluation import evaluation_runner as er         # noqa: E402
from evaluation import results_logger as rl            # noqa: E402
from task_generator import question_validator as qv    # noqa: E402
from task_generator import questions as qgen           # noqa: E402


def make_scene(image_id="warehouse_test_001", workers=None, zones=None):
    if workers is None:
        workers = [(150, 150), (700, 450)]
    if zones is None:
        zones = [(100, 100, 300, 300)]

    objects = []
    for idx, (x, y) in enumerate(workers, start=1):
        objects.append(
            {
                "object_id": f"worker_{idx}",
                "type": "worker",
                "x": x,
                "y": y,
                "width": 20,
                "height": 40,
            }
        )
    objects.append(
        {
            "object_id": "pallet_1",
            "type": "pallet",
            "x": 500,
            "y": 500,
            "width": 50,
            "height": 50,
        }
    )
    safety_zones = [
        {"zone_id": f"zone_{idx}", "x1": z[0], "y1": z[1], "x2": z[2], "y2": z[3]}
        for idx, z in enumerate(zones, start=1)
    ]
    return {
        "image_id": image_id,
        "image_width": 900,
        "image_height": 600,
        "objects": objects,
        "safety_zones": safety_zones,
    }


class IsolatedStage2TestCase(unittest.TestCase):
    """Isolate SQLite DB and JSONL result paths in a temporary directory."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)
        self._orig_db = bm.DATABASE_PATH
        self._orig_results = rl.RESULTS_FILE
        self._orig_runs = er.RUNS_FILE

        bm.DATABASE_PATH = self.base / "benchmark_registry.db"
        rl.RESULTS_FILE = self.base / "evaluation_results.jsonl"
        er.RUNS_FILE = self.base / "evaluation_runs.jsonl"
        bm.initialize_database()

    def tearDown(self):
        bm.DATABASE_PATH = self._orig_db
        rl.RESULTS_FILE = self._orig_results
        er.RUNS_FILE = self._orig_runs
        self.tmp.cleanup()

    def register_and_approve_image(self, image_id="warehouse_test_001", status="approved"):
        img_path = self.base / f"{image_id}.png"
        meta_path = self.base / f"{image_id}.json"
        img_path.write_bytes(b"\x89PNG")
        scene = make_scene(image_id=image_id)
        meta_path.write_text(json.dumps(scene), encoding="utf-8")
        scene["_metadata_file"] = str(meta_path)

        bm.register_image(image_id, img_path, meta_path, validation_status="passed")
        if status != "needs_review":
            bm.update_image_approval(image_id, status)
        return scene, img_path, meta_path


class TestDatabaseMigrationAndSafety(IsolatedStage2TestCase):
    def test_stage1_database_migrates_without_losing_images_or_questions(self):
        legacy_db = self.base / "legacy.db"
        bm.DATABASE_PATH = legacy_db
        conn = sqlite3.connect(legacy_db)
        try:
            conn.execute("""
                CREATE TABLE images (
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
            conn.execute("""
                CREATE TABLE questions (
                    question_id TEXT PRIMARY KEY,
                    image_id TEXT NOT NULL,
                    question_text TEXT NOT NULL,
                    question_data TEXT NOT NULL,
                    validation_status TEXT DEFAULT 'pending',
                    approval_status TEXT DEFAULT 'needs_review',
                    review_notes TEXT,
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY (image_id) REFERENCES images(image_id)
                )
            """)
            conn.execute("""
                CREATE TABLE evaluation_runs (
                    run_id TEXT PRIMARY KEY,
                    model_name TEXT,
                    started_at TEXT NOT NULL,
                    completed_at TEXT,
                    status TEXT DEFAULT 'running'
                )
            """)

            # Preserve existing image approvals during migration.
            conn.execute("""
                INSERT INTO images VALUES (
                    'img_keep', '/tmp/img_keep.png', '/tmp/img_keep.json',
                    1, 'passed', 'approved', 'looks good',
                    '2026-01-01T00:00:00+00:00'
                )
            """)
            conn.execute("""
                INSERT INTO images VALUES (
                    'img_rej', '/tmp/img_rej.png', '/tmp/img_rej.json',
                    1, 'passed', 'rejected', 'bad scene',
                    '2026-01-01T00:00:00+00:00'
                )
            """)

            legacy_q = json.dumps({
                "question": "How many workers are visible in the image?",
                "answer": 2,
                "category": "object_counting",
                "image_id": "img_keep",
                "object_type": "worker",
                "question_style": "visual",
                "evaluation_mode": "visual",
            })
            conn.execute(
                """
                INSERT INTO questions VALUES (
                    'img_keep:count:worker',
                    'img_keep',
                    'How many workers are visible in the image?',
                    ?, 'passed', 'approved', 'pre-existing',
                    '2026-01-01T00:00:00+00:00'
                )
                """,
                (legacy_q,),
            )
            conn.commit()
        finally:
            conn.close()

        # Run Stage 2 migration twice to verify idempotency.
        bm.initialize_database()
        bm.initialize_database()

        conn = sqlite3.connect(legacy_db)
        try:
            columns = {
                row[1] for row in conn.execute("PRAGMA table_info(questions)")
            }
        finally:
            conn.close()

        self.assertIn("question_version", columns)

        images = {img["image_id"]: img for img in bm.get_images()}
        self.assertEqual(images["img_keep"]["approval_status"], "approved")
        self.assertEqual(images["img_keep"]["review_notes"], "looks good")
        self.assertEqual(images["img_rej"]["approval_status"], "rejected")

        qs = bm.get_questions(image_id="img_keep")
        self.assertEqual(len(qs), 1)
        q = qs[0]
        self.assertEqual(q["approval_status"], "approved")
        self.assertEqual(q["validation_status"], "passed")
        self.assertEqual(q["answer"], 2)
        self.assertEqual(q["category"], "object_counting")
        self.assertEqual(q["evaluation_mode"], "visual")
        self.assertTrue(q["question_fingerprint"])

        versions = bm.get_question_versions("img_keep:count:worker")
        self.assertEqual(len(versions), 1)
        self.assertEqual(versions[0]["question_version"], 1)


class TestQuestionPersistenceAndEligibility(IsolatedStage2TestCase):
    def test_cannot_generate_or_save_for_unapproved_or_unvalidated_image(self):
        scene_unapproved, _, _ = self.register_and_approve_image("img_unapproved", status="needs_review")
        tasks = qgen.generate_questions(scene_unapproved)
        with self.assertRaises(ValueError):
            bm.save_generated_questions("img_unapproved", tasks, scene_unapproved)

        scene_approved, _, _ = self.register_and_approve_image("img_approved", status="approved")
        tasks_ok = qgen.generate_questions(scene_approved)
        with self.assertRaises(ValueError):
            bm.save_generated_questions("img_approved", tasks_ok, scene_approved, is_image_validated=False)

    def test_question_persistence_retains_all_required_fields(self):
        scene, _, _ = self.register_and_approve_image("img_1", status="approved")
        tasks = qgen.generate_questions(scene)
        report = bm.save_generated_questions("img_1", tasks, scene)

        # 4 counting + 2 workers * 1 zone * 2 styles = 8 questions
        self.assertEqual(report["total"], 8)
        self.assertEqual(report["created"], 8)
        self.assertEqual(report["valid_count"], 8)
        self.assertEqual(report["invalid_count"], 0)

        saved = bm.get_questions(image_id="img_1")
        self.assertEqual(len(saved), 8)
        for q in saved:
            self.assertTrue(q["question_id"])
            self.assertEqual(q["image_id"], "img_1")
            self.assertTrue(q["question_text"])
            self.assertIsNotNone(q["reference_answer"])
            self.assertIn(q["category"], {"object_counting", "spatial_reasoning"})
            self.assertIn(q["question_style"], {"visual", "visual_reference", "id_based"})
            self.assertIn(q["evaluation_mode"], {"visual", "metadata_only"})
            self.assertEqual(q["question_version"], 1)
            self.assertEqual(q["validation_status"], "passed")
            self.assertEqual(q["approval_status"], "needs_review")
            self.assertTrue(q["updated_at"])

        worker_count = bm.get_question("img_1:count:worker")
        self.assertIs(type(worker_count["answer"]), int)
        self.assertEqual(worker_count["answer"], 2)


class TestDuplicatePreventionAndVersioning(IsolatedStage2TestCase):
    def test_duplicate_registration_is_prevented_and_preserves_approval(self):
        scene, _, _ = self.register_and_approve_image("img_dup", status="approved")
        tasks = qgen.generate_questions(scene)
        bm.save_generated_questions("img_dup", tasks, scene)

        bm.update_question_approval("img_dup:count:worker", "approved")

        # Duplicate within batch + repeat save of identical questions
        res = bm.save_generated_questions("img_dup", tasks + [tasks[0]], scene)
        self.assertEqual(res["total"], 8)
        self.assertEqual(res["unchanged"], 8)
        self.assertEqual(res["created"], 0)
        self.assertEqual(res["versioned"], 0)

        q = bm.get_question("img_dup:count:worker")
        self.assertEqual(q["question_version"], 1)
        self.assertEqual(q["approval_status"], "approved")
        self.assertEqual(len(bm.get_questions(image_id="img_dup")), 8)

    def test_editing_or_changing_approved_question_creates_new_version_and_invalidates_approval(self):
        scene, _, _ = self.register_and_approve_image("img_ver", status="approved")
        tasks = qgen.generate_questions(scene)
        bm.save_generated_questions("img_ver", tasks, scene)

        qid = "img_ver:count:worker"
        bm.update_question_approval(qid, "approved", review_notes="v1 approved")

        # Edit question text
        outcome = bm.update_question_content(
            qid,
            question_text="How many workers appear in this warehouse image?",
            reference_answer=2,
            scene=scene,
        )
        self.assertEqual(outcome["action"], "versioned")
        updated = bm.get_question(qid)
        self.assertEqual(updated["question_version"], 2)
        self.assertEqual(updated["approval_status"], "needs_review")
        self.assertEqual(updated["validation_status"], "passed")
        self.assertEqual(updated["question_text"], "How many workers appear in this warehouse image?")

        # Version history preserves v1 intact as approved
        versions = bm.get_question_versions(qid)
        self.assertEqual([v["question_version"] for v in versions], [1, 2])
        self.assertEqual(versions[0]["approval_status"], "approved")
        self.assertEqual(versions[0]["question_text"], "How many workers are visible in the image?")
        self.assertEqual(versions[1]["approval_status"], "needs_review")

        # Stale version approval is rejected
        with self.assertRaises(ValueError):
            bm.update_question_approval(qid, "approved", expected_version=1)

        # Approving current v2 succeeds
        bm.update_question_approval(qid, "approved", expected_version=2)
        self.assertEqual(bm.get_question(qid)["approval_status"], "approved")


class TestApprovalTransitionsAndInvalidRejection(IsolatedStage2TestCase):
    def test_approval_transitions_and_invalid_question_cannot_be_approved(self):
        scene, _, _ = self.register_and_approve_image("img_val", status="approved")
        valid_tasks = qgen.generate_questions(scene)

        # Add an invalid question (wrong worker count)
        bad_task = {
            "question": "How many workers are visible in the image?",
            "answer": 999,
            "category": "object_counting",
            "image_id": "img_val",
            "object_type": "worker",
            "question_style": "visual",
            "evaluation_mode": "visual",
            "question_id": "img_val:count:worker_bad",
        }
        report = bm.save_generated_questions("img_val", valid_tasks + [bad_task], scene)
        self.assertEqual(report["invalid_count"], 1)

        bad = bm.get_question("img_val:count:worker_bad")
        self.assertEqual(bad["validation_status"], "failed")
        self.assertTrue(bad["validation_errors"])

        # Requirement 9: invalid questions must NOT be approvable
        with self.assertRaises(ValueError):
            bm.update_question_approval("img_val:count:worker_bad", "approved")

        # Pending (unvalidated) questions must NOT be approvable either
        bm.register_question(
            "img_val:pending_q",
            "img_val",
            "Pending question?",
            {"question": "Pending question?", "answer": 1, "category": "object_counting"},
            validation_status="pending",
        )
        with self.assertRaises(ValueError):
            bm.update_question_approval("img_val:pending_q", "approved")

        # Invalid question CAN be rejected or returned for review
        bm.update_question_approval("img_val:count:worker_bad", "rejected", review_notes="wrong count")
        self.assertEqual(bm.get_question("img_val:count:worker_bad")["approval_status"], "rejected")
        bm.update_question_approval("img_val:count:worker_bad", "needs_review")
        self.assertEqual(bm.get_question("img_val:count:worker_bad")["approval_status"], "needs_review")

        # Valid question transitions: needs_review -> approved -> rejected -> needs_review
        good_id = "img_val:count:forklift"
        bm.update_question_approval(good_id, "approved")
        self.assertEqual(bm.get_question(good_id)["approval_status"], "approved")
        bm.update_question_approval(good_id, "rejected")
        self.assertEqual(bm.get_question(good_id)["approval_status"], "rejected")
        bm.update_question_approval(good_id, "needs_review")
        self.assertEqual(bm.get_question(good_id)["approval_status"], "needs_review")

        # Bulk approval skips invalid and metadata_only when visual_only=True
        bulk = bm.approve_valid_questions_for_image("img_val", visual_only=True)
        self.assertEqual(bulk["approved"], 6)  # 4 counting + 2 visual_reference spatial
        self.assertGreaterEqual(bulk["skipped_invalid"], 1)

        # Filtering by approval & validation status
        approved_passed = bm.get_questions(
            image_id="img_val", approval_status="approved", validation_status="passed"
        )
        self.assertEqual(len(approved_passed), 6)
        failed_qs = bm.get_questions(image_id="img_val", validation_status="failed")
        self.assertEqual(len(failed_qs), 1)


class TestMetadataOnlyExclusionAndApprovedRetrieval(IsolatedStage2TestCase):
    def test_metadata_only_excluded_from_approved_visual_retrieval(self):
        scene, _, _ = self.register_and_approve_image("img_meta", status="approved")
        tasks = qgen.generate_questions(scene)
        bm.save_generated_questions("img_meta", tasks, scene)

        # Even if a human approves EVERY valid question (including metadata_only),
        # get_approved_visual_questions must exclude metadata_only.
        bm.approve_valid_questions_for_image("img_meta", visual_only=False)

        all_approved = bm.get_questions(image_id="img_meta", approval_status="approved")
        self.assertEqual(len(all_approved), 8)  # 6 visual + 2 metadata_only

        visual_only = bm.get_approved_visual_questions(["img_meta"])
        self.assertEqual(len(visual_only), 6)
        self.assertEqual({q["evaluation_mode"] for q in visual_only}, {"visual"})
        self.assertNotIn("id_based", {q["question_style"] for q in visual_only})

        # Unapproving the image also excludes its questions from approved retrieval
        bm.update_image_approval("img_meta", "needs_review")
        self.assertEqual(bm.get_approved_visual_questions(["img_meta"]), [])


class TestSavedQuestionEvaluation(IsolatedStage2TestCase):
    def test_evaluation_loads_saved_questions_without_regeneration_and_logs_version(self):
        scene, img_path, _ = self.register_and_approve_image("img_eval", status="approved")
        tasks = qgen.generate_questions(scene)
        bm.save_generated_questions("img_eval", tasks, scene)

        # Approve all valid visual questions
        bm.approve_valid_questions_for_image("img_eval", visual_only=True)
        # Also approve one metadata_only question to prove evaluator still excludes it
        meta_q = bm.get_questions(image_id="img_eval", evaluation_mode="metadata_only")[0]
        bm.update_question_approval(meta_q["question_id"], "approved")

        # Reject one visual question so it is excluded
        rejected_q_id = "img_eval:count:rack"
        bm.update_question_approval(rejected_q_id, "rejected")

        # Edit one visual question -> v2 and approve v2
        revised_q_id = "img_eval:count:worker"
        bm.update_question_content(
            revised_q_id,
            question_text="Count every worker visible in the warehouse image.",
            reference_answer=2,
            scene=scene,
        )
        bm.update_question_approval(revised_q_id, "approved", expected_version=2)

        # Remove metadata file & assert generate_questions is NEVER called during eval planning/run
        Path(scene["_metadata_file"]).unlink()
        with mock.patch(
            "task_generator.questions.generate_questions",
            side_effect=AssertionError("generate_questions must not be called at evaluation time"),
        ):
            info = er.build_saved_evaluation_plan([scene])

        self.assertEqual(info["expected_total"], 5)  # 6 visual - 1 rejected
        breakdown = info["breakdown"][0]
        self.assertEqual(breakdown["sent_to_gemini"], 5)
        self.assertEqual(breakdown["metadata_only_excluded"], 2)
        self.assertEqual(breakdown["unapproved_excluded"], 1)

        # Run evaluation with an oracle mock
        by_qid = {t["question_id"]: t for t in info["plan"]["img_eval"]["tasks"]}
        self.assertEqual(by_qid[revised_q_id]["question_version"], 2)
        self.assertEqual(by_qid["img_eval:count:pallet"]["question_version"], 1)

        prompt_to_answer = {t["question"]: str(t["answer"]) for t in by_qid.values()}

        def fake_ask(_path, prompt):
            return {
                "ok": True,
                "text": prompt_to_answer[prompt],
                "latency_ms": 5,
                "retry_count": 0,
                "model_name": "mock-gemini",
            }

        summary = er.run_individual_evaluation(
            info["plan"],
            {"img_eval": img_path},
            model_name="mock-gemini",
            ask_fn=fake_ask,
            inter_call_delay=0,
            expected_total=info["expected_total"],
            expected_fingerprint=info["fingerprint"],
        )
        self.assertEqual(summary["attempted"], 5)
        self.assertEqual(summary["metrics"]["strict_accuracy"], 100.0)

        saved_results, skipped = rl.load_results()
        self.assertEqual(skipped, 0)
        self.assertEqual(len(saved_results), 5)
        versions_logged = {r["question_id"]: r["question_version"] for r in saved_results}
        self.assertEqual(versions_logged[revised_q_id], 2)
        self.assertEqual(versions_logged["img_eval:count:pallet"], 1)
        self.assertTrue(all(r["evaluation_mode"] == "visual" for r in saved_results))

    def test_runner_refuses_unapproved_or_invalid_or_changed_saved_plan_before_api_call(self):
        scene, img_path, _ = self.register_and_approve_image("img_guard", status="approved")
        tasks = qgen.generate_questions(scene)
        bm.save_generated_questions("img_guard", tasks, scene)
        bm.approve_valid_questions_for_image("img_guard", visual_only=True)

        preview = er.build_saved_evaluation_plan([scene])
        calls = []

        def fake_ask(_p, q):
            calls.append(q)
            return {"ok": True, "text": "1", "latency_ms": 1, "retry_count": 0, "model_name": "m"}

        # 1. Tamper approval_status in plan -> refused before API call
        tampered = er.build_saved_evaluation_plan([scene])
        tampered["plan"]["img_guard"]["tasks"][0]["approval_status"] = "needs_review"
        with self.assertRaises(er.PlanError):
            er.run_individual_evaluation(
                tampered["plan"], {"img_guard": img_path}, model_name="m", ask_fn=fake_ask, inter_call_delay=0
            )
        self.assertEqual(calls, [])

        # 2. Tamper validation_status in plan -> refused before API call
        tampered2 = er.build_saved_evaluation_plan([scene])
        tampered2["plan"]["img_guard"]["tasks"][0]["validation_status"] = "failed"
        with self.assertRaises(er.PlanError):
            er.run_individual_evaluation(
                tampered2["plan"], {"img_guard": img_path}, model_name="m", ask_fn=fake_ask, inter_call_delay=0
            )
        self.assertEqual(calls, [])

        # 3. Question unapproved in SQLite between preview and run -> fingerprint mismatch refused
        bm.update_question_approval("img_guard:count:rack", "needs_review")
        fresh = er.build_saved_evaluation_plan([scene])
        with self.assertRaises(er.PlanError):
            er.run_individual_evaluation(
                fresh["plan"],
                {"img_guard": img_path},
                model_name="m",
                ask_fn=fake_ask,
                inter_call_delay=0,
                expected_total=preview["expected_total"],
                expected_fingerprint=preview["fingerprint"],
            )
        self.assertEqual(calls, [])


class TestQuestionValidatorHelpers(unittest.TestCase):
    def test_validate_question_and_detailed_preserve_stage1_contract(self):
        scene = make_scene("img_qv")
        tasks = qgen.generate_questions(scene)
        self.assertEqual(qv.validate_questions(tasks, scene), [])
        detailed = qv.validate_questions_detailed(tasks, scene)
        self.assertEqual(len(detailed), len(tasks))
        self.assertTrue(all(item["passed"] for item in detailed))

        bad = dict(tasks[0], answer=99)
        single = qv.validate_question(bad, scene)
        self.assertFalse(single["passed"])
        self.assertIn("Incorrect object count answer", single["errors"])


if __name__ == "__main__":
    unittest.main()
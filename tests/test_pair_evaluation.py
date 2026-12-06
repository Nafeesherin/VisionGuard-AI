"""Stage 3 paired counterfactual evaluation tests.

Run from the project root:
    python -m unittest tests.test_pair_evaluation -v

These tests use temporary SQLite databases and fake model functions.
They do not call Gemini or consume API credits.
"""
import hashlib
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

from evaluation.pair_evaluation import (
    EXPECTED_TRANSITION,
    build_pair_question,
    initialize_pair_schema,
    list_pair_questions,
    normalize_transition,
    run_pair_evaluation,
    save_pair_question,
    set_pair_question_approval,
)


def make_scene(image_id, variant, worker_x):
    return {
        "image_id": image_id,
        "pair_id": "pair_test_001",
        "variant": variant,
        "image_width": 640,
        "image_height": 480,
        "objects": [
            {
                "object_id": "worker_001",
                "type": "worker",
                "x": worker_x,
                "y": 180,
                "width": 30,
                "height": 50,
            }
        ],
        "safety_zones": [
            {
                "zone_id": "zone_001",
                "type": "forklift_safety_zone",
                "x1": 100,
                "y1": 100,
                "x2": 300,
                "y2": 300,
            }
        ],
    }


class PairEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.connection = sqlite3.connect(":memory:")
        self.connection.row_factory = sqlite3.Row
        initialize_pair_schema(self.connection)

        self.inside_scene = make_scene("inside_001", "inside", 200)
        self.outside_scene = make_scene("outside_001", "outside", 400)
        self.task = build_pair_question(
            "pair_test_001", self.inside_scene, self.outside_scene
        )

        self.inside_path = self.root / "inside.png"
        self.outside_path = self.root / "outside.png"
        # The runner validates file existence; the fake model does not decode them.
        self.inside_path.write_bytes(b"fake-inside-image")
        self.outside_path.write_bytes(b"fake-outside-image")
        self.image_paths = {
            "inside_001": self.inside_path,
            "outside_001": self.outside_path,
        }

    def tearDown(self):
        self.connection.close()
        self.temp_dir.cleanup()

    def test_builds_expected_inside_to_outside_pair_question(self):
        self.assertEqual(self.task["expected_transition"], EXPECTED_TRANSITION)
        self.assertEqual(self.task["inside_reference_answer"], "fully_inside")
        self.assertEqual(self.task["outside_reference_answer"], "outside")
        self.assertEqual(self.task["validation_status"], "passed")
        self.assertEqual(self.task["approval_status"], "needs_review")

    def test_rejects_mismatched_pair_or_variant(self):
        wrong_pair = dict(self.outside_scene, pair_id="another_pair")
        with self.assertRaises(ValueError):
            build_pair_question(
                "pair_test_001", self.inside_scene, wrong_pair
            )

        wrong_variant = dict(self.outside_scene, variant="inside")
        with self.assertRaises(ValueError):
            build_pair_question(
                "pair_test_001", self.inside_scene, wrong_variant
            )

    def test_sqlite_storage_and_approval_transitions(self):
        saved = save_pair_question(self.connection, self.task)
        self.connection.commit()
        self.assertEqual(saved["question_version"], 1)
        self.assertEqual(saved["approval_status"], "needs_review")
        self.assertEqual(len(list_pair_questions(self.connection, "pair_test_001")), 1)

        with self.assertRaises(ValueError):
            set_pair_question_approval(
                self.connection, self.task["pair_question_id"], "invalid"
            )

        set_pair_question_approval(
            self.connection, self.task["pair_question_id"], "approved"
        )
        self.connection.commit()
        row = list_pair_questions(self.connection, "pair_test_001")[0]
        self.assertEqual(row["approval_status"], "approved")

        set_pair_question_approval(
            self.connection, self.task["pair_question_id"], "rejected"
        )
        self.connection.commit()
        row = list_pair_questions(self.connection, "pair_test_001")[0]
        self.assertEqual(row["approval_status"], "rejected")

    def test_changed_question_content_creates_new_version_and_needs_review(self):
        first = save_pair_question(self.connection, self.task)
        changed = dict(self.task)
        changed["question_text"] = self.task["question_text"] + " Identify the same worker."
        fingerprint_payload = {
            key: value for key, value in changed.items() if key != "fingerprint"
        }
        changed["fingerprint"] = hashlib.sha256(
            json.dumps(fingerprint_payload, sort_keys=True).encode("utf-8")
        ).hexdigest()

        second = save_pair_question(self.connection, changed)
        self.assertEqual(first["question_version"], 1)
        self.assertEqual(second["question_version"], 2)
        self.assertEqual(second["approval_status"], "needs_review")

    def test_unapproved_question_is_refused_before_model_call(self):
        calls = []

        def fake_model(*args):
            calls.append(args)
            return "fully_inside->outside"

        with self.assertRaises(ValueError):
            run_pair_evaluation(
                [self.task],
                self.image_paths,
                ask_pair_fn=fake_model,
                inter_call_delay=0,
            )
        self.assertEqual(calls, [])

    def test_both_images_are_sent_in_exactly_one_model_call(self):
        approved = dict(self.task, approval_status="approved", question_version=1)
        calls = []

        def fake_model(inside_path, outside_path, question):
            calls.append((inside_path, outside_path, question))
            return "fully_inside->outside"

        summary = run_pair_evaluation(
            [approved],
            self.image_paths,
            ask_pair_fn=fake_model,
            model_name="fake-model",
            inter_call_delay=0,
        )

        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][0], self.inside_path)
        self.assertEqual(calls[0][1], self.outside_path)
        self.assertEqual(summary["attempted"], 1)
        self.assertEqual(summary["correct"], 1)
        self.assertEqual(summary["records"][0]["outcome"], "correct")

    def test_incorrect_uncertain_and_api_error_are_separated(self):
        approved = dict(self.task, approval_status="approved", question_version=1)

        incorrect = run_pair_evaluation(
            [approved], self.image_paths,
            ask_pair_fn=lambda *_: "partially_inside->outside",
            inter_call_delay=0,
        )
        self.assertEqual(incorrect["incorrect"], 1)

        uncertain = run_pair_evaluation(
            [approved], self.image_paths,
            ask_pair_fn=lambda *_: "Uncertain",
            inter_call_delay=0,
        )
        self.assertEqual(uncertain["uncertain"], 1)
        self.assertIsNone(uncertain["accuracy"])

        def failing_model(*_):
            raise RuntimeError("simulated API failure")

        failed = run_pair_evaluation(
            [approved], self.image_paths,
            ask_pair_fn=failing_model,
            inter_call_delay=0,
        )
        self.assertEqual(failed["api_errors"], 1)
        self.assertEqual(failed["records"][0]["outcome"], "api_error")
        self.assertIsNone(failed["records"][0]["is_correct"])

    def test_missing_image_is_rejected_before_model_call(self):
        approved = dict(self.task, approval_status="approved", question_version=1)
        calls = []

        with self.assertRaises(FileNotFoundError):
            run_pair_evaluation(
                [approved],
                {"inside_001": self.inside_path, "outside_001": self.root / "missing.png"},
                ask_pair_fn=lambda *args: calls.append(args),
                inter_call_delay=0,
            )
        self.assertEqual(calls, [])

    def test_transition_normalization(self):
        self.assertEqual(normalize_transition("fully_inside->outside"), EXPECTED_TRANSITION)
        self.assertEqual(normalize_transition("inside->outside"), EXPECTED_TRANSITION)
        self.assertEqual(
    normalize_transition("partially_inside->outside"),
    "partially_inside->outside"
)
        self.assertIsNone(normalize_transition("Uncertain"))


if __name__ == "__main__":
    unittest.main()

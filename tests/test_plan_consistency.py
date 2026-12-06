"""Preview-vs-run consistency tests. MOCKED model; no Gemini call is made.

Run from the project root:
    python -m unittest tests.test_plan_consistency -v
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from evaluation import evaluation_runner as er   # noqa: E402
from evaluation import results_logger as rl      # noqa: E402


def write_scene(folder, image_id, workers, zones):
    scene = {"image_id": image_id, "image_width": 900, "image_height": 600,
             "objects": [], "safety_zones": []}
    for k, (x, y) in enumerate(workers, 1):
        scene["objects"].append({"object_id": f"w{k}", "type": "worker", "x": x, "y": y, "width": 20, "height": 40})
    for k, z in enumerate(zones, 1):
        scene["safety_zones"].append({"zone_id": f"z{k}", "x1": z[0], "y1": z[1], "x2": z[2], "y2": z[3]})
    path = folder / f"{image_id}.json"
    path.write_text(json.dumps(scene), encoding="utf-8")
    scene["_metadata_file"] = str(path)
    return scene


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        base = Path(self.tmp.name)
        self._saved = (rl.RESULTS_FILE, er.RUNS_FILE)
        rl.RESULTS_FILE = base / "results.jsonl"
        er.RUNS_FILE = base / "runs.jsonl"
        self.scenes = [
            write_scene(base, "a", [(100, 100), (450, 300)], [(0, 0, 200, 200)]),
            write_scene(base, "b", [(100, 100), (450, 300), (800, 500)], [(0, 0, 200, 200), (300, 200, 600, 400)]),
            write_scene(base, "c", [(100, 100)], [(0, 0, 200, 200)]),
        ]
        self.calls = []

    def tearDown(self):
        rl.RESULTS_FILE, er.RUNS_FILE = self._saved
        self.tmp.cleanup()

    def ask(self, path, question):
        self.calls.append(question)
        return {"ok": True, "text": "x", "latency_ms": 1, "retry_count": 0, "model_name": "mock"}

    def run_plan(self, info, **kw):
        return er.run_individual_evaluation(
            info["plan"], {i: Path(i) for i in info["plan"]}, model_name="mock",
            ask_fn=self.ask, inter_call_delay=0, **kw)


class TestConsistency(Base):
    def test_preview_equals_planned_equals_attempted(self):
        info = er.build_evaluation_plan(self.scenes)
        summary = self.run_plan(info, expected_total=info["expected_total"],
                                expected_fingerprint=info["fingerprint"])
        self.assertEqual(info["expected_total"], 21)       # 6 + 10 + 5
        self.assertEqual(summary["planned_questions"], 21)
        self.assertEqual(summary["attempted"], 21)
        self.assertEqual(len(self.calls), 21)
        self.assertEqual(summary["previewed_questions"], 21)

    def test_visual_questions_are_not_dropped(self):
        # 4 counting + 1 visual spatial per (worker x zone); metadata-only excluded.
        info = er.build_evaluation_plan(self.scenes)
        expected = {"a": 4 + 2 * 1, "b": 4 + 3 * 2, "c": 4 + 1 * 1}
        got = {r["image_id"]: r["sent_to_gemini"] for r in info["breakdown"]}
        self.assertEqual(got, expected)
        meta = {r["image_id"]: r["metadata_only_excluded"] for r in info["breakdown"]}
        self.assertEqual(meta, {"a": 2, "b": 6, "c": 1})

    def test_breakdown_adds_up(self):
        info = er.build_evaluation_plan(self.scenes)
        for row in info["breakdown"]:
            self.assertEqual(row["object_counting"] + row["spatial_reasoning"] + row["other_visual"],
                             row["sent_to_gemini"])
        self.assertEqual(sum(r["sent_to_gemini"] for r in info["breakdown"]), info["expected_total"])
        listed = er.planned_question_rows(info["plan"])
        self.assertEqual(len(listed), info["expected_total"])
        self.assertEqual({r["evaluation_mode"] for r in listed}, {"visual"})
        self.assertNotIn("id_based", {r["question_style"] for r in listed})

    def test_metadata_only_question_is_refused_before_any_call(self):
        info = er.build_evaluation_plan(self.scenes)
        rogue = dict(info["plan"]["a"]["tasks"][0])
        rogue.update(question_id="a:rogue", evaluation_mode="metadata_only", question_style="id_based")
        info["plan"]["a"]["tasks"].append(rogue)
        with self.assertRaises(er.PlanError):
            self.run_plan(info)
        self.assertEqual(self.calls, [])
        self.assertFalse(rl.RESULTS_FILE.exists())

    def test_count_mismatch_refused_before_any_call(self):
        info = er.build_evaluation_plan(self.scenes)
        with self.assertRaises(er.PlanError) as ctx:
            self.run_plan(info, expected_total=info["expected_total"] - 2)
        self.assertIn("previewed", str(ctx.exception))
        self.assertEqual(self.calls, [])

    def test_changed_questions_with_same_count_refused(self):
        info = er.build_evaluation_plan(self.scenes)
        original = info["fingerprint"]
        info["plan"]["a"]["tasks"][0]["question_fingerprint"] = "changed"
        with self.assertRaises(er.PlanError):
            self.run_plan(info, expected_fingerprint=original)
        self.assertEqual(self.calls, [])

    def test_existing_history_untouched_by_refused_run(self):
        rl.RESULTS_FILE.write_text('{"run_id":"old","image_id":"a","reference_answer":1,'
                                   '"model_answer":"1","normalized_answer":1,"is_correct":true}\n',
                                   encoding="utf-8")
        before = rl.RESULTS_FILE.read_text(encoding="utf-8")
        info = er.build_evaluation_plan(self.scenes)
        with self.assertRaises(er.PlanError):
            self.run_plan(info, expected_total=1)
        self.assertEqual(rl.RESULTS_FILE.read_text(encoding="utf-8"), before)

    def test_subset_after_dropped_image_matches(self):
        # Start-time flow when one selected image is no longer eligible.
        preview = er.build_evaluation_plan(self.scenes)
        subset_ids = ["a", "c"]
        fresh = er.build_evaluation_plan([s for s in self.scenes if s["image_id"] in subset_ids])
        previewed_subset = {i: preview["plan"][i] for i in subset_ids}
        summary = self.run_plan(
            fresh,
            expected_total=sum(len(e["tasks"]) for e in previewed_subset.values()),
            expected_fingerprint=er.plan_fingerprint(previewed_subset))
        self.assertEqual(summary["attempted"], 6 + 5)


if __name__ == "__main__":
    unittest.main()

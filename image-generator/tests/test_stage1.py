"""Stage 1 tests. MOCKED: no Gemini call is ever made.

Run from the project root:
    python -m unittest tests.test_stage1 -v

The Gemini SDK is replaced by a fake (see FakeClient), so these tests prove
the retry/classification/logging code paths only - not real API behaviour.
"""
import json
import socket
import sys
import tempfile
import types as pytypes
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

# ---- fake google.genai + key, installed before importing model_interface ----
import os
os.environ.setdefault("GEMINI_API_KEY", "AIzaSyFAKEFAKEFAKEFAKEFAKEFAKEFAKE12345")

if "google.genai" not in sys.modules or os.environ.get("VG_FORCE_FAKE_GENAI"):
    google = pytypes.ModuleType("google")
    genai = pytypes.ModuleType("google.genai")
    gtypes = pytypes.ModuleType("google.genai.types")

    class _Client:
        def __init__(self, **kw):
            self.models = self
        def generate_content(self, **kw):
            raise RuntimeError("replaced in tests")

    class _HttpOptions:
        def __init__(self, **kw):
            self.kw = kw

    class _Part:
        @staticmethod
        def from_bytes(data, mime_type):
            return ("part", mime_type, len(data))

    genai.Client = _Client
    gtypes.HttpOptions = _HttpOptions
    gtypes.Part = _Part
    genai.types = gtypes
    google.genai = genai
    sys.modules.update({"google": google, "google.genai": genai, "google.genai.types": gtypes})

from evaluation import model_interface as mi          # noqa: E402
from evaluation import results_logger as rl           # noqa: E402
from evaluation import evaluation_runner as er        # noqa: E402

FAKE_KEY = os.environ["GEMINI_API_KEY"]


class ApiError(Exception):
    def __init__(self, code, message):
        super().__init__(f"{code} {message}")
        self.code = code


class Resp:
    def __init__(self, text):
        self.text = text


class FakeClient:
    """Plays back a list of outcomes: Exception -> raise, str -> response."""
    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.calls = 0
        self.models = self
    def generate_content(self, **kw):
        self.calls += 1
        item = self.outcomes.pop(0)
        if isinstance(item, Exception):
            raise item
        return Resp(item)


def gaierror():
    return socket.gaierror(11001, "getaddrinfo failed")


class TestClassification(unittest.TestCase):
    def test_dns_failure_is_retryable(self):
        info = mi.classify_error(gaierror())
        self.assertEqual(info["error_type"], "dns_failure")
        self.assertTrue(info["retryable"])

    def test_wrapped_dns_failure(self):
        try:
            try:
                raise gaierror()
            except OSError as inner:
                raise RuntimeError("[Errno 11001] getaddrinfo failed") from inner
        except RuntimeError as outer:
            self.assertEqual(mi.classify_error(outer)["error_type"], "dns_failure")

    def test_http_statuses(self):
        cases = {429: ("rate_limited", True), 503: ("server_error", True),
                 500: ("server_error", True), 401: ("auth_error", False),
                 403: ("auth_error", False), 400: ("invalid_request", False),
                 404: ("invalid_request", False)}
        for code, (kind, retry) in cases.items():
            info = mi.classify_error(ApiError(code, "boom"))
            self.assertEqual((info["error_type"], info["retryable"]), (kind, retry), code)

    def test_invalid_key_is_auth_not_retryable(self):
        info = mi.classify_error(ApiError(400, "API key not valid. Please pass a valid API key."))
        self.assertEqual(info["error_type"], "auth_error")
        self.assertFalse(info["retryable"])

    def test_timeout_and_connection(self):
        self.assertEqual(mi.classify_error(TimeoutError("timed out"))["error_type"], "timeout")
        self.assertEqual(mi.classify_error(ConnectionResetError("reset"))["error_type"], "connection_error")

    def test_key_is_redacted(self):
        info = mi.classify_error(RuntimeError(f"bad url ...?key={FAKE_KEY} failed"))
        self.assertNotIn(FAKE_KEY, info["message"])
        self.assertNotIn("AIzaSy", info["message"])


class TestCallGemini(unittest.TestCase):
    def setUp(self):
        self.sleeps = []
        self._orig = mi.client

    def tearDown(self):
        mi.client = self._orig

    def test_retries_dns_then_succeeds(self):
        mi.client = FakeClient([gaierror(), gaierror(), "3"])
        result = mi.call_gemini(["x"], sleep_fn=self.sleeps.append)
        self.assertTrue(result["ok"])
        self.assertEqual(result["text"], "3")
        self.assertEqual(result["retry_count"], 2)
        self.assertEqual(len(self.sleeps), 2)
        self.assertGreater(self.sleeps[1], self.sleeps[0] * 1.2)  # exponential growth

    def test_auth_error_not_retried(self):
        mi.client = FakeClient([ApiError(401, "unauthenticated")])
        result = mi.call_gemini(["x"], sleep_fn=self.sleeps.append)
        self.assertFalse(result["ok"])
        self.assertEqual(result["attempts"], 1)
        self.assertEqual(self.sleeps, [])
        self.assertIsNone(result["text"])

    def test_retries_are_bounded(self):
        mi.client = FakeClient([gaierror()] * 10)
        result = mi.call_gemini(["x"], sleep_fn=self.sleeps.append)
        self.assertFalse(result["ok"])
        self.assertEqual(result["attempts"], mi.MAX_RETRIES)
        self.assertEqual(result["error_type"], "dns_failure")
        self.assertIsNone(result["text"])          # a failure is never answer text
        self.assertEqual(len(self.sleeps), mi.MAX_RETRIES - 1)

    def test_empty_response_retried_then_fails(self):
        mi.client = FakeClient(["", "  ", None, ""])
        result = mi.call_gemini(["x"], sleep_fn=self.sleeps.append)
        self.assertFalse(result["ok"])
        self.assertEqual(result["error_type"], "empty_response")

    def test_key_never_in_result(self):
        mi.client = FakeClient([RuntimeError(f"url?key={FAKE_KEY}")] * 5)
        result = mi.call_gemini(["x"], sleep_fn=lambda s: None)
        self.assertNotIn(FAKE_KEY, json.dumps(result))

    def test_legacy_ask_gemini_raises_on_failure(self):
        mi.client = FakeClient([ApiError(401, "no")])
        with tempfile.TemporaryDirectory() as tmp:
            img = Path(tmp) / "a.png"
            img.write_bytes(b"\x89PNG")
            with self.assertRaises(mi.GeminiAPIError):
                mi.ask_gemini(img, "q")

    def test_missing_image_is_local_error_not_prediction(self):
        result = mi.ask_gemini_detailed("/nonexistent/x.png", "q")
        self.assertFalse(result["ok"])
        self.assertEqual(result["error_type"], "local_file_error")


class IsolatedResults(unittest.TestCase):
    """Redirect result files into a temp dir so real results are untouched."""
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        base = Path(self.tmp.name)
        self._saved = (rl.RESULTS_FILE, er.RUNS_FILE)
        rl.RESULTS_FILE = base / "evaluation_results.jsonl"
        er.RUNS_FILE = base / "evaluation_runs.jsonl"

    def tearDown(self):
        rl.RESULTS_FILE, er.RUNS_FILE = self._saved
        self.tmp.cleanup()


class TestLogger(IsolatedResults):
    def test_success_and_failure_records(self):
        ok = rl.save_attempt({"run_id": "r", "image_id": "i", "question": "q",
                              "reference_answer": 2, "model_answer": "2",
                              "normalized_answer": 2, "is_correct": True})
        bad = rl.save_attempt({"run_id": "r", "image_id": "i", "question": "q",
                               "reference_answer": 2, "status": "api_error",
                               "model_answer": "ERROR: should be dropped",
                               "is_correct": False, "error_type": "dns_failure",
                               "error_message": "getaddrinfo failed"})
        self.assertEqual(ok["outcome"], "correct")
        self.assertEqual(bad["outcome"], "api_error")
        self.assertIsNone(bad["model_answer"])
        self.assertIsNone(bad["is_correct"])
        records, skipped = rl.load_results()
        self.assertEqual((len(records), skipped), (2, 0))

    def test_legacy_save_result_signature_still_works(self):
        rl.save_result("r", "img", "q", "object_counting", 3, "3", 3, True, "m")
        records, _ = rl.load_results()
        self.assertEqual(records[0]["outcome"], "correct")
        self.assertEqual(records[0]["suite"], "individual")

    def test_legacy_records_remain_readable_and_untouched(self):
        legacy = [
            {"run_id": "old", "image_id": "a", "question": "q", "category": "c",
             "reference_answer": 1, "model_answer": "1", "normalized_answer": 1,
             "is_correct": True, "model_name": "m"},
            {"run_id": "old", "image_id": "a", "reference_answer": 1,
             "model_answer": "Uncertain", "normalized_answer": None, "is_correct": False},
            {"run_id": "old", "image_id": "a", "reference_answer": 1,
             "model_answer": "2", "normalized_answer": 2, "is_correct": False},
            {"run_id": "old", "image_id": "a", "reference_answer": 1,
             "model_answer": "ERROR: [Errno 11001] getaddrinfo failed",
             "normalized_answer": None, "is_correct": False},
        ]
        text = "\n".join(json.dumps(r) for r in legacy) + "\nnot json\n"
        rl.RESULTS_FILE.write_text(text, encoding="utf-8")
        records, skipped = rl.load_results()
        self.assertEqual(skipped, 1)
        self.assertEqual([r["outcome"] for r in records],
                         ["correct", "uncertain", "incorrect", "api_error"])
        self.assertEqual(rl.RESULTS_FILE.read_text(encoding="utf-8"), text)  # file unchanged

    def test_metrics_exclude_api_failures(self):
        recs = [{"outcome": o} for o in
                ["correct", "correct", "incorrect", "uncertain", "api_error", "api_error"]]
        m = rl.compute_metrics(recs)
        self.assertEqual((m["successful"], m["api_failures"], m["attempts"]), (4, 2, 6))
        self.assertAlmostEqual(m["strict_accuracy"], 50.0)
        self.assertAlmostEqual(m["answered_accuracy"], 2 / 3 * 100)
        self.assertAlmostEqual(m["coverage"], 75.0)
        self.assertIsNone(rl.compute_metrics([{"outcome": "api_error"}])["strict_accuracy"])


# ------------------------------------------------------------------ scenes
def make_scene(image_id, workers, zone=(100, 100, 300, 300), pair=None):
    scene = {
        "image_id": image_id, "image_width": 900, "image_height": 600,
        "objects": [], "safety_zones": [{"zone_id": "zone_1", "x1": zone[0], "y1": zone[1], "x2": zone[2], "y2": zone[3]}],
    }
    for i, (x, y) in enumerate(workers, 1):
        scene["objects"].append({"object_id": f"worker_{i}", "type": "worker", "x": x, "y": y, "width": 20, "height": 40})
    scene["objects"].append({"object_id": "pallet_1", "type": "pallet", "x": 700, "y": 500, "width": 50, "height": 50})
    if pair:
        scene["pair_id"], scene["variant"] = pair
    return scene


class TestEligibilityAndPlanning(IsolatedResults):
    def setUp(self):
        super().setUp()
        self.dir = Path(self.tmp.name) / "meta"
        self.dir.mkdir()
        self.rows, self.approval = [], {}

    def add(self, image_id, status="approved", file=True, pair=None, workers=((200, 200),), register=True):
        scene = make_scene(image_id, list(workers), pair=pair)
        meta = self.dir / f"{image_id}.json"
        meta.write_text(json.dumps(scene), encoding="utf-8")
        scene["_metadata_file"] = str(meta)
        if file:
            (self.dir / f"{image_id}.png").write_bytes(b"png")
        if register:
            self.approval[image_id] = {"approval_status": status}
        self.rows.append(scene)
        return scene

    def path_fn(self, scene):
        p = self.dir / f"{scene['image_id']}.png"
        return p if p.is_file() else None

    def check(self, single=None, pair=None, force=True):
        return er.check_individual_eligibility(
            self.rows, self.approval, image_path_fn=self.path_fn,
            validate_single_fn=single or (lambda i, j: {"passed": True}),
            validate_pair_fn=pair or (lambda pid, recs: {"passed": True}),
            force=force)

    def test_every_scene_in_exactly_one_list_with_reasons(self):
        self.add("ok_1")
        self.add("rej", status="rejected")
        self.add("new", status="needs_review")
        self.add("nofile", file=False)
        self.add("unreg", register=False)
        self.add("bad_val")
        self.add("p1_in", pair=("p1", "inside"))
        self.add("p1_out", pair=("p1", "outside"))
        self.add("p2_in", pair=("p2", "inside"))
        self.add("p2_out", pair=("p2", "outside"), status="rejected")
        self.add("p3_in", pair=("p3", "inside"))                       # no partner
        self.add("p4_in", pair=("p4", "inside"))
        self.add("p4_out", pair=("p4", "outside"))
        eligible, excluded = self.check(
            single=lambda i, j: {"passed": i.stem != "bad_val", "errors": ["synthetic failure"]},
            pair=lambda pid, recs: {"passed": pid != "p4", "errors": ["pair mismatch"]})
        ok = {s["image_id"] for s in eligible}
        reasons = {e["image_id"]: e["reason"] for e in excluded}
        self.assertEqual(ok, {"ok_1", "p1_in", "p1_out"})
        self.assertEqual(len(eligible) + len(excluded), len(self.rows))
        self.assertIn("rejected", reasons["rej"])
        self.assertIn("needs_review", reasons["new"])
        self.assertIn("missing", reasons["nofile"])
        self.assertIn("not registered", reasons["unreg"])
        self.assertIn("synthetic failure", reasons["bad_val"])
        self.assertIn("partner", reasons["p2_in"])
        self.assertIn("rejected", reasons["p2_out"])
        self.assertIn("incomplete", reasons["p3_in"])
        self.assertIn("pair validation failed", reasons["p4_in"])
        self.assertIn("pair validation failed", reasons["p4_out"])

    def test_validator_exception_becomes_exclusion(self):
        self.add("x")
        def boom(i, j):
            raise RuntimeError("renderer missing")
        eligible, excluded = self.check(single=boom)
        self.assertEqual(eligible, [])
        self.assertIn("renderer missing", excluded[0]["reason"])

    def test_plan_uses_only_visual_validated_questions(self):
        a = self.add("img_a", workers=((200, 200), (700, 100)))
        plan = er.plan_individual_questions([a])
        entry = plan["img_a"]
        self.assertIsNone(entry["error"], entry["error"])
        styles = {t["question_style"] for t in entry["tasks"]}
        modes = {t["evaluation_mode"] for t in entry["tasks"]}
        self.assertEqual(modes, {"visual"})
        self.assertNotIn("id_based", styles)
        self.assertEqual(len(entry["tasks"]), 4 + 2)           # 4 counts + 2 workers x 1 zone
        self.assertEqual(entry["metadata_only_count"], 2)
        ids = [t["question_id"] for t in entry["tasks"]]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertTrue(all(t["question_version"] == 1 for t in entry["tasks"]))
        again = er.plan_individual_questions([a])["img_a"]["tasks"]
        self.assertEqual(ids, [t["question_id"] for t in again])      # deterministic

    def test_plan_reports_generation_failure_instead_of_skipping(self):
        a = self.add("crowded", workers=((200, 200), (210, 205)))       # same grid cell -> ValueError
        entry = er.plan_individual_questions([a])["crowded"]
        self.assertEqual(entry["tasks"], [])
        self.assertIn("question generation failed", entry["error"])


class TestRun(IsolatedResults):
    def make_plan(self, n_images=2):
        plan, paths = {}, {}
        for i in range(n_images):
            image_id = f"img_{i}"
            tasks = [
                {"question": "How many workers?", "answer": 1, "category": "object_counting",
                 "question_style": "visual", "evaluation_mode": "visual",
                 "question_id": f"{image_id}:count:worker", "question_version": 1},
                {"question": "Relationship?", "answer": "outside", "category": "spatial_reasoning",
                 "question_style": "visual_reference", "evaluation_mode": "visual",
                 "question_id": f"{image_id}:spatial:w:z", "question_version": 1},
            ]
            plan[image_id] = {"scene": {"image_id": image_id, "pair_id": "p1" if i == 0 else None,
                                        "variant": "inside" if i == 0 else None},
                              "tasks": tasks, "error": None}
            paths[image_id] = Path(f"/tmp/{image_id}.png")
        return plan, paths

    @staticmethod
    def ok(text):
        return {"ok": True, "text": text, "latency_ms": 12, "retry_count": 0, "model_name": "m"}

    @staticmethod
    def fail(kind="dns_failure"):
        return {"ok": False, "text": None, "error_type": kind, "error_message": "getaddrinfo failed",
                "latency_ms": 99, "retry_count": 3, "model_name": "m", "http_status": None}

    def execute(self, plan, paths, ask, **kw):
        events = []
        summary = er.run_individual_evaluation(
            plan, paths, model_name="m", ask_fn=ask, progress_callback=events.append,
            inter_call_delay=0, **kw)
        return summary, events

    def test_mixed_outcomes_logged_and_counted_correctly(self):
        plan, paths = self.make_plan(2)
        script = iter([self.ok("1"), self.ok("outside"),          # img_0: both correct
                       self.ok("2"), self.fail()])                # img_1: one wrong, one API failure
        summary, events = self.execute(plan, paths, lambda p, q: next(script))
        m = summary["metrics"]
        self.assertEqual((m["correct"], m["incorrect"], m["api_failures"], m["attempts"]), (2, 1, 1, 4))
        self.assertAlmostEqual(m["answered_accuracy"], 2 / 3 * 100)    # API failure not in denominator
        saved, _ = rl.load_results()
        self.assertEqual(len(saved), 4)
        failure = [r for r in saved if r["outcome"] == "api_error"][0]
        self.assertIsNone(failure["model_answer"])
        self.assertIsNone(failure["is_correct"])
        self.assertEqual(failure["error_type"], "dns_failure")
        self.assertEqual(failure["retry_count"], 3)
        self.assertEqual({r["run_id"] for r in saved}, {summary["run_id"]})
        self.assertTrue(all(r["suite"] == "individual" and r["question_id"] for r in saved))
        self.assertEqual(saved[0]["pair_id"], "p1")
        kinds = [e["type"] for e in events]
        self.assertEqual(kinds.count("image_start"), 2)
        self.assertEqual(kinds.count("question_done"), 4)
        self.assertEqual(events[-1]["done"], events[-1]["total"])
        self.assertTrue(er.RUNS_FILE.exists())

    def test_run_aborts_after_consecutive_failures_and_reports_remainder(self):
        plan, paths = self.make_plan(4)                              # 8 questions
        summary, _ = self.execute(plan, paths, lambda p, q: self.fail(), systemic_failure_limit=3)
        self.assertTrue(summary["aborted"])
        self.assertEqual(summary["attempted"], 3)
        self.assertEqual(summary["not_attempted"], 5)
        self.assertEqual(summary["metrics"]["correct"] + summary["metrics"]["incorrect"], 0)
        self.assertIn("3 consecutive", summary["abort_reason"])

    def test_success_resets_failure_streak(self):
        plan, paths = self.make_plan(2)
        script = iter([self.fail(), self.fail(), self.ok("1"), self.fail()])
        summary, _ = self.execute(plan, paths, lambda p, q: next(script), systemic_failure_limit=3)
        self.assertFalse(summary["aborted"])
        self.assertEqual(summary["attempted"], 4)

    def test_duplicate_question_not_evaluated_twice_in_one_run(self):
        plan, paths = self.make_plan(1)
        plan["img_0"]["tasks"].append(dict(plan["img_0"]["tasks"][0]))      # same id + version
        calls = []
        summary, _ = self.execute(plan, paths, lambda p, q: calls.append(q) or self.ok("1"))
        self.assertEqual(len(calls), 2)
        self.assertEqual(summary["duplicates_skipped"], 1)

    def test_new_run_id_preserves_history(self):
        plan, paths = self.make_plan(1)
        s1, _ = self.execute(plan, paths, lambda p, q: self.ok("1"))
        s2, _ = self.execute(plan, paths, lambda p, q: self.ok("1"))
        self.assertNotEqual(s1["run_id"], s2["run_id"])
        saved, _ = rl.load_results()
        self.assertEqual(len(saved), 4)

    def test_plan_errors_are_reported_not_run(self):
        plan, paths = self.make_plan(2)
        plan["img_1"]["error"] = "question validation failed: x"
        calls = []
        summary, _ = self.execute(plan, paths, lambda p, q: calls.append(p) or self.ok("1"))
        self.assertEqual(summary["images_run"], ["img_0"])
        self.assertIn("img_1", summary["images_not_run"])
        self.assertEqual(len(calls), 2)

    def test_log_write_failure_is_surfaced(self):
        plan, paths = self.make_plan(1)
        def broken_log(fields):
            raise OSError("disk full")
        summary, _ = self.execute(plan, paths, lambda p, q: self.ok("1"), log_fn=broken_log)
        self.assertEqual(len(summary["log_failures"]), 2)


class TestEndToEndMocked(TestEligibilityAndPlanning):
    """Real planner + real normalizer + real logger; only the model is mocked."""
    def test_oracle_model_scores_100_percent_and_bad_model_does_not(self):
        a = self.add("img_a", workers=((200, 200), (700, 100)))
        b = self.add("img_b", workers=((50, 50),))
        plan = er.plan_individual_questions([a, b])
        # Question text repeats across images, so key answers by (image, question).
        answers = {(i, t["question"]): t["answer"] for i, e in plan.items() for t in e["tasks"]}
        paths = {i: self.dir / f"{i}.png" for i in plan}
        oracle = lambda p, q: {"ok": True, "text": str(answers[(Path(p).stem, q)]), "latency_ms": 1, "retry_count": 0, "model_name": "mock"}
        s1 = er.run_individual_evaluation(plan, paths, model_name="mock", ask_fn=oracle, inter_call_delay=0)
        self.assertEqual(s1["metrics"]["strict_accuracy"], 100.0)
        self.assertEqual(s1["attempted"], 6 + 5)
        wrong = lambda p, q: {"ok": True, "text": "Uncertain", "latency_ms": 1, "retry_count": 0, "model_name": "mock"}
        s2 = er.run_individual_evaluation(plan, paths, model_name="mock", ask_fn=wrong, inter_call_delay=0)
        self.assertEqual(s2["metrics"]["uncertain"], 11)
        self.assertEqual(s2["metrics"]["answered_accuracy"], None)
        saved, _ = rl.load_results()
        self.assertEqual(len(saved), 22)
        self.assertEqual(len({r["run_id"] for r in saved}), 2)


if __name__ == "__main__":
    unittest.main()

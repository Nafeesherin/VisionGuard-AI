"""Unit and integration tests for independent regression, paired-scene generation, and paired validation."""

from __future__ import annotations

import copy
import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

IMAGE_GENERATOR_DIR = Path(__file__).resolve().parent.parent
if str(IMAGE_GENERATOR_DIR) not in sys.path:
    sys.path.insert(0, str(IMAGE_GENERATOR_DIR))

import scene_builder  # noqa: E402
from engine.scene_validator import (  # noqa: E402
    REQUIRED_TOP_LEVEL_KEYS,
    classify_worker_zone_relationship,
    format_paired_validation_report,
    validate_dataset,
    validate_metadata_dict,
    validate_pair_group,
    validate_paired_dataset,
)

try:
    from PIL import Image

    HAS_PIL = True
except ImportError:
    Image = None  # type: ignore[assignment]
    HAS_PIL = False

try:
    import svg2png_py  # noqa: F401

    HAS_SVG2PNG_PY = True
except ImportError:
    HAS_SVG2PNG_PY = False


def _prepare_test_assets(assets_dir: Path) -> None:
    """Create real PNG assets if svg2png-py is present, otherwise minimal RGBA PNGs."""
    if HAS_SVG2PNG_PY:
        from engine.asset_generator import generate_all_assets

        generate_all_assets(assets_dir=assets_dir, overwrite=True, convert_png=True)
        return

    specs = {
        "backgrounds/warehouse_floor.png": ((1280, 720), (180, 190, 200, 255)),
        "safety_zones/safety_zone.png": ((512, 512), (245, 158, 11, 90)),
        "racks/rack_top.png": ((512, 192), (29, 78, 216, 255)),
        "pallets/pallet_top.png": ((256, 256), (180, 130, 80, 255)),
        "forklifts/forklift_top.png": ((512, 512), (245, 158, 11, 255)),
        "workers/worker_top.png": ((256, 256), (132, 204, 22, 255)),
    }
    for rel, (size, color) in specs.items():
        p = assets_dir / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGBA", size, color).save(p)


def _sample_paired_metadata(root: Path, pair_id: str = "pair_001") -> tuple[dict, dict, Path, Path, Path, Path]:
    """Build a valid pair of metadata dicts and write JSONs (and PNGs if Pillow is installed)."""
    img_dir = root / "generated_images_v2"
    meta_dir = root / "scene_metadata_v2"
    img_dir.mkdir(parents=True, exist_ok=True)
    meta_dir.mkdir(parents=True, exist_ok=True)

    base_objects = [
        {
            "object_id": "forklift_001",
            "type": "forklift",
            "x": 500,
            "y": 350,
            "width": 150,
            "height": 96,
        },
        {
            "object_id": "worker_001",
            "type": "worker",
            "x": 540,
            "y": 310,
            "width": 40,
            "height": 48,
        },
        {
            "object_id": "worker_002",
            "type": "worker",
            "x": 250,
            "y": 500,
            "width": 40,
            "height": 48,
        },
        {
            "object_id": "pallet_001",
            "type": "pallet",
            "x": 300,
            "y": 250,
            "width": 50,
            "height": 50,
        },
        {
            "object_id": "rack_001",
            "type": "rack",
            "x": 100,
            "y": 200,
            "width": 48,
            "height": 128,
        },
    ]
    safety_zones = [
        {
            "zone_id": "zone_001",
            "type": "forklift_safety_zone",
            "x1": 385,
            "y1": 255,
            "x2": 615,
            "y2": 445,
        }
    ]

    meta_in = {
        "image_id": "warehouse_011",
        "image_path": "generated_images_v2/warehouse_011.png",
        "image_width": 1000,
        "image_height": 700,
        "pair_id": pair_id,
        "variant": "inside",
        "objects": copy.deepcopy(base_objects),
        "safety_zones": copy.deepcopy(safety_zones),
    }

    meta_out = copy.deepcopy(meta_in)
    meta_out["image_id"] = "warehouse_012"
    meta_out["image_path"] = "generated_images_v2/warehouse_012.png"
    meta_out["variant"] = "outside"
    # Move target worker_001 cleanly outside [385..615] x [255..445]
    meta_out["objects"][1]["x"] = 760
    meta_out["objects"][1]["y"] = 520

    in_json = meta_dir / "warehouse_011.json"
    out_json = meta_dir / "warehouse_012.json"
    in_png = img_dir / "warehouse_011.png"
    out_png = img_dir / "warehouse_012.png"

    return meta_in, meta_out, in_png, out_png, in_json, out_json


def _write_pair_files(
    meta_in: dict,
    meta_out: dict,
    in_png: Path,
    out_png: Path,
    in_json: Path,
    out_json: Path,
    *,
    write_pngs: bool = True,
    assets_dir: Path | None = None,
) -> None:
    in_json.write_text(json.dumps(meta_in, indent=2), encoding="utf-8")
    out_json.write_text(json.dumps(meta_out, indent=2), encoding="utf-8")

    if HAS_PIL and write_pngs:
        floor_color = (180, 190, 200, 255)
        if assets_dir is not None:
            floor_path = assets_dir / "backgrounds" / "warehouse_floor.png"
            floor_path.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGBA", (1280, 720), floor_color).save(floor_path)

        for meta, png_path in ((meta_in, in_png), (meta_out, out_png)):
            canvas = Image.new("RGBA", (1000, 700), floor_color)
            for obj in meta.get("objects", []):
                cx = int(obj["x"])
                cy = int(obj["y"])
                for dx in range(-6, 7):
                    for dy in range(-6, 7):
                        if 0 <= cx + dx < 1000 and 0 <= cy + dy < 700:
                            canvas.putpixel((cx + dx, cy + dy), (245, 158, 11, 255))
            canvas.save(png_path)


class TestIndependentGenerationRegression(unittest.TestCase):
    """Ensure independent random generation, reproducibility, sequential IDs, and schema remain intact."""

    def test_independent_single_and_multiple_scenes_keep_exact_schema(self) -> None:
        scene_one = scene_builder.generate_scene(seed=77)
        self.assertIsNotNone(scene_one)
        assert scene_one is not None

        meta_one = scene_builder.build_metadata(
            scene_one,
            image_id="warehouse_001",
            image_path="generated_images_v2/warehouse_001.png",
        )
        self.assertEqual(set(meta_one.keys()), set(REQUIRED_TOP_LEVEL_KEYS))
        self.assertNotIn("pair_id", meta_one)
        self.assertNotIn("variant", meta_one)
        res = validate_metadata_dict(meta_one, require_independent=True)
        self.assertTrue(res["passed"], res["errors"])

        # Reproducibility with same seed
        scene_two = scene_builder.generate_scene(seed=77)
        self.assertEqual(scene_one, scene_two)

        # Build 5 independent scenes and ensure each satisfies independent schema
        for offset in range(5):
            s = scene_builder.generate_scene(seed=200 + offset)
            self.assertIsNotNone(s)
            assert s is not None
            m = scene_builder.build_metadata(
                s,
                image_id=f"warehouse_{offset + 1:03d}",
                image_path=f"generated_images_v2/warehouse_{offset + 1:03d}.png",
            )
            self.assertTrue(validate_metadata_dict(m, require_independent=True)["passed"])

    def test_sequential_id_allocators_prevent_overwriting(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            img_dir = root / "generated_images_v2"
            meta_dir = root / "scene_metadata_v2"
            img_dir.mkdir()
            meta_dir.mkdir()

            self.assertEqual(scene_builder.get_next_image_index(img_dir, meta_dir), 1)
            self.assertEqual(scene_builder.get_next_pair_index(meta_dir), 1)

            (img_dir / "warehouse_005.png").write_bytes(b"png")
            (meta_dir / "warehouse_010.json").write_text(
                json.dumps({"pair_id": "pair_003", "variant": "inside"}),
                encoding="utf-8",
            )
            self.assertEqual(scene_builder.get_next_image_index(img_dir, meta_dir), 11)
            self.assertEqual(scene_builder.get_next_pair_index(meta_dir), 4)

    def test_cli_help_includes_existing_and_paired_flags(self) -> None:
        proc = subprocess.run(
            [sys.executable, "scene_builder.py", "--help"],
            cwd=str(IMAGE_GENERATOR_DIR),
            capture_output=True,
            text=True,
            check=True,
        )
        for flag in (
            "--integration-test",
            "--validate-dataset",
            "--count",
            "--seed",
            "--generate-pairs",
            "--validate-pairs",
        ):
            self.assertIn(flag, proc.stdout)


class TestPairedSceneGenerationPurePython(unittest.TestCase):
    """Verify paired scene generation invariants and full-footprint geometry without requiring Pillow."""

    def test_generate_paired_scene_satisfies_all_invariants(self) -> None:
        for seed in (10, 42, 100):
            paired = scene_builder.generate_paired_scene(seed=seed)
            s_in = paired["inside_scene"]
            s_out = paired["outside_scene"]
            t_idx = paired["target_worker_index"]

            self.assertEqual(s_in["layout_type"], s_out["layout_type"])
            self.assertEqual((s_in["image_width"], s_in["image_height"]), (1000, 700))
            self.assertEqual((s_out["image_width"], s_out["image_height"]), (1000, 700))
            self.assertEqual(s_in["racks"], s_out["racks"])
            self.assertEqual(s_in["forklifts"], s_out["forklifts"])
            self.assertEqual(s_in["pallets"], s_out["pallets"])
            self.assertEqual(s_in["safety_zones"], s_out["safety_zones"])
            self.assertEqual(len(s_in["workers"]), len(s_out["workers"]))

            for idx, (w_in, w_out) in enumerate(zip(s_in["workers"], s_out["workers"])):
                if idx == t_idx:
                    self.assertNotEqual((w_in["x"], w_in["y"]), (w_out["x"], w_out["y"]))
                    self.assertEqual(w_in["width"], w_out["width"])
                    self.assertEqual(w_in["height"], w_out["height"])
                    self.assertEqual(w_in["angle"], w_out["angle"])
                else:
                    self.assertEqual(w_in, w_out)

            meta_in = scene_builder.build_metadata(
                s_in,
                image_id="warehouse_011",
                image_path="generated_images_v2/warehouse_011.png",
                pair_id="pair_001",
                variant="inside",
            )
            meta_out = scene_builder.build_metadata(
                s_out,
                image_id="warehouse_012",
                image_path="generated_images_v2/warehouse_012.png",
                pair_id="pair_001",
                variant="outside",
            )

            self.assertEqual(meta_in["pair_id"], meta_out["pair_id"])
            self.assertNotEqual(meta_in["image_id"], meta_out["image_id"])
            self.assertEqual(meta_in["variant"], "inside")
            self.assertEqual(meta_out["variant"], "outside")
            self.assertTrue(validate_metadata_dict(meta_in, require_paired=True)["passed"])
            self.assertTrue(validate_metadata_dict(meta_out, require_paired=True)["passed"])

            # Verify full-footprint classification of target worker
            target_id = paired["target_worker_id"]
            w_in_obj = next(o for o in meta_in["objects"] if o["object_id"] == target_id)
            w_out_obj = next(o for o in meta_out["objects"] if o["object_id"] == target_id)

            in_rels = [classify_worker_zone_relationship(w_in_obj, z) for z in meta_in["safety_zones"]]
            out_rels = [classify_worker_zone_relationship(w_out_obj, z) for z in meta_out["safety_zones"]]
            self.assertIn("fully_inside", in_rels)
            self.assertNotIn("partially_inside", in_rels)
            self.assertTrue(all(r == "outside" for r in out_rels))


class TestPairedValidationNegativeCases(unittest.TestCase):
    """Verify all required negative paired-validation failure cases."""

    def _run_pair_check(self, root: Path, meta_in: dict | None, meta_out: dict | None, *, write_pngs: bool = True) -> dict:
        in_json = root / "scene_metadata_v2" / "warehouse_011.json"
        out_json = root / "scene_metadata_v2" / "warehouse_012.json"
        in_png = root / "generated_images_v2" / "warehouse_011.png"
        out_png = root / "generated_images_v2" / "warehouse_012.png"
        assets_dir = root / "assets"

        in_json.parent.mkdir(parents=True, exist_ok=True)
        in_png.parent.mkdir(parents=True, exist_ok=True)

        if meta_in is not None:
            in_json.write_text(json.dumps(meta_in), encoding="utf-8")
        if meta_out is not None:
            out_json.write_text(json.dumps(meta_out), encoding="utf-8")

        if HAS_PIL and write_pngs:
            _write_pair_files(
                meta_in or {},
                meta_out or {},
                in_png,
                out_png,
                in_json,
                out_json,
                write_pngs=True,
                assets_dir=assets_dir,
            )

        recs = []
        if meta_in is not None:
            recs.append({"json_path": in_json, "image_path": in_png})
        if meta_out is not None:
            recs.append({"json_path": out_json, "image_path": out_png})

        pid = (meta_in or {}).get("pair_id", "") if isinstance(meta_in, dict) else ""
        return validate_pair_group(pid, recs, assets_dir=assets_dir, check_visual_consistency=False)

    def test_1_missing_pair_id(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            m_in, m_out, *_ = _sample_paired_metadata(Path(td))
            del m_in["pair_id"]
            res = self._run_pair_check(Path(td), m_in, m_out)
            self.assertFalse(res["passed"])
            self.assertIn("Missing required paired key: 'pair_id'", "\n".join(res["errors"]))

    def test_2_empty_pair_id(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            m_in, m_out, *_ = _sample_paired_metadata(Path(td), pair_id="   ")
            res = self._run_pair_check(Path(td), m_in, m_out)
            self.assertFalse(res["passed"])
            self.assertIn("Invalid pair_id", "\n".join(res["errors"]))

    def test_3_duplicate_image_ids(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            m_in, m_out, *_ = _sample_paired_metadata(Path(td))
            m_out["image_id"] = "warehouse_011"
            res = self._run_pair_check(Path(td), m_in, m_out)
            self.assertFalse(res["passed"])
            self.assertIn("duplicate image_id", "\n".join(res["errors"]))

    def test_4_missing_inside_variant(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            _, m_out, *_ = _sample_paired_metadata(Path(td))
            res = validate_paired_dataset(Path(td) / "generated_images_v2", Path(td) / "scene_metadata_v2")
            # Write only outside record
            out_json = Path(td) / "scene_metadata_v2" / "warehouse_012.json"
            out_json.write_text(json.dumps(m_out), encoding="utf-8")
            res = validate_paired_dataset(Path(td) / "generated_images_v2", Path(td) / "scene_metadata_v2")
            self.assertFalse(res["passed"])
            self.assertIn("must contain exactly 2 records", "\n".join(res["pairs"][0]["errors"]))

    def test_5_missing_outside_variant(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            m_in, _, *_ = _sample_paired_metadata(Path(td))
            in_json = Path(td) / "scene_metadata_v2" / "warehouse_011.json"
            in_json.write_text(json.dumps(m_in), encoding="utf-8")
            res = validate_paired_dataset(Path(td) / "generated_images_v2", Path(td) / "scene_metadata_v2")
            self.assertFalse(res["passed"])
            self.assertIn("must contain exactly 2 records", "\n".join(res["pairs"][0]["errors"]))

    def test_6_duplicate_inside_variants(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            m_in, m_out, *_ = _sample_paired_metadata(Path(td))
            m_out["variant"] = "inside"
            res = self._run_pair_check(Path(td), m_in, m_out)
            self.assertFalse(res["passed"])
            self.assertIn("must have exactly one 'inside' and one 'outside'", "\n".join(res["errors"]))

    def test_7_more_than_two_images_in_one_pair(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            m_in, m_out, in_png, out_png, in_json, out_json = _sample_paired_metadata(root)
            _write_pair_files(m_in, m_out, in_png, out_png, in_json, out_json, write_pngs=False)
            m_extra = copy.deepcopy(m_out)
            m_extra["image_id"] = "warehouse_013"
            m_extra["image_path"] = "generated_images_v2/warehouse_013.png"
            extra_json = root / "scene_metadata_v2" / "warehouse_013.json"
            extra_json.write_text(json.dumps(m_extra), encoding="utf-8")

            res = validate_paired_dataset(root / "generated_images_v2", root / "scene_metadata_v2")
            self.assertFalse(res["passed"])
            self.assertIn("must contain exactly 2 records (found 3)", "\n".join(res["pairs"][0]["errors"]))

    def test_8_missing_target_worker_or_unmoved(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            m_in, m_out, *_ = _sample_paired_metadata(Path(td))
            # Case A: identical positions -> no moved target worker
            m_out["objects"][1]["x"] = m_in["objects"][1]["x"]
            m_out["objects"][1]["y"] = m_in["objects"][1]["y"]
            res = self._run_pair_check(Path(td), m_in, m_out)
            self.assertFalse(res["passed"])
            self.assertIn("no moved target worker found", "\n".join(res["errors"]))

            # Case B: worker_001 removed from outside metadata
            m_out_missing = copy.deepcopy(m_out)
            m_out_missing["objects"] = [o for o in m_out_missing["objects"] if o["object_id"] != "worker_001"]
            res_missing = self._run_pair_check(Path(td), m_in, m_out_missing)
            self.assertFalse(res_missing["passed"])
            self.assertIn("object counts differ", "\n".join(res_missing["errors"]))

    def test_9_incorrect_target_worker_classification(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            m_in, m_out, *_ = _sample_paired_metadata(Path(td))
            # Swap coordinates so inside is actually outside and outside is actually inside
            m_in["objects"][1]["x"], m_out["objects"][1]["x"] = m_out["objects"][1]["x"], m_in["objects"][1]["x"]
            m_in["objects"][1]["y"], m_out["objects"][1]["y"] = m_out["objects"][1]["y"], m_in["objects"][1]["y"]
            res = self._run_pair_check(Path(td), m_in, m_out)
            self.assertFalse(res["passed"])
            err_text = "\n".join(res["errors"])
            self.assertIn("not fully inside any safety zone", err_text)
            self.assertIn("not fully outside all safety zones", err_text)

    def test_10_partially_overlapping_target_worker(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            m_in, m_out, *_ = _sample_paired_metadata(Path(td))
            # Zone x1=385, worker width=40 -> center at 385 straddles left edge [365..405]
            m_in["objects"][1]["x"] = 385
            m_in["objects"][1]["y"] = 310
            res_in = self._run_pair_check(Path(td), m_in, m_out)
            self.assertFalse(res_in["passed"])
            self.assertIn("partially overlaps", "\n".join(res_in["errors"]))

            m_in2, m_out2, *_ = _sample_paired_metadata(Path(td))
            m_out2["objects"][1]["x"] = 615  # Straddles right edge x2=615
            m_out2["objects"][1]["y"] = 310
            res_out = self._run_pair_check(Path(td), m_in2, m_out2)
            self.assertFalse(res_out["passed"])
            self.assertIn("partially_inside", "\n".join(res_out["errors"]))

    def test_11_changed_forklift_position(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            m_in, m_out, *_ = _sample_paired_metadata(Path(td))
            m_out["objects"][0]["x"] += 15
            res = self._run_pair_check(Path(td), m_in, m_out)
            self.assertFalse(res["passed"])
            self.assertIn("forklift_001", "\n".join(res["errors"]))

    def test_12_changed_pallet_position(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            m_in, m_out, *_ = _sample_paired_metadata(Path(td))
            m_out["objects"][3]["y"] += 15
            res = self._run_pair_check(Path(td), m_in, m_out)
            self.assertFalse(res["passed"])
            self.assertIn("pallet_001", "\n".join(res["errors"]))

    def test_13_changed_rack_position(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            m_in, m_out, *_ = _sample_paired_metadata(Path(td))
            m_out["objects"][4]["y"] += 10
            res = self._run_pair_check(Path(td), m_in, m_out)
            self.assertFalse(res["passed"])
            self.assertIn("rack_001", "\n".join(res["errors"]))

    def test_14_changed_safety_zone_geometry(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            m_in, m_out, *_ = _sample_paired_metadata(Path(td))
            m_out["safety_zones"][0]["x2"] += 20
            res = self._run_pair_check(Path(td), m_in, m_out)
            self.assertFalse(res["passed"])
            self.assertIn("safety_zones differ", "\n".join(res["errors"]))

    def test_15_missing_png_file(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            m_in, m_out, *_ = _sample_paired_metadata(Path(td))
            res = self._run_pair_check(Path(td), m_in, m_out, write_pngs=False)
            self.assertFalse(res["passed"])
            self.assertIn("Image file does not exist", "\n".join(res["errors"]))

    def test_16_missing_metadata_file(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            m_in, _, in_png, out_png, in_json, out_json = _sample_paired_metadata(root)
            in_json.write_text(json.dumps(m_in), encoding="utf-8")
            # out_json deliberately missing
            res = validate_pair_group(
                "pair_001",
                [
                    {"json_path": in_json, "image_path": in_png},
                    {"json_path": out_json, "image_path": out_png},
                ],
                assets_dir=root / "assets",
                check_visual_consistency=False,
            )
            self.assertFalse(res["passed"])
            self.assertIn("Missing JSON metadata file", "\n".join(res["errors"]))

    def test_17_mismatched_image_dimensions(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            m_in, m_out, *_ = _sample_paired_metadata(Path(td))
            m_out["image_width"] = 1200
            res = self._run_pair_check(Path(td), m_in, m_out)
            self.assertFalse(res["passed"])
            self.assertIn("canvas dimensions differ", "\n".join(res["errors"]))

    def test_18_invalid_coordinates_nan_inf_and_out_of_bounds(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            m_in, m_out, *_ = _sample_paired_metadata(Path(td))
            m_in_nan = copy.deepcopy(m_in)
            m_in_nan["objects"][1]["x"] = math.nan
            res_nan = validate_metadata_dict(m_in_nan, require_paired=True)
            self.assertFalse(res_nan["passed"])
            self.assertIn("non-finite", "\n".join(res_nan["errors"]))

            m_in_inf = copy.deepcopy(m_in)
            m_in_inf["safety_zones"][0]["x2"] = math.inf
            res_inf = validate_metadata_dict(m_in_inf, require_paired=True)
            self.assertFalse(res_inf["passed"])
            self.assertIn("non-finite", "\n".join(res_inf["errors"]))

            m_oob = copy.deepcopy(m_out)
            m_oob["objects"][1]["x"] = 995  # right edge 1015 > 1000
            res_oob = self._run_pair_check(Path(td), m_in, m_oob)
            self.assertFalse(res_oob["passed"])
            self.assertIn("extends outside", "\n".join(res_oob["errors"]))

    def test_19_invalid_json_structure(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            img_dir = root / "generated_images_v2"
            meta_dir = root / "scene_metadata_v2"
            img_dir.mkdir(parents=True, exist_ok=True)
            meta_dir.mkdir(parents=True, exist_ok=True)
            bad_json = meta_dir / "warehouse_011.json"
            bad_json.write_text("{not valid json", encoding="utf-8")

            report = validate_paired_dataset(img_dir, meta_dir)
            self.assertFalse(report["passed"])
            self.assertIn("Failed to parse JSON", "\n".join(report["dataset_errors"]))

            # Non-dict JSON root + extra unapproved keys must also be rejected cleanly
            self.assertFalse(validate_metadata_dict(["bad_root"])["passed"])  # type: ignore[arg-type]
            m_in, _, *_ = _sample_paired_metadata(root)
            m_in["angle"] = 90
            res_extra = validate_metadata_dict(m_in, require_paired=True)
            self.assertFalse(res_extra["passed"])
            self.assertIn("Unexpected extra top-level keys", "\n".join(res_extra["errors"]))

    def test_20_duplicate_object_ids(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            m_in, m_out, *_ = _sample_paired_metadata(Path(td))
            m_in["objects"][2]["object_id"] = "worker_001"
            res = self._run_pair_check(Path(td), m_in, m_out)
            self.assertFalse(res["passed"])
            self.assertIn("Duplicate object_id", "\n".join(res["errors"]))


@unittest.skipUnless(HAS_PIL, "Pillow is not installed in this environment")
class TestPairedGenerationAndValidationWithPillow(unittest.TestCase):
    """End-to-end paired rendering, non-overwriting IDs, PNG dimension checks, and visual diff validation."""

    def test_generate_paired_dataset_and_mixed_validation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            assets_dir = root / "assets"
            img_dir = root / "generated_images_v2"
            meta_dir = root / "scene_metadata_v2"
            _prepare_test_assets(assets_dir)

            # First generate 2 independent scenes -> warehouse_001, warehouse_002
            count, indep_report = scene_builder.generate_dataset(
                count=2,
                seed=50,
                output_dir=img_dir,
                metadata_dir=meta_dir,
                assets_dir=assets_dir,
            )
            self.assertEqual(count, 2)
            self.assertTrue(indep_report["passed"])

            # Now generate 3 paired scenes -> warehouse_003..008, pair_001..003 (no overwrite!)
            pair_res = scene_builder.generate_paired_dataset(
                pair_count=3,
                seed=100,
                output_dir=img_dir,
                metadata_dir=meta_dir,
                assets_dir=assets_dir,
            )
            self.assertEqual(pair_res["pairs_requested"], 3)
            self.assertEqual(pair_res["pairs_generated"], 3)
            self.assertTrue(pair_res["validation_report"]["passed"])

            for p_info in pair_res["generated_pairs"]:
                in_p = Path(p_info["inside_image_path"])
                out_p = Path(p_info["outside_image_path"])
                self.assertTrue(in_p.is_file())
                self.assertTrue(out_p.is_file())
                with Image.open(in_p) as im1, Image.open(out_p) as im2:
                    self.assertEqual(im1.size, (1000, 700))
                    self.assertEqual(im2.size, (1000, 700))

            # Full dataset validation must pass for ALL 8 mixed scenes (2 independent + 6 paired)
            mixed_report = validate_dataset(img_dir, meta_dir, assets_dir=assets_dir)
            self.assertTrue(mixed_report["passed"], mixed_report)
            self.assertEqual(mixed_report["total_scenes"], 8)

            # Paired report formatting check
            text = format_paired_validation_report(pair_res["validation_report"])
            self.assertIn("PAIRED VALIDATION [PASS]", text)
            self.assertIn("visual_diff=checked", text)

    def test_paired_png_dimension_mismatch_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            assets_dir = root / "assets"
            m_in, m_out, in_png, out_png, in_json, out_json = _sample_paired_metadata(root)
            _write_pair_files(m_in, m_out, in_png, out_png, in_json, out_json, write_pngs=True, assets_dir=assets_dir)

            # Corrupt outside PNG size to 800x600 while metadata says 1000x700
            Image.new("RGBA", (800, 600), (180, 190, 200, 255)).save(out_png)
            res = validate_pair_group(
                "pair_001",
                [
                    {"json_path": in_json, "image_path": in_png},
                    {"json_path": out_json, "image_path": out_png},
                ],
                assets_dir=assets_dir,
            )
            self.assertFalse(res["passed"])
            self.assertIn("Image dimension mismatch", "\n".join(res["errors"]))


if __name__ == "__main__":
    unittest.main()

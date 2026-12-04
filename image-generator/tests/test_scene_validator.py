"""Unit tests for engine.scene_validator geometric, schema, and image-level checks."""

from __future__ import annotations

import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path

IMAGE_GENERATOR_DIR = Path(__file__).resolve().parent.parent
if str(IMAGE_GENERATOR_DIR) not in sys.path:
    sys.path.insert(0, str(IMAGE_GENERATOR_DIR))

from engine.scene_validator import (  # noqa: E402
    classify_worker_zone_relationship,
    format_validation_report,
    validate_dataset,
    validate_metadata_dict,
    validate_rendered_image,
)

try:
    from PIL import Image

    HAS_PIL = True
except ImportError:
    Image = None  # type: ignore[assignment]
    HAS_PIL = False


def _sample_valid_metadata() -> dict:
    return {
        "image_id": "warehouse_001",
        "image_path": "generated_images_v2/warehouse_001.png",
        "image_width": 1000,
        "image_height": 700,
        "objects": [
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
                "y": 270,
                "width": 40,
                "height": 48,
            },
            {
                "object_id": "pallet_001",
                "type": "pallet",
                "x": 300,
                "y": 400,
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
        ],
        "safety_zones": [
            {
                "zone_id": "zone_001",
                "type": "forklift_safety_zone",
                "x1": 385,
                "y1": 255,
                "x2": 615,
                "y2": 445,
            }
        ],
    }


class TestSceneValidatorGeometryAndSchema(unittest.TestCase):
    """Verify schema enforcement, collision logic, and full-footprint worker-zone classification."""

    def test_valid_metadata_passes(self) -> None:
        meta = _sample_valid_metadata()
        result = validate_metadata_dict(meta, expected_object_count=4)
        self.assertTrue(result["passed"], result["errors"])
        self.assertEqual(result["summary"]["total_objects"], 4)
        self.assertEqual(
            result["summary"]["worker_zone_relations"],
            [
                {
                    "worker_id": "worker_001",
                    "zone_id": "zone_001",
                    "relationship": "partially_inside",
                }
            ],
        )

    def test_full_footprint_worker_zone_classification(self) -> None:
        zone = {"zone_id": "zone_001", "type": "forklift_safety_zone", "x1": 400, "y1": 250, "x2": 600, "y2": 450}
        # Complete 40x48 box fits inside [400, 600] x [250, 450]
        inside_worker = {"object_id": "w1", "type": "worker", "x": 500, "y": 350, "width": 40, "height": 48}
        self.assertEqual(classify_worker_zone_relationship(inside_worker, zone), "fully_inside")

        # Center is inside (410 > 400), but left edge is at 390 < 400 -> partially_inside
        boundary_worker = {"object_id": "w2", "type": "worker", "x": 410, "y": 350, "width": 40, "height": 48}
        self.assertEqual(classify_worker_zone_relationship(boundary_worker, zone), "partially_inside")

        # Completely clear of zone
        outside_worker = {"object_id": "w3", "type": "worker", "x": 200, "y": 350, "width": 40, "height": 48}
        self.assertEqual(classify_worker_zone_relationship(outside_worker, zone), "outside")

    def test_rejects_extra_fields_and_duplicate_ids(self) -> None:
        meta = _sample_valid_metadata()
        meta["unexpected_extra"] = True
        meta["objects"][1]["object_id"] = "forklift_001"
        meta["safety_zones"].append(copy.deepcopy(meta["safety_zones"][0]))

        result = validate_metadata_dict(meta)
        self.assertFalse(result["passed"])
        joined = "\n".join(result["errors"])
        self.assertIn("unexpected_extra", joined)
        self.assertIn("Duplicate object_id", joined)
        self.assertIn("Duplicate zone_id", joined)

    def test_rejects_out_of_bounds_object_and_safety_zone(self) -> None:
        meta = _sample_valid_metadata()
        meta["objects"][2]["x"] = 10  # 50px wide -> x1 = -15
        meta["safety_zones"][0]["x2"] = 1050

        result = validate_metadata_dict(meta)
        self.assertFalse(result["passed"])
        joined = "\n".join(result["errors"])
        self.assertIn("pallet_001", joined)
        self.assertIn("zone_001", joined)

    def test_rejects_invalid_collisions_but_allows_controlled_worker_pallet_overlap(self) -> None:
        # 1. Controlled partial worker-pallet overlap (<= 0.35) should PASS
        meta = _sample_valid_metadata()
        meta["objects"][1]["x"] = 335
        meta["objects"][1]["y"] = 400  # worker [315..355] vs pallet [275..325] -> 10px x 48px = 480 / 1920 = 0.25
        res_ok = validate_metadata_dict(meta)
        self.assertTrue(res_ok["passed"], res_ok["errors"])
        self.assertEqual(len(res_ok["summary"]["intended_partial_overlaps"]), 1)

        # 2. Excessive worker-pallet overlap (> 0.35) should FAIL
        meta_excessive = copy.deepcopy(meta)
        meta_excessive["objects"][1]["x"] = 310
        res_bad_wp = validate_metadata_dict(meta_excessive)
        self.assertFalse(res_bad_wp["passed"])
        self.assertIn("Excessive worker-pallet overlap", "\n".join(res_bad_wp["errors"]))

        # 3. Forklift-worker collision should ALWAYS FAIL
        meta_fw = _sample_valid_metadata()
        meta_fw["objects"][1]["x"] = 500
        meta_fw["objects"][1]["y"] = 350
        res_fw = validate_metadata_dict(meta_fw)
        self.assertFalse(res_fw["passed"])
        self.assertIn("Invalid collision", "\n".join(res_fw["errors"]))

    def test_validate_dataset_detects_missing_pairs_and_formats_report(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            img_dir = root / "images"
            meta_dir = root / "metadata"
            img_dir.mkdir()
            meta_dir.mkdir()

            meta_file = meta_dir / "warehouse_001.json"
            meta_file.write_text(json.dumps(_sample_valid_metadata()), encoding="utf-8")

            report = validate_dataset(img_dir, meta_dir, assets_dir=root / "assets")
            self.assertFalse(report["passed"])
            self.assertIn("no matching PNG image", "\n".join(report["dataset_errors"]))

            text = format_validation_report(report)
            self.assertIn("VALIDATION REPORT [FAIL]", text)
            self.assertIn("Verification scope:", text)


@unittest.skipUnless(HAS_PIL, "Pillow is not installed in this environment")
class TestSceneValidatorWithPillow(unittest.TestCase):
    """Verify image dimension checks and floor-diff pixel-presence checks."""

    def test_validate_rendered_image_checks_dimensions_and_pixel_presence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            assets_dir = root / "assets"
            floor_path = assets_dir / "backgrounds" / "warehouse_floor.png"
            floor_path.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGBA", (1280, 720), (180, 185, 190, 255)).save(floor_path)

            meta = _sample_valid_metadata()
            img_path = root / "warehouse_001.png"

            # Blank floor image should FAIL pixel-presence check for objects
            blank_canvas = Image.new("RGBA", (1000, 700), (180, 185, 190, 255))
            blank_canvas.save(img_path)
            res_blank = validate_rendered_image(img_path, meta, assets_dir=assets_dir)
            self.assertFalse(res_blank["passed"])
            self.assertEqual(res_blank["checked_objects"], 4)

            # Drawing contrasting pixels inside each object footprint should PASS
            populated = blank_canvas.copy()
            for obj in meta["objects"]:
                cx, cy = int(obj["x"]), int(obj["y"])
                for dx in range(-5, 6):
                    for dy in range(-5, 6):
                        populated.putpixel((cx + dx, cy + dy), (245, 158, 11, 255))
            populated.save(img_path)

            res_ok = validate_rendered_image(img_path, meta, assets_dir=assets_dir)
            self.assertTrue(res_ok["passed"], res_ok["errors"])
            self.assertEqual(res_ok["checked_objects"], 4)


if __name__ == "__main__":
    unittest.main()

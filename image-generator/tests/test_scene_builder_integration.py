"""Integration and geometry tests for scene_builder.py (V2.2) and engine.image_renderer."""

from __future__ import annotations

import json
import random
import sys
import tempfile
import unittest
from pathlib import Path

IMAGE_GENERATOR_DIR = Path(__file__).resolve().parent.parent
if str(IMAGE_GENERATOR_DIR) not in sys.path:
    sys.path.insert(0, str(IMAGE_GENERATOR_DIR))

import scene_builder  # noqa: E402
from engine.scene_validator import (  # noqa: E402
    REQUIRED_OBJECT_KEYS,
    REQUIRED_TOP_LEVEL_KEYS,
    REQUIRED_ZONE_KEYS,
    validate_metadata_dict,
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


class TestSceneBuilderCenterGeometryAndSchema(unittest.TestCase):
    """Verify center-based geometry, exact JSON metadata contract, and adapter mapping."""

    def test_center_based_bounding_boxes_are_symmetric(self) -> None:
        self.assertEqual(
            scene_builder.box_from_center(500, 350, 100, 60),
            (450.0, 320.0, 550.0, 380.0),
        )
        fb = scene_builder.forklift_box(400, 300)
        self.assertEqual((fb[0] + fb[2]) / 2.0, 400.0)
        self.assertEqual((fb[1] + fb[3]) / 2.0, 300.0)
        self.assertEqual(fb[2] - fb[0], scene_builder.FORKLIFT_WIDTH)
        self.assertEqual(fb[3] - fb[1], scene_builder.FORKLIFT_HEIGHT)

        wb = scene_builder.worker_box(220, 180)
        self.assertEqual((wb[0] + wb[2]) / 2.0, 220.0)
        self.assertEqual((wb[1] + wb[3]) / 2.0, 180.0)
        self.assertEqual(wb[2] - wb[0], scene_builder.WORKER_WIDTH)
        self.assertEqual(wb[3] - wb[1], scene_builder.WORKER_HEIGHT)

        pb = scene_builder.pallet_box(310, 410)
        self.assertEqual((pb[0] + pb[2]) / 2.0, 310.0)
        self.assertEqual((pb[1] + pb[3]) / 2.0, 410.0)
        self.assertEqual(pb[2] - pb[0], scene_builder.PALLET_WIDTH)
        self.assertEqual(pb[3] - pb[1], scene_builder.PALLET_HEIGHT)

        rb = scene_builder.rack_box({"x": 100, "y": 200, "width": 48, "height": 128})
        self.assertEqual(rb, (76.0, 136.0, 124.0, 264.0))

    def test_generate_scene_is_reproducible_with_seed(self) -> None:
        scene_a = scene_builder.generate_scene(seed=42)
        scene_b = scene_builder.generate_scene(seed=42)
        self.assertIsNotNone(scene_a)
        self.assertEqual(scene_a, scene_b)

    def test_build_metadata_matches_exact_contract_and_passes_validation(self) -> None:
        rng = random.Random(42)
        valid_count = 0
        layouts_seen = set()

        for idx in range(1, 11):
            scene = None
            for _ in range(50):
                scene = scene_builder.generate_scene(rng=rng)
                if scene is not None:
                    break
            self.assertIsNotNone(scene)
            assert scene is not None
            layouts_seen.add(scene["layout_type"])

            image_id = f"warehouse_{idx:03d}"
            meta = scene_builder.build_metadata(
                scene,
                image_id=image_id,
                image_path=f"generated_images_v2/{image_id}.png",
            )

            self.assertEqual(set(meta.keys()), set(REQUIRED_TOP_LEVEL_KEYS))
            self.assertEqual(meta["image_width"], 1000)
            self.assertEqual(meta["image_height"], 700)

            for obj in meta["objects"]:
                self.assertEqual(set(obj.keys()), set(REQUIRED_OBJECT_KEYS))
            for zone in meta["safety_zones"]:
                self.assertEqual(set(zone.keys()), set(REQUIRED_ZONE_KEYS))

            expected_count = (
                len(scene["forklifts"])
                + len(scene["workers"])
                + len(scene["pallets"])
                + len(scene["racks"])
            )
            result = validate_metadata_dict(meta, expected_object_count=expected_count)
            self.assertTrue(result["passed"], f"Scene {idx} failed: {result['errors']}")
            valid_count += 1

        self.assertEqual(valid_count, 10)
        self.assertGreaterEqual(len(layouts_seen), 2)

    def test_scene_to_render_config_maps_horizontal_and_vertical_racks_without_mutation(self) -> None:
        sample_scene = {
            "layout_type": "loading_bay",
            "image_width": 1000,
            "image_height": 700,
            "racks": [
                {"x": 100, "y": 140, "width": 48, "height": 128},
                {"x": 720, "y": 615, "width": 144, "height": 54},
            ],
            "forklifts": [{"x": 540, "y": 360, "width": 150, "height": 96, "angle": 180}],
            "workers": [{"x": 580, "y": 380, "width": 40, "height": 48, "angle": 0}],
            "pallets": [{"x": 300, "y": 300, "width": 50, "height": 50}],
            "safety_zones": [{"x1": 425, "y1": 265, "x2": 655, "y2": 455}],
        }
        snapshot = json.dumps(sample_scene, sort_keys=True)
        cfg = scene_builder.scene_to_render_config(sample_scene)

        self.assertEqual(json.dumps(sample_scene, sort_keys=True), snapshot)
        self.assertEqual(cfg["canvas_size"], (1000, 700))
        self.assertEqual(cfg["background"], "warehouse_floor")
        self.assertEqual(cfg["safety_zones"][0]["bbox"], (425, 265, 655, 455))

        # Vertical rack: width=48, height=128 -> target_width=128 rotated 90 degrees
        self.assertEqual(cfg["racks"][0], {"x": 100, "y": 140, "width": 128, "angle": 90})
        # Horizontal rack: width=144, height=54 -> target_width=144 rotated 0 degrees
        self.assertEqual(cfg["racks"][1], {"x": 720, "y": 615, "width": 144, "angle": 0})

        self.assertEqual(cfg["forklifts"][0]["angle"], 180)
        self.assertEqual(cfg["forklifts"][0]["width"], scene_builder.FORKLIFT_RENDER_WIDTH)
        self.assertEqual(cfg["workers"][0]["width"], scene_builder.WORKER_RENDER_WIDTH)
        self.assertEqual(cfg["pallets"][0]["width"], scene_builder.PALLET_RENDER_WIDTH)


@unittest.skipUnless(HAS_PIL, "Pillow is not installed in this environment")
class TestSceneBuilderIntegrationWithPillow(unittest.TestCase):
    """Verify full render_scene, run_integration_test, and dataset validation with Pillow."""

    def _prepare_assets(self, tmp_assets: Path) -> None:
        if HAS_SVG2PNG_PY:
            from engine.asset_generator import generate_all_assets

            generate_all_assets(assets_dir=tmp_assets, overwrite=True, convert_png=True)
        else:
            specs = {
                "backgrounds/warehouse_floor.png": ((1280, 720), (180, 190, 200, 255)),
                "safety_zones/safety_zone.png": ((512, 512), (245, 158, 11, 90)),
                "racks/rack_top.png": ((512, 192), (29, 78, 216, 255)),
                "pallets/pallet_top.png": ((256, 256), (180, 130, 80, 255)),
                "forklifts/forklift_top.png": ((512, 512), (245, 158, 11, 255)),
                "workers/worker_top.png": ((256, 256), (132, 204, 22, 255)),
            }
            for rel, (size, color) in specs.items():
                path = tmp_assets / rel
                path.parent.mkdir(parents=True, exist_ok=True)
                Image.new("RGBA", size, color).save(path)

    def test_run_integration_test_writes_validated_v2_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_root = Path(tmp_dir)
            tmp_assets = tmp_root / "assets"
            out_png = tmp_root / "generated_images_v2" / "integration_test.png"
            out_json = tmp_root / "scene_metadata_v2" / "integration_test.json"
            self._prepare_assets(tmp_assets)

            saved_png, saved_json, metadata, validation = scene_builder.run_integration_test(
                seed=42,
                output_image_path=out_png,
                output_json_path=out_json,
                assets_dir=tmp_assets,
            )
            self.assertEqual(saved_png, out_png)
            self.assertEqual(saved_json, out_json)
            self.assertTrue(out_png.is_file())
            self.assertTrue(out_json.is_file())
            self.assertTrue(validation["passed"])

            with Image.open(out_png) as img:
                self.assertEqual(img.size, (1000, 700))

            loaded_meta = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(loaded_meta, metadata)
            self.assertEqual(loaded_meta["image_path"], "generated_images_v2/integration_test.png")


if __name__ == "__main__":
    unittest.main()

"""Unit tests for Phase 3 SVG generation, overwrite protection, and renderer logic."""

from __future__ import annotations

import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

IMAGE_GENERATOR_DIR = Path(__file__).resolve().parent.parent
if str(IMAGE_GENERATOR_DIR) not in sys.path:
    sys.path.insert(0, str(IMAGE_GENERATOR_DIR))

from engine.asset_generator import (  # noqa: E402
    VECTOR_ASSET_SPECS,
    generate_all_assets,
    save_svg_asset,
)
from engine.image_renderer import (  # noqa: E402
    RENDER_LAYER_ORDER,
    draw_safety_zone,
    place_asset,
    render_warehouse,
)

try:
    from PIL import Image

    HAS_PIL = True
except ImportError:
    Image = None  # type: ignore[assignment]
    HAS_PIL = False


class TestPhase3SvgGeneration(unittest.TestCase):
    """Verify SVG builders and overwrite protection (works without external binaries)."""

    def test_all_six_svg_specs_are_valid_xml(self) -> None:
        self.assertEqual(len(VECTOR_ASSET_SPECS), 6)
        expected_keys = {
            "forklift",
            "worker",
            "pallet",
            "rack",
            "warehouse_floor",
            "safety_zone",
        }
        self.assertEqual({spec.key for spec in VECTOR_ASSET_SPECS}, expected_keys)

        for spec in VECTOR_ASSET_SPECS:
            svg_markup = spec.builder()
            root = ET.fromstring(svg_markup)
            self.assertTrue(
                root.tag.endswith("svg"),
                f"{spec.key} builder did not produce an <svg> root element",
            )

    def test_generate_svgs_does_not_silently_overwrite(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_assets = Path(tmp_dir)
            tmp_svg_dir = tmp_assets / "svg"

            first_run = generate_all_assets(
                assets_dir=tmp_assets,
                svg_dir=tmp_svg_dir,
                overwrite=False,
                convert_png=False,
            )
            for info in first_run.values():
                self.assertEqual(info["svg_status"], "created")

            # Write sentinel content into forklift SVG and verify it is NOT overwritten.
            forklift_svg = tmp_svg_dir / "forklift_top.svg"
            forklift_svg.write_text("<svg><!-- sentinel --></svg>", encoding="utf-8")

            second_run = generate_all_assets(
                assets_dir=tmp_assets,
                svg_dir=tmp_svg_dir,
                overwrite=False,
                convert_png=False,
            )
            self.assertEqual(second_run["forklift"]["svg_status"], "skipped")
            self.assertIn("sentinel", forklift_svg.read_text(encoding="utf-8"))

            # Explicit overwrite=True replaces it.
            spec = next(s for s in VECTOR_ASSET_SPECS if s.key == "forklift")
            _, status = save_svg_asset(spec, svg_dir=tmp_svg_dir, overwrite=True)
            self.assertEqual(status, "overwritten")
            self.assertNotIn("sentinel", forklift_svg.read_text(encoding="utf-8"))

    def test_render_layer_order_is_preserved(self) -> None:
        self.assertEqual(
            RENDER_LAYER_ORDER,
            (
                "warehouse_floor",
                "safety_zones",
                "racks",
                "pallets",
                "forklifts",
                "workers",
            ),
        )


@unittest.skipUnless(HAS_PIL, "Pillow is not installed in this environment")
class TestPhase3PillowComposition(unittest.TestCase):
    """Verify place_asset, draw_safety_zone, and render_warehouse with Pillow."""

    def _create_dummy_assets(self, assets_dir: Path) -> None:
        specs = {
            "backgrounds/warehouse_floor.png": ((320, 240), (180, 190, 200, 255)),
            "safety_zones/safety_zone.png": ((100, 100), (245, 158, 11, 90)),
            "racks/rack_top.png": ((120, 48), (29, 78, 216, 255)),
            "pallets/pallet_top.png": ((64, 64), (180, 130, 80, 255)),
            "forklifts/forklift_top.png": ((96, 96), (245, 158, 11, 255)),
            "workers/worker_top.png": ((48, 48), (132, 204, 22, 255)),
        }
        for rel, (size, color) in specs.items():
            path = assets_dir / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGBA", size, color).save(path)

    def test_place_asset_and_draw_safety_zone_alpha_composite(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_assets = Path(tmp_dir)
            self._create_dummy_assets(tmp_assets)

            canvas = Image.new("RGBA", (320, 240), (180, 190, 200, 255))
            draw_safety_zone(canvas, center=(160, 120), width=100, height=100, assets_dir=tmp_assets)
            # Floor beneath translucent safety zone must be tinted, not opaque solid
            r, g, b, a = canvas.getpixel((160, 120))
            self.assertEqual(a, 255)
            self.assertNotEqual((r, g, b), (245, 158, 11))

            bbox = place_asset(canvas, "worker", 160, 120, target_width=40, assets_dir=tmp_assets)
            self.assertEqual(bbox[2] - bbox[0], 40)
            self.assertEqual(canvas.getpixel((160, 120))[:3], (132, 204, 22))

    def test_render_warehouse_outputs_png(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_assets = Path(tmp_dir) / "assets"
            self._create_dummy_assets(tmp_assets)
            out_file = Path(tmp_dir) / "out.png"

            scene = {
                "canvas_size": (320, 240),
                "safety_zones": [{"center": (160, 120), "width": 100, "height": 100}],
                "racks": [{"x": 80, "y": 40, "width": 100}],
                "pallets": [{"x": 80, "y": 160, "width": 40}],
                "forklifts": [{"x": 160, "y": 120, "width": 64}],
                "workers": [{"x": 160, "y": 120, "width": 32}],
            }
            img = render_warehouse(scene, assets_dir=tmp_assets, output_path=out_file)
            self.assertTrue(out_file.is_file())
            self.assertEqual(img.size, (320, 240))
            # Worker (top layer) should win at shared center (160, 120)
            self.assertEqual(img.getpixel((160, 120))[:3], (132, 204, 22))


if __name__ == "__main__":
    unittest.main()

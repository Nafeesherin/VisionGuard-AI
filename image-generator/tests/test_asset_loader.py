"""Unit tests for Phase 2: asset folder structure and asset-loading utilities."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

# Allow running tests directly from `image-generator/`
IMAGE_GENERATOR_DIR = Path(__file__).resolve().parent.parent
if str(IMAGE_GENERATOR_DIR) not in sys.path:
    sys.path.insert(0, str(IMAGE_GENERATOR_DIR))

from engine.image_renderer import (  # noqa: E402
    ASSETS_DIR,
    REQUIRED_ASSETS,
    check_required_assets,
    compute_aspect_preserving_size,
    get_missing_assets,
    load_asset,
    resize_asset,
    resolve_asset_path,
    rotate_asset,
)

try:
    from PIL import Image

    HAS_PIL = True
except ImportError:
    Image = None  # type: ignore[assignment]
    HAS_PIL = False


class TestPhase2AssetStructure(unittest.TestCase):
    """Verify the Phase 2 directory layout and asset path resolution."""

    def test_asset_subfolders_exist(self) -> None:
        expected_folders = [
            "backgrounds",
            "forklifts",
            "workers",
            "pallets",
            "racks",
            "safety_zones",
        ]
        for folder in expected_folders:
            self.assertTrue(
                (ASSETS_DIR / folder).is_dir(),
                f"Expected asset subfolder '{folder}' to exist under {ASSETS_DIR}",
            )

    def test_resolve_asset_path_accepts_logical_key_and_relative_path(self) -> None:
        self.assertEqual(
            resolve_asset_path("forklift"),
            ASSETS_DIR / "forklifts" / "forklift_top.png",
        )
        self.assertEqual(
            resolve_asset_path("workers/worker_top.png"),
            ASSETS_DIR / "workers" / "worker_top.png",
        )

    def test_check_required_assets_reports_missing_honestly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_assets = Path(tmp_dir)
            report = check_required_assets(assets_dir=tmp_assets)
            self.assertEqual(set(report.keys()), set(REQUIRED_ASSETS.keys()))
            for info in report.values():
                self.assertFalse(info["exists"])

            missing = get_missing_assets(assets_dir=tmp_assets)
            self.assertEqual(len(missing), len(REQUIRED_ASSETS))

    def test_compute_aspect_preserving_size(self) -> None:
        # Width-only scaling (200x100 -> 100x50)
        self.assertEqual(
            compute_aspect_preserving_size((200, 100), target_width=100),
            (100, 50),
        )
        # Height-only scaling (200x100 -> 50x25)
        self.assertEqual(
            compute_aspect_preserving_size((200, 100), target_height=25),
            (50, 25),
        )
        # Bounding-box scaling (200x100 inside 100x100 -> 100x50)
        self.assertEqual(
            compute_aspect_preserving_size((200, 100), max_width=100, max_height=100),
            (100, 50),
        )
        # No-op when no target given
        self.assertEqual(
            compute_aspect_preserving_size((200, 100)),
            (200, 100),
        )

    def test_compute_aspect_preserving_size_rejects_non_positive(self) -> None:
        with self.assertRaises(ValueError):
            compute_aspect_preserving_size((0, 100), target_width=50)
        with self.assertRaises(ValueError):
            compute_aspect_preserving_size((100, 100), target_width=-10)


@unittest.skipUnless(HAS_PIL, "Pillow is not installed in this environment")
class TestPhase2PillowAssetOperations(unittest.TestCase):
    """Run RGBA loading, resizing, and rotation tests when Pillow is installed."""

    def test_load_resize_and_rotate_rgba_asset(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_assets = Path(tmp_dir)
            forklift_path = tmp_assets / "forklifts" / "forklift_top.png"
            forklift_path.parent.mkdir(parents=True, exist_ok=True)

            sample = Image.new("RGBA", (200, 100), (255, 180, 0, 255))
            sample.save(forklift_path)

            loaded = load_asset("forklift", assets_dir=tmp_assets)
            self.assertEqual(loaded.mode, "RGBA")
            self.assertEqual(loaded.size, (200, 100))

            resized = resize_asset(loaded, target_width=100)
            self.assertEqual(resized.size, (100, 50))
            self.assertEqual(resized.mode, "RGBA")

            rotated = rotate_asset(resized, 90)
            self.assertEqual(rotated.size, (50, 100))
            self.assertEqual(rotated.mode, "RGBA")

    def test_load_asset_missing_raises_file_not_found(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            with self.assertRaises(FileNotFoundError):
                load_asset("worker", assets_dir=Path(tmp_dir))


if __name__ == "__main__":
    unittest.main()

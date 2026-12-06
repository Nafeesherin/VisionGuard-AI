"""
VisionGuard AI — Phase 3 End-to-End Renderer & Asset Test Script.

This script:
1. Generates reusable SVG vector assets and converts them to PNGs
   (without silently overwriting existing files unless `--overwrite` is passed).
2. Verifies every required asset exists on disk.
3. Opens every asset with Pillow and checks RGBA transparency on foreground objects.
4. Tests aspect-ratio-preserving resizing and rotation.
5. Renders a sample top-down warehouse scene to `generated_images/renderer_test.png`.

Run from the repository root:
    PYTHONPATH=image-generator python3 image-generator/test_renderer.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

IMAGE_GENERATOR_DIR = Path(__file__).resolve().parent
if str(IMAGE_GENERATOR_DIR) not in sys.path:
    sys.path.insert(0, str(IMAGE_GENERATOR_DIR))

from engine.asset_generator import generate_all_assets  # noqa: E402
from engine.image_renderer import (  # noqa: E402
    ASSETS_DIR,
    ASSET_SPECIFICATIONS,
    BASE_DIR,
    check_required_assets,
    load_asset,
    render_warehouse,
    resize_asset,
    rotate_asset,
)


def _has_transparent_pixels(rgba_image) -> bool:
    """Return True if the image contains at least some transparent/translucent pixels."""
    alpha = rgba_image.getchannel("A")
    min_alpha, _ = alpha.getextrema()
    return min_alpha < 255


def run_phase3_test(overwrite_assets: bool = False) -> Path:
    """Execute all Phase 3 verification steps and write `generated_images/renderer_test.png`."""
    print("Step 1/5: Generating SVG assets and converting to PNGs...")
    gen_results = generate_all_assets(
        assets_dir=ASSETS_DIR,
        overwrite=overwrite_assets,
        convert_png=True,
    )
    for key, info in gen_results.items():
        print(
            f"  - {key:15s} | SVG: {info['svg_status']:11s} | PNG: {info['png_status']}"
        )

    print("\nStep 2/5: Verifying all required assets exist...")
    report = check_required_assets(assets_dir=ASSETS_DIR)
    missing = [key for key, info in report.items() if not info["exists"]]
    if missing:
        raise FileNotFoundError(f"Missing required assets after generation: {missing}")
    print(f"  All {len(report)} required assets verified on disk.")

    print("\nStep 3/5: Opening each asset and checking transparent RGBA backgrounds...")
    for key, spec in ASSET_SPECIFICATIONS.items():
        img = load_asset(key, assets_dir=ASSETS_DIR, convert_mode="RGBA")
        has_alpha = _has_transparent_pixels(img)
        if spec.requires_transparency and not has_alpha:
            raise AssertionError(
                f"Asset '{key}' requires a transparent background, but alpha min was 255."
            )
        print(
            f"  - {key:15s} | size={img.size} | mode={img.mode} | transparent_bg={has_alpha}"
        )

    print("\nStep 4/5: Testing aspect-ratio-preserving resize and rotation...")
    forklift = load_asset("forklift", assets_dir=ASSETS_DIR)
    resized_forklift = resize_asset(forklift, target_width=180)
    expected_h = round(forklift.height * (180 / forklift.width))
    assert resized_forklift.size == (180, expected_h), (
        f"Aspect ratio mismatch: expected (180, {expected_h}), got {resized_forklift.size}"
    )
    rotated_forklift = rotate_asset(resized_forklift, angle_degrees=45)
    assert rotated_forklift.mode == "RGBA"
    assert rotated_forklift.width > resized_forklift.width
    print(
        f"  Resize OK: {forklift.size} -> {resized_forklift.size}; "
        f"Rotate(45 deg) OK -> {rotated_forklift.size}"
    )

    print("\nStep 5/5: Rendering sample top-down warehouse composition...")
    sample_scene = {
        "canvas_size": (1280, 720),
        "background": "warehouse_floor",
        # Layer 2: Translucent yellow/orange safety zones
        "safety_zones": [
            {
                "center": (560, 345),
                "width": 340,
                "height": 230,
                "angle": 0,
                "opacity": 0.85,
            },
        ],
        # Layer 3: Storage racks along top & bottom staging bays
        "racks": [
            {"x": 280, "y": 115, "width": 360, "angle": 0},
            {"x": 690, "y": 115, "width": 360, "angle": 0},
            {"x": 1030, "y": 115, "width": 260, "angle": 0},
            {"x": 280, "y": 545, "width": 360, "angle": 0},
            {"x": 960, "y": 545, "width": 360, "angle": 0},
        ],
        # Layer 4: Loaded wooden pallets
        "pallets": [
            {"x": 180, "y": 310, "width": 84, "angle": 0},
            {"x": 180, "y": 405, "width": 84, "angle": 90},
            {"x": 850, "y": 315, "width": 88, "angle": 12},
            {"x": 1080, "y": 365, "width": 88, "angle": -15},
            {"x": 620, "y": 550, "width": 84, "angle": 0},
        ],
        # Layer 5: Industrial forklifts
        "forklifts": [
            {"x": 540, "y": 345, "width": 170, "angle": 0},
            {"x": 980, "y": 365, "width": 165, "angle": 180},
        ],
        # Layer 6: Warehouse workers (one near safety zone edge, one in pedestrian walkway)
        "workers": [
            {"x": 665, "y": 395, "width": 58, "angle": 145},
            {"x": 380, "y": 650, "width": 58, "angle": 0},
            {"x": 820, "y": 650, "width": 58, "angle": 180},
        ],
    }

    output_path = BASE_DIR / "generated_images" / "renderer_test.png"
    rendered = render_warehouse(
        sample_scene,
        assets_dir=ASSETS_DIR,
        output_path=output_path,
    )
    assert output_path.is_file(), "Rendered output file was not saved."
    print(f"  Saved sample composition: {output_path} ({rendered.size}, {rendered.mode})")
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="VisionGuard AI Phase 3 asset & renderer verification script."
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Explicitly regenerate and overwrite existing SVG/PNG assets.",
    )
    args = parser.parse_args()
    run_phase3_test(overwrite_assets=args.overwrite)


if __name__ == "__main__":
    main()

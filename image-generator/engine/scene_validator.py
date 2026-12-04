"""
VisionGuard AI — Automated Scene & Dataset Validator.

Validates generated warehouse scenes, JSON metadata contracts, center-based
bounding-box geometry, collision rules (distinguishing intended partial
occlusion from invalid overlaps), full-footprint worker-zone relationships,
paired inside/outside scene consistency, and image-level dimension / pixel checks.

Boundary semantics for worker-to-safety-zone classification:
- `fully_inside`: left >= x1 and right <= x2 and top >= y1 and bottom <= y2
  (touching an inner boundary edge without crossing outside counts as inside).
- `outside`: no positive-area overlap with the zone (left >= x2 or right <= x1
  or top >= y2 or bottom <= y1; touching an outer edge with zero overlap area
  counts as outside).
- `partially_inside`: positive-area intersection without being fully inside.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from engine.image_renderer import ASSETS_DIR, fit_background_to_canvas, load_asset

try:
    from PIL import Image, ImageChops, ImageDraw

    HAS_PIL = True
except ImportError:  # pragma: no cover
    Image = None  # type: ignore[assignment]
    ImageChops = None  # type: ignore[assignment]
    ImageDraw = None  # type: ignore[assignment]
    HAS_PIL = False


REQUIRED_TOP_LEVEL_KEYS: tuple[str, ...] = (
    "image_id",
    "image_path",
    "image_width",
    "image_height",
    "objects",
    "safety_zones",
)
PAIRED_TOP_LEVEL_KEYS: tuple[str, ...] = ("pair_id", "variant")
ALLOWED_VARIANTS: frozenset[str] = frozenset({"inside", "outside"})

REQUIRED_OBJECT_KEYS: tuple[str, ...] = (
    "object_id",
    "type",
    "x",
    "y",
    "width",
    "height",
)
REQUIRED_ZONE_KEYS: tuple[str, ...] = (
    "zone_id",
    "type",
    "x1",
    "y1",
    "x2",
    "y2",
)
ALLOWED_OBJECT_TYPES: frozenset[str] = frozenset(
    {"forklift", "worker", "pallet", "rack"}
)
ALLOWED_ZONE_TYPES: frozenset[str] = frozenset({"forklift_safety_zone"})

# Controlled worker-pallet partial occlusion may overlap up to 35% of the smaller box.
MAX_CONTROLLED_PARTIAL_OVERLAP_RATIO = 0.35

# Worker sprite render width (88px) plus SVG drop-shadow margin (~4px/side).
DEFAULT_WORKER_RENDER_HALF_EXTENT = 48


def object_footprint(obj: dict[str, Any]) -> tuple[float, float, float, float]:
    """Return center-based footprint `(x1, y1, x2, y2)` from `{x, y, width, height}`."""
    cx = float(obj["x"])
    cy = float(obj["y"])
    half_w = float(obj["width"]) / 2.0
    half_h = float(obj["height"]) / 2.0
    return (cx - half_w, cy - half_h, cx + half_w, cy + half_h)


def zone_box(zone: dict[str, Any]) -> tuple[float, float, float, float]:
    """Return `(x1, y1, x2, y2)` for a safety-zone metadata dictionary."""
    return (
        float(zone["x1"]),
        float(zone["y1"]),
        float(zone["x2"]),
        float(zone["y2"]),
    )


def rectangles_overlap(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> bool:
    """Return True if two axis-aligned boxes have positive-area intersection."""
    return a[0] < b[2] and a[2] > b[0] and a[1] < b[3] and a[3] > b[1]


def rectangle_intersection_area(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> float:
    """Return intersection area between two rectangles (0.0 if disjoint)."""
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    return (ix2 - ix1) * (iy2 - iy1)


def rectangle_area(box: tuple[float, float, float, float]) -> float:
    """Return area of `(x1, y1, x2, y2)`."""
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def box_within_bounds(
    box: tuple[float, float, float, float],
    width: float,
    height: float,
) -> bool:
    """Return True if `(x1, y1, x2, y2)` stays completely inside `[0, width] x [0, height]`."""
    return box[0] >= 0 and box[1] >= 0 and box[2] <= width and box[3] <= height


def classify_worker_zone_relationship(
    worker_obj: dict[str, Any],
    zone_obj: dict[str, Any],
) -> str:
    """
    Classify worker vs. safety-zone relationship using the COMPLETE worker footprint.

    Returns one of:
    - `'fully_inside'`: entire worker footprint lies within the safety zone
      (`left >= x1 and right <= x2 and top >= y1 and bottom <= y2`).
    - `'partially_inside'`: worker footprint has positive-area overlap with the
      safety zone without being completely inside.
    - `'outside'`: worker footprint has no positive-area overlap with the zone.
    """
    wb = object_footprint(worker_obj)
    zb = zone_box(zone_obj)

    if wb[0] >= zb[0] and wb[1] >= zb[1] and wb[2] <= zb[2] and wb[3] <= zb[3]:
        return "fully_inside"
    if rectangles_overlap(wb, zb):
        return "partially_inside"
    return "outside"


def _is_real_number(value: Any) -> bool:
    """Return True for finite int/float values (excluding booleans, NaN, and +/-inf)."""
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def validate_metadata_dict(
    metadata: dict[str, Any],
    *,
    expected_object_count: int | None = None,
    max_partial_overlap_ratio: float = MAX_CONTROLLED_PARTIAL_OVERLAP_RATIO,
    require_paired: bool = False,
    require_independent: bool = False,
) -> dict[str, Any]:
    """
    Perform geometric and schema validation on a parsed metadata dictionary.

    Note: By default, accepts both independent metadata (exact 6 top-level keys)
    and paired metadata (`pair_id` + `variant` alongside those 6 keys). Set
    `require_independent=True` or `require_paired=True` to enforce a single mode.
    """
    errors: list[str] = []
    warnings: list[str] = []

    if require_paired and require_independent:
        raise ValueError("Cannot require both paired and independent metadata simultaneously.")

    if not isinstance(metadata, dict):
        return {
            "passed": False,
            "errors": ["Metadata root must be a JSON object."],
            "warnings": [],
            "summary": {},
        }

    # 1. Top-level contract
    missing_top = [k for k in REQUIRED_TOP_LEVEL_KEYS if k not in metadata]
    allowed_top = set(REQUIRED_TOP_LEVEL_KEYS)
    if not require_independent:
        allowed_top.update(PAIRED_TOP_LEVEL_KEYS)
    extra_top = [k for k in metadata.keys() if k not in allowed_top]

    if missing_top:
        errors.append(f"Missing required top-level keys: {missing_top}")
    if extra_top:
        errors.append(f"Unexpected extra top-level keys: {extra_top}")

    # Validate image_id and image_path strings
    image_id = metadata.get("image_id")
    if not isinstance(image_id, str) or not image_id.strip():
        errors.append(f"Invalid image_id: {image_id!r}")

    image_path_val = metadata.get("image_path")
    if not isinstance(image_path_val, str) or not image_path_val.strip():
        errors.append(f"Invalid image_path: {image_path_val!r}")

    # Validate optional/paired top-level keys (`pair_id`, `variant`)
    has_pair_id = "pair_id" in metadata
    has_variant = "variant" in metadata
    if require_paired:
        if not has_pair_id:
            errors.append("Missing required paired key: 'pair_id'")
        if not has_variant:
            errors.append("Missing required paired key: 'variant'")
    elif has_pair_id != has_variant:
        errors.append("Both 'pair_id' and 'variant' must be provided together for paired scenes.")

    if has_pair_id:
        pair_id_val = metadata.get("pair_id")
        if not isinstance(pair_id_val, str) or not pair_id_val.strip():
            errors.append(f"Invalid pair_id: {pair_id_val!r}")

    if has_variant:
        variant_val = metadata.get("variant")
        if variant_val not in ALLOWED_VARIANTS:
            errors.append(
                f"Invalid variant {variant_val!r}; expected one of {sorted(ALLOWED_VARIANTS)}."
            )

    img_w = metadata.get("image_width")
    img_h = metadata.get("image_height")
    if not _is_real_number(img_w) or img_w <= 0:
        errors.append(f"Invalid image_width: {img_w!r}")
        img_w = 0
    if not _is_real_number(img_h) or img_h <= 0:
        errors.append(f"Invalid image_height: {img_h!r}")
        img_h = 0

    objects = metadata.get("objects")
    zones = metadata.get("safety_zones")
    if not isinstance(objects, list):
        errors.append("'objects' must be a list.")
        objects = []
    if not isinstance(zones, list):
        errors.append("'safety_zones' must be a list.")
        zones = []

    if expected_object_count is not None and len(objects) != expected_object_count:
        errors.append(
            f"Object count mismatch: expected {expected_object_count}, recorded {len(objects)}."
        )

    # 2. Validate every object entry & unique object_id
    seen_object_ids: set[str] = set()
    valid_objects: list[dict[str, Any]] = []
    counts_by_type: dict[str, int] = {t: 0 for t in sorted(ALLOWED_OBJECT_TYPES)}

    for idx, obj in enumerate(objects):
        if not isinstance(obj, dict):
            errors.append(f"objects[{idx}] must be a dict.")
            continue

        missing_obj = [k for k in REQUIRED_OBJECT_KEYS if k not in obj]
        extra_obj = [k for k in obj.keys() if k not in REQUIRED_OBJECT_KEYS]
        if missing_obj:
            errors.append(f"objects[{idx}] missing keys: {missing_obj}")
            continue
        if extra_obj:
            errors.append(f"objects[{idx}] has unexpected keys: {extra_obj}")

        obj_id = obj["object_id"]
        if not isinstance(obj_id, str) or not obj_id.strip():
            errors.append(f"objects[{idx}] invalid object_id: {obj_id!r}")
        elif obj_id in seen_object_ids:
            errors.append(f"Duplicate object_id detected: '{obj_id}'")
        else:
            seen_object_ids.add(obj_id)

        obj_type = obj["type"]
        if obj_type not in ALLOWED_OBJECT_TYPES:
            errors.append(f"objects[{idx}] ('{obj_id}') invalid type: {obj_type!r}")
        else:
            counts_by_type[obj_type] += 1

        numeric_ok = all(_is_real_number(obj[k]) for k in ("x", "y", "width", "height"))
        if not numeric_ok:
            errors.append(
                f"objects[{idx}] ('{obj_id}') has non-numeric or non-finite coordinates/dimensions."
            )
            continue

        if obj["width"] <= 0 or obj["height"] <= 0:
            errors.append(
                f"objects[{idx}] ('{obj_id}') dimensions must be > 0, "
                f"got ({obj['width']}, {obj['height']})."
            )
            continue

        fp = object_footprint(obj)
        if img_w > 0 and img_h > 0 and not box_within_bounds(fp, img_w, img_h):
            errors.append(
                f"Object '{obj_id}' footprint {fp} extends outside "
                f"image bounds (0, 0, {img_w}, {img_h})."
            )

        valid_objects.append(obj)

    # 3. Validate every safety zone & unique zone_id
    seen_zone_ids: set[str] = set()
    valid_zones: list[dict[str, Any]] = []
    for idx, zone in enumerate(zones):
        if not isinstance(zone, dict):
            errors.append(f"safety_zones[{idx}] must be a dict.")
            continue

        missing_z = [k for k in REQUIRED_ZONE_KEYS if k not in zone]
        extra_z = [k for k in zone.keys() if k not in REQUIRED_ZONE_KEYS]
        if missing_z:
            errors.append(f"safety_zones[{idx}] missing keys: {missing_z}")
            continue
        if extra_z:
            errors.append(f"safety_zones[{idx}] has unexpected keys: {extra_z}")

        zone_id = zone["zone_id"]
        if not isinstance(zone_id, str) or not zone_id.strip():
            errors.append(f"safety_zones[{idx}] invalid zone_id: {zone_id!r}")
        elif zone_id in seen_zone_ids:
            errors.append(f"Duplicate zone_id detected: '{zone_id}'")
        else:
            seen_zone_ids.add(zone_id)

        if zone["type"] not in ALLOWED_ZONE_TYPES:
            errors.append(f"safety_zones[{idx}] ('{zone_id}') invalid type: {zone['type']!r}")

        if not all(_is_real_number(zone[k]) for k in ("x1", "y1", "x2", "y2")):
            errors.append(
                f"safety_zones[{idx}] ('{zone_id}') has non-numeric or non-finite boundaries."
            )
            continue

        zb = zone_box(zone)
        if zb[0] >= zb[2] or zb[1] >= zb[3]:
            errors.append(
                f"Safety zone '{zone_id}' has invalid geometry (x1>=x2 or y1>=y2): {zb}"
            )
            continue

        if img_w > 0 and img_h > 0 and not box_within_bounds(zb, img_w, img_h):
            errors.append(
                f"Safety zone '{zone_id}' {zb} extends outside "
                f"image bounds (0, 0, {img_w}, {img_h})."
            )

        valid_zones.append(zone)

    # 4. Pairwise collision checks using center-based footprints
    intended_partial_overlaps: list[dict[str, Any]] = []
    for i in range(len(valid_objects)):
        obj_a = valid_objects[i]
        box_a = object_footprint(obj_a)
        for j in range(i + 1, len(valid_objects)):
            obj_b = valid_objects[j]
            box_b = object_footprint(obj_b)
            if not rectangles_overlap(box_a, box_b):
                continue

            pair_types = frozenset({obj_a["type"], obj_b["type"]})
            area = rectangle_intersection_area(box_a, box_b)
            min_area = min(rectangle_area(box_a), rectangle_area(box_b))
            ratio = (area / min_area) if min_area > 0 else 1.0

            # Controlled partial occlusion: worker edge slightly overlapping pallet
            if pair_types == frozenset({"worker", "pallet"}):
                if ratio <= max_partial_overlap_ratio:
                    intended_partial_overlaps.append(
                        {
                            "objects": (obj_a["object_id"], obj_b["object_id"]),
                            "overlap_ratio": round(ratio, 3),
                        }
                    )
                else:
                    errors.append(
                        f"Excessive worker-pallet overlap between '{obj_a['object_id']}' "
                        f"and '{obj_b['object_id']}' (ratio={ratio:.2f} > {max_partial_overlap_ratio:.2f})."
                    )
            else:
                errors.append(
                    f"Invalid collision between {obj_a['type']} '{obj_a['object_id']}' "
                    f"and {obj_b['type']} '{obj_b['object_id']}' (overlap_area={area:.1f})."
                )

    # 5. Full-footprint worker-to-safety-zone classification
    worker_zone_relations: list[dict[str, str]] = []
    for obj in valid_objects:
        if obj["type"] != "worker":
            continue
        for zone in valid_zones:
            relation = classify_worker_zone_relationship(obj, zone)
            worker_zone_relations.append(
                {
                    "worker_id": obj["object_id"],
                    "zone_id": zone["zone_id"],
                    "relationship": relation,
                }
            )

    return {
        "passed": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "summary": {
            "is_paired": has_pair_id and has_variant,
            "pair_id": metadata.get("pair_id"),
            "variant": metadata.get("variant"),
            "total_objects": len(valid_objects),
            "counts_by_type": counts_by_type,
            "safety_zone_count": len(valid_zones),
            "intended_partial_overlaps": intended_partial_overlaps,
            "worker_zone_relations": worker_zone_relations,
        },
    }


def validate_rendered_image(
    image_path: Path,
    metadata: dict[str, Any],
    assets_dir: Path = ASSETS_DIR,
) -> dict[str, Any]:
    """
    Perform image-level verification on the saved PNG file.

    Checks:
    1. Image file exists and opens cleanly.
    2. Image `(width, height)` equals `(metadata['image_width'], metadata['image_height'])`.
    3. Pixel-presence check against the clean floor background inside each recorded object bbox.
    """
    errors: list[str] = []
    warnings: list[str] = []

    if not image_path.is_file():
        return {
            "passed": False,
            "errors": [f"Image file does not exist: {image_path}"],
            "warnings": [],
            "checked_objects": 0,
        }

    if not HAS_PIL:
        return {
            "passed": False,
            "errors": ["Pillow is required for image-level validation (pip install Pillow)."],
            "warnings": [],
            "checked_objects": 0,
        }

    try:
        with Image.open(image_path) as raw_img:
            img = raw_img.convert("RGBA")
    except Exception as exc:
        return {
            "passed": False,
            "errors": [f"Failed to open PNG image '{image_path}': {exc}"],
            "warnings": [],
            "checked_objects": 0,
        }

    raw_w = metadata.get("image_width", 0)
    raw_h = metadata.get("image_height", 0)
    if not _is_real_number(raw_w) or not _is_real_number(raw_h) or raw_w <= 0 or raw_h <= 0:
        return {
            "passed": False,
            "errors": [f"Cannot verify image dimensions against invalid metadata size ({raw_w!r}, {raw_h!r})."],
            "warnings": [],
            "checked_objects": 0,
        }

    expected_size = (int(raw_w), int(raw_h))
    if img.size != expected_size:
        errors.append(
            f"Image dimension mismatch for '{image_path.name}': "
            f"actual {img.size} != metadata {expected_size}."
        )
        return {
            "passed": False,
            "errors": errors,
            "warnings": warnings,
            "checked_objects": 0,
        }

    checked_objects = 0
    floor_path = assets_dir / "backgrounds" / "warehouse_floor.png"
    if floor_path.is_file():
        floor_bg = fit_background_to_canvas(
            load_asset("warehouse_floor", assets_dir=assets_dir, convert_mode="RGBA"),
            expected_size,
        )
        diff = ImageChops.difference(img.convert("RGB"), floor_bg.convert("RGB"))
        for obj in metadata.get("objects", []):
            if not isinstance(obj, dict) or not all(
                _is_real_number(obj.get(k)) for k in ("x", "y", "width", "height")
            ):
                continue
            x1, y1, x2, y2 = object_footprint(obj)
            crop_box = (
                max(0, int(round(x1))),
                max(0, int(round(y1))),
                min(expected_size[0], int(round(x2))),
                min(expected_size[1], int(round(y2))),
            )
            if crop_box[2] <= crop_box[0] or crop_box[3] <= crop_box[1]:
                continue
            checked_objects += 1
            region = diff.crop(crop_box)
            extrema = region.getextrema()
            max_channel_delta = max(hi for _, hi in extrema)
            if max_channel_delta < 15:
                errors.append(
                    f"No visible rendered pixels detected vs. floor inside '{obj.get('object_id')}' "
                    f"bbox {crop_box} (max_delta={max_channel_delta})."
                )
    else:
        warnings.append(
            f"Skipped floor-diff pixel check because '{floor_path}' was not found."
        )

    return {
        "passed": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "checked_objects": checked_objects,
    }


def validate_scene_pair(
    image_path: Path,
    json_path: Path,
    assets_dir: Path = ASSETS_DIR,
    expected_object_count: int | None = None,
    require_paired: bool = False,
    require_independent: bool = False,
) -> dict[str, Any]:
    """Validate one `(image_path, json_path)` pair across JSON, geometry, and image checks."""
    errors: list[str] = []
    warnings: list[str] = []

    if not json_path.is_file():
        errors.append(f"Missing JSON metadata file: {json_path}")
        return {
            "passed": False,
            "image_path": str(image_path),
            "json_path": str(json_path),
            "errors": errors,
            "warnings": warnings,
            "geometric_summary": {},
            "pixel_checked_objects": 0,
            "metadata": None,
        }

    try:
        metadata = json.loads(json_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        errors.append(f"Failed to parse JSON '{json_path}': {exc}")
        return {
            "passed": False,
            "image_path": str(image_path),
            "json_path": str(json_path),
            "errors": errors,
            "warnings": warnings,
            "geometric_summary": {},
            "pixel_checked_objects": 0,
            "metadata": None,
        }

    if isinstance(metadata, dict):
        meta_id = metadata.get("image_id")
        if isinstance(meta_id, str) and meta_id.strip():
            if meta_id != json_path.stem:
                errors.append(
                    f"Filename mismatch: JSON image_id '{meta_id}' != metadata filename stem '{json_path.stem}'."
                )
            if meta_id != image_path.stem:
                errors.append(
                    f"Filename mismatch: JSON image_id '{meta_id}' != image filename stem '{image_path.stem}'."
                )
        meta_img_path = metadata.get("image_path")
        if isinstance(meta_img_path, str) and meta_img_path.strip():
            if Path(meta_img_path).name != image_path.name:
                errors.append(
                    f"JSON image_path '{meta_img_path}' does not match image filename '{image_path.name}'."
                )

    geom = validate_metadata_dict(
        metadata,
        expected_object_count=expected_object_count,
        require_paired=require_paired,
        require_independent=require_independent,
    )
    img_res = validate_rendered_image(
        image_path,
        metadata if isinstance(metadata, dict) else {},
        assets_dir=assets_dir,
    )

    errors.extend(geom["errors"])
    errors.extend(img_res["errors"])
    warnings.extend(geom["warnings"])
    warnings.extend(img_res["warnings"])

    return {
        "passed": len(errors) == 0,
        "image_path": str(image_path),
        "json_path": str(json_path),
        "errors": errors,
        "warnings": warnings,
        "geometric_summary": geom["summary"],
        "pixel_checked_objects": img_res["checked_objects"],
        "metadata": metadata if isinstance(metadata, dict) else None,
    }


def compare_paired_images_visual_diff(
    inside_image_path: Path,
    outside_image_path: Path,
    inside_worker: dict[str, Any],
    outside_worker: dict[str, Any],
    *,
    worker_render_half_extent: int = DEFAULT_WORKER_RENDER_HALF_EXTENT,
) -> dict[str, Any]:
    """
    Compare two rendered paired PNGs using Pillow to verify visual consistency.

    Checks:
    1. Both PNG files exist and have identical dimensions.
    2. Pixels inside the `inside` target-worker footprint AND inside the
       `outside` target-worker footprint actually differ between the two images.
    3. Every pixel OUTSIDE the two target-worker sprite render regions
       (centered at each target worker with half-extent `worker_render_half_extent`)
       is pixel-identical between the two images.
    """
    errors: list[str] = []
    warnings: list[str] = []

    if not inside_image_path.is_file() or not outside_image_path.is_file():
        return {
            "passed": False,
            "checked": False,
            "errors": ["Cannot visually compare paired images because one or both PNG files are missing."],
            "warnings": [],
        }

    if not HAS_PIL:
        return {
            "passed": True,
            "checked": False,
            "errors": [],
            "warnings": [
                "Skipped visual pixel-diff comparison between paired PNGs (Pillow not installed)."
            ],
        }

    try:
        with Image.open(inside_image_path) as im_in, Image.open(outside_image_path) as im_out:
            rgb_in = im_in.convert("RGB")
            rgb_out = im_out.convert("RGB")
    except Exception as exc:
        return {
            "passed": False,
            "checked": False,
            "errors": [f"Failed to open paired PNGs for visual comparison: {exc}"],
            "warnings": [],
        }

    if rgb_in.size != rgb_out.size:
        return {
            "passed": False,
            "checked": True,
            "errors": [
                f"Paired PNG sizes do not match: {rgb_in.size} vs {rgb_out.size}."
            ],
            "warnings": [],
        }

    diff = ImageChops.difference(rgb_in, rgb_out)
    w, h = rgb_in.size

    # Verify visible pixel difference inside both target worker positions
    for label, worker in (("inside", inside_worker), ("outside", outside_worker)):
        x1, y1, x2, y2 = object_footprint(worker)
        crop_box = (
            max(0, int(round(x1))),
            max(0, int(round(y1))),
            min(w, int(round(x2))),
            min(h, int(round(y2))),
        )
        if crop_box[2] > crop_box[0] and crop_box[3] > crop_box[1]:
            max_delta = max(hi for _, hi in diff.crop(crop_box).getextrema())
            if max_delta < 15:
                errors.append(
                    f"Visual diff check failed: no visible pixel change at '{label}' "
                    f"target worker box {crop_box} (max_delta={max_delta})."
                )

    # Mask out the two target-worker sprite boxes and assert identical background elsewhere
    masked_diff = diff.copy()
    draw = ImageDraw.Draw(masked_diff)
    for worker in (inside_worker, outside_worker):
        cx = float(worker["x"])
        cy = float(worker["y"])
        mask_box = (
            max(0, int(math.floor(cx - worker_render_half_extent))),
            max(0, int(math.floor(cy - worker_render_half_extent))),
            min(w - 1, int(math.ceil(cx + worker_render_half_extent))),
            min(h - 1, int(math.ceil(cy + worker_render_half_extent))),
        )
        draw.rectangle(mask_box, fill=(0, 0, 0))

    max_outside_delta = max(hi for _, hi in masked_diff.getextrema())
    if max_outside_delta > 0:
        errors.append(
            "Visual diff check failed: unexpected pixel differences detected outside the "
            f"target worker regions (max_outside_delta={max_outside_delta})."
        )

    return {
        "passed": len(errors) == 0,
        "checked": True,
        "errors": errors,
        "warnings": warnings,
        "max_outside_delta": max_outside_delta,
    }


def validate_pair_group(
    pair_id: str,
    records: list[dict[str, Any]],
    *,
    assets_dir: Path = ASSETS_DIR,
    check_visual_consistency: bool = True,
    worker_render_half_extent: int = DEFAULT_WORKER_RENDER_HALF_EXTENT,
) -> dict[str, Any]:
    """
    Validate a paired inside/outside scene group.

    Each item in `records` must contain `{"json_path": Path, "image_path": Path}`
    (and optionally pre-loaded `"metadata"`).
    """
    errors: list[str] = []
    warnings: list[str] = []

    if not isinstance(pair_id, str) or not pair_id.strip():
        errors.append(f"Invalid pair_id: {pair_id!r}")

    if len(records) != 2:
        errors.append(
            f"Pair '{pair_id}' must contain exactly 2 records (found {len(records)})."
        )

    validated_records: list[dict[str, Any]] = []
    for rec in records:
        json_path = Path(rec["json_path"])
        image_path = Path(rec["image_path"])
        pair_res = validate_scene_pair(
            image_path=image_path,
            json_path=json_path,
            assets_dir=assets_dir,
            require_paired=True,
        )
        errors.extend(pair_res["errors"])
        warnings.extend(pair_res["warnings"])
        validated_records.append(
            {
                "image_path": image_path,
                "json_path": json_path,
                "result": pair_res,
                "metadata": pair_res.get("metadata"),
            }
        )

    # Check variants & distinct image IDs if both JSONs parsed cleanly
    inside_rec = None
    outside_rec = None
    image_ids: list[str] = []
    variants: list[str] = []

    for entry in validated_records:
        meta = entry["metadata"]
        if not isinstance(meta, dict):
            continue
        img_id = meta.get("image_id")
        if isinstance(img_id, str):
            image_ids.append(img_id)
        variant = meta.get("variant")
        if isinstance(variant, str):
            variants.append(variant)
        if variant == "inside" and inside_rec is None:
            inside_rec = entry
        elif variant == "outside" and outside_rec is None:
            outside_rec = entry

    if len(image_ids) == 2 and image_ids[0] == image_ids[1]:
        errors.append(f"Pair '{pair_id}' has duplicate image_id '{image_ids[0]}'.")

    if len(records) == 2:
        if variants.count("inside") != 1 or variants.count("outside") != 1:
            errors.append(
                f"Pair '{pair_id}' must have exactly one 'inside' and one 'outside' variant "
                f"(found {variants})."
            )

    target_worker_id: str | None = None
    matched_zone_ids: list[str] = []
    visual_diff_checked = False

    if inside_rec is not None and outside_rec is not None and len(records) == 2:
        meta_in = inside_rec["metadata"]
        meta_out = outside_rec["metadata"]

        if (meta_in.get("image_width"), meta_in.get("image_height")) != (
            meta_out.get("image_width"),
            meta_out.get("image_height"),
        ):
            errors.append(
                f"Pair '{pair_id}' canvas dimensions differ: "
                f"{(meta_in.get('image_width'), meta_in.get('image_height'))} vs "
                f"{(meta_out.get('image_width'), meta_out.get('image_height'))}."
            )

        if meta_in.get("safety_zones") != meta_out.get("safety_zones"):
            errors.append(f"Pair '{pair_id}' safety_zones differ between variants.")

        objs_in = meta_in.get("objects", [])
        objs_out = meta_out.get("objects", [])
        if len(objs_in) != len(objs_out):
            errors.append(
                f"Pair '{pair_id}' object counts differ: {len(objs_in)} vs {len(objs_out)}."
            )
        else:
            out_by_id = {
                o.get("object_id"): o for o in objs_out if isinstance(o, dict) and "object_id" in o
            }
            moved_objects: list[tuple[dict[str, Any], dict[str, Any]]] = []

            for o_in in objs_in:
                if not isinstance(o_in, dict) or "object_id" not in o_in:
                    continue
                oid = o_in["object_id"]
                o_out = out_by_id.get(oid)
                if o_out is None:
                    errors.append(
                        f"Pair '{pair_id}' object '{oid}' missing in 'outside' variant."
                    )
                    continue

                if o_in.get("type") != o_out.get("type"):
                    errors.append(
                        f"Pair '{pair_id}' object '{oid}' type changed: "
                        f"{o_in.get('type')} vs {o_out.get('type')}."
                    )
                if (o_in.get("width"), o_in.get("height")) != (
                    o_out.get("width"),
                    o_out.get("height"),
                ):
                    errors.append(
                        f"Pair '{pair_id}' object '{oid}' dimensions changed: "
                        f"{(o_in.get('width'), o_in.get('height'))} vs "
                        f"{(o_out.get('width'), o_out.get('height'))}."
                    )

                if (o_in.get("x"), o_in.get("y")) != (o_out.get("x"), o_out.get("y")):
                    moved_objects.append((o_in, o_out))

            if len(moved_objects) == 0:
                errors.append(
                    f"Pair '{pair_id}' has identical coordinates for every object; "
                    "no moved target worker found."
                )
            elif len(moved_objects) > 1:
                moved_ids = [a.get("object_id") for a, _ in moved_objects]
                errors.append(
                    f"Pair '{pair_id}' changed positions of multiple objects {moved_ids}; "
                    "only one target worker may move."
                )
            else:
                w_in, w_out = moved_objects[0]
                if w_in.get("type") != "worker":
                    errors.append(
                        f"Pair '{pair_id}' moved non-worker object '{w_in.get('object_id')}' "
                        f"(type={w_in.get('type')})."
                    )
                else:
                    target_worker_id = str(w_in["object_id"])
                    zones = meta_in.get("safety_zones", [])
                    if not zones:
                        errors.append(f"Pair '{pair_id}' has no safety_zones to classify against.")
                    elif all(
                        isinstance(o, dict)
                        and all(_is_real_number(o.get(k)) for k in ("x", "y", "width", "height"))
                        for o in (w_in, w_out)
                    ) and all(
                        isinstance(z, dict)
                        and all(_is_real_number(z.get(k)) for k in ("x1", "y1", "x2", "y2"))
                        for z in zones
                    ):
                        in_rels = [
                            (z["zone_id"], classify_worker_zone_relationship(w_in, z))
                            for z in zones
                        ]
                        out_rels = [
                            (z["zone_id"], classify_worker_zone_relationship(w_out, z))
                            for z in zones
                        ]

                        matched_zone_ids = [
                            zid for zid, rel in in_rels if rel == "fully_inside"
                        ]
                        in_partial = [
                            zid for zid, rel in in_rels if rel == "partially_inside"
                        ]
                        if not matched_zone_ids:
                            errors.append(
                                f"Pair '{pair_id}' target worker '{target_worker_id}' in 'inside' "
                                f"variant is not fully inside any safety zone (relations={in_rels})."
                            )
                        if in_partial:
                            errors.append(
                                f"Pair '{pair_id}' target worker '{target_worker_id}' in 'inside' "
                                f"variant partially overlaps zone(s) {in_partial}."
                            )

                        not_outside = [
                            (zid, rel) for zid, rel in out_rels if rel != "outside"
                        ]
                        if not_outside:
                            errors.append(
                                f"Pair '{pair_id}' target worker '{target_worker_id}' in 'outside' "
                                f"variant is not fully outside all safety zones (non-outside={not_outside})."
                            )

                        if check_visual_consistency:
                            vdiff = compare_paired_images_visual_diff(
                                inside_rec["image_path"],
                                outside_rec["image_path"],
                                w_in,
                                w_out,
                                worker_render_half_extent=worker_render_half_extent,
                            )
                            visual_diff_checked = vdiff["checked"]
                            errors.extend(vdiff["errors"])
                            warnings.extend(vdiff["warnings"])

    return {
        "pair_id": pair_id,
        "passed": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "image_ids": image_ids,
        "variants": variants,
        "target_worker_id": target_worker_id,
        "matched_zone_ids": matched_zone_ids,
        "visual_diff_checked": visual_diff_checked,
    }


def validate_dataset(
    images_dir: Path,
    metadata_dir: Path,
    assets_dir: Path = ASSETS_DIR,
) -> dict[str, Any]:
    """
    Validate all image and metadata JSON pairs inside `images_dir` and `metadata_dir`.
    Supports both independent scenes and paired scenes cleanly.
    """
    image_files = {p.stem: p for p in sorted(images_dir.glob("*.png"))} if images_dir.is_dir() else {}
    json_files = {p.stem: p for p in sorted(metadata_dir.glob("*.json"))} if metadata_dir.is_dir() else {}

    all_stems = sorted(set(image_files.keys()) | set(json_files.keys()))
    dataset_errors: list[str] = []
    pair_results: list[dict[str, Any]] = []

    if not all_stems:
        dataset_errors.append(
            f"No PNG or JSON files found in '{images_dir}' and '{metadata_dir}'."
        )

    for stem in all_stems:
        img_p = image_files.get(stem, images_dir / f"{stem}.png")
        json_p = json_files.get(stem, metadata_dir / f"{stem}.json")
        if stem not in image_files:
            dataset_errors.append(f"JSON '{json_p.name}' has no matching PNG image.")
        if stem not in json_files:
            dataset_errors.append(f"Image '{img_p.name}' has no matching JSON metadata file.")

        res = validate_scene_pair(img_p, json_p, assets_dir=assets_dir)
        pair_results.append({"stem": stem, **res})

    passed_count = sum(1 for r in pair_results if r["passed"])
    failed_count = len(pair_results) - passed_count
    overall_passed = len(dataset_errors) == 0 and failed_count == 0 and len(pair_results) > 0

    return {
        "passed": overall_passed,
        "images_dir": str(images_dir),
        "metadata_dir": str(metadata_dir),
        "total_scenes": len(pair_results),
        "passed_scenes": passed_count,
        "failed_scenes": failed_count,
        "dataset_errors": dataset_errors,
        "scenes": pair_results,
        "verification_scope": {
            "geometric_checks": [
                "JSON schema & required fields (finite coordinates, exact independent vs paired keys)",
                "Unique object_id and zone_id",
                "Filename stem and image_id consistency",
                "Center-based object footprints within image bounds",
                "Safety-zone boundary validity",
                "Invalid collision vs. controlled partial overlap checks",
                "Full-footprint worker-to-safety-zone classification",
            ],
            "image_level_checks": [
                "PNG file readability and exact (image_width, image_height) match",
                "Floor-difference pixel presence check inside each recorded object bbox",
            ],
            "requires_visual_inspection": [
                "Visual realism, lighting, and fine alignment inside transparent sprite edges",
            ],
        },
    }


def validate_paired_dataset(
    images_dir: Path,
    metadata_dir: Path,
    assets_dir: Path = ASSETS_DIR,
    check_visual_consistency: bool = True,
) -> dict[str, Any]:
    """Discover all paired-scene JSON files in `metadata_dir` and validate each `pair_id`."""
    json_paths = sorted(metadata_dir.glob("*.json")) if metadata_dir.is_dir() else []
    grouped: dict[str, list[dict[str, Any]]] = {}
    dataset_errors: list[str] = []

    for json_p in json_paths:
        try:
            data = json.loads(json_p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            dataset_errors.append(f"Failed to parse JSON '{json_p.name}': {exc}")
            continue

        if not isinstance(data, dict):
            dataset_errors.append(f"JSON root in '{json_p.name}' must be an object.")
            continue

        has_pair = "pair_id" in data
        has_var = "variant" in data
        if not has_pair and not has_var:
            # Independent scene; skip in paired-only validation
            continue

        raw_pid = data.get("pair_id")
        if not isinstance(raw_pid, str) or not raw_pid.strip():
            # Group under synthetic bucket so validate_pair_group reports invalid pair_id cleanly
            bucket_key = f"<invalid_pair_id:{json_p.stem}>"
            grouped.setdefault(bucket_key, []).append(
                {
                    "json_path": json_p,
                    "image_path": images_dir / f"{json_p.stem}.png",
                    "raw_pair_id": raw_pid,
                }
            )
        else:
            grouped.setdefault(raw_pid, []).append(
                {
                    "json_path": json_p,
                    "image_path": images_dir / f"{json_p.stem}.png",
                    "raw_pair_id": raw_pid,
                }
            )

    if not grouped and not dataset_errors:
        dataset_errors.append(f"No paired scene metadata found in '{metadata_dir}'.")

    pair_reports: list[dict[str, Any]] = []
    for bucket_key in sorted(grouped.keys()):
        recs = grouped[bucket_key]
        raw_pid = recs[0].get("raw_pair_id")
        effective_pid = raw_pid if isinstance(raw_pid, str) else ""
        res = validate_pair_group(
            effective_pid,
            recs,
            assets_dir=assets_dir,
            check_visual_consistency=check_visual_consistency,
        )
        pair_reports.append(res)

    passed_pairs = sum(1 for r in pair_reports if r["passed"])
    failed_pairs = len(pair_reports) - passed_pairs
    overall_passed = len(dataset_errors) == 0 and failed_pairs == 0 and len(pair_reports) > 0

    return {
        "passed": overall_passed,
        "images_dir": str(images_dir),
        "metadata_dir": str(metadata_dir),
        "total_pairs": len(pair_reports),
        "passed_pairs": passed_pairs,
        "failed_pairs": failed_pairs,
        "dataset_errors": dataset_errors,
        "pairs": pair_reports,
        "verification_scope": {
            "pair_structural_checks": [
                "Exactly 2 scenes per pair_id (one 'inside', one 'outside')",
                "Distinct image_ids and matching PNG/JSON filenames",
                "Identical canvas dimensions, safety zones, racks, pallets, forklifts, and non-target workers",
                "Exactly one moved worker identified as target worker",
            ],
            "geometry_and_variant_checks": [
                "Full-footprint worker-zone classification ('fully_inside' vs 'outside', rejecting 'partially_inside')",
                "Finite coordinates, bounds, unique IDs, and collision rules",
            ],
            "visual_diff_checks": [
                "PNG readability, exact dimensions, floor-diff pixel presence",
                "Pixel-identical check outside target worker render boxes + pixel change at both target worker boxes (when Pillow is installed)",
            ],
        },
    }


def format_validation_report(report: dict[str, Any]) -> str:
    """Format a dataset validation report into a readable terminal summary."""
    status = "PASS" if report["passed"] else "FAIL"
    lines = [
        "============================================",
        f"VISIONGUARD AI - VALIDATION REPORT [{status}]",
        "============================================",
        f"Images dir:    {report['images_dir']}",
        f"Metadata dir:  {report['metadata_dir']}",
        f"Scenes total:  {report['total_scenes']} | Passed: {report['passed_scenes']} | Failed: {report['failed_scenes']}",
    ]

    for err in report.get("dataset_errors", []):
        lines.append(f"  [DATASET ERROR] {err}")

    for scene in report.get("scenes", []):
        tag = "PASS" if scene["passed"] else "FAIL"
        summary = scene.get("geometric_summary", {})
        counts = summary.get("counts_by_type", {})
        pair_tag = (
            f" | pair={summary['pair_id']}({summary['variant']})"
            if summary.get("is_paired")
            else ""
        )
        lines.append(
            f"  - {scene['stem']:18s} [{tag}] | objects={summary.get('total_objects', 0)} "
            f"(F:{counts.get('forklift', 0)}, W:{counts.get('worker', 0)}, "
            f"P:{counts.get('pallet', 0)}, R:{counts.get('rack', 0)}) "
            f"| zones={summary.get('safety_zone_count', 0)}{pair_tag}"
        )
        for err in scene.get("errors", []):
            lines.append(f"      ERROR: {err}")
        for warn in scene.get("warnings", []):
            lines.append(f"      WARN:  {warn}")

    scope = report.get("verification_scope", {})
    lines.append("--------------------------------------------")
    lines.append("Verification scope:")
    lines.append("  Geometric:         " + "; ".join(scope.get("geometric_checks", [])))
    lines.append("  Image-level:       " + "; ".join(scope.get("image_level_checks", [])))
    lines.append("  Visual inspection: " + "; ".join(scope.get("requires_visual_inspection", [])))
    lines.append("============================================")
    return "\n".join(lines)


def format_paired_validation_report(report: dict[str, Any]) -> str:
    """Format a paired-scene validation report into a readable terminal summary."""
    status = "PASS" if report["passed"] else "FAIL"
    lines = [
        "============================================",
        f"VISIONGUARD AI - PAIRED VALIDATION [{status}]",
        "============================================",
        f"Images dir:    {report['images_dir']}",
        f"Metadata dir:  {report['metadata_dir']}",
        f"Pairs total:   {report['total_pairs']} | Passed: {report['passed_pairs']} | Failed: {report['failed_pairs']}",
    ]

    for err in report.get("dataset_errors", []):
        lines.append(f"  [DATASET ERROR] {err}")

    for pair in report.get("pairs", []):
        tag = "PASS" if pair["passed"] else "FAIL"
        lines.append(
            f"  - {pair['pair_id'] or '<invalid>':12s} [{tag}] | "
            f"images={pair.get('image_ids', [])} | "
            f"target={pair.get('target_worker_id')} | "
            f"zones={pair.get('matched_zone_ids', [])} | "
            f"visual_diff={'checked' if pair.get('visual_diff_checked') else 'not_checked'}"
        )
        for err in pair.get("errors", []):
            lines.append(f"      ERROR: {err}")
        for warn in pair.get("warnings", []):
            lines.append(f"      WARN:  {warn}")

    scope = report.get("verification_scope", {})
    lines.append("--------------------------------------------")
    lines.append("Verification scope:")
    lines.append("  Pair structure:    " + "; ".join(scope.get("pair_structural_checks", [])))
    lines.append("  Geometry/variants: " + "; ".join(scope.get("geometry_and_variant_checks", [])))
    lines.append("  Visual diff:       " + "; ".join(scope.get("visual_diff_checks", [])))
    lines.append("============================================")
    return "\n".join(lines)

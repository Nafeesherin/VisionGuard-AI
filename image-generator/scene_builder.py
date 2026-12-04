import argparse
import copy
import hashlib
import json
import random
import re
from pathlib import Path

from engine.image_renderer import (
    ASSETS_DIR,
    REQUIRED_ASSETS,
    check_required_assets,
    get_missing_assets,
    render_warehouse,
)
from engine.scene_validator import (
    format_paired_validation_report,
    format_validation_report,
    rectangle_area,
    rectangle_intersection_area,
    validate_dataset,
    validate_metadata_dict,
    validate_paired_dataset,
    validate_scene_pair,
)

# ==========================================
# VISIONGUARD AI
# PROFESSIONAL WAREHOUSE GENERATOR V2.3
# ==========================================

WIDTH = 1000
HEIGHT = 700
NUMBER_OF_IMAGES = 10

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "generated_images_v2"
METADATA_DIR = BASE_DIR / "scene_metadata_v2"

# ==========================================
# CENTER-BASED GEOMETRIC FOOTPRINTS
# Matched to the visible proportions of each SVG-derived PNG asset.
# ==========================================

# forklift_top.png (512x512): visible forklift body+forks span 444x284 (86.7% x 55.5%)
FORKLIFT_WIDTH = 150
FORKLIFT_HEIGHT = 96
FORKLIFT_RENDER_WIDTH = 173  # 173 * (444/512) = 150, 173 * (284/512) = 96

# worker_top.png (256x256): visible arms+vest+hat span 117x140 (45.7% x 54.7%)
WORKER_WIDTH = 40
WORKER_HEIGHT = 48
WORKER_RENDER_WIDTH = 88  # 88 * (117/256) = 40.2, 88 * (140/256) = 48.1

# pallet_top.png (256x256): visible wooden pallet spans 220x216 (85.9% x 84.4%)
PALLET_WIDTH = 50
PALLET_HEIGHT = 50
PALLET_RENDER_WIDTH = 58  # 58 * (220/256) = 49.8, 58 * (216/256) = 48.9

# rack_top.png (512x192): exact 8:3 integer aspect ratio
RACK_HORIZ_WIDTH = 144
RACK_HORIZ_HEIGHT = 54
RACK_VERT_WIDTH = 48
RACK_VERT_HEIGHT = 128

# Forklift safety zone half-extents around forklift center (280x240 zone around 150x96 forklift)
SAFETY_ZONE_HALF_WIDTH = 140
SAFETY_ZONE_HALF_HEIGHT = 120
SAFETY_ZONE_OPACITY = 0.85

# Controlled partial occlusion bounds (worker edge overlapping pallet edge)
MAX_WORKER_PALLET_PARTIAL_OVERLAP = 0.30


# ==========================================
# 1. WAREHOUSE LAYOUT GENERATOR
# ==========================================

def generate_layout(rng=None):
    """
    Choose a warehouse layout and return `(layout_type, rack_specs)`.
    Each rack entry is a center-based dict: `{"x", "y", "width", "height"}`.
    """
    chooser = rng if rng is not None else random
    layout_type = chooser.choice([
        "left_storage",
        "top_storage",
        "loading_bay",
        "dual_aisle",
        "cross_aisle",
    ])

    if layout_type == "left_storage":
        racks = [
            {"x": 100, "y": 135, "width": RACK_VERT_WIDTH, "height": RACK_VERT_HEIGHT},
            {"x": 100, "y": 325, "width": RACK_VERT_WIDTH, "height": RACK_VERT_HEIGHT},
            {"x": 100, "y": 515, "width": RACK_VERT_WIDTH, "height": RACK_VERT_HEIGHT},
        ]
    elif layout_type == "top_storage":
        racks = [
            {"x": 280, "y": 95, "width": RACK_HORIZ_WIDTH, "height": RACK_HORIZ_HEIGHT},
            {"x": 490, "y": 95, "width": RACK_HORIZ_WIDTH, "height": RACK_HORIZ_HEIGHT},
            {"x": 700, "y": 95, "width": RACK_HORIZ_WIDTH, "height": RACK_HORIZ_HEIGHT},
        ]
    elif layout_type == "loading_bay":
        racks = [
            {"x": 100, "y": 140, "width": RACK_VERT_WIDTH, "height": RACK_VERT_HEIGHT},
            {"x": 100, "y": 340, "width": RACK_VERT_WIDTH, "height": RACK_VERT_HEIGHT},
            {"x": 720, "y": 560, "width": RACK_HORIZ_WIDTH, "height": RACK_HORIZ_HEIGHT},
        ]
    elif layout_type == "dual_aisle":
        racks = [
            {"x": 95, "y": 170, "width": RACK_VERT_WIDTH, "height": RACK_VERT_HEIGHT},
            {"x": 95, "y": 420, "width": RACK_VERT_WIDTH, "height": RACK_VERT_HEIGHT},
            {"x": 905, "y": 170, "width": RACK_VERT_WIDTH, "height": RACK_VERT_HEIGHT},
            {"x": 905, "y": 420, "width": RACK_VERT_WIDTH, "height": RACK_VERT_HEIGHT},
        ]
    else:  # cross_aisle
        racks = [
            {"x": 290, "y": 95, "width": RACK_HORIZ_WIDTH, "height": RACK_HORIZ_HEIGHT},
            {"x": 690, "y": 95, "width": RACK_HORIZ_WIDTH, "height": RACK_HORIZ_HEIGHT},
            {"x": 290, "y": 560, "width": RACK_HORIZ_WIDTH, "height": RACK_HORIZ_HEIGHT},
        ]

    return layout_type, racks


# ==========================================
# 2. CENTER-BASED OBJECT COLLISION GEOMETRY
# ==========================================

def box_from_center(x, y, width, height):
    """Return `(x1, y1, x2, y2)` centered symmetrically at `(x, y)`."""
    half_w = width / 2.0
    half_h = height / 2.0
    return (x - half_w, y - half_h, x + half_w, y + half_h)


def rectangles_overlap(a, b):
    """Return True if two `(x1, y1, x2, y2)` boxes overlap with positive area."""
    return a[0] < b[2] and a[2] > b[0] and a[1] < b[3] and a[3] > b[1]


def expand_box(box, margin):
    """Return `box` expanded outward by `margin` pixels on every side."""
    return (
        box[0] - margin,
        box[1] - margin,
        box[2] + margin,
        box[3] + margin,
    )


def forklift_box(x, y, width=FORKLIFT_WIDTH, height=FORKLIFT_HEIGHT):
    """Center-based bounding box for a forklift."""
    return box_from_center(x, y, width, height)


def worker_box(x, y, width=WORKER_WIDTH, height=WORKER_HEIGHT):
    """Center-based bounding box for a worker."""
    return box_from_center(x, y, width, height)


def pallet_box(x, y, width=PALLET_WIDTH, height=PALLET_HEIGHT):
    """Center-based bounding box for a pallet."""
    return box_from_center(x, y, width, height)


def rack_box(rack):
    """Center-based bounding box for a rack dict (or legacy 4-tuple)."""
    if isinstance(rack, dict):
        return box_from_center(rack["x"], rack["y"], rack["width"], rack["height"])
    return tuple(rack)


# ==========================================
# 3. SCENE VALIDATION HELPERS
# ==========================================

def box_within_canvas(box, margin=20):
    """Check whether an `(x1, y1, x2, y2)` footprint fits inside the canvas."""
    return (
        box[0] >= margin
        and box[1] >= margin
        and box[2] <= WIDTH - margin
        and box[3] <= HEIGHT - margin
    )


def point_is_free(x, y, racks, margin=35):
    """Check whether a point `(x, y)` is inside the floor and clear of racks."""
    if not (margin <= x <= WIDTH - margin and margin <= y <= HEIGHT - margin):
        return False

    for r in racks:
        rx1, ry1, rx2, ry2 = rack_box(r)
        if rx1 - margin < x < rx2 + margin and ry1 - margin < y < ry2 + margin:
            return False
    return True


def box_is_free_of_racks(box, racks, margin=12):
    """Check that `box` stays inside the canvas and does not collide with racks."""
    if not box_within_canvas(box, margin=20):
        return False
    for r in racks:
        if rectangles_overlap(box, expand_box(rack_box(r), margin)):
            return False
    return True


def point_in_zone(x, y, zone):
    """Return True if point `(x, y)` lies inside `(x1, y1, x2, y2)`."""
    return zone[0] <= x <= zone[2] and zone[1] <= y <= zone[3]


def worker_fully_inside_zone(x, y, zone, margin=4):
    """Check whether the complete worker footprint fits inside `zone`."""
    box = worker_box(x, y)
    return (
        box[0] >= zone[0] + margin
        and box[1] >= zone[1] + margin
        and box[2] <= zone[2] - margin
        and box[3] <= zone[3] - margin
    )


def worker_partially_in_zone(x, y, zone):
    """Check whether the complete worker footprint straddles a boundary of `zone`."""
    box = worker_box(x, y)
    return rectangles_overlap(box, zone) and not worker_fully_inside_zone(x, y, zone, margin=0)


def worker_clear_of_zone(x, y, zone, margin=8):
    """Check whether the complete worker footprint stays outside `zone` with a gap."""
    box = worker_box(x, y)
    return not rectangles_overlap(box, expand_box(zone, margin))


def get_next_image_index(
    output_dir=OUTPUT_DIR,
    metadata_dir=METADATA_DIR,
    prefix="warehouse_",
) -> int:
    """
    Scan existing PNG and JSON files to allocate the next unused sequential
    integer index so new runs never overwrite existing generated data.
    """
    pattern = re.compile(rf"^{re.escape(prefix)}(\d+)$")
    max_idx = 0

    for folder, ext in ((Path(output_dir), "*.png"), (Path(metadata_dir), "*.json")):
        if not folder.is_dir():
            continue
        for file_path in folder.glob(ext):
            match = pattern.match(file_path.stem)
            if match:
                max_idx = max(max_idx, int(match.group(1)))

    return max_idx + 1


def get_next_pair_index(metadata_dir=METADATA_DIR, prefix="pair_") -> int:
    """
    Scan existing JSON metadata files for `pair_id` values and return the next
    unused sequential pair index.
    """
    pattern = re.compile(rf"^{re.escape(prefix)}(\d+)$")
    max_idx = 0
    meta_root = Path(metadata_dir)

    if meta_root.is_dir():
        for json_path in meta_root.glob("*.json"):
            try:
                data = json.loads(json_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if isinstance(data, dict):
                raw_pid = data.get("pair_id")
                if isinstance(raw_pid, str):
                    match = pattern.match(raw_pid)
                    if match:
                        max_idx = max(max_idx, int(match.group(1)))

    return max_idx + 1


# ==========================================
# 4. RANDOM SCENE GENERATION (WITH VARIATION)
# ==========================================

def _make_safety_zone_for_forklift(fx, fy):
    return (
        fx - SAFETY_ZONE_HALF_WIDTH,
        fy - SAFETY_ZONE_HALF_HEIGHT,
        fx + SAFETY_ZONE_HALF_WIDTH,
        fy + SAFETY_ZONE_HALF_HEIGHT,
    )


def generate_scene(seed=None, rng=None):
    """
    Generate a reproducible warehouse scene using center-based geometry.

    Supports:
    - 5 warehouse layouts
    - 1 to 2 forklifts (each with its own safety zone)
    - 1 to 3 workers (fully inside, partially inside, and outside safety zones)
    - 2 to 6 pallets
    - Controlled close-proximity and partial worker-pallet edge occlusion
    """
    local_rng = rng if rng is not None else (random.Random(seed) if seed is not None else random)

    layout_type, racks = generate_layout(rng=local_rng)

    # 1. Place 1 or 2 forklifts with valid in-bounds safety zones
    target_forklifts = local_rng.choice([1, 1, 2])
    forklifts = []
    safety_zones = []

    for _ in range(target_forklifts):
        for _attempt in range(150):
            fx = local_rng.randint(200, 800)
            fy = local_rng.randint(160, 540)
            f_box = forklift_box(fx, fy)
            z_box = _make_safety_zone_for_forklift(fx, fy)

            if not box_within_canvas(z_box, margin=15):
                continue
            if not box_is_free_of_racks(f_box, racks, margin=18):
                continue

            if any(
                rectangles_overlap(expand_box(f_box, 40), forklift_box(old["x"], old["y"]))
                for old in forklifts
            ):
                continue
            if any(
                rectangles_overlap(z_box, (old_z["x1"], old_z["y1"], old_z["x2"], old_z["y2"]))
                for old_z in safety_zones
            ):
                continue

            forklifts.append({
                "x": fx,
                "y": fy,
                "width": FORKLIFT_WIDTH,
                "height": FORKLIFT_HEIGHT,
                "angle": local_rng.choice([0, 180]),
            })
            safety_zones.append({
                "x1": z_box[0],
                "y1": z_box[1],
                "x2": z_box[2],
                "y2": z_box[3],
            })
            break

    if not forklifts:
        return None

    # 2. Place 1 to 3 workers covering safe, boundary, and unsafe scenarios
    target_workers = local_rng.choice([1, 2, 2, 3])
    scenario_pool = ["inside", "boundary", "outside"]
    workers = []

    for w_idx in range(target_workers):
        desired_status = scenario_pool[w_idx % 3] if w_idx > 0 else local_rng.choice(scenario_pool)
        target_zone_idx = w_idx % len(safety_zones)
        target_zone = (
            safety_zones[target_zone_idx]["x1"],
            safety_zones[target_zone_idx]["y1"],
            safety_zones[target_zone_idx]["x2"],
            safety_zones[target_zone_idx]["y2"],
        )

        placed_worker = None
        for _attempt in range(300):
            if desired_status == "inside":
                wx = local_rng.randint(
                    int(target_zone[0] + WORKER_WIDTH // 2 + 6),
                    int(target_zone[2] - WORKER_WIDTH // 2 - 6),
                )
                wy = local_rng.randint(
                    int(target_zone[1] + WORKER_HEIGHT // 2 + 6),
                    int(target_zone[3] - WORKER_HEIGHT // 2 - 6),
                )
            elif desired_status == "boundary":
                edge = local_rng.choice(["left", "right", "top", "bottom"])
                if edge == "left":
                    wx = local_rng.randint(int(target_zone[0] - 12), int(target_zone[0] + 12))
                    wy = local_rng.randint(int(target_zone[1]), int(target_zone[3]))
                elif edge == "right":
                    wx = local_rng.randint(int(target_zone[2] - 12), int(target_zone[2] + 12))
                    wy = local_rng.randint(int(target_zone[1]), int(target_zone[3]))
                elif edge == "top":
                    wx = local_rng.randint(int(target_zone[0]), int(target_zone[2]))
                    wy = local_rng.randint(int(target_zone[1] - 14), int(target_zone[1] + 14))
                else:
                    wx = local_rng.randint(int(target_zone[0]), int(target_zone[2]))
                    wy = local_rng.randint(int(target_zone[3] - 14), int(target_zone[3] + 14))
            else:
                wx = local_rng.randint(80, WIDTH - 80)
                wy = local_rng.randint(80, HEIGHT - 80)

            w_box = worker_box(wx, wy)
            if not box_is_free_of_racks(w_box, racks, margin=10):
                continue

            if any(rectangles_overlap(w_box, forklift_box(f["x"], f["y"])) for f in forklifts):
                continue
            if any(rectangles_overlap(expand_box(w_box, 10), worker_box(w["x"], w["y"])) for w in workers):
                continue

            if desired_status == "inside" and not worker_fully_inside_zone(wx, wy, target_zone):
                continue
            if desired_status == "boundary" and not worker_partially_in_zone(wx, wy, target_zone):
                continue
            if desired_status == "outside":
                if any(
                    not worker_clear_of_zone(
                        wx, wy, (z["x1"], z["y1"], z["x2"], z["y2"]), margin=8
                    )
                    for z in safety_zones
                ):
                    continue

            placed_worker = {
                "x": wx,
                "y": wy,
                "width": WORKER_WIDTH,
                "height": WORKER_HEIGHT,
                "status": desired_status,
                "angle": local_rng.choice([0, 180]),
            }
            break

        if placed_worker is not None:
            workers.append(placed_worker)

    if not workers:
        return None

    # 3. Place 2 to 6 pallets (including optional controlled close-proximity / partial-occlusion pallet)
    requested_pallets = local_rng.randint(2, 6)
    pallets = []
    allow_partial_occlusion = local_rng.random() < 0.45

    for p_idx in range(requested_pallets):
        for _attempt in range(150):
            if p_idx == 0 and allow_partial_occlusion:
                anchor_w = local_rng.choice(workers)
                offset_x = local_rng.choice([-1, 1]) * local_rng.randint(30, 38)
                offset_y = local_rng.randint(-14, 14)
                px = anchor_w["x"] + offset_x
                py = anchor_w["y"] + offset_y
            else:
                px = local_rng.randint(80, WIDTH - 80)
                py = local_rng.randint(80, HEIGHT - 80)

            p_box = pallet_box(px, py)
            if not box_is_free_of_racks(p_box, racks, margin=10):
                continue

            if any(rectangles_overlap(expand_box(p_box, 12), forklift_box(f["x"], f["y"])) for f in forklifts):
                continue
            if any(rectangles_overlap(expand_box(p_box, 8), pallet_box(old["x"], old["y"])) for old in pallets):
                continue

            valid_vs_workers = True
            for w in workers:
                wb = worker_box(w["x"], w["y"])
                if not rectangles_overlap(p_box, wb):
                    continue
                if not (p_idx == 0 and allow_partial_occlusion):
                    valid_vs_workers = False
                    break
                inter = rectangle_intersection_area(p_box, wb)
                min_a = min(rectangle_area(p_box), rectangle_area(wb))
                ratio = inter / min_a if min_a > 0 else 1.0
                if ratio > MAX_WORKER_PALLET_PARTIAL_OVERLAP:
                    valid_vs_workers = False
                    break

            if not valid_vs_workers:
                continue

            pallets.append({
                "x": px,
                "y": py,
                "width": PALLET_WIDTH,
                "height": PALLET_HEIGHT,
            })
            break

    if not pallets:
        return None

    return {
        "layout_type": layout_type,
        "image_width": WIDTH,
        "image_height": HEIGHT,
        "racks": racks,
        "forklifts": forklifts,
        "workers": workers,
        "pallets": pallets,
        "safety_zones": safety_zones,
    }


# ==========================================
# 4B. PAIRED SCENE GENERATION (INSIDE / OUTSIDE)
# ==========================================

def _worker_candidate_is_clear(wx, wy, racks, forklifts, pallets, other_workers):
    """
    Verify that placing the target worker at `(wx, wy)` keeps its full footprint
    within the canvas and completely clear of racks, forklifts, pallets, and
    non-target workers.
    """
    w_box = worker_box(wx, wy)
    if not box_is_free_of_racks(w_box, racks, margin=12):
        return False
    if any(rectangles_overlap(expand_box(w_box, 10), forklift_box(f["x"], f["y"])) for f in forklifts):
        return False
    if any(rectangles_overlap(expand_box(w_box, 8), pallet_box(p["x"], p["y"])) for p in pallets):
        return False
    if any(rectangles_overlap(expand_box(w_box, 12), worker_box(w["x"], w["y"])) for w in other_workers):
        return False
    return True


def _find_inside_worker_position(
    zone_tuple,
    all_safety_zones,
    racks,
    forklifts,
    pallets,
    other_workers,
    rng,
    max_attempts=250,
):
    """Find a valid `(wx, wy)` where the complete worker footprint fits inside `zone_tuple`."""
    min_x = int(zone_tuple[0] + WORKER_WIDTH // 2 + 6)
    max_x = int(zone_tuple[2] - WORKER_WIDTH // 2 - 6)
    min_y = int(zone_tuple[1] + WORKER_HEIGHT // 2 + 6)
    max_y = int(zone_tuple[3] - WORKER_HEIGHT // 2 - 6)
    if min_x > max_x or min_y > max_y:
        return None

    other_zones = [
        (z["x1"], z["y1"], z["x2"], z["y2"])
        for z in all_safety_zones
        if (z["x1"], z["y1"], z["x2"], z["y2"]) != zone_tuple
    ]

    for _ in range(max_attempts):
        wx = rng.randint(min_x, max_x)
        wy = rng.randint(min_y, max_y)
        if not worker_fully_inside_zone(wx, wy, zone_tuple, margin=4):
            continue
        if any(worker_partially_in_zone(wx, wy, oz) for oz in other_zones):
            continue
        if _worker_candidate_is_clear(wx, wy, racks, forklifts, pallets, other_workers):
            return (wx, wy)
    return None


def _find_outside_worker_position(
    safety_zones,
    racks,
    forklifts,
    pallets,
    other_workers,
    rng,
    max_attempts=250,
):
    """Find a valid `(wx, wy)` completely outside ALL safety zones in the scene."""
    zone_tuples = [(z["x1"], z["y1"], z["x2"], z["y2"]) for z in safety_zones]
    for _ in range(max_attempts):
        wx = rng.randint(80, WIDTH - 80)
        wy = rng.randint(80, HEIGHT - 80)
        if any(not worker_clear_of_zone(wx, wy, zt, margin=12) for zt in zone_tuples):
            continue
        if _worker_candidate_is_clear(wx, wy, racks, forklifts, pallets, other_workers):
            return (wx, wy)
    return None


def generate_paired_scene(
    seed=None,
    rng=None,
    max_base_attempts=80,
    max_placement_attempts=250,
):
    """
    Generate a paired `(inside_scene, outside_scene)` warehouse configuration.

    Both scenes share identical layout, floor, racks, forklifts, pallets,
    safety zones, and non-target workers. Only the designated target worker's
    `(x, y)` coordinates change between `inside` and `outside` variants.
    """
    local_rng = rng if rng is not None else (random.Random(seed) if seed is not None else random.Random())

    for _ in range(max_base_attempts):
        base_scene = generate_scene(rng=local_rng)
        if base_scene is None or not base_scene["workers"] or not base_scene["safety_zones"]:
            continue

        racks = base_scene["racks"]
        forklifts = base_scene["forklifts"]
        pallets = base_scene["pallets"]
        workers = base_scene["workers"]
        safety_zones = base_scene["safety_zones"]

        # Prefer selecting a target worker that does not already overlap a pallet
        # so any existing controlled worker-pallet edge occlusion on non-target
        # workers stays untouched across both variants.
        candidate_worker_indices = [
            idx
            for idx, w in enumerate(workers)
            if not any(
                rectangles_overlap(worker_box(w["x"], w["y"]), pallet_box(p["x"], p["y"]))
                for p in pallets
            )
        ]
        if not candidate_worker_indices:
            candidate_worker_indices = list(range(len(workers)))

        local_rng.shuffle(candidate_worker_indices)
        zone_indices = list(range(len(safety_zones)))
        local_rng.shuffle(zone_indices)

        for target_w_idx in candidate_worker_indices:
            other_workers = [w for i, w in enumerate(workers) if i != target_w_idx]

            for target_z_idx in zone_indices:
                zt = (
                    safety_zones[target_z_idx]["x1"],
                    safety_zones[target_z_idx]["y1"],
                    safety_zones[target_z_idx]["x2"],
                    safety_zones[target_z_idx]["y2"],
                )
                inside_pos = _find_inside_worker_position(
                    zt,
                    safety_zones,
                    racks,
                    forklifts,
                    pallets,
                    other_workers,
                    local_rng,
                    max_attempts=max_placement_attempts,
                )
                if inside_pos is None:
                    continue

                outside_pos = _find_outside_worker_position(
                    safety_zones,
                    racks,
                    forklifts,
                    pallets,
                    other_workers,
                    local_rng,
                    max_attempts=max_placement_attempts,
                )
                if outside_pos is None or outside_pos == inside_pos:
                    continue

                scene_inside = copy.deepcopy(base_scene)
                scene_outside = copy.deepcopy(base_scene)

                # Keep target worker orientation identical across both variants
                scene_inside["workers"][target_w_idx]["x"] = inside_pos[0]
                scene_inside["workers"][target_w_idx]["y"] = inside_pos[1]
                scene_inside["workers"][target_w_idx]["status"] = "inside"

                scene_outside["workers"][target_w_idx]["x"] = outside_pos[0]
                scene_outside["workers"][target_w_idx]["y"] = outside_pos[1]
                scene_outside["workers"][target_w_idx]["status"] = "outside"

                return {
                    "target_worker_index": target_w_idx,
                    "target_worker_id": f"worker_{target_w_idx + 1:03d}",
                    "target_zone_index": target_z_idx,
                    "target_zone_id": f"zone_{target_z_idx + 1:03d}",
                    "inside_scene": scene_inside,
                    "outside_scene": scene_outside,
                }

    raise RuntimeError(
        f"Failed to generate a valid paired warehouse scene after {max_base_attempts} base scene attempts."
    )


# ==========================================
# 5. METADATA CONTRACT BUILDER (SECTION 4)
# ==========================================

def build_metadata(scene, image_id, image_path, pair_id=None, variant=None):
    """
    Build the exact agreed JSON metadata dictionary from a generated scene:
    - Independent scenes: image_id, image_path, image_width, image_height, objects, safety_zones
    - Paired scenes: adds ONLY top-level `pair_id` and `variant` (`'inside'` or `'outside'`)
    """
    if (pair_id is None) != (variant is None):
        raise ValueError("Both `pair_id` and `variant` must be supplied together for paired metadata.")
    if variant is not None and variant not in ("inside", "outside"):
        raise ValueError(f"Invalid paired variant {variant!r}; expected 'inside' or 'outside'.")

    objects = []

    for idx, f in enumerate(scene["forklifts"], start=1):
        objects.append({
            "object_id": f"forklift_{idx:03d}",
            "type": "forklift",
            "x": f["x"],
            "y": f["y"],
            "width": f["width"],
            "height": f["height"],
        })

    for idx, w in enumerate(scene["workers"], start=1):
        objects.append({
            "object_id": f"worker_{idx:03d}",
            "type": "worker",
            "x": w["x"],
            "y": w["y"],
            "width": w["width"],
            "height": w["height"],
        })

    for idx, p in enumerate(scene["pallets"], start=1):
        objects.append({
            "object_id": f"pallet_{idx:03d}",
            "type": "pallet",
            "x": p["x"],
            "y": p["y"],
            "width": p["width"],
            "height": p["height"],
        })

    for idx, r in enumerate(scene["racks"], start=1):
        objects.append({
            "object_id": f"rack_{idx:03d}",
            "type": "rack",
            "x": r["x"],
            "y": r["y"],
            "width": r["width"],
            "height": r["height"],
        })

    safety_zones = [
        {
            "zone_id": f"zone_{idx:03d}",
            "type": "forklift_safety_zone",
            "x1": z["x1"],
            "y1": z["y1"],
            "x2": z["x2"],
            "y2": z["y2"],
        }
        for idx, z in enumerate(scene["safety_zones"], start=1)
    ]

    metadata = {
        "image_id": image_id,
        "image_path": str(image_path),
        "image_width": scene["image_width"],
        "image_height": scene["image_height"],
    }
    if pair_id is not None and variant is not None:
        metadata["pair_id"] = pair_id
        metadata["variant"] = variant

    metadata["objects"] = objects
    metadata["safety_zones"] = safety_zones
    return metadata


# ==========================================
# 6. RENDERER ADAPTER & ASSET RENDERING
# ==========================================

def scene_to_render_config(scene):
    """
    Convert a generated scene (or metadata-like dict) into the exact layer dict
    expected by `engine.image_renderer.render_warehouse()`.

    Important: Does not mutate `scene`.
    """
    safety_zones = [
        {
            "bbox": (z["x1"], z["y1"], z["x2"], z["y2"]),
            "angle": 0,
            "opacity": SAFETY_ZONE_OPACITY,
        }
        for z in scene["safety_zones"]
    ]

    racks = []
    for r in scene["racks"]:
        rw = r["width"]
        rh = r["height"]
        if rh > rw:
            racks.append({
                "x": r["x"],
                "y": r["y"],
                "width": rh,
                "angle": 90,
            })
        else:
            racks.append({
                "x": r["x"],
                "y": r["y"],
                "width": rw,
                "angle": 0,
            })

    pallets = [
        {
            "x": p["x"],
            "y": p["y"],
            "width": PALLET_RENDER_WIDTH,
            "angle": 0,
        }
        for p in scene["pallets"]
    ]

    forklifts = [
        {
            "x": f["x"],
            "y": f["y"],
            "width": FORKLIFT_RENDER_WIDTH,
            "angle": f.get("angle", 0),
        }
        for f in scene["forklifts"]
    ]

    workers = [
        {
            "x": w["x"],
            "y": w["y"],
            "width": WORKER_RENDER_WIDTH,
            "angle": w.get("angle", 0),
        }
        for w in scene["workers"]
    ]

    return {
        "canvas_size": (scene.get("image_width", WIDTH), scene.get("image_height", HEIGHT)),
        "background": "warehouse_floor",
        "safety_zones": safety_zones,
        "racks": racks,
        "pallets": pallets,
        "forklifts": forklifts,
        "workers": workers,
    }


def render_scene(scene, assets_dir=ASSETS_DIR):
    """
    Render a warehouse scene using the asset-based top-down renderer in strict
    layer order: floor -> safety zones -> racks -> pallets -> forklifts -> workers.
    """
    missing = get_missing_assets(assets_dir=assets_dir)
    if missing:
        missing_list = ", ".join(str(p) for p in missing)
        raise FileNotFoundError(
            f"Cannot render scene because required PNG assets are missing: {missing_list}. "
            "Run `python test_renderer.py` first to generate the PNG assets."
        )

    render_config = scene_to_render_config(scene)
    return render_warehouse(render_config, assets_dir=assets_dir)


# ==========================================
# 7. INTEGRATION TEST & DATASET VALIDATION
# ==========================================

def run_integration_test(
    seed=42,
    output_image_path=None,
    output_json_path=None,
    assets_dir=ASSETS_DIR,
):
    """
    Generate, render, save, and validate a single deterministic scene.
    Saves to `generated_images_v2/integration_test.png` and
    `scene_metadata_v2/integration_test.json` by default.
    """
    asset_report = check_required_assets(assets_dir=assets_dir)
    missing_keys = [k for k, info in asset_report.items() if not info["exists"]]
    if missing_keys:
        raise FileNotFoundError(
            f"Missing required assets: {missing_keys}. "
            "Run `python test_renderer.py` first to generate PNG assets from SVGs."
        )

    rng = random.Random(seed)
    scene = None
    for _ in range(100):
        scene = generate_scene(rng=rng)
        if scene is not None:
            break

    if scene is None:
        raise RuntimeError("Failed to generate a valid deterministic test scene.")

    image_path = (
        Path(output_image_path)
        if output_image_path is not None
        else (OUTPUT_DIR / "integration_test.png")
    )
    json_path = (
        Path(output_json_path)
        if output_json_path is not None
        else (METADATA_DIR / "integration_test.json")
    )
    image_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.parent.mkdir(parents=True, exist_ok=True)

    rel_image_path = f"{image_path.parent.name}/{image_path.name}"
    metadata = build_metadata(scene, image_id="integration_test", image_path=rel_image_path)

    expected_obj_count = (
        len(scene["forklifts"])
        + len(scene["workers"])
        + len(scene["pallets"])
        + len(scene["racks"])
    )

    image = render_scene(scene, assets_dir=assets_dir)
    image.save(image_path)
    json_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    validation = validate_scene_pair(
        image_path=image_path,
        json_path=json_path,
        assets_dir=assets_dir,
        expected_object_count=expected_obj_count,
        require_independent=True,
    )

    status = "PASS" if validation["passed"] else "FAIL"
    print("============================================")
    print(f"VISIONGUARD AI - INTEGRATION TEST [{status}]")
    print("============================================")
    print(f"Seed:             {seed}")
    print(f"Layout type:      {scene['layout_type']}")
    print(f"Assets verified:  {len(REQUIRED_ASSETS)} / {len(REQUIRED_ASSETS)}")
    print(f"Image saved:      {image_path} ({image.size[0]}x{image.size[1]})")
    print(f"Metadata saved:   {json_path}")
    print(f"Objects recorded: {len(metadata['objects'])} (expected {expected_obj_count})")
    print(f"Safety zones:     {len(metadata['safety_zones'])}")
    print(f"Pixel checked:    {validation['pixel_checked_objects']} objects verified against floor")
    print(
        "Worker-zone rels: "
        + json.dumps(validation["geometric_summary"].get("worker_zone_relations", []))
    )

    if validation["errors"]:
        for err in validation["errors"]:
            print(f"  ERROR: {err}")
        raise AssertionError(f"Integration test failed validation: {validation['errors']}")

    print("Result:           PASS")
    return image_path, json_path, metadata, validation


def run_dataset_validation(
    images_dir=OUTPUT_DIR,
    metadata_dir=METADATA_DIR,
    assets_dir=ASSETS_DIR,
):
    """Validate all generated image and metadata pairs and print a full report."""
    report = validate_dataset(
        images_dir=Path(images_dir),
        metadata_dir=Path(metadata_dir),
        assets_dir=Path(assets_dir),
    )
    print(format_validation_report(report))
    return report


def run_paired_dataset_validation(
    images_dir=OUTPUT_DIR,
    metadata_dir=METADATA_DIR,
    assets_dir=ASSETS_DIR,
):
    """Validate all paired inside/outside scenes and print a detailed paired report."""
    report = validate_paired_dataset(
        images_dir=Path(images_dir),
        metadata_dir=Path(metadata_dir),
        assets_dir=Path(assets_dir),
    )
    print(format_paired_validation_report(report))
    return report


# ==========================================
# 8. GENERATE UNIQUE INDEPENDENT & PAIRED DATASETS
# ==========================================

def generate_dataset(
    count=NUMBER_OF_IMAGES,
    seed=100,
    output_dir=OUTPUT_DIR,
    metadata_dir=METADATA_DIR,
    assets_dir=ASSETS_DIR,
):
    """
    Generate `count` unique, reproducible independent warehouse scenes into
    `output_dir` and `metadata_dir`, using non-overwriting sequential IDs.
    """
    if count < 0:
        raise ValueError(f"count must be >= 0, got {count}")

    output_dir = Path(output_dir)
    metadata_dir = Path(metadata_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(seed)
    local_used_scenes = set()
    local_used_images = set()

    next_index = get_next_image_index(output_dir=output_dir, metadata_dir=metadata_dir)
    generated = 0
    attempts = 0
    max_attempts = max(1000, count * 50)

    while generated < count and attempts < max_attempts:
        attempts += 1
        scene = generate_scene(rng=rng)
        if scene is None:
            continue

        candidate_id = f"warehouse_{next_index:03d}"
        image_path = output_dir / f"{candidate_id}.png"
        json_path = metadata_dir / f"{candidate_id}.json"
        if image_path.exists() or json_path.exists():
            next_index += 1
            continue

        rel_path = f"{output_dir.name}/{candidate_id}.png"
        metadata = build_metadata(scene, image_id=candidate_id, image_path=rel_path)
        geom_check = validate_metadata_dict(metadata, require_independent=True)
        if not geom_check["passed"]:
            continue

        scene_key = json.dumps(scene, sort_keys=True)
        if scene_key in local_used_scenes:
            continue

        image = render_scene(scene, assets_dir=assets_dir)
        image_hash = hashlib.sha256(image.tobytes()).hexdigest()
        if image_hash in local_used_images:
            continue

        local_used_scenes.add(scene_key)
        local_used_images.add(image_hash)

        image.save(image_path)
        json_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

        generated += 1
        next_index += 1

        print(
            f"Generated {candidate_id} | "
            f"Layout: {scene['layout_type']:12s} | "
            f"Forklifts: {len(scene['forklifts'])} | "
            f"Workers: {len(scene['workers'])} | "
            f"Pallets: {len(scene['pallets'])}"
        )

    print("\n============================================")
    print("VISIONGUARD AI V2 - GENERATION REPORT")
    print("============================================")
    print(f"Images generated:    {generated}")
    print(f"Generation attempts: {attempts}")
    print(f"Output directory:    {output_dir}")
    print(f"Metadata directory:  {metadata_dir}")

    if generated < count:
        print("Warning: Could not generate the requested number of unique scenes.")

    report = run_dataset_validation(
        images_dir=output_dir,
        metadata_dir=metadata_dir,
        assets_dir=assets_dir,
    )
    return generated, report


def generate_paired_dataset(
    pair_count=5,
    seed=100,
    output_dir=OUTPUT_DIR,
    metadata_dir=METADATA_DIR,
    assets_dir=ASSETS_DIR,
    max_attempts_per_pair=60,
):
    """
    Generate `pair_count` inside/outside paired warehouse scenes without
    overwriting existing files, render both images independently, save both
    metadata JSON files, and run paired validation.
    """
    if pair_count < 0:
        raise ValueError(f"pair_count must be >= 0, got {pair_count}")

    missing = get_missing_assets(assets_dir=assets_dir)
    if missing:
        missing_list = ", ".join(str(p) for p in missing)
        raise FileNotFoundError(
            f"Cannot generate paired scenes because required PNG assets are missing: {missing_list}. "
            "Run `python test_renderer.py` first to generate the PNG assets."
        )

    output_dir = Path(output_dir)
    metadata_dir = Path(metadata_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(seed)
    next_img_idx = get_next_image_index(output_dir=output_dir, metadata_dir=metadata_dir)
    next_pair_idx = get_next_pair_index(metadata_dir=metadata_dir)

    generated_pairs = []
    failed_attempts = 0
    max_total_attempts = max(10, pair_count * max_attempts_per_pair)
    attempts = 0
    local_used_pairs = set()

    while len(generated_pairs) < pair_count and attempts < max_total_attempts:
        attempts += 1
        try:
            paired = generate_paired_scene(rng=rng)
        except RuntimeError:
            failed_attempts += 1
            continue

        pair_signature = json.dumps(
            {
                "inside": paired["inside_scene"],
                "outside": paired["outside_scene"],
            },
            sort_keys=True,
        )
        if pair_signature in local_used_pairs:
            failed_attempts += 1
            continue

        while (
            (output_dir / f"warehouse_{next_img_idx:03d}.png").exists()
            or (metadata_dir / f"warehouse_{next_img_idx:03d}.json").exists()
            or (output_dir / f"warehouse_{next_img_idx + 1:03d}.png").exists()
            or (metadata_dir / f"warehouse_{next_img_idx + 1:03d}.json").exists()
        ):
            next_img_idx += 1

        pair_id = f"pair_{next_pair_idx:03d}"
        inside_id = f"warehouse_{next_img_idx:03d}"
        outside_id = f"warehouse_{next_img_idx + 1:03d}"

        inside_img_path = output_dir / f"{inside_id}.png"
        outside_img_path = output_dir / f"{outside_id}.png"
        inside_json_path = metadata_dir / f"{inside_id}.json"
        outside_json_path = metadata_dir / f"{outside_id}.json"

        meta_inside = build_metadata(
            paired["inside_scene"],
            image_id=inside_id,
            image_path=f"{output_dir.name}/{inside_id}.png",
            pair_id=pair_id,
            variant="inside",
        )
        meta_outside = build_metadata(
            paired["outside_scene"],
            image_id=outside_id,
            image_path=f"{output_dir.name}/{outside_id}.png",
            pair_id=pair_id,
            variant="outside",
        )

        check_in = validate_metadata_dict(meta_inside, require_paired=True)
        check_out = validate_metadata_dict(meta_outside, require_paired=True)
        if not check_in["passed"] or not check_out["passed"]:
            failed_attempts += 1
            continue

        img_inside = render_scene(paired["inside_scene"], assets_dir=assets_dir)
        img_outside = render_scene(paired["outside_scene"], assets_dir=assets_dir)

        img_inside.save(inside_img_path)
        img_outside.save(outside_img_path)
        inside_json_path.write_text(json.dumps(meta_inside, indent=2), encoding="utf-8")
        outside_json_path.write_text(json.dumps(meta_outside, indent=2), encoding="utf-8")

        local_used_pairs.add(pair_signature)
        generated_pairs.append({
            "pair_id": pair_id,
            "target_worker_id": paired["target_worker_id"],
            "target_zone_id": paired["target_zone_id"],
            "inside_image_id": inside_id,
            "outside_image_id": outside_id,
            "inside_image_path": str(inside_img_path),
            "outside_image_path": str(outside_img_path),
            "inside_json_path": str(inside_json_path),
            "outside_json_path": str(outside_json_path),
        })

        print(
            f"Generated {pair_id} | Target: {paired['target_worker_id']} | "
            f"Inside: {inside_id}.png | Outside: {outside_id}.png"
        )

        next_img_idx += 2
        next_pair_idx += 1

    print("\n============================================")
    print("VISIONGUARD AI V2 - PAIRED GENERATION REPORT")
    print("============================================")
    print(f"Pairs requested:     {pair_count}")
    print(f"Pairs generated:     {len(generated_pairs)}")
    print(f"Failed attempts:     {failed_attempts}")
    print(f"Output directory:    {output_dir}")
    print(f"Metadata directory:  {metadata_dir}")

    if len(generated_pairs) < pair_count:
        print("Warning: Could not generate the requested number of unique paired scenes.")

    validation_report = run_paired_dataset_validation(
        images_dir=output_dir,
        metadata_dir=metadata_dir,
        assets_dir=assets_dir,
    )

    return {
        "pairs_requested": pair_count,
        "pairs_generated": len(generated_pairs),
        "failed_attempts": failed_attempts,
        "generated_pairs": generated_pairs,
        "validation_report": validation_report,
    }


def main():
    return generate_dataset()


# ==========================================
# 9. CLI EXECUTION
# ==========================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="VisionGuard AI synthetic warehouse dataset generator (v2)."
    )
    parser.add_argument(
        "--integration-test",
        action="store_true",
        help="Run the single-scene deterministic integration test into generated_images_v2/ and scene_metadata_v2/.",
    )
    parser.add_argument(
        "--validate-dataset",
        action="store_true",
        help="Validate all image and JSON pairs in generated_images_v2/ and scene_metadata_v2/.",
    )
    parser.add_argument(
        "--generate-pairs",
        type=int,
        default=None,
        metavar="N",
        help="Generate N inside/outside paired scenes into generated_images_v2/ and scene_metadata_v2/.",
    )
    parser.add_argument(
        "--validate-pairs",
        action="store_true",
        help="Validate all paired inside/outside scenes in generated_images_v2/ and scene_metadata_v2/.",
    )
    parser.add_argument(
        "--count",
        type=int,
        default=NUMBER_OF_IMAGES,
        help=f"Number of independent scenes to generate (default: {NUMBER_OF_IMAGES}).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible generation (default: 42).",
    )
    args = parser.parse_args()

    if args.integration_test:
        run_integration_test(seed=args.seed)
    elif args.validate_dataset:
        report = run_dataset_validation()
        if not report["passed"]:
            raise SystemExit(1)
    elif args.validate_pairs:
        report = run_paired_dataset_validation()
        if not report["passed"]:
            raise SystemExit(1)
    elif args.generate_pairs is not None:
        result = generate_paired_dataset(pair_count=args.generate_pairs, seed=args.seed)
        if (
            result["pairs_generated"] < args.generate_pairs
            or not result["validation_report"]["passed"]
        ):
            raise SystemExit(1)
    else:
        _, report = generate_dataset(count=args.count, seed=args.seed)
        if not report["passed"]:
            raise SystemExit(1)

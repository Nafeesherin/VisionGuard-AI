"""
VisionGuard AI — Top-Down Warehouse Image Renderer (Phase 2 & Phase 3).

Provides:
- Asset directory paths, specifications, and missing-asset checks.
- `load_asset()`: loads a PNG asset with RGBA alpha transparency.
- `compute_aspect_preserving_size()` and `resize_asset()`: resizes without distortion.
- `rotate_asset()`: rotates transparent RGBA sprites cleanly without clipping.
- `place_asset()`: composites an RGBA sprite onto a canvas using alpha compositing.
- `draw_safety_zone()`: composites a translucent yellow/orange safety-zone overlay.
- `render_warehouse()`: renders a full scene in strict top-down layer order.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from PIL import Image as PILImage

try:
    from PIL import Image
except ImportError:  # pragma: no cover - handled gracefully when Pillow is not installed
    Image = None  # type: ignore[assignment]


BASE_DIR = Path(__file__).resolve().parent.parent
ASSETS_DIR = BASE_DIR / "assets"

# Logical asset names mapped to their expected paths inside `assets/`.
REQUIRED_ASSETS: dict[str, Path] = {
    "warehouse_floor": Path("backgrounds/warehouse_floor.png"),
    "forklift": Path("forklifts/forklift_top.png"),
    "worker": Path("workers/worker_top.png"),
    "pallet": Path("pallets/pallet_top.png"),
    "rack": Path("racks/rack_top.png"),
    "safety_zone": Path("safety_zones/safety_zone.png"),
}


@dataclass(frozen=True)
class AssetSpec:
    """Describes the expected file and visual requirements for an asset."""

    key: str
    relative_path: Path
    requires_transparency: bool
    recommended_size: str
    description: str


ASSET_SPECIFICATIONS: dict[str, AssetSpec] = {
    "warehouse_floor": AssetSpec(
        key="warehouse_floor",
        relative_path=REQUIRED_ASSETS["warehouse_floor"],
        requires_transparency=False,
        recommended_size="1280x720 or 1024x1024 px",
        description="Top-down concrete warehouse floor with clean industrial texture and optional lane markings.",
    ),
    "forklift": AssetSpec(
        key="forklift",
        relative_path=REQUIRED_ASSETS["forklift"],
        requires_transparency=True,
        recommended_size="256x256 or 512x512 px (tightly cropped, transparent background)",
        description="Top-down industrial forklift facing right (0 deg) or up with clear forks and cabin.",
    ),
    "worker": AssetSpec(
        key="worker",
        relative_path=REQUIRED_ASSETS["worker"],
        requires_transparency=True,
        recommended_size="128x128 or 256x256 px (transparent background)",
        description="Top-down warehouse worker wearing high-visibility vest and hard hat.",
    ),
    "pallet": AssetSpec(
        key="pallet",
        relative_path=REQUIRED_ASSETS["pallet"],
        requires_transparency=True,
        recommended_size="192x192 or 256x256 px (transparent background)",
        description="Top-down wooden or plastic warehouse pallet with stacked cargo/boxes.",
    ),
    "rack": AssetSpec(
        key="rack",
        relative_path=REQUIRED_ASSETS["rack"],
        requires_transparency=True,
        recommended_size="512x192 px (transparent background)",
        description="Top-down storage rack bay showing shelving beams and stored goods.",
    ),
    "safety_zone": AssetSpec(
        key="safety_zone",
        relative_path=REQUIRED_ASSETS["safety_zone"],
        requires_transparency=True,
        recommended_size="512x512 px (translucent PNG)",
        description="Top-down translucent yellow/orange hazard safety-zone overlay with dashed or striped border.",
    ),
}


def _require_pillow() -> Any:
    """Return the PIL.Image module or raise a helpful installation error."""
    if Image is None:
        raise ImportError(
            "Pillow is required for image operations. Install it with: pip install Pillow"
        )
    return Image


def resolve_asset_path(
    asset_name_or_path: str | Path,
    assets_dir: Path = ASSETS_DIR,
) -> Path:
    """
    Resolve an asset key (e.g., 'forklift') or path into a full filesystem Path.

    Args:
        asset_name_or_path: Either a key in REQUIRED_ASSETS (like 'worker'),
            a relative path inside assets_dir (like 'workers/worker_top.png'),
            or an absolute Path.
        assets_dir: Root directory containing the asset subfolders.

    Returns:
        Resolved Path to the asset file.
    """
    if isinstance(asset_name_or_path, str) and asset_name_or_path in REQUIRED_ASSETS:
        return assets_dir / REQUIRED_ASSETS[asset_name_or_path]

    candidate = Path(asset_name_or_path)
    if candidate.is_absolute():
        return candidate

    return assets_dir / candidate


def check_required_assets(assets_dir: Path = ASSETS_DIR) -> dict[str, dict[str, Any]]:
    """
    Inspect the assets directory and report which required assets exist vs. are missing.

    This function checks the real filesystem and never assumes files exist.
    """
    report: dict[str, dict[str, Any]] = {}
    for key, spec in ASSET_SPECIFICATIONS.items():
        full_path = assets_dir / spec.relative_path
        report[key] = {
            "path": full_path,
            "relative_path": spec.relative_path.as_posix(),
            "exists": full_path.is_file(),
            "requires_transparency": spec.requires_transparency,
            "recommended_size": spec.recommended_size,
            "description": spec.description,
        }
    return report


def get_missing_assets(assets_dir: Path = ASSETS_DIR) -> list[Path]:
    """Return a list of full Paths for all required assets that are currently missing."""
    report = check_required_assets(assets_dir=assets_dir)
    return [info["path"] for info in report.values() if not info["exists"]]


def load_asset(
    asset_name_or_path: str | Path,
    assets_dir: Path = ASSETS_DIR,
    convert_mode: str = "RGBA",
) -> "PILImage.Image":
    """
    Load an image asset from disk and convert it to RGBA (or the requested mode).

    Args:
        asset_name_or_path: Logical asset name (e.g. 'forklift') or file path.
        assets_dir: Base asset directory when resolving logical names or relative paths.
        convert_mode: Pillow image mode; defaults to 'RGBA' so alpha compositing works.

    Raises:
        FileNotFoundError: If the asset file does not exist on disk.
        ImportError: If Pillow is not installed.
    """
    pil_image = _require_pillow()
    asset_path = resolve_asset_path(asset_name_or_path, assets_dir=assets_dir)

    if not asset_path.is_file():
        raise FileNotFoundError(
            f"Missing asset file: '{asset_path}'. "
            "Please supply or create this PNG asset before rendering."
        )

    with pil_image.open(asset_path) as img:
        img.load()
        return img.convert(convert_mode) if convert_mode else img.copy()


def compute_aspect_preserving_size(
    original_size: tuple[int, int],
    target_width: int | None = None,
    target_height: int | None = None,
    max_width: int | None = None,
    max_height: int | None = None,
) -> tuple[int, int]:
    """
    Calculate new (width, height) dimensions while preserving the original aspect ratio.

    Modes:
    - Provide only `target_width`: scales height proportionally.
    - Provide only `target_height`: scales width proportionally.
    - Provide both `target_width` and `target_height` (or `max_width` / `max_height`):
      fits the image inside that bounding box without stretching.
    """
    orig_w, orig_h = original_size
    if orig_w <= 0 or orig_h <= 0:
        raise ValueError(f"Original dimensions must be positive, got {original_size}.")

    box_w = max_width if max_width is not None else target_width
    box_h = max_height if max_height is not None else target_height

    if box_w is not None and box_w <= 0:
        raise ValueError(f"Target width must be positive, got {box_w}.")
    if box_h is not None and box_h <= 0:
        raise ValueError(f"Target height must be positive, got {box_h}.")

    if box_w is None and box_h is None:
        return (orig_w, orig_h)

    if box_w is not None and box_h is not None:
        scale = min(box_w / orig_w, box_h / orig_h)
    elif box_w is not None:
        scale = box_w / orig_w
    else:
        assert box_h is not None
        scale = box_h / orig_h

    new_w = max(1, round(orig_w * scale))
    new_h = max(1, round(orig_h * scale))
    return (new_w, new_h)


def resize_asset(
    image: "PILImage.Image",
    target_width: int | None = None,
    target_height: int | None = None,
    max_width: int | None = None,
    max_height: int | None = None,
) -> "PILImage.Image":
    """
    Resize a Pillow image while preserving its aspect ratio.

    Uses LANCZOS resampling for crisp, high-quality vector-style edges.
    """
    pil_image = _require_pillow()
    new_size = compute_aspect_preserving_size(
        original_size=image.size,
        target_width=target_width,
        target_height=target_height,
        max_width=max_width,
        max_height=max_height,
    )
    if new_size == image.size:
        return image.copy()

    return image.resize(new_size, resample=pil_image.Resampling.LANCZOS)


def rotate_asset(
    image: "PILImage.Image",
    angle_degrees: float,
    expand: bool = True,
) -> "PILImage.Image":
    """
    Rotate an RGBA asset counter-clockwise by `angle_degrees`.

    Args:
        image: Source Pillow image (converted to RGBA if needed).
        angle_degrees: Counter-clockwise rotation angle in degrees.
        expand: When True (default), expands the output canvas so rotated corners
            are never clipped. Uses transparent fill (0, 0, 0, 0).
    """
    pil_image = _require_pillow()
    rgba_image = image.convert("RGBA") if image.mode != "RGBA" else image

    if angle_degrees % 360 == 0:
        return rgba_image.copy()

    return rgba_image.rotate(
        angle_degrees,
        resample=pil_image.Resampling.BICUBIC,
        expand=expand,
        fillcolor=(0, 0, 0, 0),
    )


# Strict top-down rendering order enforced by `render_warehouse()`.
RENDER_LAYER_ORDER: tuple[str, ...] = (
    "warehouse_floor",
    "safety_zones",
    "racks",
    "pallets",
    "forklifts",
    "workers",
)


def apply_opacity(image: "PILImage.Image", opacity: float) -> "PILImage.Image":
    """
    Scale the alpha channel of an RGBA image by `opacity` in [0.0, 1.0].
    """
    if not 0.0 <= opacity <= 1.0:
        raise ValueError(f"Opacity must be between 0.0 and 1.0, got {opacity}.")

    rgba = image.convert("RGBA") if image.mode != "RGBA" else image.copy()
    if opacity == 1.0:
        return rgba

    r, g, b, alpha = rgba.split()
    scaled_alpha = alpha.point(lambda a: round(a * opacity))
    rgba.putalpha(scaled_alpha)
    return rgba


def _composite_clipped(
    canvas: "PILImage.Image",
    sprite: "PILImage.Image",
    top_left_x: int,
    top_left_y: int,
) -> tuple[int, int, int, int]:
    """
    Alpha-composite `sprite` onto `canvas` at `(top_left_x, top_left_y)`,
    safely clipping if the sprite extends past the canvas boundaries.
    """
    canvas_w, canvas_h = canvas.size
    sprite_w, sprite_h = sprite.size

    src_x1 = max(0, -top_left_x)
    src_y1 = max(0, -top_left_y)
    src_x2 = min(sprite_w, canvas_w - top_left_x)
    src_y2 = min(sprite_h, canvas_h - top_left_y)

    dest_x1 = max(0, top_left_x)
    dest_y1 = max(0, top_left_y)

    if src_x2 > src_x1 and src_y2 > src_y1:
        cropped = (
            sprite
            if (src_x1 == 0 and src_y1 == 0 and src_x2 == sprite_w and src_y2 == sprite_h)
            else sprite.crop((src_x1, src_y1, src_x2, src_y2))
        )
        canvas.alpha_composite(cropped, dest=(dest_x1, dest_y1))

    return (top_left_x, top_left_y, top_left_x + sprite_w, top_left_y + sprite_h)


def place_asset(
    canvas: "PILImage.Image",
    asset: "PILImage.Image | str | Path",
    x: float,
    y: float,
    *,
    target_width: int | None = None,
    target_height: int | None = None,
    max_width: int | None = None,
    max_height: int | None = None,
    angle_degrees: float = 0.0,
    opacity: float = 1.0,
    anchor: str = "center",
    assets_dir: Path = ASSETS_DIR,
) -> tuple[int, int, int, int]:
    """
    Resize (preserving aspect ratio), rotate, and alpha-composite an asset onto `canvas`.

    Args:
        canvas: Target RGBA Pillow image (modified in-place via alpha_composite).
        asset: Preloaded Pillow Image, logical asset key (e.g. 'forklift'), or Path.
        x: X coordinate on the canvas (center by default, or top-left if anchor='topleft').
        y: Y coordinate on the canvas (center by default, or top-left if anchor='topleft').
        target_width: Optional target width (preserves aspect ratio).
        target_height: Optional target height (preserves aspect ratio).
        max_width: Optional bounding-box max width (preserves aspect ratio).
        max_height: Optional bounding-box max height (preserves aspect ratio).
        angle_degrees: Counter-clockwise rotation angle in degrees.
        opacity: Alpha multiplier in [0.0, 1.0].
        anchor: 'center' (default) or 'topleft'.
        assets_dir: Base asset directory used when `asset` is a key/path.

    Returns:
        Placed bounding box `(x1, y1, x2, y2)` on the canvas.
    """
    _require_pillow()
    if canvas.mode != "RGBA":
        raise ValueError(f"Canvas must be in RGBA mode for alpha compositing, got '{canvas.mode}'.")
    if anchor not in ("center", "topleft"):
        raise ValueError(f"Unsupported anchor '{anchor}'. Use 'center' or 'topleft'.")

    sprite = (
        load_asset(asset, assets_dir=assets_dir, convert_mode="RGBA")
        if isinstance(asset, (str, Path))
        else (asset.convert("RGBA") if asset.mode != "RGBA" else asset)
    )

    if any(v is not None for v in (target_width, target_height, max_width, max_height)):
        sprite = resize_asset(
            sprite,
            target_width=target_width,
            target_height=target_height,
            max_width=max_width,
            max_height=max_height,
        )

    if angle_degrees % 360 != 0:
        sprite = rotate_asset(sprite, angle_degrees=angle_degrees, expand=True)

    if opacity < 1.0:
        sprite = apply_opacity(sprite, opacity)

    sprite_w, sprite_h = sprite.size
    if anchor == "center":
        paste_x = round(x - sprite_w / 2)
        paste_y = round(y - sprite_h / 2)
    else:
        paste_x = round(x)
        paste_y = round(y)

    return _composite_clipped(canvas, sprite, paste_x, paste_y)


def draw_safety_zone(
    canvas: "PILImage.Image",
    *,
    bbox: tuple[float, float, float, float] | list[float] | None = None,
    center: tuple[float, float] | None = None,
    width: int | None = None,
    height: int | None = None,
    angle_degrees: float = 0.0,
    opacity: float = 0.85,
    zone_asset: "PILImage.Image | str | Path" = "safety_zone",
    assets_dir: Path = ASSETS_DIR,
) -> tuple[int, int, int, int]:
    """
    Draw a translucent yellow/orange safety-zone overlay onto `canvas`.

    The overlay uses `assets/safety_zones/safety_zone.png` (which already contains
    translucent fill and hazard stripes) so underlying floor textures and markings
    remain clearly visible.

    You can specify placement either with `bbox=(x1, y1, x2, y2)` or with
    `center=(cx, cy)` plus `width`/`height`.
    """
    _require_pillow()
    if bbox is not None:
        x1, y1, x2, y2 = bbox
        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2
        zone_w = max(1, round(x2 - x1))
        zone_h = max(1, round(y2 - y1))
    elif center is not None:
        cx, cy = center
        zone_w = width
        zone_h = height
    else:
        raise ValueError("Provide either `bbox` or `center` to draw_safety_zone().")

    sprite = (
        load_asset(zone_asset, assets_dir=assets_dir, convert_mode="RGBA")
        if isinstance(zone_asset, (str, Path))
        else (zone_asset.convert("RGBA") if zone_asset.mode != "RGBA" else zone_asset)
    )

    if zone_w is not None and zone_h is not None and zone_w != zone_h:
        pil_image = _require_pillow()
        sprite = sprite.resize((zone_w, zone_h), resample=pil_image.Resampling.LANCZOS)
    elif zone_w is not None or zone_h is not None:
        sprite = resize_asset(
            sprite,
            max_width=zone_w,
            max_height=zone_h,
        )

    if angle_degrees % 360 != 0:
        sprite = rotate_asset(sprite, angle_degrees=angle_degrees, expand=True)

    if opacity < 1.0:
        sprite = apply_opacity(sprite, opacity)

    paste_x = round(cx - sprite.width / 2)
    paste_y = round(cy - sprite.height / 2)
    return _composite_clipped(canvas, sprite, paste_x, paste_y)


def _extract_center(item: dict[str, Any]) -> tuple[float, float]:
    """Read (cx, cy) from either `center`, `(x, y)`, or `bbox` fields."""
    if "center" in item:
        cx, cy = item["center"]
        return (float(cx), float(cy))
    if "x" in item and "y" in item:
        return (float(item["x"]), float(item["y"]))
    if "bbox" in item:
        x1, y1, x2, y2 = item["bbox"]
        return ((float(x1) + float(x2)) / 2.0, (float(y1) + float(y2)) / 2.0)
    raise KeyError(
        f"Scene object must specify 'center', ('x', 'y'), or 'bbox'. Got keys: {list(item.keys())}"
    )


def fit_background_to_canvas(
    background: "PILImage.Image",
    canvas_size: tuple[int, int],
) -> "PILImage.Image":
    """
    Fit a background image to `canvas_size` without stretching or distortion.

    Scales the background proportionally so it completely covers `canvas_size`
    (aspect-preserving cover scale), then center-crops any excess edges.
    """
    pil_image = _require_pillow()
    target_w, target_h = int(canvas_size[0]), int(canvas_size[1])
    if target_w <= 0 or target_h <= 0:
        raise ValueError(f"Canvas size must be positive, got {canvas_size}.")

    rgba_bg = background.convert("RGBA") if background.mode != "RGBA" else background
    orig_w, orig_h = rgba_bg.size
    if (orig_w, orig_h) == (target_w, target_h):
        return rgba_bg.copy()

    scale = max(target_w / orig_w, target_h / orig_h)
    scaled_w = max(target_w, round(orig_w * scale))
    scaled_h = max(target_h, round(orig_h * scale))

    resized = rgba_bg.resize((scaled_w, scaled_h), resample=pil_image.Resampling.LANCZOS)
    left = (scaled_w - target_w) // 2
    top = (scaled_h - target_h) // 2
    return resized.crop((left, top, left + target_w, top + target_h))


def render_warehouse(
    scene: dict[str, Any],
    assets_dir: Path = ASSETS_DIR,
    output_path: str | Path | None = None,
) -> "PILImage.Image":
    """
    Render a complete top-down warehouse scene using Pillow alpha compositing.

    Strictly follows the required rendering order:
    1. Warehouse floor (aspect-preserved cover + center crop if canvas_size differs)
    2. Safety zones
    3. Storage racks
    4. Pallets
    5. Forklifts
    6. Workers
    """
    _require_pillow()

    # 1. Warehouse floor (base canvas)
    floor_key = scene.get("background", "warehouse_floor")
    floor_img = load_asset(floor_key, assets_dir=assets_dir, convert_mode="RGBA")

    canvas_size = scene.get("canvas_size")
    if canvas_size is not None:
        canvas = fit_background_to_canvas(
            floor_img,
            (int(canvas_size[0]), int(canvas_size[1])),
        )
    else:
        canvas = floor_img.copy()

    # Cache loaded foreground assets so repeated objects don't re-read disk.
    loaded_cache: dict[str, "PILImage.Image"] = {}

    def _get_cached(key_or_path: str | Path) -> "PILImage.Image":
        cache_key = str(key_or_path)
        if cache_key not in loaded_cache:
            loaded_cache[cache_key] = load_asset(
                key_or_path, assets_dir=assets_dir, convert_mode="RGBA"
            )
        return loaded_cache[cache_key]

    # 2. Safety-zone overlays
    for zone in scene.get("safety_zones", []):
        zone_asset = _get_cached(zone.get("asset", "safety_zone"))
        draw_safety_zone(
            canvas,
            bbox=zone.get("bbox"),
            center=zone.get("center"),
            width=zone.get("width"),
            height=zone.get("height"),
            angle_degrees=float(zone.get("angle", 0.0)),
            opacity=float(zone.get("opacity", 0.85)),
            zone_asset=zone_asset,
            assets_dir=assets_dir,
        )

    # 3. Storage racks -> 4. Pallets -> 5. Forklifts -> 6. Workers
    layer_defaults = (
        ("racks", "rack"),
        ("pallets", "pallet"),
        ("forklifts", "forklift"),
        ("workers", "worker"),
    )
    for scene_key, default_asset in layer_defaults:
        for obj in scene.get(scene_key, []):
            cx, cy = _extract_center(obj)
            sprite = _get_cached(obj.get("asset", default_asset))
            place_asset(
                canvas,
                sprite,
                cx,
                cy,
                target_width=obj.get("width"),
                target_height=obj.get("height"),
                max_width=obj.get("max_width"),
                max_height=obj.get("max_height"),
                angle_degrees=float(obj.get("angle", 0.0)),
                opacity=float(obj.get("opacity", 1.0)),
                anchor=str(obj.get("anchor", "center")),
                assets_dir=assets_dir,
            )

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        canvas.save(out, format="PNG")

    return canvas


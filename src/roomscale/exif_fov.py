"""EXIF camera field-of-view extraction and image loading (JPEG, PNG, WebP, HEIC)."""

from __future__ import annotations

import io
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO

from PIL import ExifTags, Image, ImageOps, UnidentifiedImageError

try:
    import pillow_heif

    pillow_heif.register_heif_opener()
    HEIF_ENABLED = True
except ImportError:  # pragma: no cover - optional only if package missing
    HEIF_ENABLED = False


# CIPA DC-008 full-frame 35mm reference sensor diagonal (36mm x 24mm)
_REF_35MM_DIAG_MM = math.hypot(36.0, 24.0)
DEFAULT_HFOV_DEG = 69.0
DEFAULT_VFOV_DEG = 54.0

_TAG_BY_NAME = {name: tag_id for tag_id, name in ExifTags.TAGS.items()}
_EXIF_IFD_TAG = _TAG_BY_NAME.get("ExifOffset", 0x8769)

_UNIT_TO_MM = {
    2: 25.4,     # inches (EXIF default)
    3: 10.0,     # centimeters
    4: 1.0,      # millimeters
    5: 0.001,    # micrometers
}


class ImageLoadError(ValueError):
    """Raised when an input image cannot be opened or decoded."""


@dataclass(frozen=True)
class PhotoInfo:
    """Normalized RGB image metadata and horizontal/vertical field of view."""

    width: int
    height: int
    hfov_deg: float
    vfov_deg: float
    fov_source: str
    focal_length_mm: float | None = None
    focal_length_35mm: float | None = None
    orientation: int = 1


def _to_float(value: Any) -> float | None:
    """Convert EXIF scalar or (num, den) rational to a finite positive float."""
    if value is None:
        return None
    try:
        if isinstance(value, (tuple, list)) and len(value) == 2:
            num, den = float(value[0]), float(value[1])
            if den == 0.0:
                return None
            out = num / den
        else:
            out = float(value)
    except (TypeError, ValueError, ZeroDivisionError):
        return None
    if not math.isfinite(out) or out <= 0.0:
        return None
    return out


def _fov_deg(sensor_span_mm: float, focal_mm: float) -> float:
    return 2.0 * math.degrees(math.atan(sensor_span_mm / (2.0 * focal_mm)))


def _matched_fov_pair(width: int, height: int, major_hfov_deg: float = DEFAULT_HFOV_DEG) -> tuple[float, float]:
    """Compute aspect-consistent (hfov, vfov) with square pixels when EXIF is stripped."""
    if width <= 0 or height <= 0:
        return DEFAULT_HFOV_DEG, DEFAULT_VFOV_DEG
    # Default 69 deg along the longer edge keeps standard 4:3 landscape near 69 x 54 deg.
    if width >= height:
        hfov = major_hfov_deg
        tan_half_v = math.tan(math.radians(hfov) / 2.0) * (height / width)
        vfov = 2.0 * math.degrees(math.atan(tan_half_v))
    else:
        vfov = major_hfov_deg
        tan_half_h = math.tan(math.radians(vfov) / 2.0) * (width / height)
        hfov = 2.0 * math.degrees(math.atan(tan_half_h))
    return round(hfov, 2), round(vfov, 2)


def _read_exif_tags(img: Image.Image) -> dict[str, Any]:
    """Read both IFD0 and Exif sub-IFD (0x8769) into a tag-name dictionary."""
    tags: dict[str, Any] = {}
    try:
        exif = img.getexif()
    except Exception:
        return tags
    if not exif:
        return tags

    for tag_id, value in exif.items():
        name = ExifTags.TAGS.get(tag_id)
        if name:
            tags[name] = value

    try:
        sub_ifd = exif.get_ifd(_EXIF_IFD_TAG)
    except Exception:
        sub_ifd = None
    if isinstance(sub_ifd, dict):
        for tag_id, value in sub_ifd.items():
            name = ExifTags.TAGS.get(tag_id)
            if name and name not in tags:
                tags[name] = value
    return tags


def extract_fov_from_image(
    img: Image.Image,
    default_hfov_deg: float = DEFAULT_HFOV_DEG,
) -> PhotoInfo:
    """Derive post-orientation (hfov, vfov) in degrees from an open PIL Image."""
    raw_w, raw_h = img.size
    tags = _read_exif_tags(img)
    try:
        orientation = int(tags.get("Orientation", 1) or 1)
    except (TypeError, ValueError):
        orientation = 1

    rotated_90 = orientation in (5, 6, 7, 8)
    disp_w, disp_h = (raw_h, raw_w) if rotated_90 else (raw_w, raw_h)

    focal_mm = _to_float(tags.get("FocalLength"))
    focal_35 = _to_float(tags.get("FocalLengthIn35mmFilm"))
    fp_x = _to_float(tags.get("FocalPlaneXResolution"))
    fp_y = _to_float(tags.get("FocalPlaneYResolution"))
    unit_code_raw = tags.get("FocalPlaneResolutionUnit")
    try:
        unit_code = int(unit_code_raw) if unit_code_raw is not None else 2
    except (TypeError, ValueError):
        unit_code = 2
    unit_mm = _UNIT_TO_MM.get(unit_code)

    # 1. Exact physical sensor calculation when FocalLength + FocalPlaneResolution exist.
    if focal_mm is not None and fp_x is not None and fp_y is not None and unit_mm is not None:
        raw_sensor_w_mm = (raw_w / fp_x) * unit_mm
        raw_sensor_h_mm = (raw_h / fp_y) * unit_mm
        # Sanity-check against implausible corrupted EXIF values (e.g. 1mm or 500mm sensor).
        if 1.0 <= raw_sensor_w_mm <= 100.0 and 1.0 <= raw_sensor_h_mm <= 100.0:
            disp_sw = raw_sensor_h_mm if rotated_90 else raw_sensor_w_mm
            disp_sh = raw_sensor_w_mm if rotated_90 else raw_sensor_h_mm
            hfov = _fov_deg(disp_sw, focal_mm)
            vfov = _fov_deg(disp_sh, focal_mm)
            if 5.0 <= hfov <= 165.0 and 5.0 <= vfov <= 165.0:
                return PhotoInfo(
                    width=disp_w,
                    height=disp_h,
                    hfov_deg=round(hfov, 2),
                    vfov_deg=round(vfov, 2),
                    fov_source="exif_focal_plane",
                    focal_length_mm=round(focal_mm, 3),
                    focal_length_35mm=round(focal_35, 2) if focal_35 else None,
                    orientation=orientation,
                )

    # 2. Standard 35mm-equivalent focal length scaled by displayed image aspect diagonal.
    if focal_35 is not None and disp_w > 0 and disp_h > 0:
        diag_px = math.hypot(disp_w, disp_h)
        sensor_w_eq = _REF_35MM_DIAG_MM * (disp_w / diag_px)
        sensor_h_eq = _REF_35MM_DIAG_MM * (disp_h / diag_px)
        hfov = _fov_deg(sensor_w_eq, focal_35)
        vfov = _fov_deg(sensor_h_eq, focal_35)
        if 5.0 <= hfov <= 165.0 and 5.0 <= vfov <= 165.0:
            return PhotoInfo(
                width=disp_w,
                height=disp_h,
                hfov_deg=round(hfov, 2),
                vfov_deg=round(vfov, 2),
                fov_source="exif_35mm_equiv",
                focal_length_mm=round(focal_mm, 3) if focal_mm else None,
                focal_length_35mm=round(focal_35, 2),
                orientation=orientation,
            )

    # 3. Partial EXIF (FocalLength only without sensor dimensions) or stripped EXIF fallback.
    hfov, vfov = _matched_fov_pair(disp_w, disp_h, major_hfov_deg=default_hfov_deg)
    source = "default_partial_exif" if focal_mm is not None else "default_stripped_exif"
    return PhotoInfo(
        width=disp_w,
        height=disp_h,
        hfov_deg=hfov,
        vfov_deg=vfov,
        fov_source=source,
        focal_length_mm=round(focal_mm, 3) if focal_mm else None,
        focal_length_35mm=round(focal_35, 2) if focal_35 else None,
        orientation=orientation,
    )


def _open_oriented_rgb(target: Any, err_prefix: str) -> tuple[Image.Image, PhotoInfo]:
    try:
        with Image.open(target) as opened:
            opened.load()
            info = extract_fov_from_image(opened)
            oriented = ImageOps.exif_transpose(opened).convert("RGB")
        return oriented, info
    except (UnidentifiedImageError, OSError, AttributeError) as exc:
        raise ImageLoadError(f"{err_prefix}: {exc}") from exc


def load_photo(
    source: str | Path | bytes | BinaryIO | Image.Image,
    hfov_override: float | None = None,
    vfov_override: float | None = None,
) -> tuple[Image.Image, PhotoInfo]:
    """Open an image (including HEIC), apply EXIF orientation, and return RGB PIL + FOV info."""
    if isinstance(source, Image.Image):
        info = extract_fov_from_image(source)
        oriented = ImageOps.exif_transpose(source).convert("RGB")
    elif isinstance(source, (bytes, bytearray)):
        if not source:
            raise ImageLoadError("Image payload is empty.")
        oriented, info = _open_oriented_rgb(io.BytesIO(source), "Could not decode image bytes")
    elif isinstance(source, (str, Path)):
        path = Path(source)
        if not path.exists():
            raise ImageLoadError(f"Image file not found: {path}")
        if not path.is_file():
            raise ImageLoadError(f"Path is not a file: {path}")
        oriented, info = _open_oriented_rgb(path, f"Could not open image {path.name}")
    else:
        oriented, info = _open_oriented_rgb(source, "Could not decode image stream")

    w, h = oriented.size

    hfov = info.hfov_deg
    vfov = info.vfov_deg
    fov_source = info.fov_source
    if hfov_override is not None and vfov_override is not None:
        if not (5.0 <= hfov_override <= 165.0 and 5.0 <= vfov_override <= 165.0):
            raise ImageLoadError("FOV overrides must be between 5 and 165 degrees.")
        hfov = round(float(hfov_override), 2)
        vfov = round(float(vfov_override), 2)
        fov_source = "user_override"
    elif hfov_override is not None:
        if not (5.0 <= hfov_override <= 165.0):
            raise ImageLoadError("HFOV override must be between 5 and 165 degrees.")
        hfov = round(float(hfov_override), 2)
        vfov = round(2.0 * math.degrees(math.atan(math.tan(math.radians(hfov) / 2.0) * (h / w))), 2)
        fov_source = "user_override"
    elif vfov_override is not None:
        if not (10.0 <= vfov_override <= 160.0):
            raise ImageLoadError("VFOV override must be between 10 and 160 degrees.")
        vfov = round(float(vfov_override), 2)
        hfov = round(2.0 * math.degrees(math.atan(math.tan(math.radians(vfov) / 2.0) * (w / max(1, h)))), 2)
        fov_source = "user_override"

    return oriented, PhotoInfo(
        width=w,
        height=h,
        hfov_deg=hfov,
        vfov_deg=vfov,
        fov_source=fov_source,
        focal_length_mm=info.focal_length_mm,
        focal_length_35mm=info.focal_length_35mm,
        orientation=info.orientation,
    )

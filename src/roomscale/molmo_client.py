"""Molmo3-4B inference client, prompt builders, COCO RLE helpers, and grounding normalizer."""

from __future__ import annotations

import inspect
import logging
import re
import threading
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import numpy as np
from PIL import Image

from .exif_fov import PhotoInfo, load_photo
from .geometry import (
    Box3D,
    CameraIntrinsics,
    CameraPose,
    DoorSwing,
    WallPlane,
    compute_floor_rotation,
    estimate_floor_y,
    infer_door_swing_from_box,
    infer_walls_from_normals,
    lift_box_to_room,
    merge_multiview_boxes,
)

LOGGER = logging.getLogger(__name__)

DEFAULT_MODEL_ID = "allenai/Molmo3-4B"
DEFAULT_CATEGORIES = (
    "sofa, desk, chair, table, cabinet, shelf, bookcase, bed, door, doorframe, counter, workbench"
)


class MolmoError(RuntimeError):
    """Raised when model loading or inference fails with a clear user-facing explanation."""


@dataclass
class GroundingBundle:
    """Normalized grounding elements parsed from either Molmo3 decode() or post_process_grounding()."""

    raw_text: str = ""
    boxes_3d: list[dict[str, Any]] = field(default_factory=list)
    points_normal: list[dict[str, Any]] = field(default_factory=list)
    points_3d: list[dict[str, Any]] = field(default_factory=list)
    points: list[dict[str, Any]] = field(default_factory=list)
    camera_intrinsics: list[dict[str, Any]] = field(default_factory=list)
    segmentations: list[dict[str, Any]] = field(default_factory=list)


def mask_to_rle(mask: np.ndarray) -> dict[str, Any]:
    """Encode boolean [H, W] mask into COCO compressed RLE (matching Molmo3Processor)."""
    arr = np.asarray(mask, dtype=bool)
    h, w = arr.shape
    flat = arr.reshape(-1, order="F")
    change = np.flatnonzero(flat[1:] != flat[:-1]) + 1
    runs = np.diff(np.concatenate([[0], change, [flat.size]])).tolist()
    if flat.size and flat[0]:
        runs = [0] + runs
    chars: list[str] = []
    for i, x in enumerate(runs):
        x = int(x) - (int(runs[i - 2]) if i > 2 else 0)
        more = True
        while more:
            c = x & 0x1F
            x >>= 5
            more = x != -1 if c & 0x10 else x != 0
            chars.append(chr((c | 0x20 if more else c) + 48))
    return {"size": [int(h), int(w)], "counts": "".join(chars)}


def rle_to_mask(rle: dict[str, Any]) -> np.ndarray:
    """Decode COCO RLE (compressed string or uncompressed run list) into boolean [H, W] mask."""
    h, w = int(rle["size"][0]), int(rle["size"][1])
    raw_counts = rle["counts"]
    if isinstance(raw_counts, (list, tuple)):
        counts = [int(c) for c in raw_counts]
    else:
        s = raw_counts.decode("ascii") if isinstance(raw_counts, bytes) else str(raw_counts)
        counts = []
        p = 0
        while p < len(s):
            x = k = 0
            more = True
            while more:
                if p >= len(s):
                    raise ValueError("Truncated COCO RLE string.")
                c = ord(s[p]) - 48
                x |= (c & 0x1F) << (5 * k)
                more = bool(c & 0x20)
                p += 1
                k += 1
                if not more and c & 0x10:
                    x |= -1 << (5 * k)
            counts.append(x + (counts[-2] if len(counts) > 2 else 0))

    flat = np.zeros(h * w, dtype=bool)
    pos = 0
    for i, c in enumerate(counts):
        if i % 2 == 1 and c > 0:
            flat[pos : pos + c] = True
        pos += c
    return flat.reshape((h, w), order="F")


def _first_not_none(*vals: Any) -> Any:
    for v in vals:
        if v is not None:
            return v
    return None


def _to_py(val: Any) -> Any:
    """Convert torch Tensor / numpy ndarray scalars or arrays to plain Python lists."""
    if hasattr(val, "detach"):
        val = val.detach().cpu().numpy()
    if isinstance(val, np.ndarray):
        return val.tolist()
    return val


def _ensure_rle(mask_obj: Any) -> dict[str, Any] | None:
    if mask_obj is None:
        return None
    if isinstance(mask_obj, dict) and "size" in mask_obj and "counts" in mask_obj:
        return mask_obj
    arr = np.asarray(_to_py(mask_obj), dtype=bool)
    if arr.ndim == 2:
        return mask_to_rle(arr)
    return None


def build_box3d_prompt(
    categories: str = DEFAULT_CATEGORIES,
    vfov_deg: float = 54.0,
    hfov_deg: float = 69.0,
) -> str:
    """Build the Molmo3 3D bounding box prompt with exact EXIF FOV contract."""
    clean = categories.strip().rstrip(".")
    return f"Find the 3D boxes for {clean}, vfov={vfov_deg:.2f} and hfov={hfov_deg:.2f}."


def parse_grounding_output(raw: Any) -> GroundingBundle:
    """Parse either Molmo3Processor.decode() json_objects doc or post_process_grounding() dicts."""
    bundle = GroundingBundle()
    if raw is None:
        return bundle

    if isinstance(raw, dict) and "multi_modal" in raw:
        bundle.raw_text = str(raw.get("text", ""))
        elements = raw.get("multi_modal") or []
    elif isinstance(raw, list):
        # post_process_grounding returns list[list[dict]] for a batch or list[dict] for one sample.
        if raw and isinstance(raw[0], list):
            elements = raw[0]
        else:
            elements = raw
    else:
        return bundle

    for elem in elements:
        if not isinstance(elem, dict):
            continue
        etype = elem.get("type")
        label = elem.get("label")
        confidence = float(elem.get("confidence")) if elem.get("confidence") is not None else 1.0

        # 1. Molmo3 decode() / molmo3-vllm json_objects format
        if "coordinates" in elem:
            if etype == "bounding_boxes_3d":
                for box in elem.get("coordinates") or []:
                    bundle.boxes_3d.append(
                        {
                            "label": label or "object",
                            "mm_ix": int(box.get("mm_ix", 0)),
                            "center": _to_py(box.get("center")),
                            "center_2d": _to_py(box.get("center_2d")),
                            "depth": float(box["depth"]) if box.get("depth") is not None else None,
                            "size": _to_py(box.get("size")),
                            "rotation": _to_py(box.get("rotation")),
                            "confidence": confidence,
                        }
                    )
                continue
            if etype == "points_normal" and "coordinates" in elem:
                flags = elem.get("flags") or []
                for idx, pt in enumerate(elem.get("coordinates") or []):
                    flag = int(flags[idx]) if idx < len(flags) else 0
                    bundle.points_normal.append(
                        {
                            "label": label,
                            "mm_ix": int(pt.get("mm_ix", 0)),
                            "x": float(pt["x"]),
                            "y": float(pt["y"]),
                            "nx": float(pt["nx"]) if pt.get("nx") is not None else None,
                            "ny": float(pt["ny"]) if pt.get("ny") is not None else None,
                            "nz": float(pt["nz"]) if pt.get("nz") is not None else None,
                            "flag": flag,
                        }
                    )
                continue
            if etype == "points_3d" and "coordinates" in elem:
                for pt in elem.get("coordinates") or []:
                    bundle.points_3d.append(
                        {
                            "label": label,
                            "mm_ix": int(pt.get("mm_ix", 0)),
                            "x": float(pt["x"]),
                            "y": float(pt["y"]),
                            "depth": float(pt["depth"]) if pt.get("depth") is not None else -1.0,
                        }
                    )
                continue
            if etype == "points" and "coordinates" in elem:
                for pt in elem.get("coordinates") or []:
                    bundle.points.append(
                        {
                            "label": label,
                            "mm_ix": int(pt.get("mm_ix", 0)),
                            "x": float(pt["x"]),
                            "y": float(pt["y"]),
                        }
                    )
                continue
            if etype == "camera_intrinsics" and "coordinates" in elem:
                for cam in elem.get("coordinates") or []:
                    bundle.camera_intrinsics.append(
                        {
                            "mm_ix": int(cam.get("mm_ix", 0)),
                            "hfov": float(cam["hfov"]),
                            "vfov": float(cam["vfov"]),
                        }
                    )
                continue

        # 2. Native transformers Molmo3Processor.post_process_grounding() tensor-dict format
        if etype in ("boxes_3d", "bounding_boxes_3d"):
            pts = _to_py(_first_not_none(elem.get("points"), elem.get("center_2d"), []))
            depths = _to_py(_first_not_none(elem.get("depth"), []))
            sizes = _to_py(_first_not_none(elem.get("sizes"), elem.get("size"), []))
            rots = _to_py(_first_not_none(elem.get("rotations"), elem.get("rotation"), []))
            centers = _to_py(elem.get("centers"))
            img_indices = _to_py(_first_not_none(elem.get("image_index"), [0] * len(sizes)))
            for i in range(len(sizes)):
                bundle.boxes_3d.append(
                    {
                        "label": label or "object",
                        "mm_ix": int(img_indices[i]) if i < len(img_indices) else 0,
                        "center": centers[i] if centers is not None and i < len(centers) else None,
                        "center_2d": pts[i] if i < len(pts) else None,
                        "depth": float(depths[i]) if i < len(depths) else None,
                        "size": sizes[i],
                        "rotation": rots[i] if i < len(rots) else None,
                        "confidence": confidence,
                    }
                )
        elif etype == "points_normal":
            pts = _to_py(_first_not_none(elem.get("points"), []))
            norms = _to_py(_first_not_none(elem.get("normals"), []))
            flags = _to_py(_first_not_none(elem.get("flags"), [0] * len(pts)))
            img_indices = _to_py(_first_not_none(elem.get("image_index"), [0] * len(pts)))
            for i, pt in enumerate(pts):
                nrm = norms[i] if i < len(norms) else [None, None, None]
                nrm = [None if (v is None or (isinstance(v, float) and np.isnan(v))) else float(v) for v in nrm]
                bundle.points_normal.append(
                    {
                        "label": label,
                        "mm_ix": int(img_indices[i]) if i < len(img_indices) else 0,
                        "x": float(pt[0]),
                        "y": float(pt[1]),
                        "nx": nrm[0],
                        "ny": nrm[1],
                        "nz": nrm[2],
                        "flag": int(flags[i]) if i < len(flags) else 0,
                    }
                )
        elif etype == "points_3d":
            pts = _to_py(_first_not_none(elem.get("points"), []))
            depths = _to_py(_first_not_none(elem.get("depth"), []))
            img_indices = _to_py(_first_not_none(elem.get("image_index"), [0] * len(pts)))
            for i, pt in enumerate(pts):
                d = float(depths[i]) if i < len(depths) else -1.0
                if np.isnan(d):
                    d = -1.0
                bundle.points_3d.append(
                    {
                        "label": label,
                        "mm_ix": int(img_indices[i]) if i < len(img_indices) else 0,
                        "x": float(pt[0]),
                        "y": float(pt[1]),
                        "depth": d,
                    }
                )
        elif etype == "points":
            pts = _to_py(_first_not_none(elem.get("points"), []))
            img_indices = _to_py(_first_not_none(elem.get("image_index"), [0] * len(pts)))
            for i, pt in enumerate(pts):
                bundle.points.append(
                    {
                        "label": label,
                        "mm_ix": int(img_indices[i]) if i < len(img_indices) else 0,
                        "x": float(pt[0]),
                        "y": float(pt[1]),
                    }
                )
        elif etype == "camera":
            fovs = _to_py(_first_not_none(elem.get("fovs"), []))
            img_indices = _to_py(_first_not_none(elem.get("image_index"), list(range(len(fovs)))))
            for i, fov in enumerate(fovs):
                bundle.camera_intrinsics.append(
                    {
                        "mm_ix": int(img_indices[i]) if i < len(img_indices) else i,
                        "hfov": float(fov[0]),
                        "vfov": float(fov[1]),
                    }
                )
        elif etype == "segmentation":
            raw_masks = _first_not_none(elem.get("masks"), [])
            mm_ids = _to_py(_first_not_none(elem.get("mm_ids"), elem.get("image_index"), [0] * len(raw_masks)))
            rles = [r for r in (_ensure_rle(m) for m in raw_masks) if r is not None]
            if rles:
                bundle.segmentations.append(
                    {
                        "label": label or "object",
                        "mm_ids": [int(m) for m in mm_ids] if isinstance(mm_ids, list) else [0] * len(rles),
                        "masks_rle": rles,
                    }
                )

    return bundle


def _normalize_category_token(raw: str) -> str:
    """Normalize a discovered furniture noun to clean singular form for Molmo3 prompts."""
    tok = re.sub(r"[^a-z0-9\s-]+", " ", raw.lower()).strip()
    tok = re.sub(r"\s+", " ", tok)
    if not tok:
        return ""
    irregular = {
        "shelves": "shelf",
        "bookshelves": "bookshelf",
        "benches": "bench",
        "couches": "couch",
        "sofas": "sofa",
        "chairs": "chair",
        "armchairs": "armchair",
        "tables": "table",
        "coffee tables": "coffee table",
        "side tables": "side table",
        "desks": "desk",
        "cabinets": "cabinet",
        "bookcases": "bookcase",
        "wardrobes": "wardrobe",
        "doors": "door",
        "doorframes": "doorframe",
        "beds": "bed",
        "nightstands": "nightstand",
        "counters": "counter",
        "workbenches": "workbench",
    }
    if tok in irregular:
        return irregular[tok]
    if len(tok) > 3 and tok.endswith("s") and not tok.endswith("ss"):
        return tok[:-1]
    return tok


def _match_mask_to_box(
    box: Box3D,
    segmentations: Sequence[dict[str, Any]],
    view_index: int,
    used_mask_keys: set[tuple[int, int]] | None = None,
) -> dict[str, Any] | None:
    """Attach the best matching COCO RLE mask for a detected box (label + pixel/centroid match)."""
    if not segmentations:
        return None
    label_low = box.label.lower().strip()
    cx_2d, cy_2d = (box.center_2d[0], box.center_2d[1]) if box.center_2d else (None, None)

    best_rle: dict[str, Any] | None = None
    best_key: tuple[int, int] | None = None
    best_score = -1.0
    for s_idx, seg in enumerate(segmentations):
        seg_label = str(seg.get("label") or "").lower().strip()
        label_match = (seg_label == label_low) or (label_low in seg_label) or (seg_label in label_low)
        if not label_match:
            continue
        mm_ids = seg.get("mm_ids") or [0] * len(seg.get("masks_rle", []))
        for m_idx, (rle, mm_ix) in enumerate(zip(seg.get("masks_rle", []), mm_ids)):
            if int(mm_ix) != view_index:
                continue
            key = (s_idx, m_idx)
            if used_mask_keys is not None and key in used_mask_keys:
                continue
            mask = rle_to_mask(rle)
            if not np.any(mask):
                continue
            h, w = mask.shape
            score = 1.0
            if cx_2d is not None and cy_2d is not None:
                ix = max(0, min(w - 1, int(round(cx_2d))))
                iy = max(0, min(h - 1, int(round(cy_2d))))
                if mask[iy, ix]:
                    score += 4.0
                ys, xs = np.nonzero(mask)
                dist = float(np.hypot(xs.mean() - cx_2d, ys.mean() - cy_2d))
                diag = float(np.hypot(w, h)) or 1.0
                if dist < 0.25 * diag:
                    score += max(0.0, 2.0 - 8.0 * (dist / diag))
            if score > best_score:
                best_score = score
                best_rle = rle
                best_key = key

    if best_key is not None and used_mask_keys is not None:
        used_mask_keys.add(best_key)
    return best_rle


def build_view_geometry(
    view_index: int,
    photo_info: PhotoInfo,
    boxes_bundle: GroundingBundle,
    floor_bundle: GroundingBundle | None = None,
    wall_bundle: GroundingBundle | None = None,
    seg_bundle: GroundingBundle | None = None,
    image_name: str = "",
) -> dict[str, Any]:
    """Lift one view's Molmo3 outputs into floor-leveled room coordinates (y = 0 at floor)."""
    hfov, vfov = photo_info.hfov_deg, photo_info.vfov_deg
    if boxes_bundle.camera_intrinsics and photo_info.fov_source.startswith("default"):
        # Upgrade stripped-EXIF camera estimate if Molmo3 predicted explicit intrinsics.
        cam0 = boxes_bundle.camera_intrinsics[0]
        if 10.0 <= cam0["hfov"] <= 160.0 and 10.0 <= cam0["vfov"] <= 160.0:
            hfov, vfov = cam0["hfov"], cam0["vfov"]

    intrinsics = CameraIntrinsics(
        width=photo_info.width,
        height=photo_info.height,
        hfov_deg=hfov,
        vfov_deg=vfov,
    )

    normals = []
    if floor_bundle is not None:
        for p in floor_bundle.points_normal:
            if p["nx"] is not None and p["ny"] is not None and p["nz"] is not None:
                normals.append([p["nx"], p["ny"], p["nz"]])
    R_floor = compute_floor_rotation(normals)

    segs = list(boxes_bundle.segmentations)
    if seg_bundle is not None:
        segs.extend(seg_bundle.segmentations)

    boxes_raw: list[Box3D] = []
    used_masks: set[tuple[int, int]] = set()
    for idx, b in enumerate(boxes_bundle.boxes_3d):
        box_id = f"v{view_index}_b{idx + 1}_{re.sub(r'[^a-z0-9]+', '_', b['label'].lower()).strip('_') or 'obj'}"
        lifted = lift_box_to_room(
            raw_box=b,
            intrinsics=intrinsics,
            R_floor=R_floor,
            box_id=box_id,
            label=b["label"],
            view_index=view_index,
            confidence=b.get("confidence", 1.0),
        )
        if lifted is not None:
            lifted.mask_rle = _match_mask_to_box(lifted, segs, view_index=0, used_mask_keys=used_masks)
            boxes_raw.append(lifted)

    floor_pts_cam: list[list[float]] = []
    if floor_bundle is not None:
        for pt in floor_bundle.points_3d:
            if pt["depth"] > 0.0:
                floor_pts_cam.append(intrinsics.lift_pixel(pt["x"], pt["y"], pt["depth"]))

    floor_y = estimate_floor_y(boxes_raw, floor_points_cam=floor_pts_cam, R_floor=R_floor)
    boxes_leveled: list[Box3D] = []
    for box in boxes_raw:
        boxes_leveled.append(
            Box3D(
                id=box.id,
                label=box.label,
                center=[box.center[0], box.center[1] - floor_y, box.center[2]],
                size=list(box.size),
                rotation=[list(r) for r in box.rotation],
                kind=box.kind,
                view_index=box.view_index,
                confidence=box.confidence,
                depth=box.depth,
                center_2d=box.center_2d,
                mask_rle=box.mask_rle,
            )
        )

    wall_samples: list[tuple[list[float], list[float]]] = []
    if wall_bundle is not None and wall_bundle.points_normal:
        depth_by_xy = {
            (round(pt["x"], 1), round(pt["y"], 1)): pt["depth"]
            for pt in wall_bundle.points_3d
            if pt["depth"] > 0.0
        }
        max_box_extent = max((abs(b.center[2]) for b in boxes_leveled), default=3.5)
        for pn in wall_bundle.points_normal:
            if pn["nx"] is None or pn["ny"] is None or pn["nz"] is None:
                continue
            n_room = R_floor @ np.array([pn["nx"], pn["ny"], pn["nz"]], dtype=np.float64)
            if float(np.hypot(n_room[0], n_room[2])) < 0.35:
                continue
            d = depth_by_xy.get((round(pn["x"], 1), round(pn["y"], 1)))
            if d is None:
                best_d = None
                best_dist = 40.0
                for p3 in wall_bundle.points_3d:
                    if p3["depth"] > 0.0:
                        dist_px = float(np.hypot(p3["x"] - pn["x"], p3["y"] - pn["y"]))
                        if dist_px < best_dist:
                            best_dist = dist_px
                            best_d = p3["depth"]
                d = best_d
            if d is None or d <= 0.0:
                # Fallback wall distance beyond farthest furniture item along that ray if point depth returned -1.
                d = max(2.5, min(8.0, max_box_extent + 0.4))
            wall_samples.append(
                (
                    intrinsics.lift_pixel(pn["x"], pn["y"], d),
                    [pn["nx"], pn["ny"], pn["nz"]],
                )
            )

    walls = infer_walls_from_normals(wall_samples, R_floor=R_floor, floor_y=floor_y, scale=1.0)
    cam_pose = CameraPose(
        view_index=view_index,
        intrinsics=intrinsics,
        R_cam_to_room=R_floor.tolist(),
        position_room=[0.0, float(-floor_y), 0.0],
        image_name=image_name,
    )
    return {
        "camera_pose": cam_pose,
        "boxes": boxes_leveled,
        "walls": walls,
        "floor_normal_cam": np.mean(normals, axis=0).tolist() if normals else [0.0, -1.0, 0.0],
        "floor_y_raw": float(floor_y),
    }


def assemble_room_scene(
    views: Sequence[dict[str, Any]],
    correspondences: dict[int, list[tuple[Sequence[float], Sequence[float]]]] | None = None,
) -> dict[str, Any]:
    """Combine 1-4 lifted views into a unified room scene with poses, walls, boxes, and door swings."""
    if not views:
        raise ValueError("At least one analyzed view is required.")

    views_boxes = [v["boxes"] for v in views]
    merged_boxes, transforms = merge_multiview_boxes(views_boxes, correspondences=correspondences)

    poses: list[CameraPose] = []
    all_walls: list[WallPlane] = []
    for idx, v in enumerate(views):
        pose: CameraPose = v["camera_pose"]
        R2_list, t2_list = transforms.get(idx, ([[1.0, 0.0], [0.0, 1.0]], [0.0, 0.0]))
        R2 = np.asarray(R2_list, dtype=np.float64)
        R3 = np.eye(3, dtype=np.float64)
        R3[0, 0], R3[0, 2] = R2[0, 0], R2[0, 1]
        R3[2, 0], R3[2, 2] = R2[1, 0], R2[1, 1]

        R_total = R3 @ np.asarray(pose.R_cam_to_room, dtype=np.float64)
        pos = np.asarray(pose.position_room, dtype=np.float64)
        pos_aligned = R3 @ pos + np.array([t2_list[0], 0.0, t2_list[1]], dtype=np.float64)
        poses.append(
            CameraPose(
                view_index=pose.view_index,
                intrinsics=pose.intrinsics,
                R_cam_to_room=R_total.tolist(),
                position_room=pos_aligned.tolist(),
                image_name=pose.image_name,
            )
        )
        for wall in v.get("walls", []):
            wn = R3 @ np.asarray(wall.normal, dtype=np.float64)
            wp = R3 @ np.asarray(wall.point, dtype=np.float64) + np.array([t2_list[0], 0.0, t2_list[1]], dtype=np.float64)
            all_walls.append(
                WallPlane(
                    id=f"v{idx}_{wall.id}",
                    label=wall.label,
                    normal=wn.tolist(),
                    point=wp.tolist(),
                    width=wall.width,
                    height=wall.height,
                )
            )

    door_swings: list[DoorSwing] = []
    for box in merged_boxes:
        if "door" in box.label.lower():
            door_swings.append(infer_door_swing_from_box(box))

    return {
        "scale": 1.0,
        "calibration_note": "Uncalibrated Molmo3 metric units (click two endpoints of a known span to calibrate).",
        "camera_poses": poses,
        "boxes": merged_boxes,
        "walls": all_walls,
        "door_swings": door_swings,
    }


def _transformers_supports_native_molmo3(version_str: str) -> bool:
    """Return True when transformers >= 5.26 supports native Molmo3 without trust_remote_code."""
    match = re.match(r"^\s*(\d+)\.(\d+)", str(version_str))
    if not match:
        return False
    return (int(match.group(1)), int(match.group(2))) >= (5, 26)


def _load_auto_processor(
    auto_cls: Any,
    model_id: str,
    max_crops: int,
    trust_remote_code: bool,
) -> Any:
    """Load AutoProcessor, passing max_crops only when supported by the processor."""
    try:
        return auto_cls.from_pretrained(
            model_id,
            trust_remote_code=trust_remote_code,
            max_crops=max_crops,
        )
    except TypeError as exc:
        if "max_crops" not in str(exc):
            raise
        return auto_cls.from_pretrained(
            model_id,
            trust_remote_code=trust_remote_code,
        )


class Molmo3Client:
    """Lazy-loading local HuggingFace Transformers runner for allenai/Molmo3-4B."""

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL_ID,
        max_crops: int = 8,
        device: str | None = None,
    ):
        self.model_id = model_id
        self.max_crops = int(max_crops)
        self.device = device
        self._lock = threading.RLock()
        self._processor = None
        self._model = None

    @property
    def is_loaded(self) -> bool:
        return self._model is not None and self._processor is not None

    def load(self) -> None:
        """Download (if needed) and load Molmo3-4B into GPU memory."""
        if self.is_loaded:
            return
        with self._lock:
            if self.is_loaded:
                return
            try:
                import torch
                import transformers
                from transformers import AutoModelForImageTextToText, AutoProcessor
            except ImportError as exc:
                raise MolmoError(
                    f"Missing required ML dependencies ({exc}). Install torch and transformers>=5.5.3."
                ) from exc

            target_device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
            dtype = torch.bfloat16 if target_device.startswith("cuda") else torch.float32
            LOGGER.info("Loading %s on %s (%s)...", self.model_id, target_device, dtype)
            native_first = _transformers_supports_native_molmo3(getattr(transformers, "__version__", ""))
            load_attempts = (False, True) if native_first else (True,)
            try:
                processor = None
                model = None
                last_exc: Exception | None = None
                for idx, trust_remote in enumerate(load_attempts):
                    try:
                        processor = _load_auto_processor(
                            AutoProcessor,
                            self.model_id,
                            self.max_crops,
                            trust_remote_code=trust_remote,
                        )
                        model = AutoModelForImageTextToText.from_pretrained(
                            self.model_id,
                            trust_remote_code=trust_remote,
                            dtype=dtype,
                        )
                        model = model.to(target_device).eval()
                        last_exc = None
                        break
                    except Exception as exc:
                        last_exc = exc
                        if "out of memory" in str(exc).lower() or idx == len(load_attempts) - 1:
                            break
                        LOGGER.warning(
                            "Native loading failed for %s (%s); falling back to trust_remote_code=True.",
                            self.model_id,
                            exc,
                        )
                if last_exc is not None:
                    raise last_exc
            except Exception as exc:
                msg = str(exc)
                if "out of memory" in msg.lower():
                    raise MolmoError(
                        f"CUDA out of memory loading {self.model_id}. Close other GPU apps (needs ~10 GB VRAM in bf16)."
                    ) from exc
                raise MolmoError(f"Failed to load {self.model_id}: {msg}") from exc

            self._processor = processor
            self._model = model

    def run_prompt(
        self,
        images: Sequence[Image.Image],
        prompt: str,
        intrinsics: Sequence[tuple[float, float]] | None = None,
        grounding_input: Any = None,
        max_new_tokens: int = 512,
    ) -> GroundingBundle:
        """Execute a single prompt against one or more PIL RGB images and decode grounding output."""
        with self._lock:
            self.load()
            import torch

            processor = self._processor
            model = self._model
            assert processor is not None and model is not None

            device = next(model.parameters()).device
            content = [{"type": "image"} for _ in images] + [{"type": "text", "text": prompt}]
            message: dict[str, Any] = {"role": "user", "content": content}
            if grounding_input is not None:
                message["grounding"] = grounding_input

            # Support both allenai/Molmo3-4B trust_remote_code decode() and native post_process_grounding().
            if hasattr(processor, "post_process_grounding"):
                native_content = [{"type": "image", "image": im} for im in images] + [{"type": "text", "text": prompt}]
                inputs = processor.apply_chat_template(
                    [{"role": "user", "content": native_content}],
                    add_generation_prompt=True,
                    tokenize=True,
                    return_dict=True,
                    return_tensors="pt",
                ).to(device)
                with torch.inference_mode():
                    out = model.generate(
                        **inputs,
                        max_new_tokens=max_new_tokens,
                        do_sample=False,
                        return_dict_in_generate=True,
                    )
                gen_ids = out.sequences[:, inputs["input_ids"].shape[1] :]
                target_sizes = [[(im.height, im.width) for im in images]]
                pp_kwargs: dict[str, Any] = {"target_sizes": target_sizes}
                if intrinsics:
                    try:
                        params = inspect.signature(processor.post_process_grounding).parameters
                    except (TypeError, ValueError):
                        params = {}
                    if "intrinsics" in params:
                        pp_kwargs["intrinsics"] = list(intrinsics)
                decoded = processor.post_process_grounding(
                    gen_ids, out.grounding, inputs, **pp_kwargs
                )
                return parse_grounding_output(decoded)

            inputs = processor.apply_chat_template(
                [message], images=list(images), tokenize=True
            ).to(device)
            with torch.inference_mode():
                out = model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    return_dict_in_generate=True,
                )
            ids = out.sequences[0, inputs["input_ids"].shape[1] :]
            grounding_row = out.grounding[0] if getattr(out, "grounding", None) else None
            decoded = processor.decode(
                ids,
                grounding_row,
                images=list(images),
                intrinsics=list(intrinsics) if intrinsics else None,
            )
            return parse_grounding_output(decoded)

    def _query_points_depth_and_normal(
        self,
        image: Image.Image,
        target_name: str,
    ) -> GroundingBundle:
        """Point to a surface (floor/wall), get its normals, and retrieve metric depth at those points."""
        norm_bundle = self.run_prompt(
            [image],
            f"Point to the {target_name} and give the surface normal at each.",
            max_new_tokens=256,
        )
        depth_bundle = GroundingBundle()
        if norm_bundle.points_normal and hasattr(self._processor, "encode_document"):
            pts_doc = {
                "type": "points",
                "coordinates": [
                    {"mm_ix": 0, "x": p["x"], "y": p["y"]}
                    for p in norm_bundle.points_normal[:12]
                ],
            }
            tag, g_in = self._processor.encode_document(pts_doc, images=[image])
            depth_bundle = self.run_prompt(
                [image],
                f"What is the depth of {tag}?",
                grounding_input=g_in,
                max_new_tokens=256,
            )
        else:
            depth_bundle = self.run_prompt(
                [image],
                f"Point to the {target_name} and tell me how far each is from the camera.",
                max_new_tokens=256,
            )
        norm_bundle.points_3d = depth_bundle.points_3d
        return norm_bundle

    def _discover_categories(self, image: Image.Image, requested: str) -> list[str]:
        """Choose specific singular furniture/door labels to query individually for crisp 3D boxes."""
        parts = [_normalize_category_token(p) for p in requested.split(",") if _normalize_category_token(p)]
        if len(parts) <= 5 and parts:
            return list(dict.fromkeys(parts))

        disc = self.run_prompt(
            [image],
            "List the main furniture items, shelves, cabinets, and doors visible in this room as a short comma-separated list.",
            max_new_tokens=96,
        )
        discovered = [
            _normalize_category_token(tok)
            for tok in re.split(r"[,;\n]+", disc.raw_text)
            if _normalize_category_token(tok)
        ]
        # Map generic descriptive names to clean detection categories while preserving specificity.
        cleaned: list[str] = []
        for item in discovered:
            if len(item.split()) > 3:
                continue
            if "tv" in item and ("stand" in item or "console" in item or "cabinet" in item):
                item = "cabinet"
            elif item in ("couch", "loveseat", "settee"):
                item = "sofa"
            elif item in ("armchair", "recliner"):
                item = "chair"
            elif item in ("coffee table", "side table", "end table", "dining table"):
                item = "table"
            if item not in cleaned:
                cleaned.append(item)
        if not cleaned:
            cleaned = parts[:6]
        return cleaned[:7]

    def _query_boxes_per_category(
        self,
        image: Image.Image,
        categories: Sequence[str],
        info: PhotoInfo,
    ) -> GroundingBundle:
        """Query 3D boxes per category and deduplicate near-identical centers across categories."""
        merged = GroundingBundle()
        for cat in categories:
            prompt = build_box3d_prompt(cat, info.vfov_deg, info.hfov_deg)
            res = self.run_prompt(
                [image],
                prompt,
                intrinsics=[(info.hfov_deg, info.vfov_deg)],
                max_new_tokens=384,
            )
            merged.camera_intrinsics.extend(res.camera_intrinsics)
            for box in res.boxes_3d:
                box["label"] = cat
                # Skip near-duplicate detections returned under two overlapping labels.
                c_new = box.get("center")
                dup = False
                if c_new is not None:
                    for ex in merged.boxes_3d:
                        c_old = ex.get("center")
                        if c_old is not None and float(np.linalg.norm(np.array(c_new) - np.array(c_old))) < 0.35:
                            dup = True
                            break
                if not dup:
                    merged.boxes_3d.append(box)
        return merged

    def analyze_photos(
        self,
        image_inputs: Sequence[tuple[str, Image.Image, PhotoInfo]],
        categories: str = DEFAULT_CATEGORIES,
        progress_cb: Callable[[str], None] | None = None,
    ) -> dict[str, Any]:
        """Run full 3D box, floor/wall normal, and segmentation extraction on 1-4 photos."""
        if not (1 <= len(image_inputs) <= 4):
            raise ValueError("Provide between 1 and 4 room photos.")

        views: list[dict[str, Any]] = []
        for idx, (name, img_pil, info) in enumerate(image_inputs):
            if progress_cb:
                progress_cb(f"Analyzing photo {idx + 1}/{len(image_inputs)}: {name} (FOV {info.hfov_deg:.1f}x{info.vfov_deg:.1f} deg)")

            target_cats = self._discover_categories(img_pil, categories)
            boxes_bundle = self._query_boxes_per_category(img_pil, target_cats, info)

            floor_bundle = self._query_points_depth_and_normal(img_pil, "floor")
            wall_bundle = self._query_points_depth_and_normal(img_pil, "walls")
            if not wall_bundle.points_normal:
                wall_bundle = self._query_points_depth_and_normal(img_pil, "wall")

            seg_labels = list(dict.fromkeys(b["label"] for b in boxes_bundle.boxes_3d))[:6]
            seg_bundle = GroundingBundle()
            for slabel in seg_labels:
                sres = self.run_prompt([img_pil], f"Segment {slabel}.", max_new_tokens=256)
                for seg in sres.segmentations:
                    seg["label"] = slabel
                    seg_bundle.segmentations.append(seg)

            # Ensure closer foreground boxes (< 4.5m) also try foreground-specific segmentation if unmatched.
            view_dict = build_view_geometry(
                view_index=idx,
                photo_info=info,
                boxes_bundle=boxes_bundle,
                floor_bundle=floor_bundle,
                wall_bundle=wall_bundle,
                seg_bundle=seg_bundle,
                image_name=name,
            )
            missing_fg = [b for b in view_dict["boxes"] if b.mask_rle is None and (b.depth or 99.0) < 4.5]
            if missing_fg:
                added_fg = 0
                for b_fg in missing_fg[:3]:
                    fg_res = self.run_prompt([img_pil], f"Segment the foreground {b_fg.label}.", max_new_tokens=192)
                    for seg in fg_res.segmentations:
                        seg["label"] = b_fg.label
                        seg_bundle.segmentations.append(seg)
                        added_fg += 1
                if added_fg > 0:
                    view_dict = build_view_geometry(
                        view_index=idx,
                        photo_info=info,
                        boxes_bundle=boxes_bundle,
                        floor_bundle=floor_bundle,
                        wall_bundle=wall_bundle,
                        seg_bundle=seg_bundle,
                        image_name=name,
                    )
            views.append(view_dict)

        return assemble_room_scene(views)


def load_images_for_analysis(
    items: Sequence[tuple[str, bytes | str | Image.Image]],
    hfov_override: float | None = None,
    vfov_override: float | None = None,
) -> list[tuple[str, Image.Image, PhotoInfo]]:
    """Decode uploaded bytes or paths into (name, PIL RGB, PhotoInfo) tuples."""
    out: list[tuple[str, Image.Image, PhotoInfo]] = []
    for name, src in items:
        img, info = load_photo(src, hfov_override=hfov_override, vfov_override=vfov_override)
        out.append((name, img, info))
    return out

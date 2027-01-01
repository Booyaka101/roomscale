"""3D room geometry: floor/wall alignment, metric calibration, multi-view rigid merge, and collision math."""

from __future__ import annotations

import heapq
import math
import re
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np


WALKWAY_THRESHOLD_M = 0.60
TOLERANCE_MARGIN_M = 0.05
DEFAULT_DOOR_HEIGHT_M = 2.05
DEFAULT_CEILING_HEIGHT_M = 2.45
ROOMTWIN_SPLAT_EXTENSIONS = ("spz", "ply", "splat", "ksplat", "sog", "rad")
ROOMTWIN_MAX_VIEWS = 12
ROOMTWIN_LIGHT_DEFAULTS = {"radius": 1.0, "soft_edge": 0.5, "off_dim": 0.45}


@dataclass
class CameraIntrinsics:
    """Pinhole camera intrinsics matching Molmo3 camera coordinates (x right, y down, z forward)."""

    width: int
    height: int
    hfov_deg: float
    vfov_deg: float

    @property
    def fx(self) -> float:
        return self.width / (2.0 * math.tan(math.radians(self.hfov_deg) / 2.0))

    @property
    def fy(self) -> float:
        return self.height / (2.0 * math.tan(math.radians(self.vfov_deg) / 2.0))

    @property
    def cx(self) -> float:
        return self.width / 2.0

    @property
    def cy(self) -> float:
        return self.height / 2.0

    def matrix(self) -> list[list[float]]:
        return [
            [self.fx, 0.0, self.cx],
            [0.0, self.fy, self.cy],
            [0.0, 0.0, 1.0],
        ]

    def lift_pixel(self, x_px: float, y_px: float, depth_m: float) -> list[float]:
        """Lift pixel (x, y) at metric depth into camera space [x, y, z]."""
        return [
            float(depth_m * (x_px - self.cx) / self.fx),
            float(depth_m * (y_px - self.cy) / self.fy),
            float(depth_m),
        ]

    def ray_dir(self, x_px: float, y_px: float) -> np.ndarray:
        """Unit ray direction in camera coordinates through pixel (x_px, y_px)."""
        v = np.array([(x_px - self.cx) / self.fx, (y_px - self.cy) / self.fy, 1.0], dtype=np.float64)
        return v / np.linalg.norm(v)

    def project_point(self, xyz_cam: Sequence[float]) -> tuple[float, float] | None:
        """Project camera-space [x, y, z] point to pixel coordinates (u, v)."""
        x, y, z = float(xyz_cam[0]), float(xyz_cam[1]), float(xyz_cam[2])
        if z <= 1e-4:
            return None
        return (self.fx * (x / z) + self.cx, self.fy * (y / z) + self.cy)

    def to_dict(self) -> dict[str, Any]:
        return {
            "width": int(self.width),
            "height": int(self.height),
            "hfov_deg": float(self.hfov_deg),
            "vfov_deg": float(self.vfov_deg),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CameraIntrinsics":
        return cls(
            width=int(data["width"]),
            height=int(data["height"]),
            hfov_deg=float(data["hfov_deg"]),
            vfov_deg=float(data["vfov_deg"]),
        )


@dataclass
class Box3D:
    """Oriented 3D bounding box in room (Y-up) or camera coordinates."""

    id: str
    label: str
    center: list[float]
    size: list[float]  # [sx, sy, sz] along columns of rotation
    rotation: list[list[float]]  # 3x3 column basis
    kind: str = "existing"  # "existing" | "candidate"
    view_index: int = 0
    confidence: float = 1.0
    depth: float | None = None
    center_2d: list[float] | None = None
    mask_rle: dict[str, Any] | None = None

    def corners(self) -> np.ndarray:
        """Return (8, 3) array of OBB world vertices."""
        c = np.asarray(self.center, dtype=np.float64)
        half = np.asarray(self.size, dtype=np.float64) * 0.5
        R = np.asarray(self.rotation, dtype=np.float64)
        signs = np.array(
            [
                [-1, -1, -1],
                [1, -1, -1],
                [1, 1, -1],
                [-1, 1, -1],
                [-1, -1, 1],
                [1, -1, 1],
                [1, 1, 1],
                [-1, 1, 1],
            ],
            dtype=np.float64,
        )
        return c[None, :] + (signs * half[None, :]) @ R.T

    def y_bounds(self) -> tuple[float, float]:
        ys = self.corners()[:, 1]
        return float(ys.min()), float(ys.max())

    def xz_polygon(self) -> np.ndarray:
        """Return convex hull (M, 2) in the XZ floor plane."""
        pts = self.corners()[:, [0, 2]]
        return convex_hull_2d(pts)

    def horizontal_span(self) -> float:
        """Largest horizontal edge length of the box in XZ."""
        R = np.asarray(self.rotation, dtype=np.float64)
        non_vertical = [
            float(self.size[i])
            for i in range(3)
            if abs(R[1, i]) < 0.7
        ]
        if non_vertical:
            return max(non_vertical)
        horiz = [
            float(self.size[i]) * float(math.hypot(R[0, i], R[2, i]))
            for i in range(3)
        ]
        return max(horiz)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "label": self.label,
            "center": [round(float(v), 5) for v in self.center],
            "size": [round(float(v), 5) for v in self.size],
            "rotation": [[round(float(x), 6) for x in row] for row in self.rotation],
            "kind": self.kind,
            "view_index": int(self.view_index),
            "confidence": float(self.confidence),
            "depth": float(self.depth) if self.depth is not None else None,
            "center_2d": list(self.center_2d) if self.center_2d is not None else None,
            "mask_rle": self.mask_rle,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Box3D":
        return cls(
            id=str(data["id"]),
            label=str(data["label"]),
            center=[float(v) for v in data["center"]],
            size=[float(v) for v in data["size"]],
            rotation=[[float(x) for x in row] for row in data["rotation"]],
            kind=str(data.get("kind", "existing")),
            view_index=int(data.get("view_index", 0)),
            confidence=float(data.get("confidence", 1.0)),
            depth=float(data["depth"]) if data.get("depth") is not None else None,
            center_2d=[float(v) for v in data["center_2d"]] if data.get("center_2d") is not None else None,
            mask_rle=data.get("mask_rle"),
        )


@dataclass
class WallPlane:
    """Vertical wall plane in room coordinates (normal pointing into room, passing through point)."""

    id: str
    label: str
    normal: list[float]  # unit horizontal vector [nx, 0, nz]
    point: list[float]   # point on plane [px, py, pz]
    width: float = 3.5
    height: float = 2.6

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "label": self.label,
            "normal": [round(float(v), 6) for v in self.normal],
            "point": [round(float(v), 5) for v in self.point],
            "width": round(float(self.width), 4),
            "height": round(float(self.height), 4),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "WallPlane":
        return cls(
            id=str(data["id"]),
            label=str(data.get("label", "wall")),
            normal=[float(v) for v in data["normal"]],
            point=[float(v) for v in data["point"]],
            width=float(data.get("width", 3.5)),
            height=float(data.get("height", 2.6)),
        )


@dataclass
class DoorSwing:
    """Door swing arc in XZ floor plane."""

    id: str
    label: str
    hinge_xz: list[float]      # [hx, hz]
    radius_m: float            # door leaf width (e.g. 0.85 m)
    start_angle_deg: float     # closed-leaf angle in XZ (+X = 0 deg, +Z = 90 deg)
    sweep_deg: float = 90.0    # signed arc sweep (+ CCW, - CW)
    y_min: float = 0.0
    y_max: float = DEFAULT_DOOR_HEIGHT_M

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "label": self.label,
            "hinge_xz": [round(float(v), 5) for v in self.hinge_xz],
            "radius_m": round(float(self.radius_m), 4),
            "start_angle_deg": round(float(self.start_angle_deg), 2),
            "sweep_deg": round(float(self.sweep_deg), 2),
            "y_min": round(float(self.y_min), 4),
            "y_max": round(float(self.y_max), 4),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DoorSwing":
        return cls(
            id=str(data.get("id", "door_swing_1")),
            label=str(data.get("label", "door swing")),
            hinge_xz=[float(v) for v in data["hinge_xz"]],
            radius_m=float(data["radius_m"]),
            start_angle_deg=float(data.get("start_angle_deg", 0.0)),
            sweep_deg=float(data.get("sweep_deg", 90.0)),
            y_min=float(data.get("y_min", 0.0)),
            y_max=float(data.get("y_max", DEFAULT_DOOR_HEIGHT_M)),
        )


@dataclass
class CameraPose:
    """View camera extrinsics & intrinsics in room coordinates."""

    view_index: int
    intrinsics: CameraIntrinsics
    R_cam_to_room: list[list[float]]  # 3x3 rotation
    position_room: list[float] = field(default_factory=lambda: [0.0, 1.4, 0.0])
    image_name: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "view_index": int(self.view_index),
            "intrinsics": self.intrinsics.to_dict(),
            "R_cam_to_room": [[round(float(x), 6) for x in row] for row in self.R_cam_to_room],
            "position_room": [round(float(v), 5) for v in self.position_room],
            "image_name": self.image_name,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CameraPose":
        return cls(
            view_index=int(data["view_index"]),
            intrinsics=CameraIntrinsics.from_dict(data["intrinsics"]),
            R_cam_to_room=[[float(x) for x in row] for row in data["R_cam_to_room"]],
            position_room=[float(v) for v in data.get("position_room", [0.0, 1.4, 0.0])],
            image_name=str(data.get("image_name", "")),
        )


@dataclass
class ClearanceAlert:
    """Collision or walkway warning between two room elements."""

    kind: str         # "collision" | "tight_clearance" | "narrow_walkway" | "door_collision"
    severity: str     # "red" | "amber"
    source_id: str
    source_label: str
    target_id: str
    target_label: str
    clearance_m: float
    threshold_m: float
    within_5cm_tolerance: bool
    message: str
    point_a_xz: list[float] | None = None
    point_b_xz: list[float] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "severity": self.severity,
            "source_id": self.source_id,
            "source_label": self.source_label,
            "target_id": self.target_id,
            "target_label": self.target_label,
            "clearance_m": round(float(self.clearance_m), 4),
            "threshold_m": round(float(self.threshold_m), 4),
            "within_5cm_tolerance": bool(self.within_5cm_tolerance),
            "message": self.message,
            "point_a_xz": [round(float(v), 4) for v in self.point_a_xz] if self.point_a_xz else None,
            "point_b_xz": [round(float(v), 4) for v in self.point_b_xz] if self.point_b_xz else None,
        }


def make_candidate_box(
    box_id: str,
    label: str,
    width_m: float,
    depth_m: float,
    height_m: float,
    center_xz: Sequence[float] = (0.0, -2.0),
    yaw_deg: float = 0.0,
    elevation_m: float = 0.0,
) -> Box3D:
    """Create a floor-resting Y-up candidate Box3D from metric dimensions and yaw."""
    if width_m <= 0 or depth_m <= 0 or height_m <= 0:
        raise ValueError("Candidate box dimensions must be positive.")
    rad = math.radians(yaw_deg)
    c, s = math.cos(rad), math.sin(rad)
    # Column 0 = local X (width), Column 1 = local Y (height/up), Column 2 = local Z (depth)
    rot = [
        [c, 0.0, s],
        [0.0, 1.0, 0.0],
        [-s, 0.0, c],
    ]
    cx, cz = float(center_xz[0]), float(center_xz[1])
    cy = float(elevation_m) + float(height_m) * 0.5
    return Box3D(
        id=box_id,
        label=label,
        center=[cx, cy, cz],
        size=[float(width_m), float(height_m), float(depth_m)],
        rotation=rot,
        kind="candidate",
    )


def compute_floor_rotation(normals: Sequence[Sequence[float]] | None) -> np.ndarray:
    """Compute a proper SO(3) rotation R_floor mapping floor normal -> +Y (0, 1, 0).

    Molmo3 camera frame has +x right, +y down, +z forward. A flat camera on a level
    floor yields normal (0, -1, 0), producing R_floor = diag(1, -1, -1) so room frame is
    right-handed Y-up (+X right, +Y up, -Z forward into the scene).
    """
    valid: list[np.ndarray] = []
    if normals:
        for raw in normals:
            if raw is None or len(raw) != 3:
                continue
            try:
                v = np.asarray([float(raw[0]), float(raw[1]), float(raw[2])], dtype=np.float64)
            except (TypeError, ValueError):
                continue
            if not np.all(np.isfinite(v)):
                continue
            nrm = float(np.linalg.norm(v))
            if nrm < 1e-6:
                continue
            v = v / nrm
            if v[1] > 0.0:
                v = -v
            valid.append(v)

    if not valid:
        n_floor = np.array([0.0, -1.0, 0.0], dtype=np.float64)
    elif len(valid) == 1:
        n_floor = valid[0]
    else:
        med = np.median(np.stack(valid, axis=0), axis=0)
        med_norm = float(np.linalg.norm(med))
        med = med / med_norm if med_norm > 1e-6 else valid[0]
        # Keep inliers within ~25 deg (cos >= 0.90) to reject stray non-floor points.
        inliers = [v for v in valid if float(np.dot(v, med)) >= 0.90]
        avg = np.mean(np.stack(inliers or valid, axis=0), axis=0)
        n_floor = avg / float(np.linalg.norm(avg))

    e_y = n_floor
    # Project camera backward (-Z_cam) perpendicular to floor normal -> room +Z axis.
    ref_back = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    proj = ref_back - float(np.dot(ref_back, e_y)) * e_y
    if float(np.linalg.norm(proj)) < 1e-5:
        # Camera pointing nearly straight down; align top of image (-Y_cam) to forward (-Z_room).
        ref_down = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        proj = ref_down - float(np.dot(ref_down, e_y)) * e_y
    e_z = proj / float(np.linalg.norm(proj))
    e_x = np.cross(e_y, e_z)
    e_x = e_x / float(np.linalg.norm(e_x))
    # Re-orthogonalize e_z cleanly.
    e_z = np.cross(e_x, e_y)
    e_z = e_z / float(np.linalg.norm(e_z))

    R = np.vstack([e_x, e_y, e_z])
    if np.linalg.det(R) < 0:
        R[0] = -R[0]
    return R


def lift_box_to_room(
    raw_box: dict[str, Any],
    intrinsics: CameraIntrinsics,
    R_floor: np.ndarray,
    box_id: str,
    label: str,
    view_index: int = 0,
    confidence: float = 1.0,
    mask_rle: dict[str, Any] | None = None,
) -> Box3D | None:
    """Transform a decoded Molmo3 3D box (with center_2d fallback) into floor-leveled room frame."""
    depth = raw_box.get("depth")
    center_cam = raw_box.get("center")
    center_2d = raw_box.get("center_2d")

    if center_cam is None:
        if center_2d is None or depth is None or float(depth) <= 0.0:
            return None
        center_cam = intrinsics.lift_pixel(float(center_2d[0]), float(center_2d[1]), float(depth))

    size = raw_box.get("size")
    rot_cam = raw_box.get("rotation")
    if size is None or len(size) != 3 or rot_cam is None:
        return None

    c_cam = np.asarray(center_cam, dtype=np.float64)
    R_box_cam = np.asarray(rot_cam, dtype=np.float64)
    if c_cam.shape != (3,) or R_box_cam.shape != (3, 3):
        return None
    if not (np.all(np.isfinite(c_cam)) and np.all(np.isfinite(R_box_cam))):
        return None

    c_room = R_floor @ c_cam
    R_box_room = R_floor @ R_box_cam
    # Ensure exact SO(3) columns via polar SVD in case upstream rotation drifted slightly.
    u, _, vt = np.linalg.svd(R_box_room)
    R_box_room = u @ vt
    if np.linalg.det(R_box_room) < 0:
        u[:, -1] *= -1
        R_box_room = u @ vt

    # Molmo3 outputs size=[W, H, L] where b1 (col 0) is the length axis and b3 (col 2) is width.
    size_clean = [
        max(0.02, abs(float(size[2]))),
        max(0.02, abs(float(size[1]))),
        max(0.02, abs(float(size[0]))),
    ]
    return Box3D(
        id=box_id,
        label=label,
        center=c_room.tolist(),
        size=size_clean,
        rotation=R_box_room.tolist(),
        kind="existing",
        view_index=view_index,
        confidence=float(confidence),
        depth=float(depth) if depth is not None else float(c_cam[2]),
        center_2d=[float(v) for v in center_2d] if center_2d is not None else None,
        mask_rle=mask_rle,
    )


def estimate_floor_y(
    boxes: Sequence[Box3D],
    floor_points_cam: Sequence[Sequence[float]] | None = None,
    R_floor: np.ndarray | None = None,
) -> float:
    """Estimate floor elevation Y in rotated room coordinates so shifting by -y puts floor at y=0."""
    if floor_points_cam and R_floor is not None:
        ys = [float((R_floor @ np.asarray(p, dtype=np.float64))[1]) for p in floor_points_cam]
        if ys:
            return float(np.median(ys))

    floor_standing = {
        "door", "sofa", "couch", "desk", "table", "chair", "cabinet",
        "wardrobe", "shelf", "bookshelf", "bed", "bench", "island", "fridge",
    }
    preferred_y = []
    all_y = []
    for box in boxes:
        ymin, _ = box.y_bounds()
        all_y.append(ymin)
        if any(tok in box.label.lower() for tok in floor_standing):
            preferred_y.append(ymin)
    target = preferred_y or all_y
    if not target:
        return -1.2
    # Lower 20th percentile avoids wall-mounted items dragging floor upward while resisting single outliers.
    return float(np.percentile(target, 20))


def calibrate_scale(raw_span: float, known_meters: float) -> float:
    """Compute uniform metric scale factor s = known_meters / raw_span."""
    if not math.isfinite(raw_span) or raw_span <= 1e-6:
        raise ValueError(f"Measured raw span must be > 0, got {raw_span!r}")
    if not math.isfinite(known_meters) or known_meters <= 0.0:
        raise ValueError(f"Known physical length must be > 0, got {known_meters!r}")
    return float(known_meters / raw_span)


def ray_plane_intersection(
    ray_origin: np.ndarray,
    ray_dir: np.ndarray,
    plane_point: np.ndarray,
    plane_normal: np.ndarray,
) -> np.ndarray | None:
    """Intersect ray (origin + t * dir, t > 0) with plane (point, normal)."""
    denom = float(np.dot(ray_dir, plane_normal))
    if abs(denom) < 1e-6:
        return None
    t = float(np.dot(plane_point - ray_origin, plane_normal) / denom)
    if t <= 1e-4:
        return None
    return ray_origin + t * ray_dir


def measure_pixel_span_3d(
    p1_px: Sequence[float],
    p2_px: Sequence[float],
    intrinsics: CameraIntrinsics,
    R_floor: np.ndarray,
    camera_pos_room: Sequence[float] = (0.0, 1.4, 0.0),
    plane_point_room: Sequence[float] = (0.0, 0.0, 0.0),
    plane_normal_room: Sequence[float] = (0.0, 1.0, 0.0),
) -> float:
    """Intersect two clicked pixels onto a room plane and return 3D Euclidean span."""
    origin = np.asarray(camera_pos_room, dtype=np.float64)
    p_pt = np.asarray(plane_point_room, dtype=np.float64)
    p_nrm = np.asarray(plane_normal_room, dtype=np.float64)
    p_nrm = p_nrm / float(np.linalg.norm(p_nrm))

    pts = []
    for px in (p1_px, p2_px):
        dir_room = R_floor @ intrinsics.ray_dir(float(px[0]), float(px[1]))
        hit = ray_plane_intersection(origin, dir_room, p_pt, p_nrm)
        if hit is None:
            raise ValueError("Calibration click ray is parallel to or behind the reference plane.")
        pts.append(hit)
    span = float(np.linalg.norm(pts[1] - pts[0]))
    if span <= 1e-6:
        raise ValueError("Calibration endpoints are too close together.")
    return span


def apply_scale_to_boxes(boxes: Sequence[Box3D], factor: float) -> list[Box3D]:
    """Scale centers and sizes uniformly by `factor` (preserving orientations and metadata)."""
    if not math.isfinite(factor) or factor <= 0.0:
        raise ValueError(f"Scale factor must be positive, got {factor!r}")
    out: list[Box3D] = []
    for box in boxes:
        out.append(
            Box3D(
                id=box.id,
                label=box.label,
                center=[float(v) * factor for v in box.center],
                size=[float(v) * factor for v in box.size],
                rotation=[list(row) for row in box.rotation],
                kind=box.kind,
                view_index=box.view_index,
                confidence=box.confidence,
                depth=float(box.depth) * factor if box.depth is not None else None,
                center_2d=box.center_2d,
                mask_rle=box.mask_rle,
            )
        )
    return out


def scale_scene_elements(
    boxes: Sequence[Box3D],
    walls: Sequence[WallPlane],
    poses: Sequence[CameraPose],
    door_swings: Sequence[DoorSwing],
    factor: float,
) -> tuple[list[Box3D], list[WallPlane], list[CameraPose], list[DoorSwing]]:
    """Scale boxes, wall planes, camera positions, and door swings uniformly by `factor`."""
    if not math.isfinite(factor) or factor <= 0.0:
        raise ValueError(f"Scale factor must be positive, got {factor!r}")
    scaled_boxes = apply_scale_to_boxes(boxes, factor)
    scaled_walls = [
        WallPlane(
            id=w.id,
            label=w.label,
            normal=list(w.normal),
            point=[float(v) * factor for v in w.point],
            width=float(w.width) * factor,
            height=float(w.height) * factor,
        )
        for w in walls
    ]
    scaled_poses = [
        CameraPose(
            view_index=p.view_index,
            intrinsics=p.intrinsics,
            R_cam_to_room=[list(r) for r in p.R_cam_to_room],
            position_room=[float(v) * factor for v in p.position_room],
            image_name=p.image_name,
        )
        for p in poses
    ]
    scaled_swings = [
        DoorSwing(
            id=d.id,
            label=d.label,
            hinge_xz=[float(d.hinge_xz[0]) * factor, float(d.hinge_xz[1]) * factor],
            radius_m=float(d.radius_m) * factor,
            start_angle_deg=d.start_angle_deg,
            sweep_deg=d.sweep_deg,
            y_min=float(d.y_min) * factor,
            y_max=float(d.y_max) * factor,
        )
        for d in door_swings
    ]
    return scaled_boxes, scaled_walls, scaled_poses, scaled_swings


def solve_rigid_xz(
    src_points_xz: Sequence[Sequence[float]],
    dst_points_xz: Sequence[Sequence[float]],
) -> tuple[np.ndarray, np.ndarray]:
    """Solve optimal 2D SO(2) rigid alignment (R_2x2, t_2) mapping src_xz -> dst_xz."""
    src = np.asarray(src_points_xz, dtype=np.float64)
    dst = np.asarray(dst_points_xz, dtype=np.float64)
    if src.shape != dst.shape or src.ndim != 2 or src.shape[1] != 2:
        raise ValueError("src_points_xz and dst_points_xz must have matching shape (N, 2).")
    if len(src) == 0:
        return np.eye(2, dtype=np.float64), np.zeros(2, dtype=np.float64)
    if len(src) == 1:
        return np.eye(2, dtype=np.float64), dst[0] - src[0]

    src_mean = src.mean(axis=0)
    dst_mean = dst.mean(axis=0)
    H = (src - src_mean).T @ (dst - dst_mean)
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T
    t = dst_mean - R @ src_mean
    return R, t


def transform_box_xz(box: Box3D, R_2x2: np.ndarray, t_xz: np.ndarray, dy: float = 0.0) -> Box3D:
    """Apply an SE(2) XZ rigid transform + vertical offset to a Y-up Box3D."""
    R3 = np.eye(3, dtype=np.float64)
    R3[0, 0], R3[0, 2] = R_2x2[0, 0], R_2x2[0, 1]
    R3[2, 0], R3[2, 2] = R_2x2[1, 0], R_2x2[1, 1]

    c = np.asarray(box.center, dtype=np.float64)
    new_c = R3 @ c
    new_c[0] += float(t_xz[0])
    new_c[1] += float(dy)
    new_c[2] += float(t_xz[1])
    new_rot = R3 @ np.asarray(box.rotation, dtype=np.float64)
    return Box3D(
        id=box.id,
        label=box.label,
        center=new_c.tolist(),
        size=list(box.size),
        rotation=new_rot.tolist(),
        kind=box.kind,
        view_index=box.view_index,
        confidence=box.confidence,
        depth=box.depth,
        center_2d=box.center_2d,
        mask_rle=box.mask_rle,
    )


def merge_multiview_boxes(
    views_boxes: Sequence[Sequence[Box3D]],
    correspondences: dict[int, list[tuple[Sequence[float], Sequence[float]]]] | None = None,
    merge_distance_m: float = 0.55,
) -> tuple[list[Box3D], dict[int, tuple[list[list[float]], list[float]]]]:
    """Align views 1..K into view 0's XZ frame via correspondences or label centroids, then deduplicate."""
    if not views_boxes:
        return [], {}

    merged: list[Box3D] = list(views_boxes[0])
    transforms: dict[int, tuple[list[list[float]], list[float]]] = {
        0: ([[1.0, 0.0], [0.0, 1.0]], [0.0, 0.0])
    }

    for v_idx in range(1, len(views_boxes)):
        view_items = list(views_boxes[v_idx])
        if not view_items:
            transforms[v_idx] = ([[1.0, 0.0], [0.0, 1.0]], [0.0, 0.0])
            continue

        R2 = np.eye(2, dtype=np.float64)
        t2 = np.zeros(2, dtype=np.float64)
        pairs = (correspondences or {}).get(v_idx)
        if pairs:
            src_xz = [[float(s[0]), float(s[2])] for s, _ in pairs]
            dst_xz = [[float(d[0]), float(d[2])] for _, d in pairs]
            R2, t2 = solve_rigid_xz(src_xz, dst_xz)
        else:
            # Match shared object labels (unique in both views) to align overlapping angles.
            by_label_0: dict[str, list[Box3D]] = {}
            for b in merged:
                by_label_0.setdefault(b.label.lower().strip(), []).append(b)
            by_label_v: dict[str, list[Box3D]] = {}
            for b in view_items:
                by_label_v.setdefault(b.label.lower().strip(), []).append(b)
            matched_pairs: list[tuple[Box3D, Box3D]] = []
            for b in view_items:
                lbl = b.label.lower().strip()
                cands = by_label_0.get(lbl, [])
                if len(cands) == 1 and len(by_label_v.get(lbl, [])) == 1:
                    matched_pairs.append((b, cands[0]))
            if len(matched_pairs) >= 2:
                src_pts = [[b_src.center[0], b_src.center[2]] for b_src, _ in matched_pairs]
                dst_pts = [[b_dst.center[0], b_dst.center[2]] for _, b_dst in matched_pairs]
                R2, t2 = solve_rigid_xz(src_pts, dst_pts)
            elif len(matched_pairs) == 1:
                b_src, b_dst = matched_pairs[0]
                R_s = np.asarray(b_src.rotation, dtype=np.float64)
                R_d = np.asarray(b_dst.rotation, dtype=np.float64)
                yaw_s = math.atan2(R_s[2, 0], R_s[0, 0])
                yaw_d = math.atan2(R_d[2, 0], R_d[0, 0])
                c_s = np.array([b_src.center[0], b_src.center[2]], dtype=np.float64)
                c_d = np.array([b_dst.center[0], b_dst.center[2]], dtype=np.float64)
                best_score = float("inf")
                for dyaw in (yaw_d - yaw_s, yaw_d - yaw_s + math.pi):
                    c, s = math.cos(dyaw), math.sin(dyaw)
                    R_cand = np.array([[c, -s], [s, c]], dtype=np.float64)
                    t_cand = c_d - R_cand @ c_s
                    # Score candidate yaw by sum of nearest same-label box distances (favoring aligned camera forward).
                    score = 0.0
                    for item in view_items:
                        p_a = R_cand @ np.array([item.center[0], item.center[2]]) + t_cand
                        same = by_label_0.get(item.label.lower().strip(), [])
                        if same:
                            score += min(float(np.linalg.norm(p_a - np.array([ex.center[0], ex.center[2]]))) for ex in same)
                    if score < best_score:
                        best_score = score
                        R2, t2 = R_cand, t_cand

        transforms[v_idx] = (R2.tolist(), t2.tolist())
        for b in view_items:
            aligned = transform_box_xz(b, R2, t2)
            # Deduplicate same-label boxes whose footprints overlap or sit close together.
            matched_idx = None
            best_dist = float("inf")
            for idx, existing in enumerate(merged):
                if existing.label.lower().strip() != aligned.label.lower().strip():
                    continue
                d_xz = math.hypot(
                    existing.center[0] - aligned.center[0],
                    existing.center[2] - aligned.center[2],
                )
                poly_dist, _, _ = polygon_distance_2d(existing.xz_polygon(), aligned.xz_polygon())
                if (poly_dist <= 0.08 or d_xz <= merge_distance_m) and d_xz < best_dist:
                    best_dist = d_xz
                    matched_idx = idx
            if matched_idx is None:
                merged.append(aligned)
            else:
                # Blend position/size weighted by confidence while retaining sharper orientation.
                ex = merged[matched_idx]
                w0 = max(ex.confidence, 0.1)
                w1 = max(aligned.confidence, 0.1)
                wt = w0 + w1
                if (ex.mask_rle is None and aligned.mask_rle is not None) or (
                    bool(ex.mask_rle) == bool(aligned.mask_rle) and w1 > w0
                ):
                    primary = aligned
                else:
                    primary = ex
                merged[matched_idx] = Box3D(
                    id=ex.id,
                    label=ex.label,
                    center=[(ex.center[k] * w0 + aligned.center[k] * w1) / wt for k in range(3)],
                    size=[(ex.size[k] * w0 + aligned.size[k] * w1) / wt for k in range(3)],
                    rotation=ex.rotation if w0 >= w1 else aligned.rotation,
                    kind=ex.kind,
                    view_index=primary.view_index,
                    confidence=max(ex.confidence, aligned.confidence),
                    depth=primary.depth,
                    center_2d=primary.center_2d,
                    mask_rle=primary.mask_rle,
                )
    return merged, transforms


def convex_hull_2d(points: np.ndarray) -> np.ndarray:
    """Andrew's monotone chain 2D convex hull returning CCW unique vertices (M, 2)."""
    pts = np.unique(np.round(points, 8), axis=0)
    if len(pts) <= 2:
        return pts
    order = np.lexsort((pts[:, 1], pts[:, 0]))
    pts = pts[order]

    def cross(o: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
        return float((a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]))

    lower: list[np.ndarray] = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 1e-9:
            lower.pop()
        lower.append(p)
    upper: list[np.ndarray] = []
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 1e-9:
            upper.pop()
        upper.append(p)
    return np.array(lower[:-1] + upper[:-1], dtype=np.float64)


def _point_in_convex_poly(pt: np.ndarray, poly: np.ndarray) -> bool:
    if len(poly) < 3:
        return False
    n = len(poly)
    for i in range(n):
        a, b = poly[i], poly[(i + 1) % n]
        cross = (b[0] - a[0]) * (pt[1] - a[1]) - (b[1] - a[1]) * (pt[0] - a[0])
        if cross < -1e-9:
            return False
    return True


def _closest_point_on_segment(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> tuple[float, np.ndarray]:
    ab = b - a
    denom = float(np.dot(ab, ab))
    if denom <= 1e-12:
        return float(np.linalg.norm(p - a)), a.copy()
    t = max(0.0, min(1.0, float(np.dot(p - a, ab) / denom)))
    proj = a + t * ab
    return float(np.linalg.norm(p - proj)), proj


def _segments_intersect(a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray) -> bool:
    def orient(p: np.ndarray, q: np.ndarray, r: np.ndarray) -> float:
        return float((q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0]))

    def on_seg(p: np.ndarray, q: np.ndarray, r: np.ndarray) -> bool:
        return (
            min(p[0], r[0]) - 1e-9 <= q[0] <= max(p[0], r[0]) + 1e-9
            and min(p[1], r[1]) - 1e-9 <= q[1] <= max(p[1], r[1]) + 1e-9
        )

    o1 = orient(a, b, c)
    o2 = orient(a, b, d)
    o3 = orient(c, d, a)
    o4 = orient(c, d, b)
    if (o1 > 1e-9 and o2 < -1e-9 or o1 < -1e-9 and o2 > 1e-9) and (
        o3 > 1e-9 and o4 < -1e-9 or o3 < -1e-9 and o4 > 1e-9
    ):
        return True
    if abs(o1) <= 1e-9 and on_seg(a, c, b):
        return True
    if abs(o2) <= 1e-9 and on_seg(a, d, b):
        return True
    if abs(o3) <= 1e-9 and on_seg(c, a, d):
        return True
    if abs(o4) <= 1e-9 and on_seg(c, b, d):
        return True
    return False


def _segment_distance(a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    if _segments_intersect(a, b, c, d):
        mid = 0.5 * (a + b)
        return 0.0, mid, mid
    candidates = []
    d1, p1 = _closest_point_on_segment(a, c, d)
    candidates.append((d1, a, p1))
    d2, p2 = _closest_point_on_segment(b, c, d)
    candidates.append((d2, b, p2))
    d3, p3 = _closest_point_on_segment(c, a, b)
    candidates.append((d3, p3, c))
    d4, p4 = _closest_point_on_segment(d, a, b)
    candidates.append((d4, p4, d))
    return min(candidates, key=lambda x: x[0])


def _sat_penetration(poly_a: np.ndarray, poly_b: np.ndarray) -> float | None:
    """Return minimum penetration depth if convex polygons intersect, else None."""
    if len(poly_a) < 3 or len(poly_b) < 3:
        return None
    min_overlap = float("inf")
    for poly in (poly_a, poly_b):
        n = len(poly)
        for i in range(n):
            edge = poly[(i + 1) % n] - poly[i]
            axis = np.array([-edge[1], edge[0]], dtype=np.float64)
            norm = float(np.linalg.norm(axis))
            if norm < 1e-12:
                continue
            axis /= norm
            proj_a = poly_a @ axis
            proj_b = poly_b @ axis
            overlap = min(float(proj_a.max()), float(proj_b.max())) - max(float(proj_a.min()), float(proj_b.min()))
            if overlap <= -1e-9:
                return None
            min_overlap = min(min_overlap, max(0.0, overlap))
    return min_overlap


def polygon_distance_2d(
    poly_a: np.ndarray, poly_b: np.ndarray
) -> tuple[float, np.ndarray, np.ndarray]:
    """Exact signed XZ distance between convex polygons (<0 means overlap, >0 clearance)."""
    penetration = _sat_penetration(poly_a, poly_b)
    if penetration is not None:
        ca = poly_a.mean(axis=0)
        cb = poly_b.mean(axis=0)
        return -penetration, ca, cb

    best_d = float("inf")
    best_a = poly_a[0]
    best_b = poly_b[0]
    na, nb = len(poly_a), len(poly_b)
    for i in range(na):
        a1, a2 = poly_a[i], poly_a[(i + 1) % na]
        for j in range(nb):
            b1, b2 = poly_b[j], poly_b[(j + 1) % nb]
            d, pa, pb = _segment_distance(a1, a2, b1, b2)
            if d < best_d:
                best_d, best_a, best_b = d, pa, pb
    return float(best_d), best_a, best_b


def _angle_in_sector(angle_rad: float, start_deg: float, sweep_deg: float) -> bool:
    if abs(sweep_deg) >= 360.0 - 1e-6:
        return True
    a_deg = math.degrees(angle_rad)
    if sweep_deg >= 0.0:
        rel = (a_deg - start_deg) % 360.0
        return rel <= sweep_deg + 1e-6
    rel = (start_deg - a_deg) % 360.0
    return rel <= (-sweep_deg) + 1e-6


def _point_in_sector(pt: np.ndarray, hinge: np.ndarray, radius: float, start_deg: float, sweep_deg: float) -> bool:
    v = pt - hinge
    r = float(np.linalg.norm(v))
    if r > radius + 1e-9:
        return False
    if r <= 1e-9:
        return True
    return _angle_in_sector(math.atan2(v[1], v[0]), start_deg, sweep_deg)


def _segment_intersects_arc(
    a: np.ndarray, b: np.ndarray, center: np.ndarray, radius: float, start_deg: float, sweep_deg: float
) -> bool:
    d = b - a
    f = a - center
    qa = float(np.dot(d, d))
    if qa <= 1e-12:
        return False
    qb = 2.0 * float(np.dot(f, d))
    qc = float(np.dot(f, f) - radius * radius)
    disc = qb * qb - 4.0 * qa * qc
    if disc < -1e-9:
        return False
    disc = max(0.0, disc)
    sqrt_d = math.sqrt(disc)
    for t in ((-qb - sqrt_d) / (2.0 * qa), (-qb + sqrt_d) / (2.0 * qa)):
        if -1e-7 <= t <= 1.0 + 1e-7:
            t_clamped = max(0.0, min(1.0, t))
            hit = a + t_clamped * d
            ang = math.atan2(hit[1] - center[1], hit[0] - center[0])
            if _angle_in_sector(ang, start_deg, sweep_deg):
                return True
    return False


def _segment_to_arc_distance(
    a: np.ndarray, b: np.ndarray, center: np.ndarray, radius: float, start_deg: float, sweep_deg: float
) -> tuple[float, np.ndarray, np.ndarray]:
    """Minimum distance between segment [a, b] and circular arc."""
    if _segment_intersects_arc(a, b, center, radius, start_deg, sweep_deg):
        mid = 0.5 * (a + b)
        return 0.0, mid, mid

    # Closest point on segment to center; if its ray hits the arc, that minimizes distance to the arc.
    _, q = _closest_point_on_segment(center, a, b)
    v = q - center
    r_q = float(np.linalg.norm(v))
    best = (float("inf"), a, center)
    if r_q > 1e-9:
        ang = math.atan2(v[1], v[0])
        if _angle_in_sector(ang, start_deg, sweep_deg):
            arc_pt = center + (radius / r_q) * v
            d_ray = abs(r_q - radius)
            best = (d_ray, q, arc_pt)

    # Also test segment endpoints projected onto arc + arc endpoints projected onto segment.
    for end_pt in (a, b):
        ve = end_pt - center
        re = float(np.linalg.norm(ve))
        if re > 1e-9 and _angle_in_sector(math.atan2(ve[1], ve[0]), start_deg, sweep_deg):
            arc_pt = center + (radius / re) * ve
            d_end = float(np.linalg.norm(end_pt - arc_pt))
            if d_end < best[0]:
                best = (d_end, end_pt, arc_pt)

    t0 = math.radians(start_deg)
    t1 = math.radians(start_deg + sweep_deg)
    for ang in (t0, t1):
        arc_end = center + radius * np.array([math.cos(ang), math.sin(ang)], dtype=np.float64)
        d_seg, p_seg = _closest_point_on_segment(arc_end, a, b)
        if d_seg < best[0]:
            best = (d_seg, p_seg, arc_end)
    return best


def polygon_to_door_swing_distance(
    poly: np.ndarray, door: DoorSwing
) -> tuple[float, np.ndarray, np.ndarray]:
    """Exact XZ clearance between convex polygon and circular door-swing sector (0 if intersecting)."""
    hinge = np.asarray(door.hinge_xz, dtype=np.float64)
    r = float(door.radius_m)
    t0 = math.radians(door.start_angle_deg)
    t1 = math.radians(door.start_angle_deg + door.sweep_deg)
    tip0 = hinge + r * np.array([math.cos(t0), math.sin(t0)], dtype=np.float64)
    tip1 = hinge + r * np.array([math.cos(t1), math.sin(t1)], dtype=np.float64)
    mid_ang = math.radians(door.start_angle_deg + 0.5 * door.sweep_deg)
    arc_mid = hinge + r * np.array([math.cos(mid_ang), math.sin(mid_ang)], dtype=np.float64)

    # Containment tests
    if _point_in_convex_poly(hinge, poly) or _point_in_convex_poly(tip0, poly) or _point_in_convex_poly(tip1, poly) or _point_in_convex_poly(arc_mid, poly):
        return 0.0, hinge, hinge
    for v in poly:
        if _point_in_sector(v, hinge, r, door.start_angle_deg, door.sweep_deg):
            return 0.0, v, v

    n = len(poly)
    for i in range(n):
        a, b = poly[i], poly[(i + 1) % n]
        if _segments_intersect(a, b, hinge, tip0) or _segments_intersect(a, b, hinge, tip1):
            mid = 0.5 * (a + b)
            return 0.0, mid, mid
        if _segment_intersects_arc(a, b, hinge, r, door.start_angle_deg, door.sweep_deg):
            mid = 0.5 * (a + b)
            return 0.0, mid, mid

    # Non-intersecting: minimum distance to the two radial edges and the circular arc.
    best: tuple[float, np.ndarray, np.ndarray] = (float("inf"), poly[0], hinge)
    for i in range(n):
        a, b = poly[i], poly[(i + 1) % n]
        for seg in ((hinge, tip0), (hinge, tip1)):
            d, pa, pb = _segment_distance(a, b, seg[0], seg[1])
            if d < best[0]:
                best = (d, pa, pb)
        d_arc, pa_arc, pb_arc = _segment_to_arc_distance(a, b, hinge, r, door.start_angle_deg, door.sweep_deg)
        if d_arc < best[0]:
            best = (d_arc, pa_arc, pb_arc)
    return best


def evaluate_clearances(
    boxes: Sequence[Box3D],
    door_swings: Sequence[DoorSwing] = (),
    walkway_threshold_m: float = WALKWAY_THRESHOLD_M,
    tolerance_m: float = TOLERANCE_MARGIN_M,
) -> list[ClearanceAlert]:
    """Check candidate items against existing items (and door swings) for collisions and narrow walkways."""
    candidates = [b for b in boxes if b.kind == "candidate"]
    obstacles = [b for b in boxes if b.kind != "candidate"]
    if not candidates:
        candidates = list(boxes)

    alerts: list[ClearanceAlert] = []
    checked_pairs: set[tuple[str, str]] = set()

    for cand in candidates:
        poly_c = cand.xz_polygon()
        cy_min, cy_max = cand.y_bounds()

        # Check candidate against existing furniture AND other candidates.
        for other in obstacles + [b for b in candidates if b.id != cand.id]:
            pair_key = tuple(sorted((cand.id, other.id)))
            if pair_key in checked_pairs:
                continue
            checked_pairs.add(pair_key)

            oy_min, oy_max = other.y_bounds()
            y_gap = max(cy_min - oy_max, oy_min - cy_max)
            if y_gap > tolerance_m:
                # Stacked/non-overlapping vertically (e.g. high wall cabinet above low table): ignore collision.
                continue

            poly_o = other.xz_polygon()
            dist, pt_a, pt_b = polygon_distance_2d(poly_c, poly_o)

            within_tol = (
                abs(dist) <= tolerance_m
                or abs(dist - walkway_threshold_m) <= tolerance_m
            )

            if dist <= 0.0:
                coll_tol = abs(dist) <= tolerance_m
                tol_note = f" (within ±{tolerance_m*100:.0f} cm tolerance)" if coll_tol else ""
                alerts.append(
                    ClearanceAlert(
                        kind="collision",
                        severity="red",
                        source_id=cand.id,
                        source_label=cand.label,
                        target_id=other.id,
                        target_label=other.label,
                        clearance_m=dist,
                        threshold_m=0.0,
                        within_5cm_tolerance=coll_tol,
                        message=(
                            f"Collision: {cand.label} overlaps {other.label} by "
                            f"{abs(dist):.2f} m{tol_note}."
                        ),
                        point_a_xz=pt_a.tolist(),
                        point_b_xz=pt_b.tolist(),
                    )
                )
            elif dist < tolerance_m:
                alerts.append(
                    ClearanceAlert(
                        kind="tight_clearance",
                        severity="red",
                        source_id=cand.id,
                        source_label=cand.label,
                        target_id=other.id,
                        target_label=other.label,
                        clearance_m=dist,
                        threshold_m=tolerance_m,
                        within_5cm_tolerance=True,
                        message=(
                            f"Tight clearance: {cand.label} is only {dist:.2f} m from {other.label} "
                            f"(within ±{tolerance_m*100:.0f} cm estimation tolerance)."
                        ),
                        point_a_xz=pt_a.tolist(),
                        point_b_xz=pt_b.tolist(),
                    )
                )
            elif dist < walkway_threshold_m:
                tol_note = (
                    f" (within ±{tolerance_m*100:.0f} cm of {walkway_threshold_m:.2f} m threshold)"
                    if within_tol
                    else ""
                )
                alerts.append(
                    ClearanceAlert(
                        kind="narrow_walkway",
                        severity="amber",
                        source_id=cand.id,
                        source_label=cand.label,
                        target_id=other.id,
                        target_label=other.label,
                        clearance_m=dist,
                        threshold_m=walkway_threshold_m,
                        within_5cm_tolerance=within_tol,
                        message=(
                            f"Narrow walkway: {dist:.2f} m clearance between {cand.label} and "
                            f"{other.label} (< {walkway_threshold_m:.2f} m){tol_note}."
                        ),
                        point_a_xz=pt_a.tolist(),
                        point_b_xz=pt_b.tolist(),
                    )
                )

        # Check candidate against door swings.
        for door in door_swings:
            if cy_max < door.y_min - tolerance_m or cy_min > door.y_max + tolerance_m:
                continue
            dist, pt_a, pt_b = polygon_to_door_swing_distance(poly_c, door)
            if dist <= tolerance_m:
                within_tol = dist > 0.0
                alerts.append(
                    ClearanceAlert(
                        kind="door_collision",
                        severity="red",
                        source_id=cand.id,
                        source_label=cand.label,
                        target_id=door.id,
                        target_label=door.label,
                        clearance_m=dist,
                        threshold_m=tolerance_m,
                        within_5cm_tolerance=within_tol,
                        message=(
                            f"Door collision: {cand.label} intersects {door.label} "
                            f"({door.radius_m:.2f} m sweep, clearance {dist:.2f} m, ±{tolerance_m*100:.0f} cm tolerance)."
                        ),
                        point_a_xz=pt_a.tolist(),
                        point_b_xz=pt_b.tolist(),
                    )
                )

    severity_rank = {"red": 0, "amber": 1}
    alerts.sort(key=lambda a: (severity_rank.get(a.severity, 2), a.clearance_m))
    return alerts


def infer_door_swing_from_box(door_box: Box3D, swing_radius_m: float | None = None, sweep_deg: float = 90.0) -> DoorSwing:
    """Create a default DoorSwing anchored at one edge of a detected door Box3D."""
    poly = door_box.xz_polygon()
    # Find the longest horizontal edge of the door footprint in XZ.
    best_len = 0.0
    hinge = poly[0]
    other = poly[min(1, len(poly) - 1)]
    for i in range(len(poly)):
        a, b = poly[i], poly[(i + 1) % len(poly)]
        seg_len = float(np.linalg.norm(b - a))
        if seg_len > best_len:
            best_len = seg_len
            hinge, other = a, b
    radius = float(swing_radius_m) if swing_radius_m and swing_radius_m > 0 else max(best_len, 0.75)
    start_angle = math.degrees(math.atan2(other[1] - hinge[1], other[0] - hinge[0]))
    _, ymax = door_box.y_bounds()
    return DoorSwing(
        id=f"swing_{door_box.id}",
        label=f"{door_box.label} swing",
        hinge_xz=[float(hinge[0]), float(hinge[1])],
        radius_m=round(radius, 4),
        start_angle_deg=round(start_angle, 2),
        sweep_deg=float(sweep_deg),
        y_min=0.0,
        y_max=max(DEFAULT_DOOR_HEIGHT_M, ymax),
    )


def infer_walls_from_normals(
    wall_points_cam: Sequence[tuple[Sequence[float], Sequence[float]]],
    R_floor: np.ndarray,
    floor_y: float,
    scale: float = 1.0,
) -> list[WallPlane]:
    """Cluster wall surface points+normals in room coordinates into vertical WallPlanes."""
    if not wall_points_cam:
        return []
    clusters: list[tuple[np.ndarray, list[np.ndarray]]] = []
    for pt_cam, n_cam in wall_points_cam:
        n_room = R_floor @ np.asarray(n_cam, dtype=np.float64)
        n_xz = np.array([n_room[0], 0.0, n_room[2]], dtype=np.float64)
        norm_xz = float(np.linalg.norm(n_xz))
        if norm_xz < 0.35:
            continue
        n_xz /= norm_xz
        pt_room = (R_floor @ np.asarray(pt_cam, dtype=np.float64) - np.array([0.0, floor_y, 0.0])) * scale

        placed = False
        for idx, (c_nrm, pts) in enumerate(clusters):
            if float(np.dot(c_nrm, n_xz)) > 0.90:
                pts.append(pt_room)
                avg_n = c_nrm * (len(pts) - 1) + n_xz
                clusters[idx] = (avg_n / float(np.linalg.norm(avg_n)), pts)
                placed = True
                break
        if not placed:
            clusters.append((n_xz, [pt_room]))

    walls: list[WallPlane] = []
    for i, (n_xz, pts) in enumerate(clusters):
        arr = np.stack(pts, axis=0)
        mean_pt = arr.mean(axis=0)
        tangent = np.array([-n_xz[2], 0.0, n_xz[0]], dtype=np.float64)
        span = float(np.ptp(arr @ tangent)) if len(arr) > 1 else 3.5
        walls.append(
            WallPlane(
                id=f"wall_{i + 1}",
                label=f"Wall {i + 1}",
                normal=n_xz.tolist(),
                point=[float(mean_pt[0]), 0.0, float(mean_pt[2])],
                width=max(2.5, span + 1.0),
                height=2.6,
            )
        )
    return walls


# ---------------------------------------------------------------------------
# RoomTwin metric calibration and anchor/room YAML bridge
# ---------------------------------------------------------------------------

_ENTITY_ID_RE = re.compile(r"^[a-z0-9_]+\.[a-z0-9_]+$")
_ICON_RE = re.compile(r"^[\w-]+:[\w-]+$")
_LIGHT_TOKENS = ("lamp", "light", "chandelier", "sconce", "pendant", "strip", "bulb", "lantern")
_YAML_SPECIAL_RE = re.compile(r"[:#\[\]{}&*!|>'\"%@`,\n\r]")


@dataclass
class RoomTwinCalibration:
    """Metric calibration bridging RoomScale Y-up room space and RoomTwin capture/room space."""

    scale: float
    up: list[float]
    floor: float
    ceiling_cut: float | None = None
    coordinate_frame: str = "room"  # "room" | "capture"
    room_bounds_m: dict[str, list[float]] = field(default_factory=dict)
    calibration_mode: str = "uncalibrated"
    raw_span: float | None = None
    known_meters: float | None = None
    R_cam_to_room: list[list[float]] | None = None
    camera_position_room: list[float] | None = None

    def _transform_capture_point(self, pt: Sequence[float], *, to_capture: bool) -> list[float]:
        p = np.asarray(pt, dtype=np.float64)
        if self.R_cam_to_room is None or self.camera_position_room is None:
            return (p / self.scale if to_capture else p * self.scale).tolist()
        R = np.asarray(self.R_cam_to_room, dtype=np.float64)
        cam = np.asarray(self.camera_position_room, dtype=np.float64)
        if to_capture:
            return (R.T @ ((p - cam) / self.scale)).tolist()
        return (R @ (p * self.scale) + cam).tolist()

    def room_to_capture_point(self, pt_room: Sequence[float]) -> list[float]:
        """Convert a metric Y-up room point into raw view-0 capture coordinates."""
        return self._transform_capture_point(pt_room, to_capture=True)

    def capture_to_room_point(self, pt_capture: Sequence[float]) -> list[float]:
        """Convert a raw view-0 capture point into metric Y-up room coordinates."""
        return self._transform_capture_point(pt_capture, to_capture=False)

    def to_export_point(self, pt_room: Sequence[float]) -> list[float]:
        """Project a metric room point into this calibration's configured RoomTwin frame."""
        if self.coordinate_frame == "capture":
            return self.room_to_capture_point(pt_room)
        return [float(v) for v in pt_room]

    def to_dict(self) -> dict[str, Any]:
        return {
            "scale": round(float(self.scale), 6),
            "up": [round(float(v), 4) for v in self.up],
            "floor": round(float(self.floor), 4),
            "ceiling_cut": round(float(self.ceiling_cut), 4) if self.ceiling_cut is not None else None,
            "coordinate_frame": self.coordinate_frame,
            "room_bounds_m": self.room_bounds_m,
            "calibration_mode": self.calibration_mode,
            "raw_span": round(float(self.raw_span), 4) if self.raw_span is not None else None,
            "known_meters": round(float(self.known_meters), 4) if self.known_meters is not None else None,
        }


def _room_bounds_from_elements(
    boxes: Sequence[Box3D],
    walls: Sequence[WallPlane],
    poses: Sequence[CameraPose],
) -> tuple[np.ndarray, np.ndarray]:
    """Return (min_xyz, max_xyz) bounds across boxes, walls, and camera poses."""
    pts: list[np.ndarray] = []
    for box in boxes:
        pts.append(box.corners())
    for wall in walls:
        n = np.asarray([wall.normal[0], 0.0, wall.normal[2]], dtype=np.float64)
        nrm = float(np.linalg.norm(n)) or 1.0
        t = np.array([-n[2] / nrm, 0.0, n[0] / nrm], dtype=np.float64)
        p = np.asarray(wall.point, dtype=np.float64)
        hw = float(wall.width) * 0.5
        h = float(wall.height)
        pts.append(
            np.array(
                [
                    [p[0] - t[0] * hw, 0.0, p[2] - t[2] * hw],
                    [p[0] + t[0] * hw, h, p[2] + t[2] * hw],
                ],
                dtype=np.float64,
            )
        )
    for pose in poses:
        pts.append(np.asarray([pose.position_room], dtype=np.float64))
    if not pts:
        return np.array([-2.0, 0.0, -4.0], dtype=np.float64), np.array([2.0, 2.6, 0.0], dtype=np.float64)
    stacked = np.vstack(pts)
    return stacked.min(axis=0), stacked.max(axis=0)


def compute_roomtwin_calibration(
    boxes: Sequence[Box3D] = (),
    walls: Sequence[WallPlane] = (),
    camera_poses: Sequence[CameraPose] = (),
    scale: float = 1.0,
    calibration_meta: dict[str, Any] | None = None,
    coordinate_frame: str = "room",
    ceiling_cut: float | None = None,
) -> RoomTwinCalibration:
    """Build a RoomTwin-compatible metric calibration (up, floor, ceiling_cut, bounds)."""
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError(f"Calibration scale must be positive, got {scale!r}")
    if coordinate_frame not in ("room", "capture"):
        raise ValueError(f"coordinate_frame must be 'room' or 'capture', got {coordinate_frame!r}")

    bmin, bmax = _room_bounds_from_elements(boxes, walls, camera_poses)
    bounds_dict = {
        "min": [round(float(v), 4) for v in bmin.tolist()],
        "max": [round(float(v), 4) for v in bmax.tolist()],
        "size": [round(float(v), 4) for v in (bmax - bmin).tolist()],
    }

    pose0 = camera_poses[0] if camera_poses else None
    R0 = pose0.R_cam_to_room if pose0 is not None else None
    cam0 = pose0.position_room if pose0 is not None else None

    if coordinate_frame == "capture" and pose0 is not None:
        R_mat = np.asarray(pose0.R_cam_to_room, dtype=np.float64)
        up_vec = R_mat.T @ np.array([0.0, 1.0, 0.0], dtype=np.float64)
        up_norm = float(np.linalg.norm(up_vec))
        up_list = (up_vec / up_norm).tolist() if up_norm > 1e-6 else [0.0, -1.0, 0.0]
        # RoomTwin rotates capture by quaternion(up -> +Y) then shifts by (0, -floor, 0).
        # Dot(up, p_cap_floor) equals -cam0.y / scale, so setting floor = -cam0.y / scale
        # aligns the floor plane exactly to y = 0 in RoomTwin.
        floor_val = -float(pose0.position_room[1]) / float(scale)
        unit_scale = 1.0 / float(scale)
    else:
        up_list = [0.0, 1.0, 0.0]
        floor_val = 0.0
        unit_scale = 1.0

    if ceiling_cut is not None:
        if not math.isfinite(ceiling_cut) or ceiling_cut < 0.0:
            raise ValueError(f"ceiling_cut must be >= 0, got {ceiling_cut!r}")
        eff_ceiling = float(ceiling_cut)
    else:
        wall_h = max((float(w.height) for w in walls), default=0.0)
        box_h = max((b.y_bounds()[1] for b in boxes), default=0.0)
        inferred_m = max(wall_h, box_h + 0.05) if walls else max(box_h + 0.35, DEFAULT_CEILING_HEIGHT_M)
        eff_ceiling = round(inferred_m * unit_scale, 4)

    meta = calibration_meta or {}
    return RoomTwinCalibration(
        scale=float(scale),
        up=[round(float(v), 4) for v in up_list],
        floor=round(float(floor_val), 4),
        ceiling_cut=round(float(eff_ceiling), 4),
        coordinate_frame=coordinate_frame,
        room_bounds_m=bounds_dict,
        calibration_mode=str(meta.get("mode", "uncalibrated")),
        raw_span=float(meta["raw_span"]) if meta.get("raw_span") is not None else None,
        known_meters=float(meta["known_meters"]) if meta.get("known_meters") is not None else None,
        R_cam_to_room=R0,
        camera_position_room=cam0,
    )


def _slugify_object_id(label: str, domain: str, used: set[str]) -> str:
    """Produce a unique Home Assistant entity id matching ^[a-z0-9_]+\\.[a-z0-9_]+$."""
    slug = re.sub(r"[^a-z0-9]+", "_", label.lower()).strip("_")
    if not slug:
        slug = "item"
    candidate = f"{domain}.{slug}"
    suffix = 2
    while candidate in used:
        candidate = f"{domain}.{slug}_{suffix}"
        suffix += 1
    used.add(candidate)
    return candidate


def _classify_box_for_roomtwin(
    box: Box3D,
    used_entities: set[str],
    entity_map: dict[str, str] | None = None,
) -> tuple[str, str, str]:
    """Return (kind: 'light'|'pin', entity_id, mdi_icon) for a detected RoomScale box."""
    low = box.label.lower().strip()
    override = None
    if entity_map:
        override = entity_map.get(box.id) or entity_map.get(box.label) or entity_map.get(low)
    if override is not None:
        if not _ENTITY_ID_RE.match(override):
            raise ValueError(f"Invalid Home Assistant entity id override {override!r}.")
        used_entities.add(override)
        domain = override.split(".", 1)[0]
        kind = "light" if domain == "light" else "pin"
        icon = "mdi:lamp" if kind == "light" else "mdi:cube-outline"
        return kind, override, icon

    if any(tok in low for tok in _LIGHT_TOKENS):
        icon = "mdi:ceiling-light" if box.center[1] >= 1.8 else "mdi:lamp"
        return "light", _slugify_object_id(box.label, "light", used_entities), icon
    if "door" in low:
        return "pin", _slugify_object_id(box.label, "binary_sensor", used_entities), "mdi:door"
    if "window" in low:
        return "pin", _slugify_object_id(box.label, "binary_sensor", used_entities), "mdi:window-closed"
    if any(tok in low for tok in ("tv", "television", "monitor", "screen")):
        return "pin", _slugify_object_id(box.label, "media_player", used_entities), "mdi:television"
    if any(tok in low for tok in ("speaker", "radio", "stereo")):
        return "pin", _slugify_object_id(box.label, "media_player", used_entities), "mdi:speaker"
    if any(tok in low for tok in ("heater", "radiator", "thermostat")):
        return "pin", _slugify_object_id(box.label, "climate", used_entities), "mdi:thermostat"
    if "fan" in low:
        return "pin", _slugify_object_id(box.label, "fan", used_entities), "mdi:fan"

    furniture_icons = {
        "sofa": "mdi:sofa",
        "couch": "mdi:sofa",
        "bed": "mdi:bed",
        "desk": "mdi:desk",
        "table": "mdi:table-furniture",
        "chair": "mdi:chair-rolling",
        "shelf": "mdi:bookshelf",
        "bookcase": "mdi:bookshelf",
        "bookshelf": "mdi:bookshelf",
        "wardrobe": "mdi:wardrobe",
        "cabinet": "mdi:cupboard",
        "fridge": "mdi:fridge",
    }
    icon = next((ic for tok, ic in furniture_icons.items() if tok in low), "mdi:cube-outline")
    return "pin", _slugify_object_id(box.label, "sensor", used_entities), icon


def _validate_splat_url(splat: str) -> str:
    cleaned = splat.strip()
    if not cleaned:
        raise ValueError("splat URL must be non-empty.")
    path_only = cleaned.split("?", 1)[0].split("#", 1)[0]
    ext = path_only.rsplit(".", 1)[-1].lower() if "." in path_only.rsplit("/", 1)[-1] else ""
    if ext not in ROOMTWIN_SPLAT_EXTENSIONS:
        allowed = ", ".join(f".{e}" for e in ROOMTWIN_SPLAT_EXTENSIONS)
        raise ValueError(f"splat must end in one of {allowed}, got {splat!r}")
    return cleaned


def _round_vec3(vec: Sequence[float]) -> list[float]:
    return [round(float(vec[0]), 4), round(float(vec[1]), 4), round(float(vec[2]), 4)]


def build_roomtwin_config(
    boxes: Sequence[Box3D],
    walls: Sequence[WallPlane] = (),
    camera_poses: Sequence[CameraPose] = (),
    scale: float = 1.0,
    splat: str = "/local/roomtwin/room.spz",
    calibration_meta: dict[str, Any] | None = None,
    coordinate_frame: str = "room",
    ceiling_cut: float | None = None,
    include_candidates: bool = False,
    entity_map: dict[str, str] | None = None,
) -> tuple[dict[str, Any], RoomTwinCalibration]:
    """Build a strictly valid RoomTwin card config dict plus its RoomTwinCalibration bridge."""
    splat_clean = _validate_splat_url(splat)
    calib = compute_roomtwin_calibration(
        boxes=boxes,
        walls=walls,
        camera_poses=camera_poses,
        scale=scale,
        calibration_meta=calibration_meta,
        coordinate_frame=coordinate_frame,
        ceiling_cut=ceiling_cut,
    )

    bmin = np.asarray(calib.room_bounds_m["min"], dtype=np.float64)
    bmax = np.asarray(calib.room_bounds_m["max"], dtype=np.float64)
    room_center = 0.5 * (bmin + bmax)
    room_extent = max(1.5, float(np.linalg.norm(bmax - bmin)))
    unit_scale = (1.0 / calib.scale) if coordinate_frame == "capture" else 1.0

    used_entities: set[str] = set()
    lights: list[dict[str, Any]] = []
    pins: list[dict[str, Any]] = []

    for box in boxes:
        if box.kind == "candidate" and not include_candidates:
            continue
        kind, entity, icon = _classify_box_for_roomtwin(box, used_entities, entity_map=entity_map)
        anchor = _round_vec3(calib.to_export_point(box.center))
        entry: dict[str, Any] = {
            "entity": entity,
            "anchor": anchor,
            "name": box.label.strip() or box.id,
        }
        if _ICON_RE.match(icon):
            entry["icon"] = icon
        if kind == "light":
            radius = max(0.6, min(4.0, max(float(s) for s in box.size) * 2.0)) * unit_scale
            entry["radius"] = round(max(0.05, radius), 4)
            entry["soft_edge"] = ROOMTWIN_LIGHT_DEFAULTS["soft_edge"]
            entry["off_dim"] = ROOMTWIN_LIGHT_DEFAULTS["off_dim"]
            # Emit capsule light (`end`) when fixture is distinctly elongated (e.g. light bar/strip).
            sizes = [float(s) for s in box.size]
            major_idx = int(np.argmax(sizes))
            other_max = max(sizes[i] for i in range(3) if i != major_idx)
            if sizes[major_idx] >= 0.6 and sizes[major_idx] >= other_max * 2.5:
                R = np.asarray(box.rotation, dtype=np.float64)
                axis = R[:, major_idx]
                half_len = sizes[major_idx] * 0.5
                c = np.asarray(box.center, dtype=np.float64)
                p_start = calib.to_export_point((c - axis * half_len).tolist())
                p_end = calib.to_export_point((c + axis * half_len).tolist())
                if float(np.linalg.norm(np.asarray(p_end) - np.asarray(p_start))) >= 1e-4:
                    entry["anchor"] = _round_vec3(p_start)
                    entry["end"] = _round_vec3(p_end)
            lights.append(entry)
        else:
            pins.append(entry)

    views: list[dict[str, Any]] = []
    primary_camera: dict[str, Any] | None = None
    for idx, pose in enumerate(camera_poses[: max(0, ROOMTWIN_MAX_VIEWS - 1)]):
        R_cam = np.asarray(pose.R_cam_to_room, dtype=np.float64)
        pos_room = np.asarray(pose.position_room, dtype=np.float64)
        fwd = R_cam @ np.array([0.0, 0.0, 1.0], dtype=np.float64)
        fn = float(np.linalg.norm(fwd))
        fwd = fwd / fn if fn > 1e-6 else np.array([0.0, 0.0, -1.0], dtype=np.float64)
        look_dist = max(1.0, min(room_extent * 0.5, float(np.linalg.norm(room_center - pos_room)) or 2.0))
        target_room = pos_room + fwd * look_dist
        cam_pos = _round_vec3(calib.to_export_point(pos_room.tolist()))
        cam_tgt = _round_vec3(calib.to_export_point(target_room.tolist()))
        if float(np.linalg.norm(np.asarray(cam_pos) - np.asarray(cam_tgt))) < 1e-3:
            cam_tgt = _round_vec3(calib.to_export_point((pos_room + np.array([0.0, 0.0, -1.5])).tolist()))
        if primary_camera is None:
            primary_camera = {"position": cam_pos, "target": cam_tgt}
        views.append(
            {
                "name": f"View {idx + 1}",
                "icon": "mdi:camera",
                "position": cam_pos,
                "target": cam_tgt,
            }
        )

    if primary_camera is None:
        fallback_pos = room_center + np.array([room_extent * 0.45, max(1.5, room_extent * 0.35), room_extent * 0.55])
        primary_camera = {
            "position": _round_vec3(calib.to_export_point(fallback_pos.tolist())),
            "target": _round_vec3(calib.to_export_point(room_center.tolist())),
        }

    top_pos_room = np.array([room_center[0], bmax[1] + max(2.2, room_extent * 0.85), room_center[2] + 0.25])
    top_view: dict[str, Any] = {
        "name": "Top down",
        "icon": "mdi:floor-plan",
        "position": _round_vec3(calib.to_export_point(top_pos_room.tolist())),
        "target": _round_vec3(calib.to_export_point([room_center[0], 0.0, room_center[2]])),
    }
    if calib.ceiling_cut is not None:
        top_view["ceiling_cut"] = calib.ceiling_cut
    views.append(top_view)

    config: dict[str, Any] = {
        "type": "custom:roomtwin-card",
        "splat": splat_clean,
        "up": calib.up,
        "floor": calib.floor,
        "camera": primary_camera,
        "views": views[:ROOMTWIN_MAX_VIEWS],
        "lights": lights,
        "pins": pins,
    }
    if calib.ceiling_cut is not None:
        config["ceiling_cut"] = calib.ceiling_cut
    return config, calib


def _yaml_scalar(val: Any) -> str:
    """Format a scalar value safely for YAML 1.1/1.2 (Home Assistant Lovelace compatible)."""
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, int):
        return str(val)
    if isinstance(val, float):
        text = f"{val:.4f}".rstrip("0").rstrip(".")
        return "0" if text in ("-0", "") else text
    s = str(val)
    low = s.lower()
    needs_quote = (
        not s
        or s[0] in ("-", "?", " ", "\t")
        or s[-1] in (" ", "\t")
        or low in ("true", "false", "yes", "no", "on", "off", "null", "~")
        or bool(_YAML_SPECIAL_RE.search(s))
        or bool(re.match(r"^[+-]?\d", s))
    )
    if needs_quote:
        escaped = s.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n").replace("\r", "\\r")
        return f'"{escaped}"'
    return s


def _yaml_vec3(vec: Sequence[float]) -> str:
    return "[" + ", ".join(_yaml_scalar(float(v)) for v in vec) + "]"


def _append_yaml_entries(lines: list[str], key: str, items: Sequence[dict[str, Any]]) -> None:
    if not items:
        lines.append(f"{key}: []")
        return
    lines.append(f"{key}:")
    for item in items:
        first = True
        for k, v in item.items():
            prefix = "  - " if first else "    "
            first = False
            rendered = _yaml_vec3(v) if isinstance(v, list) else _yaml_scalar(v)
            lines.append(f"{prefix}{k}: {rendered}")


def serialize_roomtwin_yaml(config: dict[str, Any], calib: RoomTwinCalibration) -> str:
    """Render an already-built RoomTwin config and calibration bridge to YAML text."""
    size = calib.room_bounds_m["size"]
    lines = [
        "# Generated by RoomScale for RoomTwin (Home Assistant 3D card)",
        f"# Metric calibration: scale={calib.scale:.6f} mode={calib.calibration_mode} frame={calib.coordinate_frame}",
        f"# Room bounds (m): W={size[0]:.2f} H={size[1]:.2f} D={size[2]:.2f}",
        f"type: {config['type']}",
        f"splat: {_yaml_scalar(config['splat'])}",
        f"up: {_yaml_vec3(config['up'])}",
        f"floor: {_yaml_scalar(config['floor'])}",
    ]
    if "ceiling_cut" in config:
        lines.append(f"ceiling_cut: {_yaml_scalar(config['ceiling_cut'])}")
    cam = config["camera"]
    lines.append("camera:")
    lines.append(f"  position: {_yaml_vec3(cam['position'])}")
    lines.append(f"  target: {_yaml_vec3(cam['target'])}")
    _append_yaml_entries(lines, "views", config["views"])
    _append_yaml_entries(lines, "lights", config["lights"])
    _append_yaml_entries(lines, "pins", config["pins"])
    return "\n".join(lines) + "\n"


def export_roomtwin_yaml(
    boxes: Sequence[Box3D],
    walls: Sequence[WallPlane] = (),
    camera_poses: Sequence[CameraPose] = (),
    scale: float = 1.0,
    splat: str = "/local/roomtwin/room.spz",
    calibration_meta: dict[str, Any] | None = None,
    coordinate_frame: str = "room",
    ceiling_cut: float | None = None,
    include_candidates: bool = False,
    entity_map: dict[str, str] | None = None,
) -> str:
    """Serialize a RoomScale scene as a strictly valid RoomTwin Home Assistant card YAML."""
    config, calib = build_roomtwin_config(
        boxes=boxes,
        walls=walls,
        camera_poses=camera_poses,
        scale=scale,
        splat=splat,
        calibration_meta=calibration_meta,
        coordinate_frame=coordinate_frame,
        ceiling_cut=ceiling_cut,
        include_candidates=include_candidates,
        entity_map=entity_map,
    )
    return serialize_roomtwin_yaml(config, calib)


# ---------------------------------------------------------------------------
# SE(2) + tilt swept-volume furniture delivery clearance pathfinder
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DeliveryPose:
    """SE(2) + single-axis tilt configuration for carrying furniture through a room."""

    x: float
    z: float
    yaw_deg: float = 0.0
    tilt_axis: str = "none"  # "none" | "roll" | "pitch"
    tilt_deg: float = 0.0
    elevation_m: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "x": round(float(self.x), 4),
            "z": round(float(self.z), 4),
            "yaw_deg": round(float(self.yaw_deg) % 360.0, 2),
            "tilt_axis": self.tilt_axis,
            "tilt_deg": round(float(self.tilt_deg), 2),
            "elevation_m": round(float(self.elevation_m), 4),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DeliveryPose":
        return cls(
            x=float(data["x"]),
            z=float(data["z"]),
            yaw_deg=float(data.get("yaw_deg", 0.0)),
            tilt_axis=str(data.get("tilt_axis", "none")),
            tilt_deg=float(data.get("tilt_deg", 0.0)),
            elevation_m=float(data.get("elevation_m", 0.0)),
        )


@dataclass
class DeliveryPathResult:
    """Outcome and diagnostics of an SE(2) + tilt swept-volume furniture delivery search."""

    reachable: bool
    requires_tilt: bool
    max_tilt_deg: float
    min_clearance_m: float
    path_length_m: float
    waypoints: list[DeliveryPose]
    swept_footprint_xz: list[list[float]]
    bottleneck: dict[str, Any] | None = None
    states_explored: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "reachable": bool(self.reachable),
            "requires_tilt": bool(self.requires_tilt),
            "max_tilt_deg": round(float(self.max_tilt_deg), 2),
            "min_clearance_m": round(float(self.min_clearance_m), 4)
            if math.isfinite(self.min_clearance_m)
            else None,
            "path_length_m": round(float(self.path_length_m), 4),
            "waypoints": [w.to_dict() for w in self.waypoints],
            "swept_footprint_xz": [[round(float(p[0]), 4), round(float(p[1]), 4)] for p in self.swept_footprint_xz],
            "bottleneck": self.bottleneck,
            "states_explored": int(self.states_explored),
        }


@dataclass(frozen=True)
class _ObbData:
    """Precomputed 3D oriented bounding box arrays for fast SAT collision queries."""

    id: str
    label: str
    kind: str
    center: np.ndarray       # (3,)
    half_size: np.ndarray    # (3,)
    axes: np.ndarray         # (3, 3) columns are unit local axes
    aabb_min: np.ndarray     # (3,)
    aabb_max: np.ndarray     # (3,)


def _tilt_rotation_matrix(yaw_deg: float, tilt_axis: str, tilt_deg: float) -> np.ndarray:
    """Compute SO(3) rotation R = R_yaw(Y) @ R_tilt(X or Z)."""
    if tilt_axis not in ("none", "roll", "pitch"):
        raise ValueError(f"tilt_axis must be 'none', 'roll', or 'pitch', got {tilt_axis!r}")
    if not math.isfinite(tilt_deg) or not (0.0 <= tilt_deg <= 90.0):
        raise ValueError(f"tilt_deg must be in [0, 90], got {tilt_deg!r}")
    yr = math.radians(yaw_deg)
    cy, sy = math.cos(yr), math.sin(yr)
    R_yaw = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
    if tilt_axis == "none" or tilt_deg <= 1e-9:
        return R_yaw
    tr = math.radians(tilt_deg)
    ct, st = math.cos(tr), math.sin(tr)
    if tilt_axis == "roll":
        # Rotate around local X (width axis): trades depth (Z) with height (Y).
        R_tilt = np.array([[1.0, 0.0, 0.0], [0.0, ct, -st], [0.0, st, ct]], dtype=np.float64)
    else:
        # Pitch around local Z (depth axis): trades width (X) with height (Y).
        R_tilt = np.array([[ct, -st, 0.0], [st, ct, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return R_yaw @ R_tilt


def make_tilted_box(
    width_m: float,
    depth_m: float,
    height_m: float,
    pose: DeliveryPose,
    box_id: str = "delivery_item",
    label: str = "Delivery Item",
) -> Box3D:
    """Construct a floor-resting (lowest corner at pose.elevation_m) tilted 3D Box3D."""
    if width_m <= 0 or depth_m <= 0 or height_m <= 0:
        raise ValueError("Furniture dimensions must be positive.")
    R = _tilt_rotation_matrix(pose.yaw_deg, pose.tilt_axis, pose.tilt_deg)
    size = np.array([float(width_m), float(height_m), float(depth_m)], dtype=np.float64)
    half_y = 0.5 * float(np.sum(np.abs(R[1, :]) * size))
    center = [float(pose.x), float(pose.elevation_m) + half_y, float(pose.z)]
    return Box3D(
        id=box_id,
        label=label,
        center=center,
        size=size.tolist(),
        rotation=R.tolist(),
        kind="candidate",
    )


def _obb_from_arrays(
    obj_id: str,
    label: str,
    kind: str,
    center: np.ndarray,
    half_size: np.ndarray,
    axes: np.ndarray,
) -> _ObbData:
    ext = np.abs(axes) @ half_size
    return _ObbData(
        id=obj_id,
        label=label,
        kind=kind,
        center=center,
        half_size=half_size,
        axes=axes,
        aabb_min=center - ext,
        aabb_max=center + ext,
    )


def _obb_from_box3d(box: Box3D, kind_override: str | None = None) -> _ObbData:
    return _obb_from_arrays(
        obj_id=box.id,
        label=box.label,
        kind=kind_override or box.kind,
        center=np.asarray(box.center, dtype=np.float64),
        half_size=np.asarray(box.size, dtype=np.float64) * 0.5,
        axes=np.asarray(box.rotation, dtype=np.float64),
    )


def wall_to_box3d(wall: WallPlane, thickness_m: float = 0.08) -> Box3D:
    """Convert a WallPlane into a solid 3D Box3D slab matching exporter wall placement."""
    n = np.asarray([wall.normal[0], 0.0, wall.normal[2]], dtype=np.float64)
    nrm = float(np.linalg.norm(n))
    if nrm < 1e-6:
        n = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    else:
        n /= nrm
    tangent = np.array([-n[2], 0.0, n[0]], dtype=np.float64)
    up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    R = np.column_stack([tangent, up, n])
    half_t = thickness_m * 0.5
    center = [
        float(wall.point[0]) - float(n[0]) * half_t,
        float(wall.height) * 0.5,
        float(wall.point[2]) - float(n[2]) * half_t,
    ]
    return Box3D(
        id=wall.id,
        label=wall.label,
        center=center,
        size=[max(0.02, float(wall.width)), max(0.02, float(wall.height)), float(thickness_m)],
        rotation=R.tolist(),
        kind="wall",
    )


def _obb_pair_separation(a: _ObbData, b: _ObbData) -> float:
    """Exact 15-axis 3D SAT separation (Ericson R-matrix form; >0 disjoint, <=0 overlap)."""
    dx = float(b.center[0] - a.center[0])
    dy = float(b.center[1] - a.center[1])
    dz = float(b.center[2] - a.center[2])

    ua = a.axes
    ub = b.axes
    ha0, ha1, ha2 = float(a.half_size[0]), float(a.half_size[1]), float(a.half_size[2])
    hb0, hb1, hb2 = float(b.half_size[0]), float(b.half_size[1]), float(b.half_size[2])

    # Express translation t = ua.T @ d and relative rotation R = ua.T @ ub in A's local frame.
    u00, u01, u02 = float(ua[0, 0]), float(ua[0, 1]), float(ua[0, 2])
    u10, u11, u12 = float(ua[1, 0]), float(ua[1, 1]), float(ua[1, 2])
    u20, u21, u22 = float(ua[2, 0]), float(ua[2, 1]), float(ua[2, 2])
    v00, v01, v02 = float(ub[0, 0]), float(ub[0, 1]), float(ub[0, 2])
    v10, v11, v12 = float(ub[1, 0]), float(ub[1, 1]), float(ub[1, 2])
    v20, v21, v22 = float(ub[2, 0]), float(ub[2, 1]), float(ub[2, 2])

    t0 = u00 * dx + u10 * dy + u20 * dz
    t1 = u01 * dx + u11 * dy + u21 * dz
    t2 = u02 * dx + u12 * dy + u22 * dz

    r00 = u00 * v00 + u10 * v10 + u20 * v20
    r01 = u00 * v01 + u10 * v11 + u20 * v21
    r02 = u00 * v02 + u10 * v12 + u20 * v22
    r10 = u01 * v00 + u11 * v10 + u21 * v20
    r11 = u01 * v01 + u11 * v11 + u21 * v21
    r12 = u01 * v02 + u11 * v12 + u21 * v22
    r20 = u02 * v00 + u12 * v10 + u22 * v20
    r21 = u02 * v01 + u12 * v11 + u22 * v21
    r22 = u02 * v02 + u12 * v12 + u22 * v22

    a00, a01, a02 = abs(r00), abs(r01), abs(r02)
    a10, a11, a12 = abs(r10), abs(r11), abs(r12)
    a20, a21, a22 = abs(r20), abs(r21), abs(r22)

    # 3 face normals of A
    max_sep = max(
        abs(t0) - (ha0 + hb0 * a00 + hb1 * a01 + hb2 * a02),
        abs(t1) - (ha1 + hb0 * a10 + hb1 * a11 + hb2 * a12),
        abs(t2) - (ha2 + hb0 * a20 + hb1 * a21 + hb2 * a22),
    )

    # 3 face normals of B
    tb0 = abs(t0 * r00 + t1 * r10 + t2 * r20) - (ha0 * a00 + ha1 * a10 + ha2 * a20 + hb0)
    tb1 = abs(t0 * r01 + t1 * r11 + t2 * r21) - (ha0 * a01 + ha1 * a11 + ha2 * a21 + hb1)
    tb2 = abs(t0 * r02 + t1 * r12 + t2 * r22) - (ha0 * a02 + ha1 * a12 + ha2 * a22 + hb2)
    if tb0 > max_sep:
        max_sep = tb0
    if tb1 > max_sep:
        max_sep = tb1
    if tb2 > max_sep:
        max_sep = tb2

    # 9 edge cross products A_i x B_j (normalized by ||A_i x B_j||)
    cross_terms = (
        (t2 * r10 - t1 * r20, ha1 * a20 + ha2 * a10 + hb1 * a02 + hb2 * a01, r10 * r10 + r20 * r20),
        (t2 * r11 - t1 * r21, ha1 * a21 + ha2 * a11 + hb0 * a02 + hb2 * a00, r11 * r11 + r21 * r21),
        (t2 * r12 - t1 * r22, ha1 * a22 + ha2 * a12 + hb0 * a01 + hb1 * a00, r12 * r12 + r22 * r22),
        (t0 * r20 - t2 * r00, ha0 * a20 + ha2 * a00 + hb1 * a12 + hb2 * a11, r00 * r00 + r20 * r20),
        (t0 * r21 - t2 * r01, ha0 * a21 + ha2 * a01 + hb0 * a12 + hb2 * a10, r01 * r01 + r21 * r21),
        (t0 * r22 - t2 * r02, ha0 * a22 + ha2 * a02 + hb0 * a11 + hb1 * a10, r02 * r02 + r22 * r22),
        (t1 * r00 - t0 * r10, ha0 * a10 + ha1 * a00 + hb1 * a22 + hb2 * a21, r00 * r00 + r10 * r10),
        (t1 * r01 - t0 * r11, ha0 * a11 + ha1 * a01 + hb0 * a22 + hb2 * a20, r01 * r01 + r11 * r11),
        (t1 * r02 - t0 * r12, ha0 * a12 + ha1 * a02 + hb0 * a21 + hb1 * a20, r02 * r02 + r12 * r12),
    )
    for proj, rad, n2 in cross_terms:
        if n2 > 1e-12:
            sep = (abs(proj) - rad) / math.sqrt(n2)
            if sep > max_sep:
                max_sep = sep
    return max_sep


def obb_separation_3d(box_a: Box3D, box_b: Box3D) -> float:
    """Exact 3D OBB SAT separation between two Box3Ds (>0 separated, <=0 intersecting)."""
    return _obb_pair_separation(_obb_from_box3d(box_a), _obb_from_box3d(box_b))


def _shortest_yaw_delta(a_deg: float, b_deg: float) -> float:
    return ((b_deg - a_deg + 180.0) % 360.0) - 180.0


def interpolate_delivery_poses(
    pose_a: DeliveryPose,
    pose_b: DeliveryPose,
    width_m: float,
    depth_m: float,
    height_m: float,
    max_corner_step_m: float = 0.06,
) -> list[DeliveryPose]:
    """Sample intermediate DeliveryPoses so no box corner moves more than max_corner_step_m."""
    # Never blend directly between non-zero roll and non-zero pitch; pivot through upright.
    if (
        pose_a.tilt_axis != pose_b.tilt_axis
        and pose_a.tilt_deg > 1e-6
        and pose_b.tilt_deg > 1e-6
    ):
        mid = DeliveryPose(
            x=0.5 * (pose_a.x + pose_b.x),
            z=0.5 * (pose_a.z + pose_b.z),
            yaw_deg=(pose_a.yaw_deg + 0.5 * _shortest_yaw_delta(pose_a.yaw_deg, pose_b.yaw_deg)) % 360.0,
            tilt_axis="none",
            tilt_deg=0.0,
            elevation_m=0.5 * (pose_a.elevation_m + pose_b.elevation_m),
        )
        first = interpolate_delivery_poses(pose_a, mid, width_m, depth_m, height_m, max_corner_step_m)
        second = interpolate_delivery_poses(mid, pose_b, width_m, depth_m, height_m, max_corner_step_m)
        return first + second[1:]

    radius = 0.5 * math.sqrt(width_m * width_m + depth_m * depth_m + height_m * height_m)
    dist_xz = math.hypot(pose_b.x - pose_a.x, pose_b.z - pose_a.z)
    dyaw = _shortest_yaw_delta(pose_a.yaw_deg, pose_b.yaw_deg)
    dtilt = pose_b.tilt_deg - pose_a.tilt_deg
    delev = abs(pose_b.elevation_m - pose_a.elevation_m)
    arc_disp = radius * (math.radians(abs(dyaw)) + math.radians(abs(dtilt)))
    total_disp = dist_xz + arc_disp + delev
    n_steps = max(1, int(math.ceil(total_disp / max(0.01, max_corner_step_m))))

    active_axis = pose_b.tilt_axis if pose_b.tilt_deg > 1e-6 else pose_a.tilt_axis
    out: list[DeliveryPose] = []
    for k in range(n_steps + 1):
        t = k / n_steps
        tilt_val = pose_a.tilt_deg + t * dtilt
        out.append(
            DeliveryPose(
                x=pose_a.x + t * (pose_b.x - pose_a.x),
                z=pose_a.z + t * (pose_b.z - pose_a.z),
                yaw_deg=(pose_a.yaw_deg + t * dyaw) % 360.0,
                tilt_axis="none" if tilt_val <= 1e-6 else active_axis,
                tilt_deg=max(0.0, tilt_val),
                elevation_m=pose_a.elevation_m + t * (pose_b.elevation_m - pose_a.elevation_m),
            )
        )
    return out


def _build_delivery_obstacles(
    boxes: Sequence[Box3D],
    walls: Sequence[WallPlane],
    exclude_ids: Sequence[str] = (),
) -> list[_ObbData]:
    excluded = set(exclude_ids)
    obs: list[_ObbData] = [
        _obb_from_box3d(b, kind_override="obstacle")
        for b in boxes
        if b.id not in excluded
    ]
    for w in walls:
        if w.id not in excluded:
            obs.append(_obb_from_box3d(wall_to_box3d(w), kind_override="wall"))
    return obs


def _check_obb_clearance(
    item_obb: _ObbData,
    obstacles: Sequence[_ObbData],
    ceiling_height_m: float,
    clearance_margin_m: float,
    door_swings: Sequence[DoorSwing] = (),
    item_xz_poly: np.ndarray | None = None,
) -> tuple[bool, float, dict[str, Any] | None]:
    """Check one item OBB against ceiling, 3D obstacles/walls, and optional door swings."""
    ceil_clear = float(ceiling_height_m) - float(item_obb.aabb_max[1])
    min_clear = ceil_clear
    bottleneck: dict[str, Any] | None = {
        "reason": "ceiling_height",
        "target_id": "ceiling",
        "target_label": "Ceiling",
        "clearance_m": round(ceil_clear, 4),
    }
    if ceil_clear < clearance_margin_m - 1e-9:
        return False, ceil_clear, bottleneck

    for obs in obstacles:
        # Fast AABB broadphase skip when boxes are clearly farther than current min_clear.
        gap = np.maximum(obs.aabb_min - item_obb.aabb_max, item_obb.aabb_min - obs.aabb_max)
        aabb_sep = float(np.max(gap))
        if aabb_sep > min_clear and aabb_sep > clearance_margin_m:
            continue
        sep = _obb_pair_separation(item_obb, obs)
        if sep < min_clear:
            min_clear = sep
            bottleneck = {
                "reason": "wall_collision" if obs.kind == "wall" else "obstacle_collision",
                "target_id": obs.id,
                "target_label": obs.label,
                "clearance_m": round(sep, 4),
            }
        if sep < clearance_margin_m - 1e-9:
            return False, sep, bottleneck

    if door_swings:
        poly = item_xz_poly
        if poly is None:
            half = item_obb.half_size
            signs = np.array(
                [[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1], [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]],
                dtype=np.float64,
            )
            verts = item_obb.center[None, :] + (signs * half[None, :]) @ item_obb.axes.T
            poly = convex_hull_2d(verts[:, [0, 2]])
        for door in door_swings:
            if item_obb.aabb_max[1] < door.y_min or item_obb.aabb_min[1] > door.y_max:
                continue
            d_door, _, _ = polygon_to_door_swing_distance(poly, door)
            if d_door < min_clear:
                min_clear = d_door
                bottleneck = {
                    "reason": "door_collision",
                    "target_id": door.id,
                    "target_label": door.label,
                    "clearance_m": round(d_door, 4),
                }
            if d_door < clearance_margin_m - 1e-9:
                return False, d_door, bottleneck

    return True, min_clear, bottleneck


def _check_swept_segment_obbs(
    pose_a: DeliveryPose,
    pose_b: DeliveryPose,
    width_m: float,
    depth_m: float,
    height_m: float,
    obstacles: Sequence[_ObbData],
    ceiling_height_m: float,
    clearance_margin_m: float,
    door_swings: Sequence[DoorSwing] = (),
    max_corner_step_m: float = 0.06,
) -> tuple[bool, float, dict[str, Any] | None]:
    samples = interpolate_delivery_poses(
        pose_a, pose_b, width_m, depth_m, height_m, max_corner_step_m=max_corner_step_m
    )
    # Check midpoint first so blocked transitions reject in 1 evaluation instead of scanning linearly.
    order = list(range(len(samples)))
    if len(order) >= 3:
        mid = len(order) // 2
        order = [mid] + [i for i in order if i != mid]

    min_clear = float("inf")
    worst: dict[str, Any] | None = None
    for idx in order:
        pose = samples[idx]
        box = make_tilted_box(width_m, depth_m, height_m, pose)
        ok, clr, blk = _check_obb_clearance(
            _obb_from_box3d(box),
            obstacles,
            ceiling_height_m=ceiling_height_m,
            clearance_margin_m=clearance_margin_m,
            door_swings=door_swings,
        )
        if clr < min_clear:
            min_clear = clr
            worst = dict(blk, pose=pose.to_dict()) if blk else None
        if not ok:
            return False, clr, worst
    return True, min_clear, worst


def swept_volume_clear(
    pose_a: DeliveryPose,
    pose_b: DeliveryPose,
    width_m: float,
    depth_m: float,
    height_m: float,
    boxes: Sequence[Box3D] = (),
    walls: Sequence[WallPlane] = (),
    door_swings: Sequence[DoorSwing] = (),
    exclude_ids: Sequence[str] = (),
    ceiling_height_m: float = DEFAULT_CEILING_HEIGHT_M,
    clearance_margin_m: float = 0.02,
    max_corner_step_m: float = 0.06,
) -> tuple[bool, float, dict[str, Any] | None]:
    """Verify the continuous SE(2)+tilt swept volume between two poses clears all obstacles."""
    obstacles = _build_delivery_obstacles(boxes, walls, exclude_ids=exclude_ids)
    return _check_swept_segment_obbs(
        pose_a,
        pose_b,
        width_m,
        depth_m,
        height_m,
        obstacles,
        ceiling_height_m=ceiling_height_m,
        clearance_margin_m=clearance_margin_m,
        door_swings=door_swings,
        max_corner_step_m=max_corner_step_m,
    )


def _coerce_delivery_pose(raw: DeliveryPose | Sequence[float]) -> DeliveryPose:
    if isinstance(raw, DeliveryPose):
        return raw
    vals = [float(v) for v in raw]
    if len(vals) == 2:
        return DeliveryPose(x=vals[0], z=vals[1])
    if len(vals) == 3:
        return DeliveryPose(x=vals[0], z=vals[1], yaw_deg=vals[2])
    raise ValueError("Pose sequence must be (x, z) or (x, z, yaw_deg).")


def _build_tilt_graph(
    allow_tilt: bool,
    tilt_angles_deg: Sequence[float],
    width_m: float,
    depth_m: float,
    height_m: float,
    ceiling_height_m: float,
    clearance_margin_m: float,
    elevation_m: float,
) -> tuple[list[tuple[str, float]], dict[int, list[int]]]:
    """Create valid tilt modes and adjacency list (always pivoting roll/pitch through upright)."""
    modes: list[tuple[str, float]] = [("none", 0.0)]
    adj: dict[int, list[int]] = {0: []}
    if not allow_tilt:
        return modes, adj

    angles = sorted({float(a) for a in tilt_angles_deg if 1e-6 < float(a) <= 90.0})
    for axis in ("roll", "pitch"):
        prev_idx = 0
        for ang in angles:
            R = _tilt_rotation_matrix(0.0, axis, ang)
            size = np.array([width_m, height_m, depth_m], dtype=np.float64)
            y_top = elevation_m + float(np.sum(np.abs(R[1, :]) * size))
            if y_top > ceiling_height_m - clearance_margin_m + 1e-9:
                continue
            idx = len(modes)
            modes.append((axis, ang))
            adj[idx] = [prev_idx]
            adj[prev_idx].append(idx)
            prev_idx = idx
    return modes, adj


def _shortcut_delivery_path(
    waypoints: list[DeliveryPose],
    width_m: float,
    depth_m: float,
    height_m: float,
    obstacles: Sequence[_ObbData],
    ceiling_height_m: float,
    clearance_margin_m: float,
    door_swings: Sequence[DoorSwing],
) -> list[DeliveryPose]:
    """Greedily collapse redundant waypoints whenever the direct swept segment stays clear."""
    if len(waypoints) <= 2:
        return waypoints
    out = [waypoints[0]]
    i = 0
    n = len(waypoints)
    while i < n - 1:
        next_i = i + 1
        # Try jumping farthest ahead first, bounded to keep shortcutting fast.
        for j in range(min(n - 1, i + 10), i + 1, -1):
            a, b = waypoints[i], waypoints[j]
            if a.tilt_axis != b.tilt_axis and a.tilt_deg > 1e-6 and b.tilt_deg > 1e-6:
                continue
            ok, _, _ = _check_swept_segment_obbs(
                a,
                b,
                width_m,
                depth_m,
                height_m,
                obstacles,
                ceiling_height_m=ceiling_height_m,
                clearance_margin_m=clearance_margin_m,
                door_swings=door_swings,
            )
            if ok:
                next_i = j
                break
        out.append(waypoints[next_i])
        i = next_i
    return out


def plan_delivery_path(
    width_m: float,
    depth_m: float,
    height_m: float,
    start: DeliveryPose | Sequence[float],
    goal: DeliveryPose | Sequence[float],
    boxes: Sequence[Box3D] = (),
    walls: Sequence[WallPlane] = (),
    door_swings: Sequence[DoorSwing] = (),
    exclude_ids: Sequence[str] = (),
    ceiling_height_m: float = DEFAULT_CEILING_HEIGHT_M,
    clearance_margin_m: float = 0.02,
    allow_tilt: bool = True,
    tilt_angles_deg: Sequence[float] = (0.0, 45.0, 90.0),
    grid_step_m: float = 0.15,
    yaw_step_deg: float = 15.0,
    include_door_swings: bool = False,
    search_padding_m: float = 2.0,
    max_expansions: int = 12000,
) -> DeliveryPathResult:
    """Plan a collision-free SE(2) + tilt swept-volume furniture delivery path via A*."""
    if width_m <= 0 or depth_m <= 0 or height_m <= 0:
        raise ValueError("Furniture dimensions must be positive.")
    if not math.isfinite(ceiling_height_m) or ceiling_height_m <= 0:
        raise ValueError("ceiling_height_m must be positive.")
    if not math.isfinite(clearance_margin_m) or clearance_margin_m < 0:
        raise ValueError("clearance_margin_m must be >= 0.")
    if grid_step_m <= 0.01 or yaw_step_deg <= 0 or yaw_step_deg > 90:
        raise ValueError("grid_step_m must be > 0.01 and yaw_step_deg in (0, 90].")

    start_pose = _coerce_delivery_pose(start)
    goal_pose = _coerce_delivery_pose(goal)
    if start_pose.tilt_deg > 1e-6:
        if not allow_tilt:
            raise ValueError("start pose has non-zero tilt_deg while allow_tilt=False.")
        if start_pose.tilt_axis not in ("roll", "pitch"):
            raise ValueError(
                f"start pose tilt_axis must be 'roll' or 'pitch' when tilt_deg > 0, got {start_pose.tilt_axis!r}."
            )
    obstacles = _build_delivery_obstacles(boxes, walls, exclude_ids=exclude_ids)
    active_doors = list(door_swings) if include_door_swings else []

    # Fast endpoint feasibility checks before launching grid search.
    for tag, pose in (("start_blocked", start_pose), ("goal_blocked", goal_pose)):
        box = make_tilted_box(width_m, depth_m, height_m, pose)
        ok, clr, blk = _check_obb_clearance(
            _obb_from_box3d(box),
            obstacles,
            ceiling_height_m=ceiling_height_m,
            clearance_margin_m=clearance_margin_m,
            door_swings=active_doors,
        )
        if not ok:
            blocker = dict(blk or {}, stage=tag, pose=pose.to_dict())
            return DeliveryPathResult(
                reachable=False,
                requires_tilt=False,
                max_tilt_deg=0.0,
                min_clearance_m=clr,
                path_length_m=0.0,
                waypoints=[],
                swept_footprint_xz=[],
                bottleneck=blocker,
                states_explored=0,
            )

    # Try immediate direct swept connection first (covers trivial open-floor delivery in < 1 ms).
    direct_ok, direct_clr, direct_blk = _check_swept_segment_obbs(
        start_pose,
        goal_pose,
        width_m,
        depth_m,
        height_m,
        obstacles,
        ceiling_height_m=ceiling_height_m,
        clearance_margin_m=clearance_margin_m,
        door_swings=active_doors,
    )
    if direct_ok:
        pts_xz = np.vstack(
            [
                make_tilted_box(width_m, depth_m, height_m, p).xz_polygon()
                for p in interpolate_delivery_poses(start_pose, goal_pose, width_m, depth_m, height_m)
            ]
        )
        hull = convex_hull_2d(pts_xz).tolist()
        max_t = max(start_pose.tilt_deg, goal_pose.tilt_deg)
        return DeliveryPathResult(
            reachable=True,
            requires_tilt=max_t > 1e-6,
            max_tilt_deg=max_t,
            min_clearance_m=direct_clr,
            path_length_m=math.hypot(goal_pose.x - start_pose.x, goal_pose.z - start_pose.z),
            waypoints=[start_pose, goal_pose],
            swept_footprint_xz=hull,
            bottleneck=direct_blk,
            states_explored=1,
        )

    tilt_modes, tilt_adj = _build_tilt_graph(
        allow_tilt=allow_tilt,
        tilt_angles_deg=tilt_angles_deg,
        width_m=width_m,
        depth_m=depth_m,
        height_m=height_m,
        ceiling_height_m=ceiling_height_m,
        clearance_margin_m=clearance_margin_m,
        elevation_m=start_pose.elevation_m,
    )
    start_tilt_idx = -1
    if start_pose.tilt_deg <= 1e-6 or start_pose.tilt_axis == "none":
        start_tilt_idx = 0
    else:
        for idx, (ax, dg) in enumerate(tilt_modes):
            if ax == start_pose.tilt_axis and abs(dg - start_pose.tilt_deg) < 1e-3:
                start_tilt_idx = idx
                break
        if start_tilt_idx < 0:
            start_tilt_idx = len(tilt_modes)
            tilt_modes.append((start_pose.tilt_axis, float(start_pose.tilt_deg)))
            # Connect the custom start tilt to its immediate bracketing modes on the same axis.
            same_axis = sorted(
                [(0.0, 0)]
                + [
                    (dg, idx)
                    for idx, (ax, dg) in enumerate(tilt_modes)
                    if ax == start_pose.tilt_axis and idx != start_tilt_idx
                ]
            )
            lower_idx = max(
                (i for ang, i in same_axis if ang < start_pose.tilt_deg),
                key=lambda i: tilt_modes[i][1],
                default=0,
            )
            higher = [i for ang, i in same_axis if ang > start_pose.tilt_deg]
            neighbors = [lower_idx] + (higher[:1] if higher else [])
            tilt_adj[start_tilt_idx] = neighbors
            for nb in neighbors:
                if start_tilt_idx not in tilt_adj[nb]:
                    tilt_adj[nb].append(start_tilt_idx)
    n_yaws = max(4, int(round(360.0 / yaw_step_deg)))
    actual_yaw_step = 360.0 / n_yaws
    half_size = np.array([width_m * 0.5, height_m * 0.5, depth_m * 0.5], dtype=np.float64)

    # Precompute local rotated templates per (iyaw, itilt): (R, half_y, aabb_ext, local_xz_poly).
    unit_signs = np.array(
        [[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1], [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]],
        dtype=np.float64,
    )
    templates: dict[tuple[int, int], tuple[np.ndarray, float, np.ndarray, np.ndarray]] = {}
    for iy in range(n_yaws):
        yaw = (start_pose.yaw_deg + iy * actual_yaw_step) % 360.0
        for it, (t_axis, t_deg) in enumerate(tilt_modes):
            R = _tilt_rotation_matrix(yaw, t_axis, t_deg)
            ext = np.abs(R) @ half_size
            local_verts = (unit_signs * half_size[None, :]) @ R.T
            local_poly = convex_hull_2d(local_verts[:, [0, 2]])
            templates[(iy, it)] = (R, float(ext[1]), ext, local_poly)

    # Compute bounded XZ search box covering start, goal, and all obstacles + padding.
    xs = [start_pose.x, goal_pose.x]
    zs = [start_pose.z, goal_pose.z]
    for obs in obstacles:
        xs.extend([float(obs.aabb_min[0]), float(obs.aabb_max[0])])
        zs.extend([float(obs.aabb_min[2]), float(obs.aabb_max[2])])
    min_ix = int(math.floor((min(xs) - search_padding_m - start_pose.x) / grid_step_m))
    max_ix = int(math.ceil((max(xs) + search_padding_m - start_pose.x) / grid_step_m))
    min_iz = int(math.floor((min(zs) - search_padding_m - start_pose.z) / grid_step_m))
    max_iz = int(math.ceil((max(zs) + search_padding_m - start_pose.z) / grid_step_m))

    def state_to_pose(st: tuple[int, int, int, int]) -> DeliveryPose:
        ix, iz, iy, it = st
        t_axis, t_deg = tilt_modes[it]
        return DeliveryPose(
            x=start_pose.x + ix * grid_step_m,
            z=start_pose.z + iz * grid_step_m,
            yaw_deg=(start_pose.yaw_deg + iy * actual_yaw_step) % 360.0,
            tilt_axis=t_axis,
            tilt_deg=t_deg,
            elevation_m=start_pose.elevation_m,
        )

    state_cache: dict[tuple[int, int, int, int], tuple[bool, float, dict[str, Any] | None]] = {}

    def check_state(st: tuple[int, int, int, int]) -> tuple[bool, float, dict[str, Any] | None]:
        cached = state_cache.get(st)
        if cached is not None:
            return cached
        ix, iz, iy, it = st
        R, half_y, ext, local_poly = templates[(iy, it)]
        cx = start_pose.x + ix * grid_step_m
        cz = start_pose.z + iz * grid_step_m
        center = np.array([cx, start_pose.elevation_m + half_y, cz], dtype=np.float64)
        obb = _ObbData(
            id="delivery_item",
            label="Delivery Item",
            kind="candidate",
            center=center,
            half_size=half_size,
            axes=R,
            aabb_min=center - ext,
            aabb_max=center + ext,
        )
        res = _check_obb_clearance(
            obb,
            obstacles,
            ceiling_height_m=ceiling_height_m,
            clearance_margin_m=clearance_margin_m,
            door_swings=active_doors,
            item_xz_poly=(local_poly + np.array([cx, cz], dtype=np.float64)) if active_doors else None,
        )
        state_cache[st] = res
        return res

    start_state = (0, 0, 0, start_tilt_idx)

    # Neighbor deltas: 8-connected XZ moves + in-place yaw rotations.
    move_deltas: list[tuple[int, int, int, float]] = [
        (dx, dz, 0, math.hypot(dx, dz) * grid_step_m)
        for dx in (-1, 0, 1)
        for dz in (-1, 0, 1)
        if not (dx == 0 and dz == 0)
    ]
    rot_cost = 0.08 * math.radians(actual_yaw_step)
    move_deltas.extend([(0, 0, -1, rot_cost), (0, 0, 1, rot_cost)])

    def heuristic(st: tuple[int, int, int, int]) -> float:
        ix, iz, _, _ = st
        px = start_pose.x + ix * grid_step_m
        pz = start_pose.z + iz * grid_step_m
        return math.hypot(goal_pose.x - px, goal_pose.z - pz)

    # Heap entries carry (f, g, state, parent) for lazy swept-edge validation on pop.
    open_heap: list[tuple[float, float, tuple[int, int, int, int], tuple[int, int, int, int] | None]] = [
        (heuristic(start_state), 0.0, start_state, None)
    ]
    g_score: dict[tuple[int, int, int, int], float] = {start_state: 0.0}
    came_from: dict[tuple[int, int, int, int], tuple[int, int, int, int]] = {}
    closed: set[tuple[int, int, int, int]] = set()

    goal_snap_dist = max(2.2 * grid_step_m, 0.35)
    explored = 0
    best_dist_to_goal = float("inf")
    best_pose_reached = start_pose
    dominant_blocker: dict[str, Any] | None = None
    found_goal_parent: tuple[int, int, int, int] | None = None

    while open_heap and explored < max_expansions:
        _, g_cur, cur, parent = heapq.heappop(open_heap)
        if cur in closed:
            continue
        cur_pose = state_to_pose(cur)
        ok_cur, cur_clr, blk_cur = check_state(cur)
        if not ok_cur:
            continue

        # Lazy swept-volume validation of the winning incoming edge (parent -> cur).
        if parent is not None:
            _, par_clr, _ = check_state(parent)
            p_ix, p_iz, p_iy, p_it = parent
            c_ix, c_iz, c_iy, c_it = cur
            step_len = math.hypot(c_ix - p_ix, c_iz - p_iz) * grid_step_m
            need_swept = (
                p_it != c_it
                or p_iy != c_iy
                or min(par_clr, cur_clr) < step_len * 0.5 + clearance_margin_m + 1e-4
            )
            if need_swept:
                ok_s, _, blk_s = _check_swept_segment_obbs(
                    state_to_pose(parent),
                    cur_pose,
                    width_m,
                    depth_m,
                    height_m,
                    obstacles,
                    ceiling_height_m=ceiling_height_m,
                    clearance_margin_m=clearance_margin_m,
                    door_swings=active_doors,
                )
                if not ok_s:
                    if blk_s is not None:
                        dominant_blocker = blk_s
                    if g_score.get(cur) == g_cur:
                        g_score.pop(cur, None)
                    continue
            came_from[cur] = parent

        closed.add(cur)
        explored += 1

        d_goal = math.hypot(goal_pose.x - cur_pose.x, goal_pose.z - cur_pose.z)
        if d_goal < best_dist_to_goal:
            best_dist_to_goal = d_goal
            best_pose_reached = cur_pose

        # Attempt exact continuous swept-volume connection when close to goal.
        if d_goal <= goal_snap_dist:
            ok_g, _, blk_g = _check_swept_segment_obbs(
                cur_pose,
                goal_pose,
                width_m,
                depth_m,
                height_m,
                obstacles,
                ceiling_height_m=ceiling_height_m,
                clearance_margin_m=clearance_margin_m,
                door_swings=active_doors,
            )
            if ok_g:
                found_goal_parent = cur
                break
            if blk_g is not None and d_goal <= best_dist_to_goal + 0.1:
                dominant_blocker = blk_g

        ix, iz, iy, it = cur
        tilt_hold_surcharge = 0.08 if it != 0 else 0.0

        # Spatial + yaw neighbors (fast endpoint check only; swept verified lazily on pop)
        for dx, dz, dyaw, base_cost in move_deltas:
            nx, nz = ix + dx, iz + dz
            if nx < min_ix or nx > max_ix or nz < min_iz or nz > max_iz:
                continue
            nxt = (nx, nz, (iy + dyaw) % n_yaws, it)
            if nxt in closed:
                continue
            tentative_g = g_cur + base_cost * (1.0 + tilt_hold_surcharge)
            if tentative_g >= g_score.get(nxt, float("inf")):
                continue
            ok_n, _, blk_n = check_state(nxt)
            if not ok_n:
                if d_goal <= best_dist_to_goal + grid_step_m * 1.5:
                    dominant_blocker = dict(blk_n or {}, pose=state_to_pose(nxt).to_dict())
                continue
            g_score[nxt] = tentative_g
            heapq.heappush(open_heap, (tentative_g + heuristic(nxt), tentative_g, nxt, cur))

        # Tilt transition neighbors
        for nit in tilt_adj.get(it, ()):
            nxt = (ix, iz, iy, nit)
            if nxt in closed:
                continue
            tilt_cost = 0.35 if nit != 0 else 0.15
            tentative_g = g_cur + tilt_cost
            if tentative_g >= g_score.get(nxt, float("inf")):
                continue
            ok_n, _, blk_n = check_state(nxt)
            if not ok_n:
                if d_goal <= best_dist_to_goal + grid_step_m * 1.5:
                    dominant_blocker = dict(blk_n or {}, pose=state_to_pose(nxt).to_dict())
                continue
            g_score[nxt] = tentative_g
            heapq.heappush(open_heap, (tentative_g + heuristic(nxt), tentative_g, nxt, cur))

    if found_goal_parent is None:
        return DeliveryPathResult(
            reachable=False,
            requires_tilt=False,
            max_tilt_deg=0.0,
            min_clearance_m=0.0,
            path_length_m=0.0,
            waypoints=[],
            swept_footprint_xz=[],
            bottleneck={
                **(dominant_blocker or {"reason": "path_blocked"}),
                "closest_pose": best_pose_reached.to_dict(),
                "remaining_distance_m": round(best_dist_to_goal, 4),
            },
            states_explored=explored,
        )

    # Reconstruct path, append exact goal, simplify with swept-volume verification.
    raw_states: list[tuple[int, int, int, int]] = []
    node: tuple[int, int, int, int] | None = found_goal_parent
    while node is not None:
        raw_states.append(node)
        node = came_from.get(node)
    raw_states.reverse()

    raw_poses = [state_to_pose(s) for s in raw_states]
    raw_poses[0] = start_pose
    if (
        math.hypot(goal_pose.x - raw_poses[-1].x, goal_pose.z - raw_poses[-1].z) > 1e-4
        or abs(_shortest_yaw_delta(raw_poses[-1].yaw_deg, goal_pose.yaw_deg)) > 1e-2
        or raw_poses[-1].tilt_axis != goal_pose.tilt_axis
        or abs(raw_poses[-1].tilt_deg - goal_pose.tilt_deg) > 1e-2
    ):
        raw_poses.append(goal_pose)

    waypoints = _shortcut_delivery_path(
        raw_poses,
        width_m,
        depth_m,
        height_m,
        obstacles,
        ceiling_height_m=ceiling_height_m,
        clearance_margin_m=clearance_margin_m,
        door_swings=active_doors,
    )

    # Compute exact swept-volume clearance, path length, and swept footprint hull.
    min_clear = float("inf")
    worst_blk: dict[str, Any] | None = None
    total_len = 0.0
    swept_pts: list[np.ndarray] = []
    for a, b in zip(waypoints[:-1], waypoints[1:]):
        total_len += math.hypot(b.x - a.x, b.z - a.z)
        _, seg_clr, seg_blk = _check_swept_segment_obbs(
            a,
            b,
            width_m,
            depth_m,
            height_m,
            obstacles,
            ceiling_height_m=ceiling_height_m,
            clearance_margin_m=clearance_margin_m,
            door_swings=active_doors,
        )
        if seg_clr < min_clear:
            min_clear = seg_clr
            worst_blk = seg_blk
        for sp in interpolate_delivery_poses(a, b, width_m, depth_m, height_m, max_corner_step_m=0.12):
            swept_pts.append(make_tilted_box(width_m, depth_m, height_m, sp).xz_polygon())

    max_tilt = max((w.tilt_deg for w in waypoints), default=0.0)
    hull = convex_hull_2d(np.vstack(swept_pts)).tolist() if swept_pts else []
    return DeliveryPathResult(
        reachable=True,
        requires_tilt=max_tilt > 1e-6,
        max_tilt_deg=max_tilt,
        min_clearance_m=min_clear,
        path_length_m=total_len,
        waypoints=waypoints,
        swept_footprint_xz=hull,
        bottleneck=worst_blk,
        states_explored=explored,
    )

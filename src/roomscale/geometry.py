"""3D room geometry: floor/wall alignment, metric calibration, multi-view rigid merge, and collision math."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np


WALKWAY_THRESHOLD_M = 0.60
TOLERANCE_MARGIN_M = 0.05
DEFAULT_DOOR_HEIGHT_M = 2.05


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

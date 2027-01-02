"""Exporters for watertight GLB blockouts, dimensioned SVG floorplans, and occluded 2D photo composites."""

from __future__ import annotations

import io
import math
from html import escape
from typing import Sequence

import numpy as np
import trimesh
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import minimum_filter
from trimesh.creation import box as tm_box

from .geometry import (
    Box3D,
    CameraPose,
    ClearanceAlert,
    DoorSwing,
    WallPlane,
    build_roomtwin_config,
    evaluate_clearances,
    export_roomtwin_yaml,
)
from .molmo_client import rle_to_mask


_EXISTING_RGBA = [100, 148, 210, 235]
_DOOR_RGBA = [56, 178, 172, 220]
_CANDIDATE_CLEAR_RGBA = [62, 184, 114, 230]
_CANDIDATE_AMBER_RGBA = [245, 166, 35, 235]
_CANDIDATE_RED_RGBA = [229, 72, 77, 240]
_FLOOR_RGBA = [226, 224, 216, 255]
_WALL_RGBA = [205, 210, 218, 140]
_SWING_CLEAR_RGBA = [56, 189, 248, 160]
_SWING_RED_RGBA = [229, 72, 77, 190]


def _box_transform_4x4(box: Box3D) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = np.asarray(box.rotation, dtype=np.float64)
    T[:3, 3] = np.asarray(box.center, dtype=np.float64)
    return T


def _candidate_severity_map(alerts: Sequence[ClearanceAlert]) -> dict[str, str]:
    rank = {"red": 2, "amber": 1}
    sev_by_id: dict[str, str] = {}
    for alert in alerts:
        cur = sev_by_id.get(alert.source_id)
        if cur is None or rank.get(alert.severity, 0) > rank.get(cur, 0):
            sev_by_id[alert.source_id] = alert.severity
    return sev_by_id


def _make_colored_box(extents: Sequence[float], transform: np.ndarray, rgba: Sequence[int]) -> trimesh.Trimesh:
    mesh = tm_box(extents=[max(0.01, float(e)) for e in extents], transform=transform)
    mesh.visual.face_colors = np.tile(np.asarray(rgba, dtype=np.uint8), (len(mesh.faces), 1))
    return mesh


def _make_sector_wedge(
    hinge_xz: Sequence[float],
    radius_m: float,
    start_angle_deg: float,
    sweep_deg: float,
    y0: float,
    height: float,
    rgba: Sequence[int],
    segments: int = 24,
) -> trimesh.Trimesh:
    """Build a watertight extruded circular sector wedge in room XZ coordinates."""
    hx, hz = float(hinge_xz[0]), float(hinge_xz[1])
    n_arc = max(4, int(segments))
    angles = np.linspace(
        math.radians(start_angle_deg),
        math.radians(start_angle_deg + sweep_deg),
        n_arc + 1,
    )
    if sweep_deg < 0:
        angles = angles[::-1]

    # Perimeter ring in XZ: hinge at 0, arc points 1..n_arc+1
    ring = [(hx, hz)] + [
        (hx + radius_m * math.cos(a), hz + radius_m * math.sin(a)) for a in angles
    ]
    n_ring = len(ring)
    y1 = y0 + height
    verts = np.array(
        [[x, y0, z] for x, z in ring] + [[x, y1, z] for x, z in ring],
        dtype=np.float64,
    )
    faces: list[list[int]] = []
    # Bottom (+Y down normal) and top (+Y up normal) triangle fans from hinge (index 0)
    for i in range(1, n_ring - 1):
        faces.append([0, i, i + 1])
        faces.append([n_ring, n_ring + i + 1, n_ring + i])
    # Side quads around perimeter
    for i in range(n_ring):
        j = (i + 1) % n_ring
        faces.append([i, n_ring + i, n_ring + j])
        faces.append([i, n_ring + j, j])

    mesh = trimesh.Trimesh(vertices=verts, faces=np.array(faces, dtype=np.int64), process=True)
    mesh.fix_normals()
    mesh.visual.face_colors = np.tile(np.asarray(rgba, dtype=np.uint8), (len(mesh.faces), 1))
    return mesh


def build_glb_scene(
    boxes: Sequence[Box3D],
    walls: Sequence[WallPlane] = (),
    door_swings: Sequence[DoorSwing] = (),
    alerts: Sequence[ClearanceAlert] | None = None,
) -> trimesh.Scene:
    """Assemble a trimesh Scene with watertight floor, walls, furniture boxes, and door swing wedges."""
    if alerts is None:
        alerts = evaluate_clearances(boxes, door_swings)
    sev_by_id = _candidate_severity_map(alerts)
    door_hits = {a.target_id for a in alerts if a.kind == "door_collision"}

    scene = trimesh.Scene()

    # Compute XZ bounds covering all boxes, walls, and door swings for floor slab sizing.
    xs: list[float] = [-2.0, 2.0]
    zs: list[float] = [-4.0, 0.5]
    for box in boxes:
        c = box.corners()
        xs.extend(c[:, 0].tolist())
        zs.extend(c[:, 2].tolist())
    for swing in door_swings:
        hx, hz = swing.hinge_xz
        xs.extend([hx - swing.radius_m, hx + swing.radius_m])
        zs.extend([hz - swing.radius_m, hz + swing.radius_m])
    for wall in walls:
        xs.append(float(wall.point[0]))
        zs.append(float(wall.point[2]))

    pad = 0.8
    min_x, max_x = min(xs) - pad, max(xs) + pad
    min_z, max_z = min(zs) - pad, max(zs) + pad
    floor_w = max(2.0, max_x - min_x)
    floor_d = max(2.0, max_z - min_z)
    floor_t = 0.04
    T_floor = np.eye(4, dtype=np.float64)
    T_floor[:3, 3] = [(min_x + max_x) * 0.5, -floor_t * 0.5, (min_z + max_z) * 0.5]
    scene.add_geometry(_make_colored_box([floor_w, floor_t, floor_d], T_floor, _FLOOR_RGBA), node_name="floor")

    for i, wall in enumerate(walls):
        n = np.asarray([wall.normal[0], 0.0, wall.normal[2]], dtype=np.float64)
        nrm = float(np.linalg.norm(n))
        if nrm < 1e-6:
            continue
        n /= nrm
        tangent = np.array([-n[2], 0.0, n[0]], dtype=np.float64)
        up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        R_wall = np.column_stack([tangent, up, n])
        T_wall = np.eye(4, dtype=np.float64)
        T_wall[:3, :3] = R_wall
        wall_t = 0.08
        T_wall[:3, 3] = [
            float(wall.point[0]) - n[0] * (wall_t * 0.5),
            float(wall.height) * 0.5,
            float(wall.point[2]) - n[2] * (wall_t * 0.5),
        ]
        scene.add_geometry(
            _make_colored_box([wall.width, wall.height, wall_t], T_wall, _WALL_RGBA),
            node_name=f"wall_{i + 1}_{wall.id}",
        )

    for box in boxes:
        if box.kind == "candidate":
            sev = sev_by_id.get(box.id)
            rgba = (
                _CANDIDATE_RED_RGBA
                if sev == "red"
                else (_CANDIDATE_AMBER_RGBA if sev == "amber" else _CANDIDATE_CLEAR_RGBA)
            )
        elif "door" in box.label.lower():
            rgba = _DOOR_RGBA
        else:
            rgba = _EXISTING_RGBA
        mesh = _make_colored_box(box.size, _box_transform_4x4(box), rgba)
        scene.add_geometry(mesh, node_name=f"{box.kind}_{box.id}")

    for swing in door_swings:
        rgba = _SWING_RED_RGBA if swing.id in door_hits else _SWING_CLEAR_RGBA
        wedge = _make_sector_wedge(
            hinge_xz=swing.hinge_xz,
            radius_m=swing.radius_m,
            start_angle_deg=swing.start_angle_deg,
            sweep_deg=swing.sweep_deg,
            y0=0.004,
            height=0.016,
            rgba=rgba,
        )
        scene.add_geometry(wedge, node_name=f"door_swing_{swing.id}")

    return scene


def export_glb_bytes(
    boxes: Sequence[Box3D],
    walls: Sequence[WallPlane] = (),
    door_swings: Sequence[DoorSwing] = (),
    alerts: Sequence[ClearanceAlert] | None = None,
) -> bytes:
    """Serialize watertight GLB binary bytes."""
    scene = build_glb_scene(boxes=boxes, walls=walls, door_swings=door_swings, alerts=alerts)
    data = scene.export(file_type="glb")
    return bytes(data)


def export_svg(
    boxes: Sequence[Box3D],
    walls: Sequence[WallPlane] = (),
    door_swings: Sequence[DoorSwing] = (),
    camera_poses: Sequence[CameraPose] = (),
    alerts: Sequence[ClearanceAlert] | None = None,
    scale_factor: float = 1.0,
    width_px: int = 1000,
    height_px: int = 760,
) -> str:
    """Render a dimensioned architectural 2D XZ SVG floorplan with clearance callouts."""
    if alerts is None:
        alerts = evaluate_clearances(boxes, door_swings)
    sev_by_id = _candidate_severity_map(alerts)
    door_hits = {a.target_id for a in alerts if a.kind == "door_collision"}

    xs: list[float] = []
    zs: list[float] = []
    for box in boxes:
        c = box.corners()
        xs.extend(c[:, 0].tolist())
        zs.extend(c[:, 2].tolist())
    for swing in door_swings:
        hx, hz = swing.hinge_xz
        xs.extend([hx - swing.radius_m, hx + swing.radius_m])
        zs.extend([hz - swing.radius_m, hz + swing.radius_m])
    for cam in camera_poses:
        xs.append(float(cam.position_room[0]))
        zs.append(float(cam.position_room[2]))
    wall_segments: list[tuple[np.ndarray, np.ndarray, str]] = []
    for wall in walls:
        n = np.asarray([wall.normal[0], wall.normal[2]], dtype=np.float64)
        nrm = float(np.linalg.norm(n)) or 1.0
        t = np.array([-n[1] / nrm, n[0] / nrm])
        p = np.array([wall.point[0], wall.point[2]])
        p1, p2 = p - t * (wall.width * 0.5), p + t * (wall.width * 0.5)
        wall_segments.append((p1, p2, wall.label))
        xs.extend([float(p1[0]), float(p2[0])])
        zs.extend([float(p1[1]), float(p2[1])])

    if not xs:
        xs, zs = [-2.0, 2.0], [-4.0, 0.0]

    min_x, max_x = min(xs) - 0.75, max(xs) + 0.75
    min_z, max_z = min(zs) - 0.75, max(zs) + 0.75
    span_x = max(2.0, max_x - min_x)
    span_z = max(2.0, max_z - min_z)

    pad_l, pad_r, pad_t, pad_b = 56.0, 40.0, 68.0, 86.0
    draw_w = width_px - pad_l - pad_r
    draw_h = height_px - pad_t - pad_b
    px_per_m = min(draw_w / span_x, draw_h / span_z)
    ox = pad_l + (draw_w - span_x * px_per_m) * 0.5
    oz = pad_t + (draw_h - span_z * px_per_m) * 0.5

    def to_px(x_m: float, z_m: float) -> tuple[float, float]:
        return ox + (x_m - min_x) * px_per_m, oz + (z_m - min_z) * px_per_m

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width_px}" height="{height_px}" '
        f'viewBox="0 0 {width_px} {height_px}" font-family="system-ui, -apple-system, Segoe UI, Roboto, sans-serif">',
        f'<rect width="{width_px}" height="{height_px}" fill="#0c0c0d"/>',
        f'<rect x="{pad_l - 12:.1f}" y="{pad_t - 12:.1f}" width="{draw_w + 24:.1f}" '
        f'height="{draw_h + 24:.1f}" rx="8" fill="#131315" stroke="#27272c" stroke-width="1"/>',
    ]

    # 0.5m metric grid lines
    gx_start = math.floor(min_x * 2.0) * 0.5
    gz_start = math.floor(min_z * 2.0) * 0.5
    gx = gx_start
    while gx <= max_x:
        px, _ = to_px(gx, min_z)
        is_major = abs(gx - round(gx)) < 1e-6
        stroke = "#2c2c32" if is_major else "#1a1a1d"
        parts.append(f'<line x1="{px:.1f}" y1="{oz:.1f}" x2="{px:.1f}" y2="{oz + span_z * px_per_m:.1f}" stroke="{stroke}" stroke-width="1"/>')
        if is_major:
            parts.append(f'<text x="{px:.1f}" y="{oz + span_z * px_per_m + 16:.1f}" fill="#a1a1aa" font-family="ui-monospace, SFMono-Regular, Menlo, Consolas, monospace" font-size="10" text-anchor="middle">{gx:.0f}m</text>')
        gx += 0.5
    gz = gz_start
    while gz <= max_z:
        _, pz = to_px(min_x, gz)
        is_major = abs(gz - round(gz)) < 1e-6
        stroke = "#2c2c32" if is_major else "#1a1a1d"
        parts.append(f'<line x1="{ox:.1f}" y1="{pz:.1f}" x2="{ox + span_x * px_per_m:.1f}" y2="{pz:.1f}" stroke="{stroke}" stroke-width="1"/>')
        if is_major:
            parts.append(f'<text x="{ox - 8:.1f}" y="{pz + 3:.1f}" fill="#a1a1aa" font-family="ui-monospace, SFMono-Regular, Menlo, Consolas, monospace" font-size="10" text-anchor="end">{gz:.0f}m</text>')
        gz += 0.5

    # Walls
    for p1, p2, _ in wall_segments:
        x1, y1 = to_px(float(p1[0]), float(p1[1]))
        x2, y2 = to_px(float(p2[0]), float(p2[1]))
        parts.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="#d4d4d8" stroke-width="5" stroke-linecap="round"/>')

    # Door swings
    for swing in door_swings:
        hx, hz = swing.hinge_xz
        cx_px, cy_px = to_px(hx, hz)
        r_px = swing.radius_m * px_per_m
        a0 = math.radians(swing.start_angle_deg)
        a1 = math.radians(swing.start_angle_deg + swing.sweep_deg)
        p0x, p0y = to_px(hx + swing.radius_m * math.cos(a0), hz + swing.radius_m * math.sin(a0))
        p1x, p1y = to_px(hx + swing.radius_m * math.cos(a1), hz + swing.radius_m * math.sin(a1))
        large_arc = 1 if abs(swing.sweep_deg) > 180 else 0
        sweep_flag = 1 if swing.sweep_deg >= 0 else 0
        is_hit = swing.id in door_hits
        stroke_c = "#f87171" if is_hit else "#60a5fa"
        fill_c = "rgba(248,113,113,0.18)" if is_hit else "rgba(96,165,250,0.14)"
        d_path = f"M {cx_px:.1f} {cy_px:.1f} L {p0x:.1f} {p0y:.1f} A {r_px:.1f} {r_px:.1f} 0 {large_arc} {sweep_flag} {p1x:.1f} {p1y:.1f} Z"
        parts.append(f'<path d="{d_path}" fill="{fill_c}" stroke="{stroke_c}" stroke-width="1.8" stroke-dasharray="5 3"/>')
        parts.append(f'<line x1="{cx_px:.1f}" y1="{cy_px:.1f}" x2="{p1x:.1f}" y2="{p1y:.1f}" stroke="{stroke_c}" stroke-width="2.5"/>')
        parts.append(f'<text x="{(cx_px + p1x)*0.5:.1f}" y="{(cy_px + p1y)*0.5 - 6:.1f}" fill="{stroke_c}" font-family="ui-monospace, SFMono-Regular, Menlo, Consolas, monospace" font-size="10" font-weight="600" text-anchor="middle">R={swing.radius_m:.2f}m</text>')

    # Furniture OBB footprints
    for box in boxes:
        poly = box.xz_polygon()
        pts_px = [to_px(float(p[0]), float(p[1])) for p in poly]
        pts_attr = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts_px)
        if box.kind == "candidate":
            sev = sev_by_id.get(box.id)
            if sev == "red":
                fill, stroke = "rgba(248,113,113,0.28)", "#f87171"
            elif sev == "amber":
                fill, stroke = "rgba(251,191,36,0.26)", "#fbbf24"
            else:
                fill, stroke = "rgba(52,211,153,0.22)", "#34d399"
            dash = ' stroke-dasharray="6 3"'
        elif "door" in box.label.lower():
            fill, stroke, dash = "rgba(45,212,191,0.24)", "#2dd4bf", ""
        else:
            fill, stroke, dash = "rgba(96,165,250,0.20)", "#60a5fa", ""

        parts.append(f'<polygon points="{pts_attr}" fill="{fill}" stroke="{stroke}" stroke-width="2"{dash}/>')
        lx, ly = to_px(box.center[0], box.center[2])
        dims_str = f"{box.size[0]:.2f}x{box.size[2]:.2f}m"
        parts.append(
            f'<text x="{lx:.1f}" y="{ly - 3:.1f}" fill="#f4f4f6" font-size="11" font-weight="600" text-anchor="middle">{escape(box.label)}</text>'
        )
        parts.append(
            f'<text x="{lx:.1f}" y="{ly + 11:.1f}" fill="#a1a1aa" font-family="ui-monospace, SFMono-Regular, Menlo, Consolas, monospace" font-size="9.5" text-anchor="middle">{dims_str}</text>'
        )

    # Camera pose icons
    for cam in camera_poses:
        cx_px, cy_px = to_px(float(cam.position_room[0]), float(cam.position_room[2]))
        R = np.asarray(cam.R_cam_to_room, dtype=np.float64)
        fwd = R @ np.array([0.0, 0.0, 1.0], dtype=np.float64)
        fn = math.hypot(fwd[0], fwd[2]) or 1.0
        fx, fz = fwd[0] / fn, fwd[2] / fn
        tx, ty = to_px(float(cam.position_room[0]) + fx * 0.55, float(cam.position_room[2]) + fz * 0.55)
        parts.append(f'<line x1="{cx_px:.1f}" y1="{cy_px:.1f}" x2="{tx:.1f}" y2="{ty:.1f}" stroke="#f06a43" stroke-width="2"/>')
        parts.append(f'<circle cx="{cx_px:.1f}" cy="{cy_px:.1f}" r="5" fill="#f06a43" stroke="#0c0c0d" stroke-width="1.5"/>')
        parts.append(f'<text x="{cx_px + 8:.1f}" y="{cy_px + 3:.1f}" fill="#ffb39b" font-family="ui-monospace, SFMono-Regular, Menlo, Consolas, monospace" font-size="10" font-weight="600">Cam {cam.view_index + 1}</text>')

    # Clearance callout lines
    for alert in alerts:
        if not alert.point_a_xz or not alert.point_b_xz:
            continue
        x1, y1 = to_px(alert.point_a_xz[0], alert.point_a_xz[1])
        x2, y2 = to_px(alert.point_b_xz[0], alert.point_b_xz[1])
        col = "#f87171" if alert.severity == "red" else "#fbbf24"
        parts.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{col}" stroke-width="2" stroke-dasharray="3 2"/>')
        parts.append(f'<circle cx="{x1:.1f}" cy="{y1:.1f}" r="3.5" fill="{col}"/>')
        parts.append(f'<circle cx="{x2:.1f}" cy="{y2:.1f}" r="3.5" fill="{col}"/>')
        mx, my = (x1 + x2) * 0.5, (y1 + y2) * 0.5
        parts.append(
            f'<rect x="{mx - 30:.1f}" y="{my - 18:.1f}" width="60" height="15" rx="4" fill="#0c0c0d" stroke="{col}" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{mx:.1f}" y="{my - 7:.1f}" fill="{col}" font-family="ui-monospace, SFMono-Regular, Menlo, Consolas, monospace" font-size="9.5" font-weight="700" text-anchor="middle">{alert.clearance_m:.2f}m</text>'
        )

    # Header & scale bar footer
    parts.append(
        f'<text x="{pad_l:.1f}" y="28" fill="#f4f4f6" font-size="16" font-weight="700">RoomScale Floorplan (Top-Down Metric XZ)</text>'
    )
    parts.append(
        f'<text x="{pad_l:.1f}" y="46" fill="#a1a1aa" font-family="ui-monospace, SFMono-Regular, Menlo, Consolas, monospace" font-size="11">Scale: {scale_factor:.4f}x | Walkway min: 0.60 m | Tolerance band: ±5 cm | Alerts: {len(alerts)}</text>'
    )

    max_bar_px = max(60.0, min(200.0, (width_px - 420) - pad_l - 24.0))
    step = next((s for s in (0.5, 1.0, 2.0, 5.0) if 60.0 <= s * px_per_m <= max_bar_px), None)
    if step is None:
        fitting = [s for s in (0.1, 0.25, 0.5, 1.0, 2.0, 5.0) if s * px_per_m <= max_bar_px]
        step = fitting[-1] if fitting else min((0.5, 1.0, 2.0, 5.0), key=lambda s: abs(s * px_per_m - 120.0))
    bar_len_px = min(step * px_per_m, max_bar_px)
    bar_x = pad_l
    bar_y = height_px - 34
    parts.append(f'<line x1="{bar_x:.1f}" y1="{bar_y:.1f}" x2="{bar_x + bar_len_px:.1f}" y2="{bar_y:.1f}" stroke="#f4f4f6" stroke-width="3"/>')
    parts.append(f'<line x1="{bar_x:.1f}" y1="{bar_y - 5:.1f}" x2="{bar_x:.1f}" y2="{bar_y + 5:.1f}" stroke="#f4f4f6" stroke-width="2"/>')
    parts.append(f'<line x1="{bar_x + bar_len_px:.1f}" y1="{bar_y - 5:.1f}" x2="{bar_x + bar_len_px:.1f}" y2="{bar_y + 5:.1f}" stroke="#f4f4f6" stroke-width="2"/>')
    parts.append(f'<text x="{bar_x + bar_len_px * 0.5:.1f}" y="{bar_y - 8:.1f}" fill="#f4f4f6" font-family="ui-monospace, SFMono-Regular, Menlo, Consolas, monospace" font-size="10.5" font-weight="600" text-anchor="middle">{step:g} m</text>')

    # Legend
    lx = width_px - 420
    for idx, (lbl, col) in enumerate(
        [("Existing", "#60a5fa"), ("Candidate Clear", "#34d399"), ("Narrow (<0.60m)", "#fbbf24"), ("Collision / Door", "#f87171")]
    ):
        ix = lx + idx * 102
        parts.append(f'<rect x="{ix}" y="{bar_y - 9}" width="12" height="12" rx="2" fill="{col}"/>')
        parts.append(f'<text x="{ix + 16}" y="{bar_y + 1}" fill="#d4d4d8" font-size="10">{escape(lbl)}</text>')

    parts.append("</svg>")
    return "\n".join(parts)


_BOX_FACES = [
    (0, 1, 2, 3),  # -z
    (4, 5, 6, 7),  # +z
    (0, 1, 5, 4),  # -y
    (2, 3, 7, 6),  # +y
    (1, 2, 6, 5),  # +x
    (0, 3, 7, 4),  # -x
]

_BOX_EDGES = [
    (0, 1), (1, 2), (2, 3), (3, 0),
    (4, 5), (5, 6), (6, 7), (7, 4),
    (0, 4), (1, 5), (2, 6), (3, 7),
]


def _rasterize_box_depth(
    box: Box3D,
    pose: CameraPose,
) -> tuple[np.ndarray, np.ndarray, list[tuple[float, float] | None]]:
    """Project a Box3D into camera space and compute per-pixel nearest depth buffer (H, W)."""
    w, h = pose.intrinsics.width, pose.intrinsics.height
    R_cam = np.asarray(pose.R_cam_to_room, dtype=np.float64)
    cam_pos = np.asarray(pose.position_room, dtype=np.float64)

    corners_room = box.corners()
    corners_cam = (corners_room - cam_pos[None, :]) @ R_cam  # row-wise R_cam.T @ (p - cam_pos)
    proj_pts: list[tuple[float, float] | None] = [
        pose.intrinsics.project_point(c) for c in corners_cam
    ]

    z_buf = np.full((h, w), np.inf, dtype=np.float32)
    mask_all = np.zeros((h, w), dtype=bool)
    uu, vv = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))

    for face in _BOX_FACES:
        verts = corners_cam[list(face)]
        if np.any(verts[:, 2] <= 0.08):
            continue
        pts2d = [pose.intrinsics.project_point(v) for v in verts]
        if any(p is None for p in pts2d):
            continue

        # Face plane equation in camera space: dot(n, x) + d = 0
        e1 = verts[1] - verts[0]
        e2 = verts[2] - verts[0]
        n = np.cross(e1, e2)
        nrm = float(np.linalg.norm(n))
        if nrm < 1e-8:
            continue
        n /= nrm
        d_plane = -float(np.dot(n, verts[0]))

        poly_img = Image.new("L", (w, h), 0)
        ImageDraw.Draw(poly_img).polygon([(float(p[0]), float(p[1])) for p in pts2d if p], fill=1)
        fmask = np.asarray(poly_img, dtype=bool)
        if not np.any(fmask):
            continue

        # Ray intersection depth z = -d_plane / (nx*(u-cx)/fx + ny*(v-cy)/fy + nz)
        rx = (uu[fmask] - pose.intrinsics.cx) / pose.intrinsics.fx
        ry = (vv[fmask] - pose.intrinsics.cy) / pose.intrinsics.fy
        denom = n[0] * rx + n[1] * ry + n[2]
        valid = np.abs(denom) > 1e-5
        if not np.any(valid):
            continue

        ys, xs = np.nonzero(fmask)
        ys, xs = ys[valid], xs[valid]
        z_vals = (-d_plane / denom[valid]).astype(np.float32)
        positive = z_vals > 0.08
        ys, xs, z_vals = ys[positive], xs[positive], z_vals[positive]
        closer = z_vals < z_buf[ys, xs]
        z_buf[ys[closer], xs[closer]] = z_vals[closer]
        mask_all[ys[closer], xs[closer]] = True

    return z_buf, mask_all, proj_pts


def render_occlusion_composite(
    image: Image.Image,
    pose: CameraPose,
    candidate_boxes: Sequence[Box3D],
    existing_boxes: Sequence[Box3D] = (),
    alerts: Sequence[ClearanceAlert] | None = None,
) -> bytes:
    """Composite candidate boxes onto the original photo, masked behind closer foreground masks."""
    base = image.convert("RGBA")
    w, h = base.size
    if (w, h) != (pose.intrinsics.width, pose.intrinsics.height):
        pose = CameraPose(
            view_index=pose.view_index,
            intrinsics=type(pose.intrinsics)(
                width=w,
                height=h,
                hfov_deg=pose.intrinsics.hfov_deg,
                vfov_deg=pose.intrinsics.vfov_deg,
            ),
            R_cam_to_room=pose.R_cam_to_room,
            position_room=pose.position_room,
            image_name=pose.image_name,
        )

    if alerts is None:
        alerts = evaluate_clearances(list(existing_boxes) + list(candidate_boxes))
    sev_by_id = _candidate_severity_map(alerts)

    # Build foreground depth map from existing boxes with segmentation masks (or projected box masks).
    fg_depth = np.full((h, w), np.inf, dtype=np.float32)
    R_cam = np.asarray(pose.R_cam_to_room, dtype=np.float64)
    cam_pos = np.asarray(pose.position_room, dtype=np.float64)
    for obj in existing_boxes:
        c_cam = R_cam.T @ (np.asarray(obj.center, dtype=np.float64) - cam_pos)
        obj_depth = float(c_cam[2])
        if obj_depth <= 0.05:
            continue
        if obj.mask_rle is not None:
            m = rle_to_mask(obj.mask_rle)
            if m.shape != (h, w):
                m_img = Image.fromarray((m.astype(np.uint8) * 255)).resize((w, h), Image.NEAREST)
                m = np.asarray(m_img) > 0
            # Slight conservative depth offset (-half min size) keeps foreground edge naturally in front.
            eff_d = max(0.05, obj_depth - min(obj.size) * 0.25)
            fg_depth[m] = np.minimum(fg_depth[m], eff_d)

    overlay = np.zeros((h, w, 4), dtype=np.uint8)
    edge_layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))

    for cand in candidate_boxes:
        z_cand, mask_cand, proj_pts = _rasterize_box_depth(cand, pose)
        if not np.any(mask_cand):
            continue

        sev = sev_by_id.get(cand.id)
        if sev == "red":
            rgb = (239, 68, 68)
        elif sev == "amber":
            rgb = (245, 158, 11)
        else:
            rgb = (34, 197, 94)

        visible = mask_cand & (z_cand <= fg_depth + 0.02)
        overlay[visible] = [rgb[0], rgb[1], rgb[2], 125]

        # Draw crisp wireframe edges (attenuated where behind closer foreground masks).
        temp_edge = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        tdraw = ImageDraw.Draw(temp_edge)
        for i0, i1 in _BOX_EDGES:
            p0, p1 = proj_pts[i0], proj_pts[i1]
            if p0 is not None and p1 is not None:
                tdraw.line([p0, p1], fill=(rgb[0], rgb[1], rgb[2], 235), width=max(2, int(round(w / 450))))
        edge_arr = np.asarray(temp_edge, dtype=np.uint8).copy()
        z_edge = minimum_filter(z_cand, size=5)
        z_cand_min = float(z_cand[mask_cand].min())
        occ_edge = np.isfinite(fg_depth) & (fg_depth < np.where(np.isfinite(z_edge), z_edge, z_cand_min))
        edge_arr[occ_edge, 3] = (edge_arr[occ_edge, 3].astype(np.float32) * 0.22).astype(np.uint8)
        edge_layer = Image.alpha_composite(edge_layer, Image.fromarray(edge_arr, mode="RGBA"))

        # Label tag near top center of visible projection
        ys_v, xs_v = np.nonzero(visible if np.any(visible) else mask_cand)
        font_sz = max(16, w // 90)
        try:
            font = ImageFont.load_default(size=font_sz)
        except TypeError:  # pragma: no cover - Pillow < 10.1
            font = ImageFont.load_default()
        edge_draw = ImageDraw.Draw(edge_layer)
        tag = f"{cand.label} ({cand.size[0]:.2f}x{cand.size[2]:.2f}x{cand.size[1]:.2f}m)"
        bbox = edge_draw.textbbox((0, 0), tag, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        pad_x, pad_y = max(8, font_sz // 2), max(5, font_sz // 3)
        tx = int(np.clip(np.mean(xs_v), tw // 2 + pad_x + 4, max(tw // 2 + pad_x + 4, w - tw // 2 - pad_x - 4)))
        ty = max(th // 2 + pad_y + 4, int(np.min(ys_v)) - th - pad_y)
        edge_draw.rounded_rectangle(
            [tx - tw // 2 - pad_x, ty - th // 2 - pad_y, tx + tw // 2 + pad_x, ty + th // 2 + pad_y],
            radius=6,
            fill=(15, 23, 42, 220),
            outline=(*rgb, 245),
            width=max(2, w // 700),
        )
        edge_draw.text((tx - tw // 2, ty - th // 2 - bbox[1]), tag, fill=(248, 250, 252, 255), font=font)

    combined = Image.alpha_composite(base, Image.fromarray(overlay, mode="RGBA"))
    combined = Image.alpha_composite(combined, edge_layer)
    buf = io.BytesIO()
    combined.convert("RGB").save(buf, format="PNG")
    return buf.getvalue()

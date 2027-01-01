"""FastAPI web server and REST API for RoomScale."""

from __future__ import annotations

import asyncio
import io
import math
import sys
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel, Field

from . import __version__
from .exif_fov import ImageLoadError, PhotoInfo
from .exporter import export_glb_bytes, export_svg, render_occlusion_composite
from .geometry import (
    DEFAULT_CEILING_HEIGHT_M,
    DEFAULT_DOOR_HEIGHT_M,
    Box3D,
    CameraIntrinsics,
    CameraPose,
    DeliveryPose,
    DoorSwing,
    WallPlane,
    build_roomtwin_config,
    calibrate_scale,
    evaluate_clearances,
    make_candidate_box,
    measure_pixel_span_3d,
    plan_delivery_path,
    scale_scene_elements,
    serialize_roomtwin_yaml,
)
from .molmo_client import (
    DEFAULT_CATEGORIES,
    DEFAULT_MODEL_ID,
    Molmo3Client,
    MolmoError,
    load_images_for_analysis,
)

STATIC_DIR = Path(__file__).resolve().parent / "static"


class CalibrateRequest(BaseModel):
    mode: str = Field(default="pixel_span", description="pixel_span | box_edge")
    view_index: int = 0
    p1: list[float] | None = None
    p2: list[float] | None = None
    plane: str = "auto"  # auto | floor | vertical
    box_id: str | None = None
    known_meters: float = Field(gt=0.0, le=50.0)


class CandidateRequest(BaseModel):
    id: str | None = None
    label: str = "L-Desk"
    width_m: float = Field(gt=0.01, le=20.0)
    depth_m: float = Field(gt=0.01, le=20.0)
    height_m: float = Field(gt=0.01, le=10.0)
    center_xz: list[float] = Field(default_factory=lambda: [0.0, -2.0], min_length=2, max_length=2)
    yaw_deg: float = 0.0
    elevation_m: float = 0.0


class DoorSwingRequest(BaseModel):
    id: str | None = None
    label: str = "Door Swing"
    hinge_xz: list[float] = Field(min_length=2, max_length=2)
    radius_m: float = Field(gt=0.1, le=3.0, default=0.85)
    start_angle_deg: float = 0.0
    sweep_deg: float = Field(ge=-360.0, le=360.0, default=90.0)


class DeliveryPathRequest(BaseModel):
    candidate_id: str | None = None
    width_m: float | None = Field(default=None, gt=0.01, le=20.0)
    depth_m: float | None = Field(default=None, gt=0.01, le=20.0)
    height_m: float | None = Field(default=None, gt=0.01, le=10.0)
    start_xz: list[float] = Field(min_length=2, max_length=2)
    start_yaw_deg: float = 0.0
    goal_xz: list[float] | None = Field(default=None, min_length=2, max_length=2)
    goal_yaw_deg: float | None = None
    ceiling_height_m: float = Field(default=DEFAULT_CEILING_HEIGHT_M, gt=0.5, le=15.0)
    clearance_margin_m: float = Field(default=0.02, ge=0.0, le=1.0)
    allow_tilt: bool = True
    grid_step_m: float = Field(default=0.15, gt=0.02, le=1.0)
    yaw_step_deg: float = Field(default=15.0, gt=1.0, le=90.0)
    include_door_swings: bool = False


@dataclass
class RoomSession:
    session_id: str
    photos: list[tuple[str, Image.Image, PhotoInfo]]
    raw_boxes: list[Box3D]
    raw_walls: list[WallPlane]
    raw_poses: list[CameraPose]
    raw_door_swings: list[DoorSwing]
    scale: float = 1.0
    calibration: dict[str, Any] = field(default_factory=dict)
    candidates: list[Box3D] = field(default_factory=list)

    def scaled_state(self) -> tuple[list[Box3D], list[WallPlane], list[CameraPose], list[DoorSwing]]:
        return scale_scene_elements(
            self.raw_boxes, self.raw_walls, self.raw_poses, self.raw_door_swings, self.scale
        )

    def to_response(self) -> dict[str, Any]:
        existing, walls, poses, swings = self.scaled_state()
        all_boxes = existing + self.candidates
        alerts = evaluate_clearances(all_boxes, swings)
        return {
            "session_id": self.session_id,
            "scale": round(float(self.scale), 6),
            "calibration": self.calibration,
            "photos": [
                {
                    "view_index": idx,
                    "name": name,
                    "width": info.width,
                    "height": info.height,
                    "hfov_deg": info.hfov_deg,
                    "vfov_deg": info.vfov_deg,
                    "fov_source": info.fov_source,
                    "url": f"/api/session/{self.session_id}/photo/{idx}",
                }
                for idx, (name, _, info) in enumerate(self.photos)
            ],
            "boxes": [b.to_dict() for b in all_boxes],
            "walls": [w.to_dict() for w in walls],
            "camera_poses": [p.to_dict() for p in poses],
            "door_swings": [d.to_dict() for d in swings],
            "alerts": [a.to_dict() for a in alerts],
        }


def _store_session(app: FastAPI, session: RoomSession, max_sessions: int = 16) -> None:
    app.state.sessions[session.session_id] = session
    while len(app.state.sessions) > max_sessions:
        oldest_id = next(iter(app.state.sessions))
        app.state.sessions.pop(oldest_id, None)


def _session_or_404(app: FastAPI, sid: str) -> RoomSession:
    session = app.state.sessions.get(sid)
    if session is None:
        raise HTTPException(status_code=404, detail=f"Session {sid!r} not found. Upload photos first.")
    return session


def _resolve_calibration_plane(
    session: RoomSession,
    view_index: int,
    p1: list[float],
    p2: list[float],
    plane_mode: str,
    box_id: str | None,
) -> tuple[list[float], list[float]]:
    """Choose a room-space calibration plane (floor horizontal or vertical facing camera)."""
    pose = session.raw_poses[view_index]
    R_cam = np.asarray(pose.R_cam_to_room, dtype=np.float64)
    cam_pos = np.asarray(pose.position_room, dtype=np.float64)
    fwd = R_cam @ np.array([0.0, 0.0, 1.0], dtype=np.float64)
    horiz_fwd = np.array([fwd[0], 0.0, fwd[2]], dtype=np.float64)
    hn = float(np.linalg.norm(horiz_fwd))
    horiz_fwd = horiz_fwd / hn if hn > 1e-6 else np.array([0.0, 0.0, -1.0], dtype=np.float64)

    target_box: Box3D | None = None
    if box_id:
        for b in session.raw_boxes:
            if b.id == box_id:
                target_box = b
                break
    elif plane_mode == "auto":
        # Check if midpoint pixel falls inside/near any detected box's projected footprint.
        mx, my = (p1[0] + p2[0]) * 0.5, (p1[1] + p2[1]) * 0.5
        best_dist = float("inf")
        for b in session.raw_boxes:
            if b.view_index != view_index or not b.center_2d:
                continue
            d_px = math.hypot(b.center_2d[0] - mx, b.center_2d[1] - my)
            if d_px < best_dist and d_px < max(pose.intrinsics.width, pose.intrinsics.height) * 0.28:
                best_dist = d_px
                target_box = b

    if plane_mode == "floor" or (plane_mode == "auto" and target_box is None):
        return [0.0, 0.0, 0.0], [0.0, 1.0, 0.0]

    if target_box is not None:
        # Front vertical plane of the selected/nearest box facing the camera.
        c = np.asarray(target_box.center, dtype=np.float64)
        half_z = min(target_box.size) * 0.4
        plane_pt = c - horiz_fwd * half_z
        return plane_pt.tolist(), (-horiz_fwd).tolist()

    # Default vertical calibration plane 2.5 raw units in front of camera.
    plane_pt = cam_pos + horiz_fwd * 2.5
    return plane_pt.tolist(), (-horiz_fwd).tolist()


def create_app(molmo_client: Molmo3Client | None = None) -> FastAPI:
    """Create and configure the RoomScale FastAPI application."""
    app = FastAPI(title="RoomScale", version=__version__)
    app.state.molmo = molmo_client or Molmo3Client()
    app.state.sessions = {}

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        html_path = STATIC_DIR / "index.html"
        if not html_path.exists():
            raise HTTPException(status_code=500, detail="Static UI missing.")
        return HTMLResponse(html_path.read_text(encoding="utf-8"))

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        cuda_ok = False
        gpu_name = None
        try:
            import torch

            cuda_ok = bool(torch.cuda.is_available())
            if cuda_ok:
                gpu_name = torch.cuda.get_device_name(0)
        except Exception:
            pass
        return {
            "status": "ok",
            "version": __version__,
            "cuda": cuda_ok,
            "gpu": gpu_name,
            "model_id": app.state.molmo.model_id,
            "model_loaded": app.state.molmo.is_loaded,
        }

    @app.post("/api/analyze")
    async def analyze(
        files: list[UploadFile] = File(...),
        categories: str = Form(DEFAULT_CATEGORIES),
        hfov_override: float | None = Form(None),
        vfov_override: float | None = Form(None),
    ) -> JSONResponse:
        if not (1 <= len(files) <= 4):
            raise HTTPException(status_code=400, detail="Upload between 1 and 4 room photos.")
        raw_items: list[tuple[str, bytes]] = []
        for f in files:
            data = await f.read()
            raw_items.append((f.filename or "photo.jpg", data))
        try:
            photos = await asyncio.to_thread(
                load_images_for_analysis,
                raw_items,
                hfov_override=hfov_override,
                vfov_override=vfov_override,
            )
            scene = await asyncio.to_thread(app.state.molmo.analyze_photos, photos, categories)
        except ImageLoadError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except MolmoError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        sid = uuid.uuid4().hex[:12]
        session = RoomSession(
            session_id=sid,
            photos=photos,
            raw_boxes=scene["boxes"],
            raw_walls=scene["walls"],
            raw_poses=scene["camera_poses"],
            raw_door_swings=scene["door_swings"],
            scale=1.0,
            calibration={"mode": "uncalibrated", "scale": 1.0},
        )
        _store_session(app, session)
        return JSONResponse(session.to_response())

    @app.post("/api/session/load")
    def load_session_from_json(payload: dict[str, Any]) -> JSONResponse:
        """Load a pre-computed scene JSON payload (e.g. from CLI scan) for interactive inspection."""
        try:
            boxes_all = [Box3D.from_dict(b) for b in payload.get("boxes", [])]
            raw_boxes = [b for b in boxes_all if b.kind != "candidate"]
            candidates = [b for b in boxes_all if b.kind == "candidate"]
            walls = [WallPlane.from_dict(w) for w in payload.get("walls", [])]
            poses = [CameraPose.from_dict(p) for p in payload.get("camera_poses", [])]
            swings = [DoorSwing.from_dict(d) for d in payload.get("door_swings", [])]
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid scene JSON: {exc}") from exc

        if not poses:
            poses = [
                CameraPose(
                    view_index=0,
                    intrinsics=CameraIntrinsics(width=1280, height=960, hfov_deg=69.0, vfov_deg=54.0),
                    R_cam_to_room=[[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]],
                    position_room=[0.0, 1.4, 0.0],
                    image_name="loaded_scene",
                )
            ]

        photos: list[tuple[str, Image.Image, PhotoInfo]] = []
        for pose in poses:
            w, h = pose.intrinsics.width, pose.intrinsics.height
            blank = Image.new("RGB", (min(2048, max(64, w)), min(2048, max(64, h))), color=(24, 34, 54))
            photos.append(
                (
                    pose.image_name or f"view_{pose.view_index}.png",
                    blank,
                    PhotoInfo(
                        width=w,
                        height=h,
                        hfov_deg=pose.intrinsics.hfov_deg,
                        vfov_deg=pose.intrinsics.vfov_deg,
                        fov_source="scene_json",
                    ),
                )
            )

        sid = uuid.uuid4().hex[:12]
        scale = float(payload.get("scale", 1.0))
        if not math.isfinite(scale) or scale <= 0:
            raise HTTPException(status_code=400, detail="Scene scale must be positive.")
        # Normalize raw geometry to scale=1.0 so future calibration stays consistent.
        raw_b, raw_w, raw_p, raw_d = scale_scene_elements(raw_boxes, walls, poses, swings, 1.0 / scale)
        session = RoomSession(
            session_id=sid,
            photos=photos,
            raw_boxes=raw_b,
            raw_walls=raw_w,
            raw_poses=raw_p,
            raw_door_swings=raw_d,
            scale=scale,
            calibration=payload.get("calibration") or {"mode": "loaded", "scale": scale},
            candidates=candidates,
        )
        _store_session(app, session)
        return JSONResponse(session.to_response())

    @app.get("/api/session/{sid}")
    def get_session(sid: str) -> JSONResponse:
        session = _session_or_404(app, sid)
        return JSONResponse(session.to_response())

    @app.get("/api/session/{sid}/photo/{view_index}")
    def get_photo(sid: str, view_index: int) -> Response:
        session = _session_or_404(app, sid)
        if not (0 <= view_index < len(session.photos)):
            raise HTTPException(status_code=404, detail=f"View index {view_index} out of range.")
        _, img, _ = session.photos[view_index]
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=90)
        return Response(content=buf.getvalue(), media_type="image/jpeg")

    @app.post("/api/session/{sid}/calibrate")
    def calibrate(sid: str, req: CalibrateRequest) -> JSONResponse:
        session = _session_or_404(app, sid)
        try:
            if req.mode == "box_edge":
                target = next((b for b in session.raw_boxes if b.id == req.box_id), None)
                if target is None:
                    raise ValueError("Select an existing object box to calibrate by box edge.")
                raw_span = target.horizontal_span()
                scale = calibrate_scale(raw_span, req.known_meters)
                session.scale = scale
                session.calibration = {
                    "mode": "box_edge",
                    "box_id": target.id,
                    "box_label": target.label,
                    "raw_span": round(raw_span, 4),
                    "known_meters": round(req.known_meters, 4),
                    "scale": round(scale, 6),
                }
            elif req.mode == "pixel_span":
                if not req.p1 or not req.p2 or len(req.p1) != 2 or len(req.p2) != 2:
                    raise ValueError("Click two pixel endpoints [x, y] to calibrate.")
                if not (0 <= req.view_index < len(session.raw_poses)):
                    raise ValueError(f"Invalid view_index {req.view_index}.")
                pose = session.raw_poses[req.view_index]
                plane_pt, plane_nrm = _resolve_calibration_plane(
                    session, req.view_index, req.p1, req.p2, req.plane, req.box_id
                )
                raw_span = measure_pixel_span_3d(
                    req.p1,
                    req.p2,
                    pose.intrinsics,
                    np.asarray(pose.R_cam_to_room, dtype=np.float64),
                    camera_pos_room=pose.position_room,
                    plane_point_room=plane_pt,
                    plane_normal_room=plane_nrm,
                )
                scale = calibrate_scale(raw_span, req.known_meters)
                session.scale = scale
                session.calibration = {
                    "mode": "pixel_span",
                    "view_index": req.view_index,
                    "plane": req.plane,
                    "raw_span": round(raw_span, 4),
                    "known_meters": round(req.known_meters, 4),
                    "scale": round(scale, 6),
                }
            else:
                raise ValueError(f"Unsupported calibration mode {req.mode!r}.")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return JSONResponse(session.to_response())

    @app.post("/api/session/{sid}/candidates")
    def upsert_candidate(sid: str, req: CandidateRequest) -> JSONResponse:
        session = _session_or_404(app, sid)
        cid = req.id or f"cand_{uuid.uuid4().hex[:6]}"
        box = make_candidate_box(
            box_id=cid,
            label=req.label.strip() or "Candidate",
            width_m=req.width_m,
            depth_m=req.depth_m,
            height_m=req.height_m,
            center_xz=req.center_xz,
            yaw_deg=req.yaw_deg,
            elevation_m=req.elevation_m,
        )
        session.candidates = [b for b in session.candidates if b.id != cid] + [box]
        return JSONResponse(session.to_response())

    @app.delete("/api/session/{sid}/candidates/{cid}")
    def delete_candidate(sid: str, cid: str) -> JSONResponse:
        session = _session_or_404(app, sid)
        session.candidates = [b for b in session.candidates if b.id != cid]
        return JSONResponse(session.to_response())

    @app.post("/api/session/{sid}/doors")
    def upsert_door(sid: str, req: DoorSwingRequest) -> JSONResponse:
        session = _session_or_404(app, sid)
        inv = 1.0 / session.scale
        did = req.id or f"door_{uuid.uuid4().hex[:6]}"
        swing = DoorSwing(
            id=did,
            label=req.label.strip() or "Door Swing",
            hinge_xz=[float(req.hinge_xz[0]) * inv, float(req.hinge_xz[1]) * inv],
            radius_m=float(req.radius_m) * inv,
            start_angle_deg=float(req.start_angle_deg),
            sweep_deg=float(req.sweep_deg),
            y_min=0.0,
            y_max=DEFAULT_DOOR_HEIGHT_M * inv,
        )
        session.raw_door_swings = [d for d in session.raw_door_swings if d.id != did] + [swing]
        return JSONResponse(session.to_response())

    @app.delete("/api/session/{sid}/doors/{did}")
    def delete_door(sid: str, did: str) -> JSONResponse:
        session = _session_or_404(app, sid)
        session.raw_door_swings = [d for d in session.raw_door_swings if d.id != did]
        return JSONResponse(session.to_response())

    @app.get("/api/session/{sid}/export/glb")
    def download_glb(sid: str) -> Response:
        session = _session_or_404(app, sid)
        existing, walls, _, swings = session.scaled_state()
        all_boxes = existing + session.candidates
        alerts = evaluate_clearances(all_boxes, swings)
        glb = export_glb_bytes(boxes=all_boxes, walls=walls, door_swings=swings, alerts=alerts)
        return Response(
            content=glb,
            media_type="model/gltf-binary",
            headers={"Content-Disposition": 'attachment; filename="room.glb"'},
        )

    @app.get("/api/session/{sid}/export/svg")
    def download_svg(sid: str) -> Response:
        session = _session_or_404(app, sid)
        existing, walls, poses, swings = session.scaled_state()
        all_boxes = existing + session.candidates
        alerts = evaluate_clearances(all_boxes, swings)
        svg = export_svg(
            boxes=all_boxes,
            walls=walls,
            door_swings=swings,
            camera_poses=poses,
            alerts=alerts,
            scale_factor=session.scale,
        )
        return Response(
            content=svg.encode("utf-8"),
            media_type="image/svg+xml",
            headers={"Content-Disposition": 'attachment; filename="floorplan.svg"'},
        )

    def _build_session_roomtwin(
        sid: str,
        splat: str,
        frame: str,
        include_candidates: bool,
        ceiling_cut: float | None,
    ) -> tuple[dict[str, Any], Any, str]:
        session = _session_or_404(app, sid)
        existing, walls, poses, _ = session.scaled_state()
        all_boxes = existing + session.candidates
        try:
            config, calib = build_roomtwin_config(
                boxes=all_boxes,
                walls=walls,
                camera_poses=poses,
                scale=session.scale,
                splat=splat,
                calibration_meta=session.calibration,
                coordinate_frame=frame,
                ceiling_cut=ceiling_cut,
                include_candidates=include_candidates,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return config, calib, serialize_roomtwin_yaml(config, calib)

    @app.get("/api/session/{sid}/export/roomtwin")
    def export_roomtwin_json(
        sid: str,
        splat: str = "/local/roomtwin/room.spz",
        frame: str = "room",
        include_candidates: bool = False,
        ceiling_cut: float | None = None,
    ) -> JSONResponse:
        config, calib, yaml_text = _build_session_roomtwin(sid, splat, frame, include_candidates, ceiling_cut)
        return JSONResponse({"calibration": calib.to_dict(), "config": config, "yaml": yaml_text})

    @app.get("/api/session/{sid}/export/roomtwin.yaml")
    def download_roomtwin_yaml(
        sid: str,
        splat: str = "/local/roomtwin/room.spz",
        frame: str = "room",
        include_candidates: bool = False,
        ceiling_cut: float | None = None,
    ) -> Response:
        _, _, yaml_text = _build_session_roomtwin(sid, splat, frame, include_candidates, ceiling_cut)
        return Response(
            content=yaml_text.encode("utf-8"),
            media_type="text/yaml; charset=utf-8",
            headers={"Content-Disposition": 'attachment; filename="roomtwin.yaml"'},
        )

    @app.post("/api/session/{sid}/delivery-path")
    def compute_delivery_path(sid: str, req: DeliveryPathRequest) -> JSONResponse:
        session = _session_or_404(app, sid)
        existing, walls, _, swings = session.scaled_state()
        exclude_ids: list[str] = []
        width_m, depth_m, height_m = req.width_m, req.depth_m, req.height_m
        goal_xz = req.goal_xz
        goal_yaw = req.goal_yaw_deg

        if req.candidate_id is not None:
            cand = next((b for b in session.candidates if b.id == req.candidate_id), None)
            if cand is None:
                raise HTTPException(status_code=404, detail=f"Candidate {req.candidate_id!r} not found.")
            exclude_ids.append(cand.id)
            width_m = width_m or float(cand.size[0])
            height_m = height_m or float(cand.size[1])
            depth_m = depth_m or float(cand.size[2])
            if goal_xz is None:
                goal_xz = [float(cand.center[0]), float(cand.center[2])]
            if goal_yaw is None:
                R_c = np.asarray(cand.rotation, dtype=np.float64)
                goal_yaw = math.degrees(math.atan2(-R_c[2, 0], R_c[0, 0]))

        if width_m is None or depth_m is None or height_m is None:
            raise HTTPException(
                status_code=400,
                detail="Provide candidate_id or explicit width_m, depth_m, and height_m.",
            )
        if goal_xz is None:
            raise HTTPException(status_code=400, detail="Provide goal_xz or candidate_id.")

        start_pose = DeliveryPose(x=req.start_xz[0], z=req.start_xz[1], yaw_deg=req.start_yaw_deg)
        goal_pose = DeliveryPose(x=goal_xz[0], z=goal_xz[1], yaw_deg=goal_yaw or 0.0)
        try:
            result = plan_delivery_path(
                width_m=width_m,
                depth_m=depth_m,
                height_m=height_m,
                start=start_pose,
                goal=goal_pose,
                boxes=existing + [b for b in session.candidates if b.id not in exclude_ids],
                walls=walls,
                door_swings=swings,
                exclude_ids=exclude_ids,
                ceiling_height_m=req.ceiling_height_m,
                clearance_margin_m=req.clearance_margin_m,
                allow_tilt=req.allow_tilt,
                grid_step_m=req.grid_step_m,
                yaw_step_deg=req.yaw_step_deg,
                include_door_swings=req.include_door_swings,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return JSONResponse(result.to_dict())

    @app.get("/api/session/{sid}/preview/composite/{view_index}")
    def preview_composite(sid: str, view_index: int) -> Response:
        session = _session_or_404(app, sid)
        if not (0 <= view_index < len(session.photos)):
            raise HTTPException(status_code=404, detail=f"View index {view_index} out of range.")
        existing, _, poses, swings = session.scaled_state()
        _, img, _ = session.photos[view_index]
        pose = poses[view_index]
        alerts = evaluate_clearances(existing + session.candidates, swings)
        png_bytes = render_occlusion_composite(
            image=img,
            pose=pose,
            candidate_boxes=session.candidates,
            existing_boxes=[b for b in existing if b.view_index == view_index],
            alerts=alerts,
        )
        return Response(content=png_bytes, media_type="image/png")

    return app


def run_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    preload: bool = False,
    model: str = DEFAULT_MODEL_ID,
    max_crops: int = 8,
    open_browser: bool = True,
) -> None:
    """Start Uvicorn with Windows SelectorEventLoop fix to avoid Proactor socket reset noise."""
    import threading
    import webbrowser
    import uvicorn

    client = Molmo3Client(model_id=model, max_crops=max_crops)
    if preload:
        client.load()
    app = create_app(molmo_client=client)

    if open_browser:
        url = f"http://{host}:{port}"
        threading.Timer(1.2, lambda: webbrowser.open(url)).start()

    kwargs: dict[str, Any] = {"host": host, "port": port, "log_level": "info"}
    if sys.platform == "win32":
        kwargs["loop"] = "asyncio:SelectorEventLoop"
    uvicorn.run(app, **kwargs)

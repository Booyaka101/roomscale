"""Command-line interface for RoomScale (`roomscale serve` and `roomscale scan`)."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from . import __version__
from .exif_fov import ImageLoadError
from .exporter import export_glb_bytes, export_svg, render_occlusion_composite
from .geometry import (
    DEFAULT_CEILING_HEIGHT_M,
    Box3D,
    CameraPose,
    DeliveryPose,
    DoorSwing,
    WallPlane,
    build_roomtwin_config,
    calibrate_scale,
    evaluate_clearances,
    export_roomtwin_yaml,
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


def _parse_candidate_spec(spec: str, idx: int) -> Box3D:
    """Parse 'Label:WxDxH[@x,z[,yaw]]' into a Box3D (auto-converts cm to meters if > 15)."""
    if ":" in spec:
        label, rest = spec.split(":", 1)
    else:
        label, rest = f"Candidate {idx + 1}", spec

    pos_part = None
    if "@" in rest:
        dim_part, pos_part = rest.split("@", 1)
    else:
        dim_part = rest

    unit_cm = False
    dim_clean = dim_part.strip().lower()
    if dim_clean.endswith("cm"):
        unit_cm = True
        dim_clean = dim_clean[:-2]
    elif dim_clean.endswith("m"):
        dim_clean = dim_clean[:-1]

    parts = [float(p.strip()) for p in dim_clean.replace("*", "x").split("x") if p.strip()]
    if len(parts) != 3:
        raise ValueError(
            f"Candidate {spec!r} must have 3 dimensions WxDxH (e.g. 'L-Desk:220x95x78' or '2.2x0.95x0.78')."
        )
    if unit_cm or any(v > 15.0 for v in parts):
        parts = [v / 100.0 for v in parts]

    cx, cz, yaw = 0.0, -2.0, 0.0
    if pos_part is not None:
        coords = [float(c.strip()) for c in pos_part.split(",") if c.strip()]
        if len(coords) not in (2, 3):
            raise ValueError(f"Invalid @x,z[,yaw] placement in candidate spec: {spec!r}")
        cx, cz = coords[0], coords[1]
        if len(coords) == 3:
            yaw = coords[2]

    return make_candidate_box(
        box_id=f"cand_{idx + 1}",
        label=label.strip() or f"Candidate {idx + 1}",
        width_m=parts[0],
        depth_m=parts[1],
        height_m=parts[2],
        center_xz=[cx, cz],
        yaw_deg=yaw,
    )


def _parse_door_spec(spec: str, idx: int, existing_doors: Sequence[DoorSwing]) -> DoorSwing:
    """Parse either a radius in cm/m ('85' / '0.85') or 'hx,hz,radius_m,start_deg,sweep_deg'."""
    s = spec.strip().lower()
    if "," not in s:
        is_cm = s.endswith("cm")
        num_str = s.removesuffix("cm") if is_cm else s.removesuffix("m")
        val = float(num_str.strip())
        radius_m = val / 100.0 if (is_cm or val > 10.0) else val
        if not math.isfinite(radius_m) or radius_m <= 0.0:
            raise ValueError(f"Door swing radius must be positive, got {spec!r}.")
        if existing_doors:
            ref = existing_doors[0]
            return DoorSwing(
                id=f"door_cli_{idx + 1}",
                label=ref.label,
                hinge_xz=list(ref.hinge_xz),
                radius_m=radius_m,
                start_angle_deg=ref.start_angle_deg,
                sweep_deg=ref.sweep_deg,
            )
        return DoorSwing(
            id=f"door_cli_{idx + 1}",
            label="Door Swing",
            hinge_xz=[-1.0, -2.0],
            radius_m=radius_m,
            start_angle_deg=0.0,
            sweep_deg=90.0,
        )

    vals = [float(v.strip()) for v in s.split(",")]
    if len(vals) < 3:
        raise ValueError(f"Door swing spec {spec!r} needs 'hx,hz,radius_m[,start_deg,sweep_deg]'.")
    if not math.isfinite(vals[2]) or vals[2] <= 0.0:
        raise ValueError(f"Door swing radius must be positive, got {vals[2]!r}.")
    return DoorSwing(
        id=f"door_cli_{idx + 1}",
        label=f"Door Swing {idx + 1}",
        hinge_xz=[vals[0], vals[1]],
        radius_m=vals[2],
        start_angle_deg=vals[3] if len(vals) >= 4 else 0.0,
        sweep_deg=vals[4] if len(vals) >= 5 else 90.0,
    )


def run_scan_command(args: argparse.Namespace) -> int:
    """Execute headless `roomscale scan` pipeline on 1-4 photos."""
    if not (1 <= len(args.images) <= 4):
        print("Error: provide between 1 and 4 room photos.", file=sys.stderr)
        return 1

    has_calib_target = bool(args.calibrate_box or args.calibrate_pixels)
    if has_calib_target and args.span_meters is None:
        print("Calibration error: --span-meters is required with --calibrate-box or --calibrate-pixels.", file=sys.stderr)
        return 1
    if args.span_meters is not None and not has_calib_target:
        print("Calibration error: --span-meters requires --calibrate-box or --calibrate-pixels.", file=sys.stderr)
        return 1
    if args.span_meters is not None and (not math.isfinite(args.span_meters) or args.span_meters <= 0.0):
        print(f"Calibration error: --span-meters must be positive, got {args.span_meters!r}.", file=sys.stderr)
        return 1

    try:
        candidates = [_parse_candidate_spec(spec, idx) for idx, spec in enumerate(args.candidate or [])]
        for idx, spec in enumerate(args.door_swing or []):
            _parse_door_spec(spec, idx, ())
    except ValueError as exc:
        print(f"Input error: {exc}", file=sys.stderr)
        return 1

    try:
        items = [(Path(p).name, Path(p)) for p in args.images]
        photos = load_images_for_analysis(
            items,
            hfov_override=args.hfov,
            vfov_override=args.vfov,
        )
    except ImageLoadError as exc:
        print(f"Error loading image: {exc}", file=sys.stderr)
        return 1

    client = Molmo3Client(model_id=args.model, max_crops=args.max_crops)
    try:
        scene = client.analyze_photos(
            photos,
            categories=args.categories,
            progress_cb=lambda msg: print(f"[roomscale] {msg}", file=sys.stderr),
        )
    except MolmoError as exc:
        print(f"Model error: {exc}", file=sys.stderr)
        return 1

    boxes: list[Box3D] = scene["boxes"]
    walls: list[WallPlane] = scene["walls"]
    poses = scene["camera_poses"]
    door_swings: list[DoorSwing] = scene["door_swings"]

    scale = 1.0
    calibration: dict[str, Any] = {"mode": "uncalibrated", "scale": 1.0}
    if args.span_meters is not None:
        if args.calibrate_pixels:
            try:
                coords = [float(x.strip()) for x in args.calibrate_pixels.split(",")]
                if len(coords) != 4:
                    raise ValueError("Expected x1,y1,x2,y2.")
                pose0 = poses[0]
                plane_pt = [0.0, 0.0, 0.0] if args.calibrate_plane == "floor" else [0.0, 0.0, -2.5]
                plane_nrm = [0.0, 1.0, 0.0] if args.calibrate_plane == "floor" else [0.0, 0.0, 1.0]
                raw_span = measure_pixel_span_3d(
                    coords[:2],
                    coords[2:],
                    pose0.intrinsics,
                    np.asarray(pose0.R_cam_to_room, dtype=np.float64),
                    camera_pos_room=pose0.position_room,
                    plane_point_room=plane_pt,
                    plane_normal_room=plane_nrm,
                )
                scale = calibrate_scale(raw_span, args.span_meters)
                calibration = {
                    "mode": "pixel_span",
                    "raw_span": round(raw_span, 4),
                    "known_meters": args.span_meters,
                    "scale": round(scale, 6),
                }
            except ValueError as exc:
                print(f"Calibration error: {exc}", file=sys.stderr)
                return 1
        elif args.calibrate_box:
            needle = args.calibrate_box.lower().strip()
            synonyms = {
                "sofa": ("sofa", "couch"),
                "couch": ("couch", "sofa"),
                "door": ("door", "doorframe"),
                "doorframe": ("doorframe", "door"),
                "shelf": ("shelf", "bookcase", "bookshelf"),
                "bookcase": ("bookcase", "shelf", "bookshelf"),
                "chair": ("chair", "armchair"),
                "table": ("table", "desk"),
                "desk": ("desk", "table"),
            }
            candidates_lbl = synonyms.get(needle, (needle,))
            match = next(
                (b for b in boxes if any(tok in b.label.lower() for tok in candidates_lbl)),
                None,
            )
            if match is None:
                print(
                    f"Calibration error: no detected box matching {args.calibrate_box!r}. "
                    f"Detected: {[b.label for b in boxes]}",
                    file=sys.stderr,
                )
                return 1
            try:
                raw_span = match.horizontal_span()
                scale = calibrate_scale(raw_span, args.span_meters)
            except ValueError as exc:
                print(f"Calibration error: {exc}", file=sys.stderr)
                return 1
            calibration = {
                "mode": "box_edge",
                "box_label": match.label,
                "raw_span": round(raw_span, 4),
                "known_meters": args.span_meters,
                "scale": round(scale, 6),
            }

    if abs(scale - 1.0) > 1e-6:
        boxes, walls, poses, door_swings = scale_scene_elements(boxes, walls, poses, door_swings, scale)

    try:
        if args.door_swing:
            door_swings = [
                _parse_door_spec(spec, idx, door_swings)
                for idx, spec in enumerate(args.door_swing)
            ]
    except ValueError as exc:
        print(f"Input error: {exc}", file=sys.stderr)
        return 1

    all_boxes = boxes + candidates
    alerts = evaluate_clearances(all_boxes, door_swings)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    scene_payload = {
        "version": __version__,
        "scale": round(scale, 6),
        "calibration": calibration,
        "camera_poses": [p.to_dict() for p in poses],
        "boxes": [b.to_dict() for b in all_boxes],
        "walls": [w.to_dict() for w in walls],
        "door_swings": [d.to_dict() for d in door_swings],
        "alerts": [a.to_dict() for a in alerts],
    }

    (out_dir / "scene.json").write_text(json.dumps(scene_payload, indent=2), encoding="utf-8")
    (out_dir / "room.glb").write_bytes(export_glb_bytes(all_boxes, walls, door_swings, alerts))
    (out_dir / "floorplan.svg").write_text(
        export_svg(all_boxes, walls, door_swings, poses, alerts, scale_factor=scale),
        encoding="utf-8",
    )
    if args.roomtwin_splat:
        try:
            rt_yaml = export_roomtwin_yaml(
                boxes=all_boxes,
                walls=walls,
                camera_poses=poses,
                scale=scale,
                splat=args.roomtwin_splat,
                calibration_meta=calibration,
                coordinate_frame=args.roomtwin_frame,
            )
        except ValueError as exc:
            print(f"RoomTwin export error: {exc}", file=sys.stderr)
            return 1
        (out_dir / "roomtwin.yaml").write_text(rt_yaml, encoding="utf-8")

    composite_paths: list[str] = []
    if candidates:
        for idx, (_, img, _) in enumerate(photos):
            png = render_occlusion_composite(
                image=img,
                pose=poses[idx],
                candidate_boxes=candidates,
                existing_boxes=[b for b in boxes if b.view_index == idx],
                alerts=alerts,
            )
            cpath = out_dir / f"composite_{idx}.png"
            cpath.write_bytes(png)
            composite_paths.append(str(cpath))

    if args.json:
        print(json.dumps(scene_payload, indent=2))
    else:
        print(f"RoomScale v{__version__} scan complete ({len(photos)} view(s))")
        print(f"  Scale: {scale:.4f}x ({calibration.get('mode')})")
        print(f"  Detected boxes ({len(boxes)}): {', '.join(b.label for b in boxes) or 'none'}")
        print(f"  Walls: {len(walls)} | Door swings: {len(door_swings)} | Candidates: {len(candidates)}")
        if alerts:
            print(f"  Clearance alerts ({len(alerts)}):")
            for a in alerts:
                print(f"    [{a.severity.upper()}] {a.message}")
        else:
            print("  Clearance alerts: none (all walkways >= 0.60 m)")
        print(f"  Exported: {out_dir / 'scene.json'}, {out_dir / 'room.glb'}, {out_dir / 'floorplan.svg'}")
        for cp in composite_paths:
            print(f"  Composite: {cp}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="roomscale",
        description="Offline 3D room planner and clearance checker powered by Molmo3-4B.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    serve_p = sub.add_parser("serve", help="Launch local web UI and Three.js viewport.")
    serve_p.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1).")
    serve_p.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765).")
    serve_p.add_argument("--no-browser", action="store_true", help="Do not auto-open browser tab.")
    serve_p.add_argument("--preload", action="store_true", help="Load Molmo3-4B weights at startup.")
    serve_p.add_argument("--model", default=DEFAULT_MODEL_ID, help="HuggingFace model id.")
    serve_p.add_argument("--max-crops", type=int, default=8, help="Molmo3 image crops (default: 8).")

    scan_p = sub.add_parser("scan", help="Analyze 1-4 room photos and export GLB/SVG/composite.")
    scan_p.add_argument("images", nargs="+", help="1 to 4 room photo paths (JPEG/PNG/HEIC).")
    scan_p.add_argument("-o", "--out-dir", default="roomscale_out", help="Output directory.")
    scan_p.add_argument("--model", default=DEFAULT_MODEL_ID, help="HuggingFace model id.")
    scan_p.add_argument("--max-crops", type=int, default=8, help="Molmo3 image crops (default: 8).")
    scan_p.add_argument("--categories", default=DEFAULT_CATEGORIES, help="Comma-separated object labels.")
    scan_p.add_argument("--hfov", type=float, default=None, help="Manual horizontal FOV override (deg).")
    scan_p.add_argument("--vfov", type=float, default=None, help="Manual vertical FOV override (deg).")
    scan_p.add_argument("--calibrate-box", default=None, help="Detected object label for metric calibration (e.g. door).")
    scan_p.add_argument("--calibrate-pixels", default=None, help="Pixel span x1,y1,x2,y2 on photo 0.")
    scan_p.add_argument("--calibrate-plane", choices=("floor", "vertical"), default="vertical")
    scan_p.add_argument("--span-meters", type=float, default=None, help="Known physical span in meters (e.g. 0.80).")
    scan_p.add_argument(
        "--candidate",
        action="append",
        help="Add candidate furniture 'Label:WxDxH[@x,z[,yaw]]' (cm or m, repeatable).",
    )
    scan_p.add_argument(
        "--door-swing",
        action="append",
        help="Override/add door swing radius in cm/m or 'hx,hz,radius_m,start_deg,sweep_deg'.",
    )
    scan_p.add_argument("--json", action="store_true", help="Print JSON summary to stdout.")
    scan_p.add_argument(
        "--roomtwin-splat",
        default=None,
        help="Also emit roomtwin.yaml targeting this RoomTwin splat URL (e.g. /local/roomtwin/room.spz).",
    )
    scan_p.add_argument(
        "--roomtwin-frame",
        choices=("room", "capture"),
        default="room",
        help="Coordinate frame for exported RoomTwin YAML (default: room).",
    )

    rt_p = sub.add_parser("roomtwin", help="Export a RoomTwin-compatible YAML config from a RoomScale scene.json.")
    rt_p.add_argument("scene_json", help="Path to RoomScale scene.json file.")
    rt_p.add_argument("-o", "--output", default=None, help="Output YAML file path (prints to stdout if omitted).")
    rt_p.add_argument("--splat", default="/local/roomtwin/room.spz", help="RoomTwin splat URL.")
    rt_p.add_argument("--frame", choices=("room", "capture"), default="room", help="Coordinate frame (room or capture).")
    rt_p.add_argument("--ceiling-cut", type=float, default=None, help="Override ceiling cut height.")
    rt_p.add_argument("--include-candidates", action="store_true", help="Include candidate boxes as RoomTwin pins.")
    rt_p.add_argument("--json", action="store_true", help="Print JSON payload {calibration, config, yaml} to stdout.")

    deliv_p = sub.add_parser("deliver", help="Plan an SE(2)+tilt swept-volume furniture delivery clearance path.")
    deliv_p.add_argument("scene_json", help="Path to RoomScale scene.json file.")
    deliv_p.add_argument("--item", default=None, help="Furniture spec 'Label:WxDxH' (cm or m).")
    deliv_p.add_argument("--candidate-id", default=None, help="Candidate box id inside scene.json.")
    deliv_p.add_argument("--start", required=True, help="Start pose 'x,z[,yaw_deg]' in room meters.")
    deliv_p.add_argument("--goal", default=None, help="Goal pose 'x,z[,yaw_deg]' (defaults to candidate pose).")
    deliv_p.add_argument("--ceiling-height", type=float, default=DEFAULT_CEILING_HEIGHT_M, help="Ceiling height in meters.")
    deliv_p.add_argument("--clearance", type=float, default=0.02, help="Minimum obstacle clearance margin in meters.")
    deliv_p.add_argument("--no-tilt", action="store_true", help="Disable roll/pitch tilt maneuvers (flat SE(2) only).")
    deliv_p.add_argument("--grid-step", type=float, default=0.15, help="XZ search grid step in meters.")
    deliv_p.add_argument("--yaw-step", type=float, default=15.0, help="Yaw discretization step in degrees.")
    deliv_p.add_argument("--include-doors", action="store_true", help="Treat door swings as obstacles.")
    deliv_p.add_argument("--json", action="store_true", help="Print full JSON delivery result to stdout.")

    return parser


def _load_scene_json(path_str: str) -> tuple[list[Box3D], list[WallPlane], list[CameraPose], list[DoorSwing], float, dict[str, Any]]:
    raw_path = Path(path_str)
    if not raw_path.is_file():
        raise ValueError(f"Scene file not found: {path_str}")
    payload = json.loads(raw_path.read_text(encoding="utf-8"))
    boxes = [Box3D.from_dict(b) for b in payload.get("boxes", [])]
    walls = [WallPlane.from_dict(w) for w in payload.get("walls", [])]
    poses = [CameraPose.from_dict(p) for p in payload.get("camera_poses", [])]
    swings = [DoorSwing.from_dict(d) for d in payload.get("door_swings", [])]
    scale = float(payload.get("scale", 1.0))
    calibration = dict(payload.get("calibration") or {"mode": "loaded", "scale": scale})
    return boxes, walls, poses, swings, scale, calibration


def _parse_pose_spec(spec: str) -> DeliveryPose:
    parts = [float(p.strip()) for p in spec.split(",") if p.strip()]
    if len(parts) not in (2, 3):
        raise ValueError(f"Pose {spec!r} must be 'x,z' or 'x,z,yaw_deg'.")
    return DeliveryPose(x=parts[0], z=parts[1], yaw_deg=parts[2] if len(parts) == 3 else 0.0)


def run_roomtwin_command(args: argparse.Namespace) -> int:
    """Export RoomTwin-compatible metric calibration and YAML config from a saved scene.json."""
    try:
        boxes, walls, poses, _, scale, calibration = _load_scene_json(args.scene_json)
        config, calib = build_roomtwin_config(
            boxes=boxes,
            walls=walls,
            camera_poses=poses,
            scale=scale,
            splat=args.splat,
            calibration_meta=calibration,
            coordinate_frame=args.frame,
            ceiling_cut=args.ceiling_cut,
            include_candidates=args.include_candidates,
        )
        yaml_text = serialize_roomtwin_yaml(config, calib)
    except (ValueError, KeyError, json.JSONDecodeError) as exc:
        print(f"RoomTwin export error: {exc}", file=sys.stderr)
        return 1

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(yaml_text, encoding="utf-8")

    if args.json:
        print(json.dumps({"calibration": calib.to_dict(), "config": config, "yaml": yaml_text}, indent=2))
    elif not args.output:
        print(yaml_text, end="")
    else:
        print(
            f"Exported RoomTwin config to {args.output} "
            f"({len(config['lights'])} light(s), {len(config['pins'])} pin(s), {len(config['views'])} view(s))."
        )
    return 0


def run_deliver_command(args: argparse.Namespace) -> int:
    """Plan an SE(2)+tilt swept-volume delivery clearance path from a saved scene.json."""
    try:
        boxes, walls, _, swings, _, _ = _load_scene_json(args.scene_json)
        start_pose = _parse_pose_spec(args.start)
        exclude_ids: list[str] = []
        if args.candidate_id:
            cand = next((b for b in boxes if b.id == args.candidate_id), None)
            if cand is None:
                raise ValueError(f"Candidate {args.candidate_id!r} not found in scene.")
            exclude_ids.append(cand.id)
            width_m, height_m, depth_m = float(cand.size[0]), float(cand.size[1]), float(cand.size[2])
            if args.goal:
                goal_pose = _parse_pose_spec(args.goal)
            else:
                R_c = np.asarray(cand.rotation, dtype=np.float64)
                yaw_c = math.degrees(math.atan2(-R_c[2, 0], R_c[0, 0]))
                goal_pose = DeliveryPose(x=float(cand.center[0]), z=float(cand.center[2]), yaw_deg=yaw_c)
        elif args.item:
            if not args.goal:
                raise ValueError("--goal is required when using --item.")
            item_box = _parse_candidate_spec(args.item, 0)
            width_m, height_m, depth_m = float(item_box.size[0]), float(item_box.size[1]), float(item_box.size[2])
            goal_pose = _parse_pose_spec(args.goal)
        else:
            raise ValueError("Provide either --item 'Label:WxDxH' or --candidate-id.")

        result = plan_delivery_path(
            width_m=width_m,
            depth_m=depth_m,
            height_m=height_m,
            start=start_pose,
            goal=goal_pose,
            boxes=boxes,
            walls=walls,
            door_swings=swings,
            exclude_ids=exclude_ids,
            ceiling_height_m=args.ceiling_height,
            clearance_margin_m=args.clearance,
            allow_tilt=not args.no_tilt,
            grid_step_m=args.grid_step,
            yaw_step_deg=args.yaw_step,
            include_door_swings=args.include_doors,
        )
    except (ValueError, KeyError, json.JSONDecodeError) as exc:
        print(f"Delivery path error: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(result.to_dict(), indent=2))
    elif result.reachable:
        tilt_note = f"requires tilt up to {result.max_tilt_deg:.0f} deg" if result.requires_tilt else "upright (no tilt)"
        print(
            f"Delivery path FOUND ({tilt_note}): {len(result.waypoints)} waypoint(s), "
            f"length {result.path_length_m:.2f} m, min clearance {result.min_clearance_m:.2f} m."
        )
    else:
        reason = (result.bottleneck or {}).get("reason", "path_blocked")
        target = (result.bottleneck or {}).get("target_label", "obstacle")
        print(f"Delivery path BLOCKED ({reason}: {target}).")
    return 0 if result.reachable else 2


def _normalize_coord_args(argv: Sequence[str] | None) -> list[str] | None:
    """Allow negative coordinate pairs like `--start -0.3,-0.4` without argparse mistaking them for flags."""
    if argv is None:
        return None
    out: list[str] = []
    it = iter(argv)
    for tok in it:
        if tok in ("--start", "--goal"):
            nxt = next(it, None)
            if nxt is not None and nxt.startswith("-") and len(nxt) > 1 and (nxt[1].isdigit() or nxt[1] == "."):
                out.append(f"{tok}={nxt}")
            else:
                out.append(tok)
                if nxt is not None:
                    out.append(nxt)
        else:
            out.append(tok)
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(_normalize_coord_args(argv))
    if args.command == "serve":
        from .server import run_server

        run_server(
            host=args.host,
            port=args.port,
            preload=args.preload,
            model=args.model,
            max_crops=args.max_crops,
            open_browser=not args.no_browser,
        )
        return 0
    if args.command == "scan":
        return run_scan_command(args)
    if args.command == "roomtwin":
        return run_roomtwin_command(args)
    if args.command == "deliver":
        return run_deliver_command(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

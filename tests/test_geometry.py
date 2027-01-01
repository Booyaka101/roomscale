"""Comprehensive unit and integration tests for RoomScale geometry, EXIF, grounding, exports, and API."""

from __future__ import annotations

import io
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest
import trimesh
from fastapi.testclient import TestClient
from PIL import ExifTags, Image

from roomscale import __version__
from roomscale.cli import main as cli_main
from roomscale.exif_fov import ImageLoadError, load_photo
from roomscale.exporter import (
    build_glb_scene,
    export_glb_bytes,
    export_svg,
    render_occlusion_composite,
)
from roomscale.geometry import (
    Box3D,
    CameraIntrinsics,
    CameraPose,
    DoorSwing,
    WallPlane,
    apply_scale_to_boxes,
    calibrate_scale,
    compute_floor_rotation,
    evaluate_clearances,
    infer_walls_from_normals,
    lift_box_to_room,
    make_candidate_box,
    measure_pixel_span_3d,
    merge_multiview_boxes,
)
from roomscale.molmo_client import (
    Molmo3Client,
    build_box3d_prompt,
    mask_to_rle,
    parse_grounding_output,
    rle_to_mask,
)
from roomscale.server import create_app


_TAG_ID = {v: k for k, v in ExifTags.TAGS.items()}


def _make_jpeg_with_exif(
    size: tuple[int, int],
    exif_tags: dict[str, object],
) -> bytes:
    img = Image.new("RGB", size, color=(120, 140, 160))
    exif = Image.Exif()
    ifd_sub = {_TAG_ID[k]: v for k, v in exif_tags.items() if k != "Orientation"}
    if "Orientation" in exif_tags:
        exif[_TAG_ID["Orientation"]] = exif_tags["Orientation"]
    # Store focal tags in top-level IFD0 (Pillow writes both IFD0 and sub-IFD reliably).
    for tag_id, val in ifd_sub.items():
        exif[tag_id] = val
    buf = io.BytesIO()
    img.save(buf, format="JPEG", exif=exif.tobytes())
    return buf.getvalue()


def test_exif_fov_focal_plane_and_worked_example():
    # 4000x3000 sensor 5.76x4.32 mm, 4.2mm focal length -> hfov ~68.9, vfov ~54.4 deg
    raw_bytes = _make_jpeg_with_exif(
        (4000, 3000),
        {
            "FocalLength": (42, 10),
            "FocalPlaneXResolution": (4000 * 2540, 576),
            "FocalPlaneYResolution": (3000 * 2540, 432),
            "FocalPlaneResolutionUnit": 2,
        },
    )
    img, info = load_photo(raw_bytes)
    assert img.size == (4000, 3000)
    assert info.fov_source == "exif_focal_plane"
    assert abs(info.hfov_deg - 68.88) < 0.2
    assert abs(info.vfov_deg - 54.43) < 0.2


def test_exif_orientation_and_35mm_equiv():
    # Landscape raw 400x300 rotated 90 deg (Orientation=6) -> portrait 300x400, 35mm equiv 25mm
    raw_bytes = _make_jpeg_with_exif(
        (400, 300),
        {"Orientation": 6, "FocalLengthIn35mmFilm": 25},
    )
    img, info = load_photo(raw_bytes)
    assert img.size == (300, 400)
    assert info.fov_source == "exif_35mm_equiv"
    assert info.vfov_deg > info.hfov_deg
    assert abs(info.vfov_deg - 69.39) < 0.5
    assert abs(info.hfov_deg - 54.88) < 0.5


def test_exif_stripped_and_bad_rational_and_heic(tmp_path: Path):
    # Stripped PNG fallback
    png_buf = io.BytesIO()
    Image.new("RGB", (800, 600), color=(30, 30, 30)).save(png_buf, format="PNG")
    _, info = load_photo(png_buf.getvalue())
    assert info.fov_source == "default_stripped_exif"
    assert abs(info.hfov_deg - 69.0) < 0.1
    assert abs(info.vfov_deg - 54.51) < 0.2

    # VFOV-only override derives aspect-consistent HFOV and enforces 5..165 deg bounds
    _, info_vfov = load_photo(png_buf.getvalue(), vfov_override=60.0)
    assert info_vfov.fov_source == "user_override"
    assert info_vfov.vfov_deg == pytest.approx(60.0)
    assert info_vfov.hfov_deg > 60.0
    _, info_vlow = load_photo(png_buf.getvalue(), vfov_override=5.0)
    assert info_vlow.vfov_deg == pytest.approx(5.0)
    _, info_vhigh = load_photo(png_buf.getvalue(), vfov_override=165.0)
    assert info_vhigh.vfov_deg == pytest.approx(165.0)
    with pytest.raises(ImageLoadError):
        load_photo(png_buf.getvalue(), vfov_override=4.9)
    with pytest.raises(ImageLoadError):
        load_photo(png_buf.getvalue(), vfov_override=165.1)

    # Zero-denominator EXIF rational degrades cleanly
    bad_exif = _make_jpeg_with_exif((800, 600), {"FocalLength": (42, 0)})
    _, info_bad = load_photo(bad_exif)
    assert info_bad.fov_source == "default_stripped_exif"

    # HEIC open via pillow-heif
    heic_path = tmp_path / "room.heic"
    Image.new("RGB", (320, 240), color=(90, 100, 110)).save(heic_path, format="HEIF")
    heic_img, heic_info = load_photo(heic_path)
    assert heic_img.size == (320, 240)
    assert heic_info.hfov_deg > 60.0

    # Missing/corrupt image raises ImageLoadError
    with pytest.raises(ImageLoadError):
        load_photo(tmp_path / "does_not_exist.jpg")
    with pytest.raises(ImageLoadError):
        load_photo(b"not an image at all")


def test_molmo_prompt_and_grounding_parsing_both_formats():
    prompt = build_box3d_prompt("sofa, door", vfov_deg=54.0, hfov_deg=69.0)
    assert prompt == "Find the 3D boxes for sofa, door, vfov=54.00 and hfov=69.00."

    mask = np.zeros((30, 40), dtype=bool)
    mask[5:20, 10:30] = True
    rle = mask_to_rle(mask)
    assert np.array_equal(rle_to_mask(rle), mask)

    # 1. Molmo3Processor.decode() json_objects schema (with center=None fallback to center_2d)
    decode_doc = {
        "text": '<camera hfov=69.00 vfov=54.00/><box3d id="1">door</box3d>',
        "multi_modal": [
            {
                "type": "bounding_boxes_3d",
                "label": "door",
                "confidence": 0.94,
                "coordinates": [
                    {
                        "mm_ix": 0,
                        "center": None,
                        "center_2d": [2000.0, 1500.0],
                        "depth": 3.0,
                        "size": [0.92, 2.10, 0.12],
                        "rotation": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
                    }
                ],
            },
            {
                "type": "camera_intrinsics",
                "label": None,
                "coordinates": [{"mm_ix": 0, "hfov": 69.0, "vfov": 54.0}],
            },
            {
                "type": "points_normal",
                "label": "floor",
                "flags": [0],
                "coordinates": [{"mm_ix": 0, "x": 2000.0, "y": 2400.0, "nx": 0.0, "ny": -1.0, "nz": 0.0}],
            },
            {
                "type": "segmentation",
                "label": "door",
                "mm_ids": [0],
                "masks": [rle],
            },
        ],
    }
    parsed_decode = parse_grounding_output(decode_doc)
    assert len(parsed_decode.boxes_3d) == 1
    assert parsed_decode.boxes_3d[0]["center"] is None
    assert parsed_decode.boxes_3d[0]["center_2d"] == [2000.0, 1500.0]
    assert len(parsed_decode.points_normal) == 1
    assert len(parsed_decode.segmentations) == 1

    # Verify center_2d fallback lifting with CameraIntrinsics
    intr = CameraIntrinsics(width=4000, height=3000, hfov_deg=69.0, vfov_deg=54.0)
    R_floor = compute_floor_rotation([[0.0, -1.0, 0.0]])
    lifted = lift_box_to_room(parsed_decode.boxes_3d[0], intr, R_floor, "b1", "door")
    assert lifted is not None
    assert np.allclose(lifted.center, [0.0, 0.0, -3.0], atol=1e-5)

    # 2. Native post_process_grounding() tensor-dict schema
    import torch

    native_out = [[
        {
            "type": "boxes_3d",
            "label": "sofa",
            "points": torch.tensor([[200.0, 150.0]]),
            "depth": torch.tensor([2.5]),
            "sizes": torch.tensor([[2.0, 0.85, 0.95]]),
            "rotations": torch.eye(3).unsqueeze(0),
            "centers": torch.tensor([[0.2, 0.3, 2.5]]),
            "image_index": torch.tensor([0]),
        },
        {
            "type": "camera",
            "label": None,
            "image_index": torch.tensor([0]),
            "fovs": torch.tensor([[69.0, 54.0]]),
        },
        {
            "type": "points_normal",
            "label": "floor",
            "points": torch.tensor([[200.0, 260.0]]),
            "normals": torch.tensor([[0.0, -0.98, -0.2]]),
            "flags": torch.tensor([0]),
            "image_index": torch.tensor([0]),
        },
        {
            "type": "segmentation",
            "label": "sofa",
            "image_index": torch.tensor([0]),
            "masks": [torch.from_numpy(mask)],
        },
    ]]
    parsed_native = parse_grounding_output(native_out)
    assert parsed_native.boxes_3d[0]["label"] == "sofa"
    assert parsed_native.boxes_3d[0]["center"] == pytest.approx([0.2, 0.3, 2.5], abs=1e-5)
    assert parsed_native.camera_intrinsics[0]["hfov"] == pytest.approx(69.0)
    assert np.array_equal(rle_to_mask(parsed_native.segmentations[0]["masks_rle"][0]), mask)


def test_floor_rotation_tilted_camera_pitch_and_roll():
    # Simulate camera pitched 22 deg downward and rolled 14 deg
    pitch = math.radians(22.0)
    roll = math.radians(14.0)
    Rx = np.array([[1, 0, 0], [0, math.cos(pitch), -math.sin(pitch)], [0, math.sin(pitch), math.cos(pitch)]])
    Rz = np.array([[math.cos(roll), -math.sin(roll), 0], [math.sin(roll), math.cos(roll), 0], [0, 0, 1]])
    n_tilted = (Rz @ Rx @ np.array([0.0, -1.0, 0.0])).tolist()

    R_floor = compute_floor_rotation([n_tilted, n_tilted, [0.0, -1.0, 0.0]])  # outlier ignored
    assert abs(np.linalg.det(R_floor) - 1.0) < 1e-10
    assert np.allclose(R_floor.T @ R_floor, np.eye(3), atol=1e-10)
    assert np.allclose(R_floor @ np.array(n_tilted), [0.0, 1.0, 0.0], atol=1e-10)


def test_worked_example_calibration_clearances_and_exports():
    # Worked example from brief:
    # 4000x3000 JPEG (vfov=54, hfov=69), door width raw=0.92 -> calibrated by 0.80m -> scale=0.8696
    intr = CameraIntrinsics(width=4000, height=3000, hfov_deg=69.0, vfov_deg=54.0)
    R_floor = compute_floor_rotation([[0.0, -1.0, 0.0]])

    raw_door = Box3D(
        id="door_1",
        label="door",
        center=[-3.0, 1.05, -3.0],
        size=[0.92, 2.10, 0.12],
        rotation=np.eye(3).tolist(),
        kind="existing",
    )
    raw_sofa = Box3D(
        id="sofa_1",
        label="sofa",
        center=[0.0, 0.42, -3.5],
        size=[2.30, 0.84, 1.00],  # calibrated Z depth ~0.87m -> front edge at z_cal = -3.04 + 0.435
        rotation=np.eye(3).tolist(),
        kind="existing",
    )

    scale = calibrate_scale(raw_door.horizontal_span(), 0.80)
    assert abs(scale - 0.869565) < 1e-4

    cal_boxes = apply_scale_to_boxes([raw_door, raw_sofa], scale)
    sofa_cal = cal_boxes[1]
    _, sofa_z_max = sofa_cal.xz_polygon()[:, 1].min(), sofa_cal.xz_polygon()[:, 1].max()

    # Place 2.20 x 0.95 x 0.78 m desk leaving exact 0.52 m walkway clearance against sofa_cal
    desk_depth = 0.95
    desk_cz = sofa_z_max + 0.52 + desk_depth * 0.5
    desk = make_candidate_box("cand_desk", "L-Desk", 2.20, desk_depth, 0.78, center_xz=[0.0, desk_cz])

    alerts = evaluate_clearances(cal_boxes + [desk])
    assert len(alerts) == 1
    assert alerts[0].kind == "narrow_walkway"
    assert alerts[0].severity == "amber"
    assert abs(alerts[0].clearance_m - 0.52) < 1e-3

    # Door swing 0.85 m intersecting a candidate near the door triggers door_collision
    door_swing = DoorSwing(
        id="swing_1",
        label="Main Door Swing",
        hinge_xz=[cal_boxes[0].center[0] - 0.40, cal_boxes[0].center[2]],
        radius_m=0.85,
        start_angle_deg=0.0,
        sweep_deg=90.0,
    )
    blocking_cand = make_candidate_box(
        "cand_block",
        "Cabinet",
        0.80,
        0.50,
        1.80,
        center_xz=[door_swing.hinge_xz[0] + 0.40, door_swing.hinge_xz[1] + 0.40],
    )
    door_alerts = evaluate_clearances(cal_boxes + [blocking_cand], [door_swing])
    assert any(a.kind == "door_collision" and a.severity == "red" for a in door_alerts)

    # Tolerance +/- 5cm flag near 0.03 m gap
    tight_cand = make_candidate_box("cand_tight", "Side Table", 0.50, 0.50, 0.55, center_xz=[0.0, sofa_z_max + 0.03 + 0.25])
    tight_alerts = evaluate_clearances([sofa_cal, tight_cand])
    assert tight_alerts[0].kind == "tight_clearance"
    assert tight_alerts[0].within_5cm_tolerance is True

    # Pixel-ray span measurement matches floor 2m span
    p_left = intr.project_point([-1.0, 1.4, 3.0])
    p_right = intr.project_point([1.0, 1.4, 3.0])
    measured = measure_pixel_span_3d(p_left, p_right, intr, R_floor, camera_pos_room=[0.0, 1.4, 0.0])
    assert abs(measured - 2.0) < 1e-4

    # Export watertight GLB + dimensioned SVG
    walls = [WallPlane(id="w1", label="Back Wall", normal=[0.0, 0.0, 1.0], point=[0.0, 0.0, -4.0], width=5.0, height=2.6)]
    glb_scene = build_glb_scene(cal_boxes + [desk], walls, [door_swing], alerts)
    for geom in glb_scene.geometry.values():
        assert isinstance(geom, trimesh.Trimesh)
        assert geom.is_watertight

    glb_bytes = export_glb_bytes(cal_boxes + [desk], walls, [door_swing], alerts)
    assert glb_bytes[:4] == b"glTF"

    svg_text = export_svg(cal_boxes + [desk], walls, [door_swing], [], alerts, scale_factor=scale)
    assert "<svg" in svg_text and "0.52m" in svg_text and "R=0.85m" in svg_text
    ET.fromstring(svg_text)

    # Special XML characters in object labels still produce well-formed SVG
    xml_svg = export_svg([make_candidate_box("xml1", "Desk <A&B>", 1.2, 0.6, 0.75)], [], [], [], [])
    ET.fromstring(xml_svg)


def test_multiview_rigid_merge_and_occlusion_composite():
    # View 1 rotated 60 deg around Y and shifted in XZ relative to View 0
    theta = math.radians(60.0)
    R60 = np.array([[math.cos(theta), 0, math.sin(theta)], [0, 1, 0], [-math.sin(theta), 0, math.cos(theta)]])
    shift = np.array([1.2, 0.0, -0.7])

    sofa_v0 = make_candidate_box("v0_sofa", "sofa", 2.0, 0.9, 0.85, center_xz=[0.0, -3.0], yaw_deg=0.0)
    sofa_v0.kind = "existing"
    desk_v0 = make_candidate_box("v0_desk", "desk", 1.4, 0.7, 0.75, center_xz=[-1.6, -2.2], yaw_deg=0.0)
    desk_v0.kind = "existing"

    # Express view 1 observations in view 1's rotated+shifted frame
    def to_v1(pt):
        return (R60.T @ (np.array(pt) - shift)).tolist()

    sofa_v1 = Box3D(
        id="v1_sofa",
        label="sofa",
        center=to_v1(sofa_v0.center),
        size=list(sofa_v0.size),
        rotation=(R60.T @ np.array(sofa_v0.rotation)).tolist(),
        kind="existing",
        view_index=1,
    )
    chair_v1 = Box3D(
        id="v1_chair",
        label="chair",
        center=to_v1([1.5, 0.45, -2.4]),
        size=[0.6, 0.9, 0.6],
        rotation=R60.T.tolist(),
        kind="existing",
        view_index=1,
    )

    # Correspondences: (p_in_view1, p_in_view0)
    corrs = {
        1: [
            (to_v1([0.0, 0.0, -3.0]), [0.0, 0.0, -3.0]),
            (to_v1([1.5, 0.0, -2.4]), [1.5, 0.0, -2.4]),
        ]
    }
    merged, _ = merge_multiview_boxes([[sofa_v0, desk_v0], [sofa_v1, chair_v1]], correspondences=corrs)
    labels = sorted(b.label for b in merged)
    # sofa deduplicated into 1 box, chair added from view 1 -> 3 boxes total
    assert labels == ["chair", "desk", "sofa"]
    merged_chair = next(b for b in merged if b.label == "chair")
    assert np.allclose(merged_chair.center, [1.5, 0.45, -2.4], atol=1e-4)

    # Occlusion composite: closer foreground box masks candidate behind it
    img = Image.new("RGB", (320, 240), color=(200, 200, 200))
    pose = CameraPose(
        view_index=0,
        intrinsics=CameraIntrinsics(width=320, height=240, hfov_deg=69.0, vfov_deg=54.0),
        R_cam_to_room=[[1, 0, 0], [0, -1, 0], [0, 0, -1]],
        position_room=[0.0, 1.2, 0.0],
    )
    fg_mask = np.zeros((240, 320), dtype=bool)
    fg_mask[90:200, 110:210] = True
    fg_box = Box3D(
        id="fg",
        label="sofa",
        center=[0.0, 0.5, -2.0],
        size=[0.8, 0.8, 0.5],
        rotation=np.eye(3).tolist(),
        kind="existing",
        mask_rle=mask_to_rle(fg_mask),
    )
    bg_cand = make_candidate_box("bg", "L-Desk", 2.0, 0.9, 1.0, center_xz=[0.0, -4.0])
    png_bytes = render_occlusion_composite(img, pose, [bg_cand], [fg_box])
    out_img = Image.open(io.BytesIO(png_bytes))
    arr = np.asarray(out_img)
    # Center pixel inside foreground mask stays grey (un-tinted by green candidate behind it)
    center_px = arr[150, 160]
    assert abs(int(center_px[0]) - int(center_px[1])) < 12


def test_fastapi_endpoints_and_error_handling():
    app = create_app(molmo_client=Molmo3Client())
    client = TestClient(app)

    assert client.get("/api/health").json()["version"] == __version__
    assert client.get("/").status_code == 200
    assert client.get("/static/vendor/three.module.js").status_code == 200
    assert client.get("/api/session/missing").status_code == 404

    # Bad image returns 400 cleanly
    bad_res = client.post("/api/analyze", files=[("files", ("bad.jpg", b"corrupt", "image/jpeg"))])
    assert bad_res.status_code == 400

    # Load scene JSON -> calibrate -> add candidate -> add door -> export GLB/SVG/composite
    scene_payload = {
        "scale": 1.0,
        "camera_poses": [
            {
                "view_index": 0,
                "intrinsics": {"width": 640, "height": 480, "hfov_deg": 69.0, "vfov_deg": 54.0},
                "R_cam_to_room": [[1, 0, 0], [0, -1, 0], [0, 0, -1]],
                "position_room": [0.0, 1.4, 0.0],
            }
        ],
        "boxes": [
            {
                "id": "b1",
                "label": "door",
                "center": [-1.2, 1.05, -3.0],
                "size": [0.92, 2.1, 0.12],
                "rotation": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
                "kind": "existing",
                "view_index": 0,
            },
            {
                "id": "b2",
                "label": "sofa",
                "center": [0.0, 0.42, -3.5],
                "size": [2.2, 0.84, 1.0],
                "rotation": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
                "kind": "existing",
                "view_index": 0,
            },
        ],
        "walls": [],
        "door_swings": [],
    }
    res_load = client.post("/api/session/load", json=scene_payload)
    assert res_load.status_code == 200
    sid = res_load.json()["session_id"]

    res_cal = client.post(
        f"/api/session/{sid}/calibrate",
        json={"mode": "box_edge", "box_id": "b1", "known_meters": 0.80},
    )
    assert res_cal.status_code == 200
    assert abs(res_cal.json()["scale"] - 0.869565) < 1e-4

    res_cand = client.post(
        f"/api/session/{sid}/candidates",
        json={"label": "L-Desk", "width_m": 2.20, "depth_m": 0.95, "height_m": 0.78, "center_xz": [0.0, -2.0]},
    )
    assert res_cand.status_code == 200
    assert any(b["label"] == "L-Desk" for b in res_cand.json()["boxes"])

    res_door = client.post(
        f"/api/session/{sid}/doors",
        json={"id": "d_test", "label": "Door", "hinge_xz": [-0.8, -2.2], "radius_m": 0.85, "start_angle_deg": 0.0, "sweep_deg": 90.0},
    )
    assert res_door.status_code == 200

    assert client.get(f"/api/session/{sid}/export/glb").content[:4] == b"glTF"
    svg_resp = client.get(f"/api/session/{sid}/export/svg").text
    assert "<svg" in svg_resp
    ET.fromstring(svg_resp)
    assert client.get(f"/api/session/{sid}/preview/composite/0").headers["content-type"] == "image/png"

    # Re-calibrating rescales existing door swings; deleting door removes it cleanly.
    res_recal = client.post(
        f"/api/session/{sid}/calibrate",
        json={"mode": "box_edge", "box_id": "b1", "known_meters": 0.40},
    )
    assert res_recal.status_code == 200
    scaled_door = next(d for d in res_recal.json()["door_swings"] if d["id"] == "d_test")
    assert scaled_door["radius_m"] == pytest.approx(0.425, abs=1e-3)
    assert scaled_door["hinge_xz"] == pytest.approx([-0.4, -1.1], abs=1e-3)

    res_del_door = client.delete(f"/api/session/{sid}/doors/d_test")
    assert res_del_door.status_code == 200
    assert res_del_door.json()["door_swings"] == []

    # Session store caps in-memory sessions at 16.
    for _ in range(18):
        assert client.post("/api/session/load", json=scene_payload).status_code == 200
    assert len(app.state.sessions) == 16


def test_cli_error_paths(tmp_path: Path):
    img_path = tmp_path / "room.png"
    Image.new("RGB", (120, 90), color=(80, 90, 100)).save(img_path)

    code = cli_main(["scan", str(tmp_path / "missing.jpg")])
    assert code == 1
    many = [str(tmp_path / f"img_{i}.jpg") for i in range(5)]
    assert cli_main(["scan", *many]) == 1

    # Mismatched/invalid calibration, candidate, and door specs fail fast without GPU inference.
    assert cli_main(["scan", str(img_path), "--calibrate-box", "sofa"]) == 1
    assert cli_main(["scan", str(img_path), "--span-meters", "1.0"]) == 1
    assert cli_main(["scan", str(img_path), "--calibrate-box", "sofa", "--span-meters", "-1"]) == 1
    assert cli_main(["scan", str(img_path), "--door-swing", "-50"]) == 1
    assert cli_main(["scan", str(img_path), "--candidate", "Desk:100x50x75@1"]) == 1


def test_serve_model_flag_and_molmo3_native_loading(monkeypatch: pytest.MonkeyPatch):
    import sys
    import types

    import roomscale.server as server_mod

    captured_run: dict[str, object] = {}

    def fake_run_server(**kwargs):
        captured_run.update(kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(server_mod, "run_server", fake_run_server)
        assert (
            cli_main(
                ["serve", "--no-browser", "--model", "allenai/Molmo3-8B", "--max-crops", "12"]
            )
            == 0
        )
    assert captured_run["model"] == "allenai/Molmo3-8B"
    assert captured_run["max_crops"] == 12
    assert captured_run["open_browser"] is False

    # Verify run_server constructs Molmo3Client with the requested model id.
    fake_uvicorn = types.ModuleType("uvicorn")
    fake_uvicorn.run = lambda app, **kwargs: setattr(fake_uvicorn, "last_app", app)
    monkeypatch.setitem(sys.modules, "uvicorn", fake_uvicorn)
    server_mod.run_server(model="allenai/Molmo3-8B", max_crops=6, open_browser=False)
    assert fake_uvicorn.last_app.state.molmo.model_id == "allenai/Molmo3-8B"
    assert fake_uvicorn.last_app.state.molmo.max_crops == 6

    class DummyModel:
        def __init__(self):
            import torch

            self._p = torch.zeros(1)

        def to(self, _device):
            return self

        def eval(self):
            return self

        def parameters(self):
            return iter([self._p])

    def _install_fake_transformers(version: str, proc_fn, model_fn):
        mod = types.ModuleType("transformers")
        mod.__version__ = version
        mod.AutoProcessor = types.SimpleNamespace(from_pretrained=proc_fn)
        mod.AutoModelForImageTextToText = types.SimpleNamespace(from_pretrained=model_fn)
        monkeypatch.setitem(sys.modules, "transformers", mod)

    # 1. transformers >= 5.26 loads natively with trust_remote_code=False and retries without max_crops.
    calls: list[tuple[str, bool, dict]] = []

    def native_proc(model_id, trust_remote_code=False, **kwargs):
        calls.append(("proc", trust_remote_code, dict(kwargs)))
        if "max_crops" in kwargs:
            raise TypeError("unexpected keyword argument 'max_crops'")
        return object()

    def native_model(model_id, trust_remote_code=False, **kwargs):
        calls.append(("model", trust_remote_code, dict(kwargs)))
        return DummyModel()

    _install_fake_transformers("5.26.0", native_proc, native_model)
    c_native = Molmo3Client(model_id="allenai/Molmo3-8B", device="cpu")
    c_native.load()
    assert c_native.is_loaded
    assert calls == [
        ("proc", False, {"max_crops": 8}),
        ("proc", False, {}),
        ("model", False, {"dtype": __import__("torch").float32}),
    ]

    # 2. transformers >= 5.26 falls back to trust_remote_code=True on non-OOM failure.
    fb_calls: list[bool] = []

    def fb_proc(model_id, trust_remote_code=False, **kwargs):
        fb_calls.append(trust_remote_code)
        if not trust_remote_code:
            raise ValueError("Unrecognized model architecture")
        return object()

    def fb_model(model_id, trust_remote_code=False, **kwargs):
        return DummyModel()

    _install_fake_transformers("5.27.0rc1", fb_proc, fb_model)
    c_fb = Molmo3Client(device="cpu")
    c_fb.load()
    assert fb_calls == [False, True]

    # 3. CUDA OOM during native load fails immediately without falling back to trust_remote_code=True.
    oom_calls: list[bool] = []

    def oom_proc(model_id, trust_remote_code=False, **kwargs):
        oom_calls.append(trust_remote_code)
        return object()

    def oom_model(model_id, trust_remote_code=False, **kwargs):
        raise RuntimeError("CUDA out of memory")

    _install_fake_transformers("5.26.1", oom_proc, oom_model)
    with pytest.raises(Exception, match="out of memory"):
        Molmo3Client(device="cpu").load()
    assert oom_calls == [False]

    # 4. transformers < 5.26 goes straight to trust_remote_code=True.
    old_calls: list[bool] = []

    def old_proc(model_id, trust_remote_code=False, **kwargs):
        old_calls.append(trust_remote_code)
        return object()

    _install_fake_transformers("5.12.0", old_proc, native_model)
    Molmo3Client(device="cpu").load()
    assert old_calls == [True]

    # 5. post_process_grounding receives intrinsics only when accepted by signature.
    import torch

    class FakeInputs(dict):
        def to(self, _device):
            return self

    class FakeGenModel(DummyModel):
        def generate(self, **kwargs):
            return types.SimpleNamespace(
                sequences=torch.tensor([[1, 2, 3]]),
                grounding=[[]],
            )

    seen_pp: list[dict] = []

    class ProcWithIntrinsics:
        def apply_chat_template(self, *args, **kwargs):
            return FakeInputs(input_ids=torch.tensor([[1, 2]]))

        def post_process_grounding(self, gen_ids, grounding, inputs, target_sizes=None, intrinsics=None):
            seen_pp.append({"target_sizes": target_sizes, "intrinsics": intrinsics})
            return [[]]

    class ProcWithoutIntrinsics:
        def apply_chat_template(self, *args, **kwargs):
            return FakeInputs(input_ids=torch.tensor([[1, 2]]))

        def post_process_grounding(self, gen_ids, grounding, inputs, target_sizes=None):
            seen_pp.append({"target_sizes": target_sizes, "no_intrinsics": True})
            return [[]]

    img = Image.new("RGB", (64, 48))
    c1 = Molmo3Client(device="cpu")
    c1._processor = ProcWithIntrinsics()
    c1._model = FakeGenModel()
    c1.run_prompt([img], "Find boxes", intrinsics=[(69.0, 54.0)])
    assert seen_pp[-1]["intrinsics"] == [(69.0, 54.0)]

    c2 = Molmo3Client(device="cpu")
    c2._processor = ProcWithoutIntrinsics()
    c2._model = FakeGenModel()
    c2.run_prompt([img], "Find boxes", intrinsics=[(69.0, 54.0)])
    assert seen_pp[-1] == {"target_sizes": [[(48, 64)]], "no_intrinsics": True}


def test_wall_clustering_numpy2_and_single_object_yaw_merge():
    R_floor = compute_floor_rotation([[0.0, -1.0, 0.0]])
    # Two samples on the same left wall verify NumPy 2.x np.ptp span clustering.
    wall_samples = [
        ([-2.5, 0.2, -2.0], [1.0, 0.0, 0.0]),
        ([-2.5, -0.1, -4.2], [0.99, 0.0, 0.05]),
    ]
    walls = infer_walls_from_normals(wall_samples, R_floor, floor_y=-1.2, scale=1.0)
    assert len(walls) == 1
    assert walls[0].width >= 3.0

    # Single shared unique object aligns yaw + translation without explicit correspondences.
    sofa0 = make_candidate_box("v0_sofa", "sofa", 2.0, 0.9, 0.85, center_xz=[0.0, -3.5], yaw_deg=40.0)
    sofa0.kind = "existing"
    table0 = make_candidate_box("v0_t1", "table", 0.8, 0.6, 0.45, center_xz=[0.2, -2.3], yaw_deg=40.0)
    table0.kind = "existing"
    table0b = make_candidate_box("v0_t2", "table", 1.2, 0.8, 0.75, center_xz=[-1.8, -3.2], yaw_deg=40.0)
    table0b.kind = "existing"

    # View 1 sees the sofa straight-on (0 deg) plus a chair next to the table.
    sofa1 = make_candidate_box("v1_sofa", "sofa", 2.0, 0.9, 0.85, center_xz=[0.0, -2.5], yaw_deg=0.0)
    sofa1.kind = "existing"
    sofa1.view_index = 1
    chair1 = make_candidate_box("v1_chair", "chair", 0.6, 0.6, 0.85, center_xz=[0.0, -1.3], yaw_deg=0.0)
    chair1.kind = "existing"
    chair1.view_index = 1

    merged, _ = merge_multiview_boxes([[sofa0, table0, table0b], [sofa1, chair1]])
    assert len(merged) == 4
    chair_out = next(b for b in merged if b.label == "chair")
    R_chair = np.asarray(chair_out.rotation)
    yaw_out = math.degrees(math.atan2(R_chair[2, 0], R_chair[0, 0]))
    assert abs((abs(yaw_out) - 40.0)) < 1.0 or abs((abs(yaw_out) - 140.0)) < 1.0


def test_review_regressions_clearances_multiview_parser_and_front_composite():
    # 1. Tolerance semantics & vertical stacking
    base = make_candidate_box("b_base", "sofa", 2.0, 0.8, 0.8, center_xz=[0.0, -3.0])
    base.kind = "existing"
    deep_overlap = make_candidate_box("c_deep", "desk", 2.0, 0.8, 0.8, center_xz=[0.0, -2.7])  # 0.5m overlap
    grazing = make_candidate_box("c_graze", "desk2", 2.0, 0.8, 0.8, center_xz=[0.0, -2.22])  # 0.02m overlap
    overhead = make_candidate_box("c_high", "shelf", 1.5, 0.4, 0.5, center_xz=[0.0, -3.0], elevation_m=1.4)

    deep_alerts = evaluate_clearances([base, deep_overlap])
    assert deep_alerts[0].kind == "collision"
    assert deep_alerts[0].within_5cm_tolerance is False

    graze_alerts = evaluate_clearances([base, grazing])
    assert graze_alerts[0].kind == "collision"
    assert graze_alerts[0].within_5cm_tolerance is True

    assert evaluate_clearances([base, overhead]) == []

    # 2. Multi-view duplicate labels in view 1 & mask/view_index consistency
    v0_chair = make_candidate_box("v0_c", "chair", 0.6, 0.6, 0.8, center_xz=[0.0, -2.0])
    v0_chair.kind = "existing"
    v0_chair.view_index = 0
    v1_c1 = make_candidate_box("v1_c1", "chair", 0.6, 0.6, 0.8, center_xz=[0.0, -2.0])
    v1_c1.kind = "existing"
    v1_c1.view_index = 1
    v1_c1.confidence = 0.6
    rle_v1 = mask_to_rle(np.ones((16, 16), dtype=bool))
    v1_c1.mask_rle = rle_v1
    v1_c2 = make_candidate_box("v1_c2", "chair", 0.6, 0.6, 0.8, center_xz=[1.5, -2.5])
    v1_c2.kind = "existing"
    v1_c2.view_index = 1

    merged_mv, transforms_mv = merge_multiview_boxes([[v0_chair], [v1_c1, v1_c2]])
    assert len(merged_mv) == 2
    assert np.allclose(transforms_mv[1][0], np.eye(2), atol=1e-6)
    blended_c = next(b for b in merged_mv if b.id == "v0_c")
    assert blended_c.mask_rle == rle_v1 and blended_c.view_index == 1

    # 3. Grounding parser native bounding_boxes_3d + truncated RLE guard
    parsed = parse_grounding_output([[{
        "type": "bounding_boxes_3d",
        "label": "desk",
        "sizes": [[1.2, 0.75, 0.6]],
        "rotations": [np.eye(3).tolist()],
        "centers": [[0.0, 0.4, 2.0]],
    }]])
    assert len(parsed.boxes_3d) == 1 and parsed.boxes_3d[0]["label"] == "desk"
    with pytest.raises(ValueError):
        rle_to_mask({"size": [4, 4], "counts": "P"})

    # 4. Candidate IN FRONT of a foreground mask keeps crisp un-occluded green edges
    img = Image.new("RGB", (320, 240), color=(180, 180, 180))
    pose = CameraPose(
        view_index=0,
        intrinsics=CameraIntrinsics(width=320, height=240, hfov_deg=69.0, vfov_deg=54.0),
        R_cam_to_room=[[1, 0, 0], [0, -1, 0], [0, 0, -1]],
        position_room=[0.0, 1.2, 0.0],
    )
    bg_mask = np.ones((240, 320), dtype=bool)
    far_fg_box = Box3D(
        id="far_wall",
        label="sofa",
        center=[0.0, 0.5, -3.5],
        size=[1.0, 1.0, 0.4],
        rotation=np.eye(3).tolist(),
        kind="existing",
        mask_rle=mask_to_rle(bg_mask),
    )
    front_cand = make_candidate_box("front_cand", "Table", 0.9, 0.6, 0.7, center_xz=[0.0, -1.6])
    front_png = render_occlusion_composite(img, pose, [front_cand], [far_fg_box])
    arr_front = np.asarray(Image.open(io.BytesIO(front_png)))
    # Crisp green border pixels must remain visibly bright green (> +60 G-R delta)
    green_delta = arr_front[:, :, 1].astype(np.int16) - arr_front[:, :, 0].astype(np.int16)
    assert int(green_delta.max()) > 70

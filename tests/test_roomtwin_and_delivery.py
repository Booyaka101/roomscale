"""Tests for RoomTwin metric calibration/YAML bridge and SE(2)+tilt swept-volume delivery pathfinder."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from roomscale.cli import main as cli_main
from roomscale.geometry import (
    ROOMTWIN_MAX_VIEWS,
    Box3D,
    CameraIntrinsics,
    CameraPose,
    DeliveryPose,
    DoorSwing,
    WallPlane,
    build_roomtwin_config,
    compute_floor_rotation,
    compute_roomtwin_calibration,
    export_roomtwin_yaml,
    make_candidate_box,
    make_tilted_box,
    obb_separation_3d,
    plan_delivery_path,
    swept_volume_clear,
)
from roomscale.molmo_client import Molmo3Client
from roomscale.server import create_app


_ROOMTWIN_TOP_KEYS = {
    "type",
    "splat",
    "up",
    "floor",
    "ceiling_cut",
    "aspect_ratio",
    "lod",
    "lod_scale",
    "occlude_pins",
    "camera",
    "ambient",
    "views",
    "lights",
    "pins",
}
_ROOMTWIN_PIN_KEYS = {"entity", "anchor", "name", "icon", "tap_action", "hold_action", "double_tap_action"}
_ROOMTWIN_LIGHT_KEYS = _ROOMTWIN_PIN_KEYS | {"radius", "soft_edge", "off_dim", "end"}
_ROOMTWIN_VIEW_KEYS = {"name", "icon", "position", "target", "ceiling_cut"}
_ENTITY_RE = re.compile(r"^[a-z0-9_]+\.[a-z0-9_]+$")
_ICON_RE = re.compile(r"^[\w-]+:[\w-]+$")


def _assert_roomtwin_schema(config: dict) -> None:
    """Validate config dict against RoomTwin src/config.ts strict schema rules."""
    assert set(config.keys()).issubset(_ROOMTWIN_TOP_KEYS)
    assert config["type"] == "custom:roomtwin-card"
    assert isinstance(config["splat"], str) and config["splat"].endswith((".spz", ".ply", ".splat", ".ksplat", ".sog", ".rad"))
    assert len(config["up"]) == 3 and math.hypot(*config["up"]) >= 1e-3
    assert isinstance(config["floor"], (int, float))
    if "ceiling_cut" in config:
        assert config["ceiling_cut"] >= 0
    if "camera" in config:
        cam = config["camera"]
        assert set(cam.keys()) == {"position", "target"}
        assert math.dist(cam["position"], cam["target"]) >= 1e-4
    views = config.get("views", [])
    assert len(views) <= ROOMTWIN_MAX_VIEWS
    for v in views:
        assert set(v.keys()).issubset(_ROOMTWIN_VIEW_KEYS)
        assert v["name"].strip() != ""
        assert math.dist(v["position"], v["target"]) >= 1e-4
        if "icon" in v:
            assert _ICON_RE.match(v["icon"])
    for light in config["lights"]:
        assert set(light.keys()).issubset(_ROOMTWIN_LIGHT_KEYS)
        assert _ENTITY_RE.match(light["entity"])
        assert len(light["anchor"]) == 3
        assert light["radius"] >= 0.01
        assert light["soft_edge"] >= 0
        assert 0.0 <= light["off_dim"] <= 1.0
        if "end" in light:
            assert math.dist(light["anchor"], light["end"]) >= 1e-6
    for pin in config["pins"]:
        assert set(pin.keys()).issubset(_ROOMTWIN_PIN_KEYS)
        assert _ENTITY_RE.match(pin["entity"])
        assert len(pin["anchor"]) == 3
        if "icon" in pin:
            assert _ICON_RE.match(pin["icon"])


def _shortest_arc_rot(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Match THREE.Quaternion.setFromUnitVectors(src, dst) for independent verification."""
    u = src / np.linalg.norm(src)
    v = dst / np.linalg.norm(dst)
    c = float(np.dot(u, v))
    if c > 1.0 - 1e-9:
        return np.eye(3)
    if c < -1.0 + 1e-9:
        axis = np.cross(u, np.array([1.0, 0.0, 0.0]))
        if np.linalg.norm(axis) < 1e-6:
            axis = np.cross(u, np.array([0.0, 0.0, 1.0]))
        axis /= np.linalg.norm(axis)
        return 2.0 * np.outer(axis, axis) - np.eye(3)
    k = np.cross(u, v)
    s = np.linalg.norm(k)
    K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    return np.eye(3) + K + (K @ K) * ((1.0 - c) / (s * s))


def _sample_room_scene() -> tuple[list[Box3D], list[WallPlane], list[CameraPose]]:
    intr = CameraIntrinsics(width=1280, height=960, hfov_deg=69.0, vfov_deg=54.0)
    R_floor = compute_floor_rotation([[0.0, -0.94, -0.34]])
    poses = [
        CameraPose(
            view_index=0,
            intrinsics=intr,
            R_cam_to_room=R_floor.tolist(),
            position_room=[0.0, 1.45, 0.2],
            image_name="angle1.jpg",
        ),
        CameraPose(
            view_index=1,
            intrinsics=intr,
            R_cam_to_room=[[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]],
            position_room=[1.8, 1.40, -0.5],
            image_name="angle2.jpg",
        ),
    ]
    boxes = [
        Box3D("b_lamp", "Floor Lamp", [-1.4, 1.1, -2.6], [0.35, 1.6, 0.35], np.eye(3).tolist(), kind="existing"),
        Box3D("b_strip", "LED Light Strip", [0.0, 2.3, -3.4], [1.8, 0.08, 0.08], np.eye(3).tolist(), kind="existing"),
        Box3D("b_door", "Entry Door", [-1.9, 1.05, -2.0], [0.85, 2.1, 0.10], np.eye(3).tolist(), kind="existing"),
        Box3D("b_sofa", "Living Sofa: Main", [0.1, 0.45, -3.1], [2.1, 0.9, 0.95], np.eye(3).tolist(), kind="existing"),
        Box3D("b_chair1", "Chair", [1.2, 0.45, -2.0], [0.6, 0.9, 0.6], np.eye(3).tolist(), kind="existing"),
        Box3D("b_chair2", "Chair", [1.6, 0.45, -1.4], [0.6, 0.9, 0.6], np.eye(3).tolist(), kind="existing"),
        make_candidate_box("cand_1", "New Desk", 1.2, 0.7, 0.75, center_xz=[-0.2, -1.5]),
    ]
    walls = [
        WallPlane("w_back", "Back Wall", [0.0, 0.0, 1.0], [0.0, 0.0, -3.8], width=4.6, height=2.65),
    ]
    return boxes, walls, poses


def test_roomtwin_calibration_room_and_capture_frames_and_yaml():
    boxes, walls, poses = _sample_room_scene()

    # 1. Room frame (default Y-up metric space)
    config, calib = build_roomtwin_config(
        boxes=boxes,
        walls=walls,
        camera_poses=poses,
        scale=0.8696,
        splat="/local/roomtwin/living.spz",
        calibration_meta={"mode": "box_edge", "raw_span": 0.92, "known_meters": 0.80},
        coordinate_frame="room",
    )
    _assert_roomtwin_schema(config)
    assert calib.up == [0.0, 1.0, 0.0]
    assert calib.floor == 0.0
    assert calib.ceiling_cut == pytest.approx(2.65, abs=1e-3)
    # Candidate excluded by default -> 2 lights + 4 existing pins
    assert len(config["lights"]) == 2
    assert len(config["pins"]) == 4
    light_entities = {item["entity"] for item in config["lights"]}
    assert light_entities == {"light.floor_lamp", "light.led_light_strip"}
    strip = next(item for item in config["lights"] if item["entity"] == "light.led_light_strip")
    assert "end" in strip and math.dist(strip["anchor"], strip["end"]) == pytest.approx(1.8, abs=1e-3)
    pin_entities = {item["entity"] for item in config["pins"]}
    assert {"binary_sensor.entry_door", "sensor.living_sofa_main", "sensor.chair", "sensor.chair_2"} == pin_entities
    assert len(config["views"]) == 3  # View 1, View 2, Top down
    assert config["views"][-1]["name"] == "Top down"
    assert config["views"][-1]["ceiling_cut"] == pytest.approx(2.65, abs=1e-3)

    # Round-trip capture <-> room point mapping
    pt_room = [0.45, 0.85, -2.75]
    pt_cap = calib.room_to_capture_point(pt_room)
    assert np.allclose(calib.capture_to_room_point(pt_cap), pt_room, atol=1e-6)

    # 2. Capture frame aligns raw tilted splat floor exactly to RoomTwin y=0
    cap_config, cap_calib = build_roomtwin_config(
        boxes=boxes,
        walls=walls,
        camera_poses=poses,
        scale=0.8696,
        splat="/local/roomtwin/living.rad",
        coordinate_frame="capture",
        entity_map={"b_sofa": "switch.sofa_recliner"},
        include_candidates=True,
    )
    _assert_roomtwin_schema(cap_config)
    assert any(p["entity"] == "switch.sofa_recliner" for p in cap_config["pins"])
    assert any(p["entity"] == "sensor.new_desk" for p in cap_config["pins"])

    # Verify RoomTwin's exact orientation transform: Q(up -> +Y) * p_cap + [0, -floor, 0] puts floor at y=0
    Q = _shortest_arc_rot(np.asarray(cap_calib.up), np.array([0.0, 1.0, 0.0]))
    for fx, fz in ((0.0, -2.0), (1.3, -3.1), (-1.8, -1.2)):
        p_cap_floor = np.asarray(cap_calib.room_to_capture_point([fx, 0.0, fz]))
        p_roomtwin = Q @ p_cap_floor + np.array([0.0, -cap_calib.floor, 0.0])
        assert abs(float(p_roomtwin[1])) < 1e-3

    # 3. YAML output quotes colons cleanly and stays valid
    yaml_text = export_roomtwin_yaml(
        boxes=boxes,
        walls=walls,
        camera_poses=poses,
        scale=0.8696,
        splat="/local/roomtwin/living.spz",
        calibration_meta={"mode": "box_edge", "raw_span": 0.92, "known_meters": 0.80},
    )
    assert "type: custom:roomtwin-card" in yaml_text
    assert 'name: "Living Sofa: Main"' in yaml_text
    assert "splat: /local/roomtwin/living.spz" in yaml_text
    assert "up: [0, 1, 0]" in yaml_text

    # Validation errors on bad splat extension or invalid entity override
    with pytest.raises(ValueError, match="splat must end"):
        export_roomtwin_yaml(boxes=boxes, splat="/local/roomtwin/room.glb")
    with pytest.raises(ValueError, match="entity id"):
        build_roomtwin_config(boxes=boxes, entity_map={"b_sofa": "NOT_VALID"})


def test_obb_separation_3d_upright_and_tilted():
    lintel = Box3D("lintel", "Door Lintel", [0.0, 2.25, -2.0], [1.2, 0.40, 0.20], np.eye(3).tolist(), kind="existing")
    # Tall bookshelf (height=2.15) upright under lintel bottom (y=2.05) -> collides (sep < 0)
    upright = make_tilted_box(0.80, 0.35, 2.15, DeliveryPose(x=0.0, z=-2.0, yaw_deg=0.0))
    assert obb_separation_3d(upright, lintel) < 0.0

    # Same bookshelf rolled 90 deg onto its 0.35 m side -> y_max = 0.35, clears lintel cleanly (> 1.5 m)
    tilted = make_tilted_box(0.80, 0.35, 2.15, DeliveryPose(x=0.0, z=-2.0, yaw_deg=0.0, tilt_axis="roll", tilt_deg=90.0))
    assert obb_separation_3d(tilted, lintel) > 1.5
    assert tilted.y_bounds()[0] == pytest.approx(0.0, abs=1e-6)
    assert tilted.y_bounds()[1] == pytest.approx(0.35, abs=1e-6)


def test_delivery_path_open_room_upright():
    sofa = Box3D("sofa", "Sofa", [2.5, 0.45, -2.0], [1.8, 0.9, 0.9], np.eye(3).tolist(), kind="existing")
    result = plan_delivery_path(
        width_m=1.4,
        depth_m=0.7,
        height_m=0.75,
        start=DeliveryPose(x=0.0, z=-0.5, yaw_deg=0.0),
        goal=DeliveryPose(x=0.0, z=-3.0, yaw_deg=0.0),
        boxes=[sofa],
    )
    assert result.reachable is True
    assert result.requires_tilt is False
    assert result.max_tilt_deg == 0.0
    assert result.path_length_m == pytest.approx(2.5, abs=1e-3)
    assert len(result.waypoints) >= 2
    assert len(result.swept_footprint_xz) >= 3


def test_delivery_path_narrow_doorway_requires_roll_tilt():
    # Two wall sections at z = -2.0 leaving a 0.84 m wide doorway opening centered at x = 0.0
    walls = [
        WallPlane("w_left", "Left Wall", [0.0, 0.0, 1.0], [-1.92, 0.0, -2.0], width=3.0, height=2.5),
        WallPlane("w_right", "Right Wall", [0.0, 0.0, 1.0], [1.92, 0.0, -2.0], width=3.0, height=2.5),
    ]
    # Desk is 1.50 m wide x 0.92 m deep x 0.68 m tall:
    # Upright min width is 0.92 m > 0.84 m doorway -> CANNOT pass flat!
    # Rolled 90 deg on its side: passes with 0.68 m width <= 0.84 m (clearance ~0.08 m per side)!
    start = DeliveryPose(x=0.0, z=-0.6, yaw_deg=90.0)
    goal = DeliveryPose(x=0.0, z=-3.4, yaw_deg=90.0)

    flat_only = plan_delivery_path(
        width_m=1.50,
        depth_m=0.92,
        height_m=0.68,
        start=start,
        goal=goal,
        walls=walls,
        ceiling_height_m=2.45,
        clearance_margin_m=0.02,
        allow_tilt=False,
        grid_step_m=0.15,
        max_expansions=3000,
    )
    assert flat_only.reachable is False

    tilted = plan_delivery_path(
        width_m=1.50,
        depth_m=0.92,
        height_m=0.68,
        start=start,
        goal=goal,
        walls=walls,
        ceiling_height_m=2.45,
        clearance_margin_m=0.02,
        allow_tilt=True,
        grid_step_m=0.15,
        max_expansions=5000,
    )
    assert tilted.reachable is True
    assert tilted.requires_tilt is True
    assert tilted.max_tilt_deg == pytest.approx(90.0)
    assert tilted.min_clearance_m >= 0.02 - 1e-4

    # Independently verify EVERY continuous swept segment along the returned path is collision-free
    for a, b in zip(tilted.waypoints[:-1], tilted.waypoints[1:]):
        ok, clr, _ = swept_volume_clear(
            a,
            b,
            width_m=1.50,
            depth_m=0.92,
            height_m=0.68,
            walls=walls,
            ceiling_height_m=2.45,
            clearance_margin_m=0.02,
        )
        assert ok is True
        assert clr >= 0.02 - 1e-4


def test_delivery_path_low_lintel_and_low_ceiling_blocking():
    # Overhead doorway header from y=2.00 to y=2.50 spanning x in [-2.5, 2.5] at z=-2.0
    lintel = Box3D("lintel", "Doorway Header", [0.0, 2.25, -2.0], [5.0, 0.50, 0.20], np.eye(3).tolist(), kind="existing")
    # Tall narrow bookshelf (0.80 x 0.36 x 2.12 m): upright height 2.12 > 2.00 header
    start = DeliveryPose(x=0.0, z=-0.6, yaw_deg=0.0)
    goal = DeliveryPose(x=0.0, z=-3.4, yaw_deg=0.0)

    # 1. With 2.45 m ceiling: tilting lowers vertical height below 2.00 m -> succeeds!
    ok_res = plan_delivery_path(
        width_m=0.80,
        depth_m=0.36,
        height_m=2.12,
        start=start,
        goal=goal,
        boxes=[lintel],
        ceiling_height_m=2.45,
        clearance_margin_m=0.02,
        allow_tilt=True,
        grid_step_m=0.20,
        max_expansions=4000,
    )
    assert ok_res.reachable is True
    assert ok_res.requires_tilt is True

    # 2. With 2.14 m ceiling: upright fits (2.12 + 0.02 == 2.14), but diagonal peak during tilt is
    # sqrt(2.12^2 + 0.36^2) = 2.150 m > 2.14 m -> swept tilt hits ceiling, so delivery is blocked!
    low_ceil_res = plan_delivery_path(
        width_m=0.80,
        depth_m=0.36,
        height_m=2.12,
        start=start,
        goal=goal,
        boxes=[lintel],
        ceiling_height_m=2.14,
        clearance_margin_m=0.01,
        allow_tilt=True,
        grid_step_m=0.20,
        max_expansions=2000,
    )
    assert low_ceil_res.reachable is False


def test_delivery_path_partition_turn_and_door_swing_and_blocked_endpoints():
    # Partition obstacle forcing SE(2) detour around it
    partition = Box3D("part", "Kitchen Island", [0.0, 0.45, -2.0], [1.4, 0.9, 0.8], np.eye(3).tolist(), kind="existing")
    detour = plan_delivery_path(
        width_m=0.90,
        depth_m=0.50,
        height_m=0.75,
        start=DeliveryPose(x=0.0, z=-0.5, yaw_deg=0.0),
        goal=DeliveryPose(x=0.0, z=-3.5, yaw_deg=0.0),
        boxes=[partition],
        allow_tilt=False,
        grid_step_m=0.20,
        max_expansions=3000,
    )
    assert detour.reachable is True
    assert detour.requires_tilt is False
    assert detour.path_length_m > 3.0

    # Door swing blocking direct line when include_door_swings=True
    swing = DoorSwing("d1", "Entry Door", hinge_xz=[-0.5, -2.0], radius_m=1.1, start_angle_deg=-30.0, sweep_deg=100.0)
    wall_r = WallPlane("wr", "Right Wall", [-1.0, 0.0, 0.0], [1.2, 0.0, -2.0], width=4.0, height=2.5)
    wall_l = WallPlane("wl", "Left Wall", [1.0, 0.0, 0.0], [-0.6, 0.0, -2.0], width=4.0, height=2.5)
    open_door = plan_delivery_path(
        width_m=0.60,
        depth_m=0.50,
        height_m=0.75,
        start=DeliveryPose(0.2, -0.5),
        goal=DeliveryPose(0.2, -3.5),
        walls=[wall_l, wall_r],
        door_swings=[swing],
        include_door_swings=False,
    )
    assert open_door.reachable is True
    closed_door = plan_delivery_path(
        width_m=0.60,
        depth_m=0.50,
        height_m=0.75,
        start=DeliveryPose(0.2, -0.5),
        goal=DeliveryPose(0.2, -3.5),
        walls=[wall_l, wall_r],
        door_swings=[swing],
        include_door_swings=True,
        max_expansions=2000,
    )
    assert closed_door.reachable is False

    # Goal placed directly inside an obstacle returns immediately with goal_blocked
    blocked = plan_delivery_path(
        width_m=0.80,
        depth_m=0.60,
        height_m=0.75,
        start=DeliveryPose(0.0, -0.5),
        goal=DeliveryPose(0.0, -2.0),
        boxes=[partition],
    )
    assert blocked.reachable is False
    assert blocked.states_explored == 0
    assert blocked.bottleneck is not None and blocked.bottleneck["stage"] == "goal_blocked"


def test_api_and_cli_roomtwin_export_and_delivery_path(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    boxes, walls, poses = _sample_room_scene()
    scene_payload = {
        "scale": 0.8696,
        "calibration": {"mode": "box_edge", "raw_span": 0.92, "known_meters": 0.80, "scale": 0.8696},
        "camera_poses": [p.to_dict() for p in poses],
        "boxes": [b.to_dict() for b in boxes],
        "walls": [w.to_dict() for w in walls],
        "door_swings": [],
    }

    # 1. FastAPI endpoints
    app = create_app(molmo_client=Molmo3Client())
    client = TestClient(app)
    sid = client.post("/api/session/load", json=scene_payload).json()["session_id"]

    rt_json = client.get(f"/api/session/{sid}/export/roomtwin?splat=/local/roomtwin/test.spz")
    assert rt_json.status_code == 200
    body = rt_json.json()
    _assert_roomtwin_schema(body["config"])
    assert body["calibration"]["scale"] == pytest.approx(0.8696, abs=1e-4)
    assert "type: custom:roomtwin-card" in body["yaml"]

    rt_yaml = client.get(f"/api/session/{sid}/export/roomtwin.yaml?splat=/local/roomtwin/test.spz")
    assert rt_yaml.status_code == 200
    assert "text/yaml" in rt_yaml.headers["content-type"]
    assert "splat: /local/roomtwin/test.spz" in rt_yaml.text

    bad_splat = client.get(f"/api/session/{sid}/export/roomtwin.yaml?splat=/local/roomtwin/bad.obj")
    assert bad_splat.status_code == 400

    # Delivery path via candidate_id
    deliv_res = client.post(
        f"/api/session/{sid}/delivery-path",
        json={"candidate_id": "cand_1", "start_xz": [-0.3, -0.4], "start_yaw_deg": 0.0},
    )
    assert deliv_res.status_code == 200
    assert deliv_res.json()["reachable"] is True
    assert len(deliv_res.json()["waypoints"]) >= 2

    assert (
        client.post(
            f"/api/session/{sid}/delivery-path",
            json={"candidate_id": "missing_cand", "start_xz": [0.0, 0.0]},
        ).status_code
        == 404
    )

    # 2. CLI `roomscale roomtwin` & `roomscale deliver`
    scene_file = tmp_path / "scene.json"
    scene_file.write_text(json.dumps(scene_payload), encoding="utf-8")
    out_yaml = tmp_path / "roomtwin.yaml"

    assert cli_main(["roomtwin", str(scene_file), "-o", str(out_yaml), "--splat", "/local/roomtwin/cli.spz"]) == 0
    assert out_yaml.is_file()
    yaml_content = out_yaml.read_text(encoding="utf-8")
    assert "splat: /local/roomtwin/cli.spz" in yaml_content

    capsys.readouterr()
    assert cli_main(["roomtwin", str(scene_file), "--json"]) == 0
    cli_rt = json.loads(capsys.readouterr().out)
    _assert_roomtwin_schema(cli_rt["config"])

    capsys.readouterr()
    assert (
        cli_main(
            [
                "deliver",
                str(scene_file),
                "--candidate-id",
                "cand_1",
                "--start",
                "-0.3,-0.4,0",
                "--json",
            ]
        )
        == 0
    )
    cli_deliv = json.loads(capsys.readouterr().out)
    assert cli_deliv["reachable"] is True

    # Blocked delivery exits with code 2; invalid arguments exit with code 1
    assert (
        cli_main(
            [
                "deliver",
                str(scene_file),
                "--item",
                "Huge:250x120x120",
                "--start",
                "0.1,-3.1",
                "--goal",
                "0.1,-3.1",
            ]
        )
        == 2
    )
    assert cli_main(["deliver", str(scene_file), "--start", "0,0"]) == 1
    assert cli_main(["roomtwin", str(tmp_path / "missing.json")]) == 1


def test_delivery_path_custom_start_tilt_validation():
    # allow_tilt=False must reject non-zero start tilt even on an open floor.
    with pytest.raises(ValueError, match="allow_tilt=False"):
        plan_delivery_path(
            width_m=1.2,
            depth_m=0.6,
            height_m=0.8,
            start=DeliveryPose(x=0.0, z=0.0, tilt_axis="roll", tilt_deg=25.0),
            goal=DeliveryPose(x=0.0, z=-2.0),
            allow_tilt=False,
        )

    with pytest.raises(ValueError, match="tilt_axis"):
        plan_delivery_path(
            width_m=1.2,
            depth_m=0.6,
            height_m=0.8,
            start=DeliveryPose(x=0.0, z=0.0, tilt_axis="none", tilt_deg=25.0),
            goal=DeliveryPose(x=0.0, z=-2.0),
            allow_tilt=True,
        )

    # Non-grid start tilt (roll 25 deg) under a lintel forces A* pathfinding starting at 25 deg.
    lintel = Box3D(
        "lintel", "Low Lintel", [0.0, 1.95, -1.5], [4.0, 0.50, 0.20], np.eye(3).tolist(), kind="existing"
    )
    start = DeliveryPose(x=0.0, z=-0.3, yaw_deg=0.0, tilt_axis="roll", tilt_deg=25.0)
    goal = DeliveryPose(x=0.0, z=-2.7, yaw_deg=0.0)
    res = plan_delivery_path(
        width_m=0.80,
        depth_m=0.35,
        height_m=1.80,
        start=start,
        goal=goal,
        boxes=[lintel],
        ceiling_height_m=2.50,
        clearance_margin_m=0.02,
        allow_tilt=True,
        grid_step_m=0.20,
        max_expansions=4000,
    )
    assert res.reachable is True
    assert res.requires_tilt is True
    assert res.waypoints[0].tilt_axis == "roll"
    assert res.waypoints[0].tilt_deg == pytest.approx(25.0)
    for a, b in zip(res.waypoints[:-1], res.waypoints[1:]):
        ok, _, _ = swept_volume_clear(
            a,
            b,
            width_m=0.80,
            depth_m=0.35,
            height_m=1.80,
            boxes=[lintel],
            ceiling_height_m=2.50,
            clearance_margin_m=0.02,
        )
        assert ok is True


def test_web_ui_delivery_roomtwin_and_session_load_controls():
    app = create_app(molmo_client=Molmo3Client())
    client = TestClient(app)
    html = client.get("/").text

    for element_id in (
        'id="delivery-card"',
        'id="deliv-target"',
        'id="btn-deliv-use-door"',
        'id="deliv-start-x"',
        'id="deliv-start-z"',
        'id="deliv-start-yaw"',
        'id="deliv-goal-x"',
        'id="deliv-ceiling"',
        'id="deliv-allow-tilt"',
        'id="deliv-include-doors"',
        'id="btn-plan-delivery"',
        'id="btn-clear-delivery"',
        'id="deliv-pose-slider"',
        'id="roomtwin-dialog"',
        'id="rt-splat"',
        'id="rt-frame"',
        'id="rt-include-candidates"',
        'id="rt-ceiling-cut"',
        'id="roomtwin-download-link"',
        'id="btn-load-scene"',
        'id="scene-json-input"',
    ):
        assert element_id in html, f"Missing UI control {element_id}"

    assert "min=\"5\" max=\"165\"" in html
    assert "id: 'door_manual'" not in html
    assert "door_manual_" in html
    assert "Math.round((Math.atan2(R[0][2], R[0][0])" not in html
    assert "applySceneUpdate(body, true)" in html
    assert "/delivery-path" in html
    assert "/api/session/load" in html

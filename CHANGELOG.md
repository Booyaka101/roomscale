# Changelog

All notable changes to RoomScale are documented in this file.

## [1.1.0] - 2026-12-20

### Added
- `roomscale.geometry` & `roomscale.exporter`: RoomTwin-compatible metric calibration bridge (`RoomTwinCalibration`, `compute_roomtwin_calibration`, `build_roomtwin_config`, `serialize_roomtwin_yaml`, `export_roomtwin_yaml`) supporting both leveled metric `room` and raw view-0 `capture` frames, Home Assistant `lights` (including elongated capsule fixtures) and `pins` mapping, camera presets, and strict RoomTwin `parseConfig()` schema compliance with zero new runtime dependencies.
- `roomscale.geometry`: SE(2) + tilt swept-volume furniture delivery clearance pathfinder (`DeliveryPose`, `DeliveryPathResult`, `make_tilted_box`, `wall_to_box3d`, `obb_separation_3d`, `interpolate_delivery_poses`, `swept_volume_clear`, `plan_delivery_path`) using exact 15-axis 3D OBB SAT separation and lazy swept-volume A* with ceiling-height enforcement and structured bottleneck diagnostics.
- `roomscale.cli`, `roomscale.server`, & Web UI: added `roomscale roomtwin`, `roomscale deliver`, `roomscale scan --roomtwin-splat`, FastAPI endpoints `/api/session/{sid}/export/roomtwin`, `/api/session/{sid}/export/roomtwin.yaml`, and `/api/session/{sid}/delivery-path`, plus a `Download roomtwin.yaml` link in the export bar.

## [1.0.0] - 2026-12-08

### Added
- `roomscale.exif_fov`: EXIF orientation handling, `FocalLength` + `FocalPlaneResolution` and `FocalLengthIn35mmFilm` FOV extraction, HEIC/HEIF support via `pillow-heif`, and aspect-consistent fallback when EXIF is stripped.
- `roomscale.molmo_client`: Lazy-loading `allenai/Molmo3-4B` client (`trust_remote_code=True`), `vfov=... and hfov=...` prompt builder, COCO compressed/uncompressed RLE mask codec, `center_2d` camera intrinsics fallback, and unified parser for both `decode()` `json_objects` and `post_process_grounding()` outputs.
- `roomscale.geometry`: `R_floor` leveling from surface normals (`points_normal`) correcting camera pitch and roll, 1-click metric span calibration (`calibrate_scale`, `measure_pixel_span_3d`), SE(2) multi-view correspondence rigid merge and deduplication, exact 2D/3D oriented bounding box clearances (`< 0.60 m` `narrow_walkway`, `±5 cm` tolerance flag), and circular-sector `DoorSwing` collision checks (`door_collision`).
- `roomscale.exporter`: Watertight `trimesh` `.glb` blockouts, dimensioned architectural `.svg` floorplans, and depth-aware alpha-occluded 2D photo composite PNG rendering behind foreground segmentation masks.
- `roomscale.server` & bundled Three.js UI: FastAPI server (`SelectorEventLoop` on Windows) and offline Three.js interactive viewport with 2-click photo calibration, floor-drag furniture placement, live collision badges, composite preview `<dialog>`, and GLB/SVG downloads.
- `roomscale.cli`: `roomscale serve` and `roomscale scan` CLI subcommands.

# Changelog

All notable changes to RoomScale are documented in this file.

## [1.3.0] - 2027-01-02

### Changed
- Web UI (`roomscale.static`): applied the Booyaka v3 design system (Pure Paper light and Crisp Obsidian dark, Signal Terracotta accent) with a 46px Top Instrument Bar, flush 3-column hairline workspace, inline Metric Ledger (`Boxes`, `Walls`, `Doors`, `Scale`, `FOV`, `Walkway`, `Tolerance`), numbered section headers (`01 / Source` through `07 / Scene Objects`), custom selects, tactile switches, flat neutral disabled CTAs, and zero CDN requests.
- `roomscale.exporter`: updated `export_svg()` palette and font stacks (`system-ui` UI labels, `ui-monospace` measurements) to match Crisp Obsidian and Signal Terracotta.

### Added
- Web UI (`roomscale.static`): added a persistent Pure Paper / Crisp Obsidian theme toggle (`localStorage["booyaka:theme"]`, `prefers-color-scheme` fallback, `?embed=1` chrome hiding, and same-origin `booyaka:theme` `postMessage` sync) that dynamically updates the Three.js viewport and 2D calibration canvas.
- Web UI (`roomscale.static`): added live scene object filtering (`/`) and a keyboard shortcuts popover (`?`, `Ctrl+Enter`, `Escape`) with modal-open guards and `aria-expanded` sync on `#btn-shortcuts`.
- Web UI (`roomscale.static`): extended `setStatus()` to accept semantic tones (`info`, `ok`, `warn`, `error`) while retaining boolean compatibility.

## [1.2.0] - 2027-01-01

### Added
- Web UI (`roomscale.static`): added a collapsible `4. Delivery Clearance Path` panel wired to `POST /api/session/{sid}/delivery-path` with candidate or custom `W/D/H` targeting, `Use Doorway` quick-fill from the first door hinge, optional goal override, ceiling height, `Allow Tilt`, `Include Door Swings`, 3D swept path polyline, translucent swept footprint hull, blocked bottleneck marker, and a `Step Pose 0..N` range scrubber animating a tilted wireframe ghost box.
- Web UI (`roomscale.static`): replaced the hardcoded `roomtwin.yaml` link with an export options `<dialog>` exposing `splat`, `frame` (`room` or `capture`), `include_candidates`, and optional `ceiling_cut`, and added a `Load scene.json` topbar button wired to `POST /api/session/load`.
- `roomscale.cli` & `roomscale.server`: added `--model` (default `allenai/Molmo3-4B`, enabling `allenai/Molmo3-8B`) to `roomscale serve`, forwarded into `Molmo3Client(model_id=model, max_crops=max_crops)`.

### Fixed
- Web UI (`roomscale.static`): generated unique `door_manual_<n>` IDs on manual door submits instead of overwriting `door_manual`, preserved fractional `yawDeg` on Three.js render/drag (displaying 1 decimal place in `#cand-yaw`), and aligned FOV override bounds to `5..165` degrees.
- `roomscale.exif_fov`: aligned the VFOV-only override branch from `10..160` to `5..165` degrees to match the paired and HFOV-only branches.
- `roomscale.geometry`: `plan_delivery_path()` now rejects non-zero `start.tilt_deg` when `allow_tilt=False` or `tilt_axis="none"`, and registers non-grid start tilts in `tilt_modes`, `tilt_adj`, and template precomputation so the first swept segment is validated from the true start pose.
- `roomscale.molmo_client`: `Molmo3Client.load()` tries native `trust_remote_code=False` first on `transformers >= 5.26` (passing `max_crops` only when accepted by the processor) with fallback to `trust_remote_code=True` on non-OOM failures or older `transformers`, and `run_prompt()` inspects `post_process_grounding` before passing `intrinsics`.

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

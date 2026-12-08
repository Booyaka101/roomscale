# Changelog

All notable changes to RoomScale are documented in this file.

## [1.0.0] - 2026-12-08

### Added
- `roomscale.exif_fov`: EXIF orientation handling, `FocalLength` + `FocalPlaneResolution` and `FocalLengthIn35mmFilm` FOV extraction, HEIC/HEIF support via `pillow-heif`, and aspect-consistent fallback when EXIF is stripped.
- `roomscale.molmo_client`: Lazy-loading `allenai/Molmo3-4B` client (`trust_remote_code=True`), `vfov=... and hfov=...` prompt builder, COCO compressed/uncompressed RLE mask codec, `center_2d` camera intrinsics fallback, and unified parser for both `decode()` `json_objects` and `post_process_grounding()` outputs.
- `roomscale.geometry`: `R_floor` leveling from surface normals (`points_normal`) correcting camera pitch and roll, 1-click metric span calibration (`calibrate_scale`, `measure_pixel_span_3d`), SE(2) multi-view correspondence rigid merge and deduplication, exact 2D/3D oriented bounding box clearances (`< 0.60 m` `narrow_walkway`, `±5 cm` tolerance flag), and circular-sector `DoorSwing` collision checks (`door_collision`).
- `roomscale.exporter`: Watertight `trimesh` `.glb` blockouts, dimensioned architectural `.svg` floorplans, and depth-aware alpha-occluded 2D photo composite PNG rendering behind foreground segmentation masks.
- `roomscale.server` & bundled Three.js UI: FastAPI server (`SelectorEventLoop` on Windows) and offline Three.js interactive viewport with 2-click photo calibration, floor-drag furniture placement, live collision badges, composite preview `<dialog>`, and GLB/SVG downloads.
- `roomscale.cli`: `roomscale serve` and `roomscale scan` CLI subcommands.

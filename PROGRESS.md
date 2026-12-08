# Progress Ledger - RoomScale v1.0.0

## Current State
Shipped complete RoomScale v1.0.0 (`roomscale` CLI + FastAPI + offline Three.js web planner) powered locally by `allenai/Molmo3-4B` on Windows 11 + RTX 4090.

## Verified Working
- **Phase 0 verification**: Verified `allenai/Molmo3-4B` (Apache 2.0) and `allenai/molmo3-vllm` schema/contracts directly; confirmed local RTX 4090 CUDA (`torch 2.6.0+cu124`, `transformers 5.12.0`).
- **EXIF FOV & image loading (`roomscale.exif_fov`)**: Tested focal-plane resolution, 35mm equivalent, EXIF Orientation transpose (`90/270` dimension & FOV swap), HEIC via `pillow-heif`, corrupted rationals, and stripped-EXIF fallback.
- **Molmo3-4B client (`roomscale.molmo_client`)**: Verified live GPU inference (`allenai/Molmo3-4B`, `trust_remote_code=True`), category discovery + per-category 3D box extraction, `vfov`/`hfov` prompt contract, `points_normal` + depth extraction for floor and walls, COCO RLE segmentation masks, `center_2d` camera fallback, and compatibility parsing for both `processor.decode()` and `processor.post_process_grounding()`.
- **3D Geometry & Clearances (`roomscale.geometry`)**: Verified `R_floor` pitch/roll leveling, 1-click/2-click metric span calibration, SE(2) multi-view alignment and deduplication, exact 2D/3D OBB clearance (`< 0.60 m` `narrow_walkway`), circular-sector `DoorSwing` collisions (`door_collision`), and `±5 cm` tolerance flags.
- **Exporters (`roomscale.exporter`)**: Verified watertight `trimesh` `.glb` blockouts, dimensioned architectural `.svg` floorplans, and depth-ordered alpha-occluded 2D photo composite PNGs behind foreground segmentation masks.
- **Real GPU end-to-end CLI scans (`roomscale scan`)**: Verified against `examples/living_room.jpg` (11 boxes, 1 wall, scale `1.1299x`, red collision + amber walkway alerts), `examples/home_office.jpg` (3 boxes, 1 wall, scale `1.0000x`), and 2-view overlapping `examples/room_angle1.png` + `examples/room_angle2.png` (15 boxes, 4 walls, auto-detected door swing, dual composites).
- **Live Browser UI E2E (`roomscale serve` + Playwright)**: Verified file upload, live Molmo3-4B GPU scan, 2-point photo canvas calibration, candidate furniture placement, door-swing collision alerts, Three.js WebGL rendering, `<dialog>` 2D occlusion composite preview, and `room.glb` / `floorplan.svg` downloads with 0 console/page errors.
- **Unit & API test suite (`pytest -v`)**: 10/10 tests pass after final edits.
- **Clean-path packaging verification**: Verified wheel build and clean virtual environment installation outside the source tree.

## Next Steps (v1.1 Roadmap)
1. **Cross-image Molmo3 correspondence points**: Query Molmo3 multi-image correspondence (`Point to the same physical corners across both images`) when 2-4 views share rooms without unique furniture labels, plus interactive user tie-point clicking in the UI.
2. **Compound L-shaped furniture geometries**: Model multi-segment L-desks and U-sectionals as unioned sub-boxes in Three.js, GLB, SVG, and clearance math instead of a single bounding rectangle.
3. **Direct scene reload CLI (`roomscale serve --scene out/scene.json`)**: Allow opening previously exported `scene.json` scans directly in the browser planner without re-running GPU inference.
4. **Wall snapping and angle alignment**: Add optional wall-snap / parallel-align toggle while dragging candidates in the Three.js viewport.

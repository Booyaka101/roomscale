<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/assets/banner-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset=".github/assets/banner-light.svg" />
  <img alt="RoomScale: Offline desktop room planner and 3D furniture clearance checker powered by Molmo3-4B." src=".github/assets/banner-light.svg" width="100%" />
</picture>

<br />

<a href="#quick-start"><picture><source media="(prefers-color-scheme: dark)" srcset=".github/assets/btn-1-dark.svg" /><source media="(prefers-color-scheme: light)" srcset=".github/assets/btn-1-light.svg" /><img alt="Quick Start" src=".github/assets/btn-1-light.svg" height="34" /></picture></a>&nbsp;&nbsp;<a href="https://github.com/Booyaka101/roomscale/releases/tag/v1.2.0"><picture><source media="(prefers-color-scheme: dark)" srcset=".github/assets/btn-2-dark.svg" /><source media="(prefers-color-scheme: light)" srcset=".github/assets/btn-2-light.svg" /><img alt="Release v1.2.0" src=".github/assets/btn-2-light.svg" height="34" /></picture></a>&nbsp;&nbsp;<a href="https://pypi.org/project/roomscale/"><picture><source media="(prefers-color-scheme: dark)" srcset=".github/assets/btn-3-dark.svg" /><source media="(prefers-color-scheme: light)" srcset=".github/assets/btn-3-light.svg" /><img alt="PyPI Package" src=".github/assets/btn-3-light.svg" height="34" /></picture></a>

<br />

<a href="https://github.com/Booyaka101/roomscale/actions/workflows/ci.yml"><img alt="CI" src="https://img.shields.io/github/actions/workflow/status/Booyaka101/roomscale/ci.yml?branch=main&style=flat-square&label=CI&labelColor=181816&color=1f6f4a" /></a>&nbsp;
<a href="https://github.com/Booyaka101/roomscale/releases/tag/v1.2.0"><img alt="Release" src="https://img.shields.io/github/v/release/Booyaka101/roomscale?style=flat-square&label=RELEASE&labelColor=181816&color=c24d2c" /></a>&nbsp;
<a href="https://pypi.org/project/roomscale/"><img alt="PyPI" src="https://img.shields.io/pypi/v/roomscale?style=flat-square&label=PYPI&labelColor=181816&color=c24d2c" /></a>&nbsp;
<img alt="Python 3.11 | 3.12" src="https://img.shields.io/badge/PYTHON-3.11%20%7C%203.12-5c5a54?style=flat-square&labelColor=181816" />&nbsp;
<a href="LICENSE"><img alt="MIT License" src="https://img.shields.io/badge/LICENSE-MIT-5c5a54?style=flat-square&labelColor=181816" /></a>

<br />

<p>
  <a href="#quick-start">Quick Start</a>&nbsp;&middot;&nbsp;
  <a href="#pipeline">Pipeline</a>&nbsp;&middot;&nbsp;
  <a href="#telemetry">Telemetry</a>&nbsp;&middot;&nbsp;
  <a href="#reference">Reference</a>&nbsp;&middot;&nbsp;
  <a href="CHANGELOG.md">Changelog</a>
</p>

</div>

Buying furniture or laying out a workshop from phone photos usually turns into tape-measure guesswork or subscription LiDAR apps. RoomScale runs offline on Windows 11 or Linux using Apache-2.0 [allenai/Molmo3-4B](https://huggingface.co/allenai/Molmo3-4B) weights to lift oriented 3D furniture boxes, floor and wall normals, and COCO RLE segmentation masks straight from 1 to 4 standard phone photos. Calibrate metric scale with two clicks on a known span (like an 80 cm doorframe), drag custom furniture and door-swing arcs in Three.js, preview alpha-occluded 2D composites masked behind foreground objects, plan SE(2)+tilt furniture delivery paths, and export watertight `.glb` blockouts, dimensioned `.svg` floorplans, or `roomtwin.yaml` configs.

<table width="100%">
  <tr>
    <td width="50%" align="center">
      <img src="examples/room_angle1.png" alt="Sample multi-view input photo: room angle 1" width="100%" /><br />
      <sub><code>examples/room_angle1.png</code> &middot; view 1 of overlapping pair</sub>
    </td>
    <td width="50%" align="center">
      <img src="examples/room_angle2.png" alt="Sample multi-view input photo: room angle 2" width="100%" /><br />
      <sub><code>examples/room_angle2.png</code> &middot; view 2 of overlapping pair</sub>
    </td>
  </tr>
</table>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset=".github/assets/demo-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset=".github/assets/demo-light.svg" />
    <img alt="RoomScale terminal demo" src=".github/assets/demo-light.svg" width="100%" />
  </picture>
</p>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/assets/divider-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset=".github/assets/divider-light.svg" />
  <img alt="" src=".github/assets/divider-light.svg" width="100%" />
</picture>

## Quick Start

**Requirements**

- Windows 11 or Linux with Python 3.11 or 3.12
- NVIDIA GPU with at least 16 GB VRAM (verified on RTX 4090 24 GB with `torch 2.6.0+cu124`, `transformers >= 5.5.3`)
- ~20 GB free disk space under `HF_HOME` for `allenai/Molmo3-4B` weights (downloaded once from Hugging Face on first run)

**Install from PyPI**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install roomscale
```

Or install from source:

```powershell
pip install -e ".[test]"
```

**Local Web Planner (`roomscale serve`)**

```powershell
roomscale serve
```

1. Open `http://127.0.0.1:8765` (launches automatically unless `--no-browser` is passed).
2. Upload 1 to 4 overlapping room photos (JPEG, PNG, WebP, or HEIC), or click **Load scene.json** in the top bar to reopen a saved scan without GPU inference. Horizontal and vertical FOV are extracted from EXIF (`FocalLength` + `FocalPlaneResolution` or `FocalLengthIn35mmFilm`), with orientation-aware fallback when EXIF is stripped.
3. Click two endpoints of a known span on the photo canvas (for example, an `0.80 m` doorframe or `0.297 m` A4 sheet), or click **Calibrate** next to any detected object box.
4. Add candidate furniture (such as a `220 x 95 x 78 cm` L-desk) and multiple door-swing arcs (`85 cm` radius), drag candidates across the floor in the Three.js viewport (preserving fractional yaw), and inspect live red/amber alerts (`< 0.60 m` narrow walkway, `door_collision`, and `±5 cm` tolerance flags).
5. Open **4. Delivery Clearance Path** to plan and scrub an SE(2)+tilt swept-volume delivery route in 3D with swept footprint hull and bottleneck diagnostics, click **Preview 2D Composite** to view the candidate masked behind foreground objects, download `room.glb` or `floorplan.svg`, or click **Export roomtwin.yaml** to configure `splat`, `frame`, `include_candidates`, and `ceiling_cut`.

**Headless CLI (`roomscale scan`, `roomtwin`, `deliver`)**

```powershell
# Single-view scan with metric calibration, candidate L-desk, and door swing
roomscale scan examples/living_room.jpg --calibrate-box sofa --span-meters 2.00 --candidate "L-Desk:220x95x78@0,-3.9,0" --door-swing 85 -o out_living

# Multi-angle scan (2 to 4 overlapping photos)
roomscale scan examples/room_angle1.png examples/room_angle2.png --calibrate-box sofa --span-meters 2.05 --candidate "L-Desk:220x95x78@0,-2.6,0" -o out_multiview

# Export a RoomTwin-compatible YAML calibration config from a saved scene.json
roomscale roomtwin out_living/scene.json --splat /local/roomtwin/room.spz -o out_living/roomtwin.yaml

# Plan an SE(2)+tilt swept-volume delivery clearance path
roomscale deliver out_living/scene.json --item "Sofa:210x90x85" --start 0,0 --goal 0,-3.5,90
```

<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/assets/divider-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset=".github/assets/divider-light.svg" />
  <img alt="" src=".github/assets/divider-light.svg" width="100%" />
</picture>

## Pipeline

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset=".github/assets/pipeline-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset=".github/assets/pipeline-light.svg" />
    <img alt="RoomScale architecture pipeline" src=".github/assets/pipeline-light.svg" width="100%" />
  </picture>
</p>

1. **Ingest (`roomscale.exif_fov`)**: Loads 1 to 4 photos (JPEG, PNG, WebP, or HEIC via `pillow-heif`), handles EXIF orientation transpose, extracts `hfov`/`vfov` from focal-plane resolution or 35 mm equivalent metadata, and falls back to aspect-consistent FOV when EXIF is stripped.
2. **Ground 3D (`roomscale.molmo_client`)**: Lazy-loads `allenai/Molmo3-4B` (or `allenai/Molmo3-8B` via `--model`), preferring native `trust_remote_code=False` on `transformers >= 5.26` with automatic fallback on older versions, prompts with `vfov`/`hfov`, parses oriented 3D furniture boxes, floor and wall normals (`points_normal`), and COCO RLE segmentation masks. Works with both `processor.decode()` and `processor.post_process_grounding()`.
3. **Calibrate (`roomscale.geometry`)**: Levels camera pitch and roll with `R_floor`, aligns overlapping views with SE(2) rigid merge and deduplication, and scales the scene from a 1-click box edge or 2-click pixel span.
4. **Check (`roomscale.geometry`)**: Runs exact 2D/3D oriented bounding box clearance (`< 0.60 m` `narrow_walkway`, `±5 cm` tolerance flags), circular-sector `DoorSwing` collisions (`door_collision`), and SE(2)+tilt swept-volume A* delivery pathfinding (`15-axis 3D OBB SAT`) with ceiling-height enforcement and bottleneck diagnostics.
5. **Export (`roomscale.exporter`)**: Writes `scene.json`, watertight `trimesh` `.glb` blockouts, dimensioned architectural `.svg` floorplans, depth-ordered alpha-occluded `composite_*.png` renders, and RoomTwin-compatible `roomtwin.yaml` configs (`room` or `capture` frame).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/assets/divider-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset=".github/assets/divider-light.svg" />
  <img alt="" src=".github/assets/divider-light.svg" width="100%" />
</picture>

## Telemetry

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset=".github/assets/metrics-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset=".github/assets/metrics-light.svg" />
    <img alt="RoomScale measured telemetry" src=".github/assets/metrics-light.svg" width="100%" />
  </picture>
</p>

Real output on `examples/living_room.jpg` (RTX 4090, `Molmo3-4B` bf16):

```text
[roomscale] Analyzing photo 1/1: living_room.jpg (FOV 69.0x54.5 deg)
RoomScale v1.0.0 scan complete (1 view(s))
  Scale: 1.1299x (box_edge)
  Detected boxes (11): shelf, shelf, shelf, cabinet, sofa, sofa, chair, table, table, table, table
  Walls: 1 | Door swings: 1 | Candidates: 1
  Clearance alerts (2):
    [RED] Collision: L-Desk overlaps sofa by 0.11 m (±5 cm tolerance).
    [AMBER] Narrow walkway: 0.26 m clearance between L-Desk and table (< 0.60 m).
  Exported: out_living/scene.json, out_living/room.glb, out_living/floorplan.svg
  Composite: out_living/composite_0.png
```

| Sample photo(s) | Views | Verified detection | Notes |
|---|---|---|---|
| [`examples/living_room.jpg`](examples/living_room.jpg) | 1 | 11 boxes, 1 wall | Scale `1.1299x` (`box_edge`), red collision + amber walkway alerts |
| [`examples/home_office.jpg`](examples/home_office.jpg) | 1 | 3 boxes, 1 wall | Scale `1.0000x` |
| [`examples/room_angle1.png`](examples/room_angle1.png) + [`examples/room_angle2.png`](examples/room_angle2.png) | 2 | 15 boxes, 4 walls | Auto-detected door swing, dual composites |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/assets/divider-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset=".github/assets/divider-light.svg" />
  <img alt="" src=".github/assets/divider-light.svg" width="100%" />
</picture>

## Reference

<details>
<summary><strong>CLI Flags and Environment Variables</strong></summary>

| Flag / Option | Default | Purpose |
|---|---|---|
| `--host` / `--port` | `127.0.0.1` / `8765` | Web server bind address (`roomscale serve`) |
| `--no-browser` | `false` | Do not auto-open browser tab (`roomscale serve`) |
| `--preload` | `false` | Load `allenai/Molmo3-4B` into VRAM on startup |
| `--max-crops` | `8` | Molmo3 high-res image tiling crops (raise to `24` for small objects) |
| `--model` | `allenai/Molmo3-4B` | Hugging Face model id (`roomscale serve` and `roomscale scan`) |
| `--categories` | Default set | Comma-separated object labels (`roomscale scan`) |
| `--hfov` / `--vfov` | Auto EXIF | Override horizontal/vertical camera field of view in degrees |
| `--calibrate-box` / `--calibrate-pixels` | Uncalibrated (`1.0x`) | Reference object label or `x1,y1,x2,y2` pixel endpoints |
| `--calibrate-plane` | `vertical` | Reference plane (`floor` or `vertical`) for `--calibrate-pixels` |
| `--span-meters` | None | Known physical span in meters for metric scaling |
| `--candidate` | None | `Label:WxDxH[@x,z[,yaw]]` (auto-converts cm to m when > 15) |
| `--door-swing` | Auto on detected doors | Swing radius in cm/m or `hx,hz,radius_m,start_deg,sweep_deg` |
| `--roomtwin-splat` | None | Also emit `roomtwin.yaml` targeting this RoomTwin splat URL (`roomscale scan`) |
| `--roomtwin-frame` | `room` | Coordinate frame for exported RoomTwin YAML (`room` or `capture`) |
| `--json` | `false` | Print machine-readable JSON output to stdout (`scan`, `roomtwin`, `deliver`) |

`roomscale roomtwin <scene_json>` options: `-o`/`--output`, `--splat` (default `/local/roomtwin/room.spz`), `--frame` (`room` | `capture`), `--ceiling-cut`, `--include-candidates`, `--json`.

`roomscale deliver <scene_json>` options: `--item "Label:WxDxH"` or `--candidate-id`, `--start "x,z[,yaw_deg]"` (required), `--goal "x,z[,yaw_deg]"`, `--ceiling-height`, `--clearance` (default `0.02`), `--no-tilt`, `--grid-step` (default `0.15`), `--yaw-step` (default `15.0`), `--include-doors`, `--json`.

Environment variables respected: `HF_HOME` / `HF_HUB_CACHE` for local Hugging Face weight caching.

</details>

<details>
<summary><strong>REST API Endpoints (FastAPI)</strong></summary>

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/` | Bundled offline Three.js web planner |
| `GET` | `/api/health` | Health check |
| `POST` | `/api/analyze` | Upload and analyze 1 to 4 room photos |
| `POST` | `/api/session/load` | Load a saved session payload |
| `GET` | `/api/session/{sid}` | Fetch current session state and clearance alerts |
| `GET` | `/api/session/{sid}/photo/{view_index}` | Retrieve uploaded photo bytes |
| `POST` | `/api/session/{sid}/calibrate` | Calibrate metric scale via `pixel_span` or `box_edge` |
| `POST` | `/api/session/{sid}/candidates` | Add or update candidate furniture box |
| `DELETE` | `/api/session/{sid}/candidates/{cid}` | Remove candidate furniture box |
| `POST` | `/api/session/{sid}/doors` | Add or update door swing arc |
| `DELETE` | `/api/session/{sid}/doors/{did}` | Remove door swing arc |
| `GET` | `/api/session/{sid}/export/glb` | Download watertight `room.glb` blockout |
| `GET` | `/api/session/{sid}/export/svg` | Download dimensioned `floorplan.svg` |
| `GET` | `/api/session/{sid}/export/roomtwin` | Fetch RoomTwin calibration JSON payload |
| `GET` | `/api/session/{sid}/export/roomtwin.yaml` | Download `roomtwin.yaml` |
| `POST` | `/api/session/{sid}/delivery-path` | Plan SE(2)+tilt swept-volume delivery path |
| `GET` | `/api/session/{sid}/preview/composite/{view_index}` | Render alpha-occluded 2D composite PNG |

</details>

<details>
<summary><strong>Limitations and Compatibility</strong></summary>

- Single-room scope for v1 (1 to 4 overlapping static angles). Whole-house multi-room SLAM meshing, continuous live camera AR streaming, and photoreal diffusion restyling are outside v1 scope.
- Monocular VLM 3D depth estimates carry natural spatial variance (`±5 cm` tolerance margin is flagged explicitly near walkway and collision thresholds), so always calibrate against a known physical span in the scene before ordering custom cabinetry.
- Uses native Molmo3 loading (`trust_remote_code=False`) on `transformers >= 5.26` and automatically falls back to `trust_remote_code=True` on older `transformers`; `Molmo3Client` handles both `processor.decode()` and `processor.post_process_grounding()` (passing `intrinsics` only when supported by the processor signature).

</details>

<details>
<summary><strong>Tests and Distribution</strong></summary>

Run the test suite:

```powershell
pytest -v
```

Build and verify the clean package wheel before publishing to PyPI (`roomscale`) and attaching release artifacts to GitHub Releases:

```powershell
python -m build
twine check dist/*
```

</details>

<details>
<summary><strong>License and Attributions</strong></summary>

- Code licensed under the [MIT License](LICENSE). Copyright (c) 2026 Booyaka101.
- Powered by [allenai/Molmo3-4B](https://huggingface.co/allenai/Molmo3-4B) (Apache-2.0).
- Bundles Three.js and `OrbitControls.js` offline under `src/roomscale/static/vendor/` (see `THREE_LICENSE`).

</details>

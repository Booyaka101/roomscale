# RoomScale

Offline Windows 11 desktop room planner and 3D furniture clearance checker powered by [allenai/Molmo3-4B](https://huggingface.co/allenai/Molmo3-4B).

Drop 1 to 4 overlapping room photos into the local browser workspace (or run `roomscale scan` from the terminal), click two endpoints of a known object such as an 80 cm interior doorframe to calibrate metric scale, drag custom-dimensioned furniture and door-swing arcs in Three.js, preview alpha-occluded 2D composites masked behind foreground furniture, and export watertight `.glb` blockouts and dimensioned `.svg` floorplans.

## What Problem It Solves

Buying furniture or laying out a workshop from phone photos usually turns into tape-measure guesswork, or requires proprietary mobile LiDAR apps locked behind subscriptions. RoomScale runs locally on an RTX 4090 using Apache-2.0 `allenai/Molmo3-4B` weights to lift 3D oriented furniture boxes, floor and wall normals, and COCO RLE segmentation masks straight from standard phone JPEGs, PNGs, or HEICs, then runs exact 2D/3D clearance and door-swing collision math before anything gets ordered or moved.

## Requirements

- Windows 11 or Linux with Python 3.11 or 3.12
- NVIDIA GPU with at least 16 GB VRAM (verified on RTX 4090 24 GB with `torch 2.6.0+cu124`, `transformers >= 5.5.3`)
- ~20 GB free disk space under `HF_HOME` for `allenai/Molmo3-4B` weights (downloaded once from Hugging Face on first run)

## Installation

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install roomscale
```

Or from source in this repository:

```powershell
pip install -e ".[test]"
```

## Usage

### Local Web Planner (`roomscale serve`)

```powershell
roomscale serve
```

1. Open `http://127.0.0.1:8765` (launches automatically unless `--no-browser` is passed).
2. Upload 1 to 4 overlapping room photos (JPEG, PNG, WebP, or HEIC). Horizontal and vertical FOV are extracted from EXIF (`FocalLength` + `FocalPlaneResolution` or `FocalLengthIn35mmFilm`), with orientation-aware fallback when EXIF is stripped.
3. Click two endpoints of a known span on the photo canvas (for example, an `0.80 m` doorframe or `0.297 m` A4 sheet), or click **Calibrate** next to any detected object box.
4. Add candidate furniture (such as a `220 x 95 x 78 cm` L-desk) and door-swing arcs (`85 cm` radius), drag candidates across the floor in the Three.js viewport, and inspect live red/amber alerts (`< 0.60 m` narrow walkway, `door_collision`, and `±5 cm` tolerance flags).
5. Click **Preview 2D Composite** to view the candidate composited behind closer foreground objects using Molmo3 segmentation masks, or download `room.glb` and `floorplan.svg`.

### Headless CLI (`roomscale scan`)

```powershell
roomscale scan examples/living_room.jpg --calibrate-box sofa --span-meters 2.00 --candidate "L-Desk:220x95x78@0,-3.9,0" --door-swing 85 -o out_living
```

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

Multi-angle room scan (2 to 4 overlapping photos):

```powershell
roomscale scan examples/room_angle1.png examples/room_angle2.png --calibrate-box sofa --span-meters 2.05 --candidate "L-Desk:220x95x78@0,-2.6,0" -o out_multiview
```

## Configuration

| Flag / Option | Default | Purpose |
|---|---|---|
| `--host` / `--port` | `127.0.0.1` / `8765` | Web server bind address (`roomscale serve`) |
| `--preload` | `false` | Load `allenai/Molmo3-4B` into VRAM on startup |
| `--max-crops` | `8` | Molmo3 high-res image tiling crops (raise to `24` for small objects) |
| `--hfov` / `--vfov` | Auto EXIF | Override horizontal/vertical camera field of view in degrees |
| `--calibrate-box` / `--calibrate-pixels` | Uncalibrated (`1.0x`) | Reference object label or `x1,y1,x2,y2` pixel endpoints |
| `--span-meters` | None | Known physical span in meters for metric scaling |
| `--candidate` | None | `Label:WxDxH[@x,z[,yaw]]` (auto-converts cm to m when > 15) |
| `--door-swing` | Auto on detected doors | Swing radius in cm/m or `hx,hz,radius_m,start_deg,sweep_deg` |

Environment variables respected: `HF_HOME` / `HF_HUB_CACHE` for local Hugging Face weight caching.

## Tests

```powershell
pytest -v
```

## Limitations

- Single-room scope for v1 (1 to 4 overlapping static angles). Whole-house multi-room SLAM meshing, continuous live camera AR streaming, and photoreal diffusion restyling are outside v1 scope.
- Monocular VLM 3D depth estimates carry natural spatial variance (`±5 cm` tolerance margin is flagged explicitly near walkway and collision thresholds), so always calibrate against a known physical span in the scene before ordering custom cabinetry.
- Requires `trust_remote_code=True` when loading `allenai/Molmo3-4B` on `transformers < 5.26`; `Molmo3Client` handles both `processor.decode()` (`allenai/Molmo3-4B`) and `processor.post_process_grounding()` (`transformers >= 5.26`).

## Distribution

Build and verify the clean package wheel before publishing to PyPI (`roomscale`) and attaching release artifacts to GitHub Releases:

```powershell
python -m build
twine check dist/*
```

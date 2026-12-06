# /print API

A LiDAR-scanned mesh, or a photo plus its measured height, in; a printable STL out.

Served by the same FastAPI app as the `/api/jobs` web uploader (`server/app.py`); the
route lives in `server/print_api.py`. The Modal deploy exposes only `/print`,
`/photo-check` and `/api/health`.

```bash
python -m uvicorn server.app:app --port 6006   # local (CPU works, photos are slow)
modal deploy deploy/modal_app.py               # serverless GPU, see that file
```

## `POST /print`

`multipart/form-data`, exactly one of `mesh` or `photo`.

| Field | Type | Default | Meaning |
|---|---|---|---|
| `mode` | `object` \| `face` | `object` | Face mode requires a photo and produces a flat-cut bust. |
| `face_transform` | JSON array of 16 floats | | Optional column-major `ARFaceAnchor.transform` in ARKit world coordinates (origin at head centre, +Y face up). Used only in face mode; requires `camera_transform` for depth fusion. |
| `mesh` | file | | LiDAR scan: `.usdz`, `.obj`, `.ply` (also `.glb`, `.stl`). Skips TripoSR. |
| `photo` | file | | `.jpg`, `.png` or `.webp` (not HEIC). EXIF rotation is honoured. |
| `height_mm` | number > 0 | | Measured height of the object in mm. Photo: replaces the 200 mm default. Mesh: overrides the scan's real size. |
| `units` | `m` \| `cm` \| `mm` | `m` | Units of an OBJ/PLY/GLB/STL mesh. USDZ uses its own `metersPerUnit`. |
| `up_axis` | `y` \| `z` | `y` | Up axis of an OBJ/PLY/GLB/STL mesh (ARKit exports Y-up). USDZ uses its own. |
| `fit_bed` | `WxDxH` mm | | Shrink, only if needed, to fit this printer bed, e.g. `220x220x250`. |
| `base_plate` | bool | `true` | Fuse a 3 mm plate underneath (adds 2.5 mm of height and a margin around). |
| `model_check` | bool | `false` | Advisory render-versus-photo review for object-mode photo prints; ignored for meshes and face mode. |
| `optimise` | bool | `false` | Remove low-stress interior material with coarse topology optimisation. |

Header `Authorization: Bearer <token>` is required when the server has `PRINT_API_TOKEN` set (the Modal deploy does).

Sizing: a mesh keeps its real size (metres → mm). `height_mm` is the object itself; the
base plate adds 2.5 mm below it, so a 120 mm object comes back 122.5 mm tall. A photo
without `height_mm` is scaled to 200 mm on its largest side.

`optimise=true` optionally removes enclosed, low-stress interior material after repair,
preserving the original exterior, at least a 2 mm shell and a 3 mm bottom layer.
The coarse SIMP model assumes the bottom is fixed and a uniform downward load acts on
top-exposed surfaces; it is not a strength guarantee for other loads. The `optimise`
report key contains `volume_saved_pct`, `volume_cm3_before`, and `volume_cm3_after`,
or `{"skipped": "reason"}` if optimisation fails or saves less than 5%. With the
option omitted or false, the existing STL and report are unchanged (no added key).

### Photo + LiDAR depth

Add these to a `photo` request, all from the same ARFrame, and the server fits TripoSR's
shape to the measured depth. True size and pose come from the depth (so `height_mm` is
only a fallback), the seen side is the LiDAR surface, and TripoSR fills in the hidden side.

| Field | Type | Meaning |
|---|---|---|
| `photo` | file | `capturedImage` in sensor orientation (not rotated), so `intrinsics` apply as-is |
| `depth` | file `.f32` | `sceneDepth.depthMap`: little-endian float32 metres, row-major, NaN = no data (or a 16-bit `.png` in mm, 0 = no data) |
| `depth_width`, `depth_height` | int | depth map size, e.g. 256 × 192 (raw depth only) |
| `depth_confidence` | file `.u8`, optional | `confidenceMap`, uint8 0/1/2, same size; 0 is dropped |
| `intrinsics` | JSON | `{"fx","fy","cx","cy","width","height"}` in photo pixels; scaled to the depth size |
| `depth_intrinsics` | JSON, optional | Same keys, calibrated depth camera values in depth pixels. Width/height describe that calibration; scaled to the uploaded depth map if different. Overrides the depth K derived from `intrinsics`. |
| `depth_extrinsics` | JSON, optional | 16 finite floats, column-major depth-camera → photo-camera transform in metres, OpenCV axes (x right, y down, z forward). Default identity. |
| `camera_transform` | JSON, optional | 16 floats, column-major camera-to-world (ARKit, world +Y up): gravity for the floor and upright, also supported for photo-only object requests without depth |
| `image_orientation` | 1 \| 3 \| 6 \| 8 | EXIF value; upright fallback without `camera_transform` |
| `object_points` | JSON, optional | `[[u, v], ...]` taps on the object in photo pixels; picks the object region |

Steps: mask the object (rembg, taps), back-project its depth pixels, find the floor (gravity
plus a RANSAC plane), align the mesh by trimmed similarity ICP from 8 yaw starts, pull the
seen vertices onto the depth surface and fade that into the hidden side, then the usual
flatten / repair / base plate. Too few depth points on the object (< 200) falls back to the
photo + `height_mm` path, reported as `"fusion": {"skipped": "..."}`.

Object mode also accepts `view_count` (1–5, including the primary) and extra frames
`view_i_photo`, `view_i_depth`, `view_i_depth_width`, `view_i_depth_height`,
`view_i_intrinsics`, `view_i_camera_transform`, `view_i_image_orientation`, optional
`view_i_depth_intrinsics`, `view_i_depth_extrinsics`, and `view_i_side` (a descriptive
side string), with indexes starting at 1. The primary must have depth; otherwise
the request returns 400. Keep the object stationary and retain the same ARKit session:
registration uses camera-to-world poses, not face anchors. Missing poses or sparse
extra depth are skipped and listed in `fusion.views_skipped`; `fusion.views_used`
includes the primary. Extra `photo`/`depth` files work with both multipart and the
S3 `uploaded=` mechanism, with calibration/side fields still sent in the form.

### Model check

Opt in with `model_check=true`. After depth fusion (if present), before print repair,
the box renders front/left/back/right with a CPU perspective z-buffer renderer and
sends one labelled photo/render grid to SiliconFlow. Photo-only review uses the saved
upright, foreground-cropped/padded TripoSR input and a **nominal**, not calibrated,
1.9-distance, 40° vertical-FOV camera. Fused review uses the photo calibration and
the fusion gravity frame; accepted extra views also get their own photo/camera comparisons.
Hidden-side verdicts are plausibility checks, not observations of unseen geometry.

The `X-Print-Report` JSON and NDJSON `done.report` include:

```json
{"model_check":{"ok":false,"sides":[{"side":"back","ok":false,"message":"The back may have missing or distorted parts. Take another photo of the back."}],"retake_side":"back","suggest_scan":false,"model":"deepseek-ai/DeepSeek-V4.1-Flash","answers":{"front":"yes","left":"yes","back":"no","right":"yes"}}}
```

`sides` contains all four sides, plus `view_1` etc. for accepted extra views.
The first bad hidden side can be retaken when primary depth exists. Without depth,
or when a model still fails after extra views were fused, `suggest_scan=true` and
the message recommends a walk-around Object Scan; `retake_side` is null. If review
fails (including unavailable VLM/key), `model_check` contains only `skipped` with a
user-safe reason. Review never blocks printing. With review disabled the key is absent.
Rendering and VLM requests stay on the box with `TRIPOSR_BACKEND=modal`; deploy the
updated `deploy/modal_triposr.py` too so it can return the preprocessed input PNG.
No OpenGL or new rendering dependencies are needed.

Object-mode photo meshes that were not depth-fused are leveled before scaling and adding the
plate. Without a camera transform, area-weighted face normals are clustered
within 10°, retaining groups covering at least 2.5% of the surface. Candidate
up directions within 35° of +Z are scored by parallel and perpendicular plane
area, then refined by weighted least squares. A correction must clearly beat
the current +Z score (by both 10% of that score and 5% of total area); otherwise
the mesh is unchanged. This supports box-like objects with missing or flattened
bottoms. If that estimate is inconclusive, a pitch-only search rotates about
TripoSR's camera-horizontal +Y axis in the downward-camera correction direction
(negative Y rotation), from 0–75° in 1° steps. It minimises AABB volume after
optimising yaw in 1° steps over 0–89°; yaw is used only for scoring, not applied.
The pitch correction must reduce that volume by more than 5% versus pitch zero.
Both geometric estimators report source `shape`; neither can repair warped
geometry or guarantee that a semantic top is facing up.
With a transform (no depth required), camera gravity takes
precedence, including the same sensor-image upright quarter turns as depth fusion;
`image_orientation` is validated but does not override supplied gravity.
`X-Print-Report` includes `"level": {"source": "gravity" | "shape" | "none",
"tilt_deg": 19.8}` for these photo meshes. The angle is the applied correction.
Depth-fused meshes, uploaded meshes, and face busts retain their existing behavior.
Face busts use their dedicated cut/cap path, without object-shape leveling.

For photo-only requests with `camera_transform`, the iOS app uploads an already
upright photo with `image_orientation=1`. The column-major matrix must be the
camera-to-world of that **upright photo camera** (inverse of ARKit's
`viewMatrix(for: interfaceOrientation)`): camera +X is pixel-right, +Y is
pixel-up, viewing direction is -Z, and world +Y is up. The server derives upright
turns from that matrix; an upright camera pitched down (including 50°) gets zero
quarter turns, so an EXIF-free upright photo is not rotated again. Depth requests
retain the sensor-oriented photo plus `ARCamera.transform` contract above.

For differently calibrated cameras or aspect ratios (e.g. 640 × 480 depth and
1280 × 720 photo), supply `depth_intrinsics` as well as the photo `intrinsics`.
The server back-projects each depth pixel, applies `depth_extrinsics`, and projects
into the photo to sample its foreground mask and register object taps. Gravity
is rotated into the depth camera frame. Without `depth_intrinsics`, the original
mask resize / scaled photo intrinsics path is retained. These fields apply to
both object and face modes.

### Face busts (`mode=face`)

Send a `photo`, optionally with front-camera TrueDepth from the same ARFrame.
On iOS, encode `ARFrame.capturedImage` in sensor orientation, **not mirrored**;
convert `ARFrame.capturedDepthData` to `DepthFloat32` and upload its depth map as
row-major little-endian float32 metres (e.g. 640 × 480), without a confidence map.
Send `ARCamera.intrinsics` with the **capturedImage** width and height, and
`ARCamera.transform` as `camera_transform`. The optional `face_transform` is
`ARFaceAnchor.transform`, also column-major (16 finite floats).

Without depth, send `image_orientation` (1, 3, 6 or 8) to turn a sensor-orientation
JPEG upright before reconstruction, even when it has no EXIF tag. This also works
in object mode. If omitted, photo-only requests retain EXIF-based orientation;
an explicit 1 leaves the image as stored. Optional `face_vertices` (float32 LE XYZ)
and `face_vertex_count` capture metadata are accepted and ignored, whether sent as
file parts or form fields.

Face fusion uses gravity, not a floor plane, rejects points more than 25 cm behind
the nearest foreground point, and cuts 12 cm below the face anchor's head centre.
Without an anchor it cuts 24 cm below the foreground top, clamped to its lowest
point. The cap makes the bust stand flat. The fusion report adds `cut`:
`"face anchor"` or `"top - 24 cm"`.

Face mode always scales the object to **100 mm tall** by default, including after
depth fusion; `height_mm` overrides this, and the base plate adds 2.5 mm. A photo
alone (or unusable depth) uses TripoSR and caps off the bottom 20% of its height;
unusable depth is reported under `fusion.skipped` as above. `face_transform` is
ignored in object mode; malformed face-mode transforms return 400. Mesh uploads
are not accepted in face mode. `X-Print-Report` includes `"mode": "face"`.

### Response

- `200`, `Content-Type: model/stl`, binary STL, `Content-Disposition: attachment; filename="<upload name>.stl"`.
- `X-Print-Job-ID` header: job UUID, including when the server generates it.
  Use it with `GET /print/{job_id}/glb` when the report includes `colour_preview: true`.
- `X-Print-Report` header, JSON:
  `{"extents_mm": [x, y, z], "watertight": true, "faces": 23898, "volume_cm3": 249.0, "scale": "height → 122.5 mm"}`.
  With depth it adds `"fusion": {"lidar_points": 2380, "icp_rmse_mm": 0.8, "scale": 0.37, "seen_vertices": 0.32, "floor": "camera gravity + plane"}`
- Every STL is checked for printing (`tools/printability.py`) and the report adds `"printability"`:
  `{"printable": true, "errors": [], "warnings": ["38% of the surface overhangs more than 45°: print with supports"], "open_edges": 0, "nonmanifold_edges": 0, "parts": 1, "base_contact_mm2": 1810.0, "overhang_pct": 38.2, "thin_wall_pct": 0.4, "min_wall_mm": 1.9, "solid_mass_g": 309.0}`.
  Warnings (overhangs, walls under 0.8 mm, floating parts, a base that may tip, bigger than a 220×220×250 bed) never block the STL; show them to the user.
  Holes, bad winding and floating parts get one repair pass first, listed in `"repaired"`.
  Only an STL that is still not watertight after that, or doesn't fit `fit_bed`, is refused with 422.
- Every STL is then sliced into PLA G-code for the CUHK Library MakerSpace's Creality K1C
  (`server/profiles/creality_k1c_pla.ini`: 0.4 mm nozzle, 0.2 mm layers, PLA 1.75 mm at 220/60 °C,
  3 walls, 15% grid infill, organic supports, Klipper `START_PRINT`/`END_PRINT`) with the PrusaSlicer CLI,
  and the report adds `"gcode"`:
  `{"printer": "Creality K1C (CUHK MakerSpace)", "filament": "PLA 1.75 mm", "layer_mm": 0.2, "filename": "mug.gcode", "print_time": "2h 5m 10s", "print_time_s": 7510, "filament_g": 31.4, "filament_m": 10.53, "bounds_mm": [[80.1, 80.4, 0.2], [139.9, 139.6, 122.6]], "size_bytes": 5123456}`.
  The toolpath is checked to stay inside the 220 × 220 × 250 mm build volume. A model that is too
  big, a slice that fails or takes over `PRINT_SLICE_TIMEOUT_S` (300 s), or a server without
  `prusa-slicer` (or `PRUSA_SLICER`) gives `{"skipped": "<why>", ...}` instead; the STL is still returned.
- `GET /print/{job_id}/gcode` (same auth, held open until the job ends) returns the G-code as
  `text/x-gcode`, `Content-Disposition: attachment; filename="<upload name>.gcode"`, or 404 with the
  skip reason. Copy it to a USB stick for the MakerSpace printer (no Wi-Fi printing there).

Errors are JSON `{"detail": "..."}`:

| Code | When |
|---|---|
| 400 | neither or both files, empty file, bad `fit_bed`, `depth` without `photo`, malformed depth/intrinsics/transform |
| 401 | missing or wrong bearer token |
| 415 | unsupported file extension (e.g. `.heic`, `.fbx`) |
| 413 | upload over 200 MB (`PRINT_MAX_UPLOAD_MB`) |
| 422 | invalid field value, a file that does not parse or reconstruct into a mesh, or an STL that can't be printed (still not watertight after repair, or doesn't fit `fit_bed`) |

### Streamed progress and print jobs

Send `Accept: application/x-ndjson` and the print becomes a job that runs on the server whether
or not the app stays connected. Auth and validation errors (400/401/413/415) are still plain
JSON errors. Otherwise the response is `200 application/x-ndjson`, one JSON object per line,
flushed as it goes:

```
{"type":"accepted","job_id":"5f0c…"}
{"type":"progress","stage":"received","progress":0.02,"message":"Upload received","elapsed_s":0.0}
{"type":"progress","stage":"reconstruct","progress":0.21,"message":"Reconstructing the shape","elapsed_s":6.1}
...
{"type":"done","progress":1.0,"filename":"mug.stl","report":{...X-Print-Report...},"stl_base64":"...","elapsed_s":41.8}
```

- Stages, in order: `received`, `background`, `reconstruct`, `mesh`, `fuse` (depth only), `review` (opt-in object photos only), `repair`, `export`, `check`, `slice`. A mesh goes straight from `received` to `repair`. Heartbeats can repeat a stage.
- The current stage repeats about every 2 s as a heartbeat, including during slow job-store reads. Its `progress` creeps toward the next stage's start and never reaches it. On Modal an always-warm CPU frontend accepts and validates uploads without waiting for a GPU, then dispatches each print to an L4 function. The GPU container retains TripoSR between jobs; its GIL cannot block the frontend. Local/dev uses an in-process runner.
- Modal jobs start at `queued` ("Waiting for a print server GPU"). They can wait up to 10 minutes for scheduling before becoming an error; the normal 90-second worker-staleness rule applies only after execution starts. Both streamed and synchronous requests use the same shared job state and retry/join semantics.
- The last line is exactly one `done`, or `{"type":"error","status":422,"detail":"...","elapsed_s":...}`. A stream that ends without either means the connection dropped, not that the print failed: resume it.
- Optional form field `job_id` (a UUID the app picks). A retry with the same id joins that job instead of starting a second print.

For large captures, upload directly to S3 before starting the print (all API calls
use the same Bearer token):

1. `POST /print/uploads` with JSON, for example
   `{"job_id":"<optional UUID>","files":{"photo":{"content_type":"image/jpeg","size":12345,"filename":"face.jpg"}}}`.
   Allowed names are `photo`, `mesh`, `depth`, `depth_confidence`, `face_vertices`.
   Sizes must be positive integers within `PRINT_MAX_UPLOAD_MB` (200 MB by default,
   per file). Invalid names, sizes or UUIDs return 400. The response is
   `{"job_id":"<UUID>","expires_in":900,"uploads":{"photo":{"url":"<presigned PUT>","method":"PUT","headers":{"Content-Type":"image/jpeg"},"file_id":"uploads/...","get_url":"<presigned GET>"}}}`.
   Each `get_url` expires in 3600 seconds and becomes usable after its PUT.
2. PUT each file to its URL with exactly the returned headers. Content-Type and
   the declared Content-Length are signed (SigV4); URLSession sets Content-Length
   from the body. URLs expire after 15 minutes; expired PUTs return S3 HTTP 403.
   Repeating step 1 with the same job ID refreshes URLs for that job and replaces
   that file's object, rather than allocating another print job.
3. `POST /print` with form fields `job_id=<returned UUID>`,
   `uploaded=photo,depth,face_vertices` (only the names actually uploaded), and the
   usual capture/calibration/sizing fields. No file parts are needed. The server
   checks every listed object before accepting and runs the same validation and
   GPU pipeline as multipart. Missing depth returns HTTP 409 with
   `{"detail":"upload missing: depth","missing":["depth"]}`; already uploaded
   parts are retained so the client can finish uploading and retry. A file part
   and the same name in `uploaded` return 400. Actual file sizes must match their
   declared sizes. Normal NDJSON acceptance/progress/results are unchanged.

`GET /print/uploads/{job_id}` (same Bearer auth) previews the existing registered
files without requiring ListBucket. It returns
`{"job_id":"<UUID>","files":{"photo":{"file_id":"uploads/...","size":12345,"get_url":"<presigned GET>"}}}`.
Preview links expire in 3600 seconds. Missing objects are omitted; no existing
files returns 404, and a bad UUID returns 400.

Whenever `PRINT_S3_BUCKET` is configured, the worker also saves the STL to
`results/<job_id>/model.stl` with Content-Type `model/stl`. No result-selection
form field is needed. The NDJSON final line keeps its existing report and
`stl_base64` payload and adds `stl_url` (presigned GET),
`stl_file_id` (`results/<job_id>/model.stl`) and `stl_expires_in` (3600).
A sliced job also saves `results/<job_id>/model.gcode` (`text/x-gcode`) and adds
`gcode_url`, `gcode_file_id` and `gcode_expires_in` the same way; G-code is never inlined.
`GET /print/{job_id}` re-signs the URL, including NDJSON replay (which continues
to omit base64 as before). Synchronous POST and `GET /print/{job_id}/result`
keep returning the identical STL bytes and `X-Print-Report`; link metadata is
returned in `X-STL-URL`, `X-STL-File-ID` and `X-STL-Expires-In` response headers.
The result endpoint also re-signs its URL. S3 upload/signing failures are logged
and omit the link fields without failing the print. With S3 unconfigured the
original response is unchanged.

Uploads are retained after dispatch, retry/join and validation failure so they
remain available for previews. Configure seven-day expiration for both
`uploads/` and `results/` with
`python -c 'from server.print_uploads import configure_lifecycle; print(configure_lifecycle())'`.
The helper merges existing rules and reports AccessDenied without failing.
Modal's CPU `web` and GPU print worker need secret `3d-print-s3` containing
`AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_REGION` and `PRINT_S3_BUCKET`;
the worker uses them only to publish result copies. Legacy multipart requests
continue to work unchanged. For local tests install
`server/requirements-test.txt` (moto is test-only).

Resuming, from any container, for 24 h after the job starts (unknown or expired ids are 404):

| Route | Answer |
|---|---|
| `GET /print/{job_id}` + `Accept: application/x-ndjson` | the latest line, then the stream as above to `done` (without `stl_base64`) or `error` |
| `GET /print/{job_id}` | the latest line as one JSON object |
| `GET /print/{job_id}/result` | held open until the job ends: `model/stl` + `X-Print-Report`, or the job's error as `{"detail"}` with its status |
| `GET /print/{job_id}/glb` | `model/gltf-binary` colour preview when the finished report has `colour_preview: true`; otherwise 404 |

The photo GLB preserves TripoSR's vertex colours before simplification, depth fusion,
and print repair. It is a preview, not the sized or repaired STL used for printing.

On Modal, job state lives in the `3d-print-jobs` modal.Dict, so any container can answer. A job whose
container dies (a redeploy) turns into an error within 90 s. Nothing arrives while Modal cold-starts
the GPU container (up to about 4 minutes).

## `POST /photo-check`

Run it on a Photo Print shot right after capture, before `/print`. A vision-language
model (SiliconFlow `deepseek-ai/DeepSeek-V4.1-Flash`, `server/vlm.py`) looks for clutter and a cut-off object, and
the phone's measured tilt catches a steep angle, so the app can ask for a retake and still
offer to print anyway. Same bearer token as `/print`.

`multipart/form-data`:

| Field | Type | Meaning |
|---|---|---|
| `photo` | file | The shot: `.jpg`, `.png` or `.webp`. EXIF rotation is honoured. |
| `camera_transform` | JSON, 16 floats | ARKit `camera.transform` at capture (column-major camera-to-world, +Y up), as sent to `/print`. Its pitch decides `steep_angle`; without it the angle is not checked (the model can't judge it: Qwen2.5-VL 3B and 7B both called a 54° top-down shot "eye level"). |

`200`, JSON:

```json
{
  "ok": false,
  "issues": [
    {"code": "steep_angle", "message": "The camera is pointing down at the object. Hold the phone level with its middle and shoot it from the side."},
    {"code": "cluttered_background", "message": "There are other things around the object. Move it to a clear spot or clear the background."}
  ],
  "angle_checked": true,
  "camera_pitch_deg": 54.0,
  "max_pitch_deg": 30.0,
  "model": "deepseek-ai/DeepSeek-V4.1-Flash",
  "answers": {"cluttered_background": "yes", "cut_off": "yes"}
}
```

- `ok`: `true` when `issues` is empty; print straight away.
- `issues[].code`, in this order: `steep_angle` (camera tilted more than `max_pitch_deg`, default 30, below level), `cluttered_background` (other things around or behind the object), `cut_off` (part of the object outside the frame). Codes are stable; show `message` to the user.
- `angle_checked` / `camera_pitch_deg`: whether `camera_transform` was sent, and its pitch (0 level, 90 straight down).
- `answers`: the model's normalized yes/no replies (`cut_off` asks "is the whole object inside?"), for debugging. Only response `content` is used, never `reasoning_content`.

Errors are JSON `{"detail": "..."}`: 400 empty photo or malformed `camera_transform`, 401 token,
413 over 25 MB, 415 extension, 422 unreadable image, 502 the model failed. A failed
check should not block printing: the app can fall through to `/print`.

The CPU web function calls `https://api.siliconflow.cn/v1/chat/completions`
directly; there is no local VLM, GPU allocation, or model-weight download. Set
`SILICONFLOW_API_KEY` in the environment for local use. Modal's web function
uses the existing `3d-print-siliconflow` secret containing that variable.
Photos are rotated upright, resized to a maximum 1024-pixel long side, and sent
as JPEG data URLs with the questions. The HTTP timeout is 60 s (10 s connect);
missing credentials, timeouts, upstream errors, and invalid answers return 502.
Latency depends on the provider; there is no VLM container cold start.

## `GET /api/health`

`{"status": "ok"}` (more fields locally), no auth.

## Examples

```bash
curl -F mesh=@scan.usdz -H "Authorization: Bearer $TOKEN" $URL/print -o scan.stl
curl -F photo=@mug.jpg -F height_mm=95 -H "Authorization: Bearer $TOKEN" $URL/print -o mug.stl
curl -F photo=@mug.jpg -H "Authorization: Bearer $TOKEN" $URL/photo-check
```

Timing: a mesh takes a few seconds; a photo about 10–20 s on a warm GPU, plus
~30–60 s when the container is cold (it scales to zero after 5 idle minutes).

<p align="center">
  <img src="https://tagit-1.onrender.com/og.png" alt="Tagit — point your camera, Tagit names the thing" width="720">
</p>

<h1 align="center">Tagit</h1>

<p align="center"><strong>Point your camera. Tagit names the thing.</strong></p>

<p align="center">
  <a href="https://tagit-1.onrender.com"><img alt="Live demo" src="https://img.shields.io/badge/live%20demo-tagit--1.onrender.com-e8442e"></a>
  <img alt="Python" src="https://img.shields.io/badge/python-3.12-3776ab">
  <img alt="Flask" src="https://img.shields.io/badge/backend-Flask-000000">
  <img alt="YOLO11" src="https://img.shields.io/badge/model-YOLO11n%20%2F%20YOLO11s-00b8a9">
  <img alt="Objects" src="https://img.shields.io/badge/objects-80%20COCO%20classes-555555">
  <img alt="No accounts" src="https://img.shields.io/badge/accounts-none%2C%20no%20tracking-2ea44f">
</p>

Real-time object detection in the browser. Your webcam frames go to a
small Flask backend, OpenCV decodes them, a YOLO11 model spots 80
everyday objects — people, phones, laptops, bottles, chairs, dogs,
cars — and the page draws labeled bounding boxes with confidence
scores, live. Capture screenshots with the boxes baked in, or upload a
photo instead.

**▶ Live demo: https://tagit-1.onrender.com**
(free hosting — first open may take ~1 minute while the server wakes up)

## Features

| Feature | Details |
| --- | --- |
| **Live webcam detection** | Front/back camera flip (mirrored selfie preview), boxes smoothed + velocity-tracked between frames so tags don't flicker or trail behind |
| **Fast / Accurate models** | YOLO11n for speed, YOLO11s for sharper tags; switch in the UI, choice remembered |
| **Camera controls** | Tap-to-focus, continuous focus/exposure/white-balance, torch (flashlight) and zoom buttons where your device supports them |
| **Confidence slider** | Tune how sure the model must be before a tag is shown (default 25%) |
| **Capture gallery** | Screenshots with boxes baked in, download or delete — created and kept in your browser |
| **Upload mode** | Detect objects in any photo at higher resolution (imgsz 768) |
| **Object guide** | All 80 COCO classes Tagit can spot, grouped by category |
| **Dark / light mode** | Designed themes, follows your system on first visit, toggle saved |
| **Pages** | Detect, Guide, About, Privacy, Terms — real URLs, back button works, camera auto-stops when you leave Detect |
| **Keyboard shortcuts** | `Space` camera · `C` capture · `F` flip · `T` theme · `1`–`5` pages |
| **Private by design** | No accounts, no tracking; frames processed in memory on the server and never stored |

## How it works

```text
┌──────────────┐   JPEG frame    ┌───────────────────────────────┐
│  Your phone  │ ──────────────▶ │  Flask backend (Render/Docker)│
│  or laptop   │   POST /detect  │                               │
│              │                 │  OpenCV decode + downscale    │
│  webcam /    │                 │        ↓                      │
│  photo upload│                 │  YOLO11n or YOLO11s (CPU)     │
│              │ ◀────────────── │        ↓                      │
│  canvas      │  boxes + labels │  detections as JSON,          │
│  overlay     │  + confidence   │  frame discarded              │
└──────────────┘                 └───────────────────────────────┘
```

1. The browser grabs a frame from your camera (or your uploaded photo)
   and sends it to `POST /api/detect`.
2. OpenCV decodes it and downscales it server-side so memory stays
   bounded no matter what the client uploads.
3. YOLO11 runs on CPU and returns labels, confidence scores, and
   normalized (0–1) box coordinates.
4. The page draws the boxes on a canvas overlay, smoothed between
   frames. The frame itself is discarded — nothing is written to disk.

## Tech stack

| Layer | Tech |
| --- | --- |
| Backend | Python 3.12 · Flask · gunicorn (1 worker) |
| Vision | OpenCV (headless) · Ultralytics YOLO11n / YOLO11s · PyTorch CPU |
| Frontend | Vanilla HTML/CSS/JS, canvas overlay, no build step |
| Hosting | Docker on Render free tier; `render.yaml` + `Dockerfile` included |
| Brand assets | OG frame, favicons, and manifest icons generated at runtime with Pillow and cached |

## Run it locally

```bash
git clone https://github.com/MikeyMadeIt/tagit
cd tagit
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# CPU-only PyTorch (much smaller than the default CUDA build)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

python app.py
```

Open http://127.0.0.1:5000 and allow camera access. First run
downloads the YOLO weights automatically (~6 MB Fast, ~19 MB Accurate).
Locally, inference runs on your own CPU, so it's typically much
snappier than the free hosted demo.

> Webcam access needs a secure context: `localhost` works; a deployed
> copy must be served over HTTPS.

## Deploy (Render free tier)

The included `Dockerfile` + `render.yaml` deploy to Render as-is
(step-by-step in [DEPLOY.md](DEPLOY.md)). Hard-won notes from getting
it live on 512 MB of RAM:

- **Weights download at runtime, not build time** — Render's build
  network killed the build-time download; the app fetches them on
  first boot instead (`TAGIT_WARMUP=1`).
- **OpenCV must be headless-only** — Ultralytics pulls GUI
  `opencv-python`, which crashes slim containers with
  `libxcb.so.1: cannot open shared object file`. The Dockerfile
  uninstalls it, force-reinstalls `opencv-python-headless`, and
  verifies `import cv2` at build time so this fails the build, not
  your users.
- **One model in RAM, ever** — measured peaks: ~273 MB Fast live,
  ~353 MB Accurate live, ~405 MB Accurate photo. Model swaps unload
  the old model and trim allocator arenas (`malloc_trim`), inference
  is serialized with a bounded wait, and errors return retryable
  `503` JSON instead of crashing the worker into a 502.
- **No test-time augmentation** — it OOM-killed the free worker;
  reliability beat the extra few confidence points.

## API

| Endpoint | What it does |
| --- | --- |
| `GET /` `/guide` `/about` `/privacy` `/terms` | Web UI pages |
| `GET /api/health` | Model name, mode, class count, device, status (`ok` / `loading` / `model_error`) |
| `GET /api/classes` | The 80 COCO classes Tagit can spot |
| `POST /api/detect` | Image in, detections out (see below) |

`POST /api/detect` accepts a multipart field `image`, or JSON
`{"image": "<base64>"}` (data-URL prefix optional). Max 8 MB.
Optional parameters (form fields or JSON keys):

| Param | Values | Default | Meaning |
| --- | --- | --- | --- |
| `conf` | `0.05`–`0.95` | `0.25` | Minimum confidence to report a detection |
| `model` | `fast` \| `accurate` | `accurate` | YOLO11n (fast) or YOLO11s (accurate) |
| `quality` | `live` \| `photo` | `live` | `photo` = larger inference size (imgsz 768) for stills |

```bash
curl -F image=@photo.jpg -F conf=0.25 -F model=accurate -F quality=photo \
  https://tagit-1.onrender.com/api/detect
```

```json
{
  "detections": [
    {"label": "person", "confidence": 0.93, "x1": 0.21, "y1": 0.08, "x2": 0.55, "y2": 0.97}
  ],
  "inference_ms": 84.2,
  "image": {"width": 1280, "height": 960},
  "model": "yolo11s.pt",
  "mode": "accurate",
  "imgsz": 768
}
```

Box coordinates are normalized (0–1) so the frontend can scale them to
any display size. While the model is still loading or switching, the
API answers `503` with `{"error": "...", "retry": true}` — retry after
a few seconds.

## Privacy, in one paragraph

Frames and uploaded photos are sent to the server over HTTPS,
processed in memory, and discarded — never written to disk, never
shared. Captures are created in your browser and stay there unless you
download them. Preferences (theme, model, confidence, camera) live in
browser local storage. No accounts, analytics, or tracking. Full text
on the site's [Privacy page](https://tagit-1.onrender.com/privacy).

## Limitations (honest list)

- **80 object types only** — the COCO classes YOLO was trained on.
  It will not name your specific mug, your cat's breed, or text.
- **It can be wrong** — low light, blur, and unusual angles cause
  missed or mislabeled objects. Lower the confidence slider to see
  more (and more false) tags.
- **Free-tier demo is slow** — Render's free CPU runs Accurate at
  roughly 0.5–1 FPS and sleeps after ~15 minutes idle (~1 minute
  wake). Fast mode is about twice as quick. Run it locally for speed.
- **Camera quirks vary** — torch/zoom/tap-to-focus only appear where
  the browser and device expose them (best on Android Chrome).

## Contributing & security

See [CONTRIBUTING.md](CONTRIBUTING.md) and [SECURITY.md](SECURITY.md).
Bug reports and feature ideas welcome via the issue templates.

## License & credits

Built by **Michael** ([@MikeyMadeIt](https://github.com/MikeyMadeIt)),
with AI assistance (Muse) for code, design, and debugging — reviewed
and tested on a real phone before each release.

- Ultralytics YOLO is **AGPL-3.0** — fine for personal and open-source
  use; a closed-source commercial deployment needs an Ultralytics
  enterprise license or a different model/runtime.
- Models are pretrained on the **COCO** dataset (80 classes).
- Fonts: Archivo + IBM Plex Mono (SIL OFL 1.1, via Google Fonts).
- Logo, OG frame, and icons are original, code-drawn artwork.

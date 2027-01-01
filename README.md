<p align="center">
  <img src="https://tagit-1.onrender.com/og.png" alt="Tagit — point your camera, Tagit names the thing" width="720">
</p>

# Tagit

**Point your camera. Tagit names the thing.**

Real-time object detection in the browser: webcam frames go to a small
Flask backend, OpenCV decodes them, a YOLO11 model spots 80 everyday
objects, and the page draws labeled bounding boxes with confidence
scores — live. Capture screenshots with the boxes baked in, or upload a
photo instead.

**Live demo:** https://tagit-1.onrender.com
(free hosting — first open may take ~1 minute to wake the server)


## Features

- **Live webcam detection** — front/back camera flip, mirrored selfie
  preview, boxes smoothed + velocity-tracked between frames so tags
  don't flicker or trail behind
- **Fast / Accurate models** — YOLO11n for speed, YOLO11s for sharper
  tags; switch in the UI, choice remembered
- **Confidence slider** — tune how sure the model must be to show a tag
- **Capture** — screenshots with boxes baked in, gallery + download,
  all in your browser
- **Upload mode** — detect objects in any photo at higher resolution
- **Object guide** — all 80 COCO classes Tagit can spot, grouped
- **Dark mode** — designed dark theme, follows your system first visit
- **Pages** — Detect, Guide, About, Privacy, Terms (real URLs)
- **Keyboard shortcuts** — `Space` camera, `C` capture, `F` flip,
  `T` theme, `1`–`5` pages
- **No accounts, no tracking** — frames are processed in memory on the
  server and never stored; captures stay in your browser

## Tech stack

| Layer | Tech |
| --- | --- |
| Backend | Python · Flask · gunicorn |
| Vision | OpenCV (headless) · Ultralytics YOLO11n / YOLO11s · PyTorch CPU |
| Frontend | Vanilla HTML/CSS/JS, canvas overlay, no build step |
| Hosting | Docker on Render (free tier); `render.yaml` included |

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

> Webcam access needs a secure context: `localhost` works; a deployed
> copy must be served over HTTPS.

## Deploy

The included `Dockerfile` + `render.yaml` deploy to Render's free tier
as-is (see [DEPLOY.md](DEPLOY.md)). Notes from getting it live:

- Weights download at **runtime**, not build time (build sandboxes may
  block the download).
- OpenCV must be **headless-only** — Ultralytics pulls GUI
  `opencv-python`, which crashes slim containers (`libxcb.so.1`); the
  Dockerfile uninstalls it and verifies `import cv2` at build time.
- Only one model is kept in RAM (512 MB free tier): ~345 MB with
  YOLO11n, ~415 MB with YOLO11s.

## API

| Endpoint | What it does |
| --- | --- |
| `GET /` `/guide` `/about` `/privacy` `/terms` | Web UI pages |
| `GET /api/health` | Model name, mode, class count, device, status |
| `GET /api/classes` | The 80 COCO classes Tagit can spot |
| `POST /api/detect` | Image in (multipart field `image`, or JSON `{"image": "<base64>"}`), detections out. Optional `conf` (0.05–0.95, default 0.25), `model` (`fast`\|`accurate`), `quality` (`live`\|`photo`). |

```json
{
  "detections": [
    {"label": "person", "confidence": 0.93, "x1": 0.21, "y1": 0.08, "x2": 0.55, "y2": 0.97}
  ],
  "inference_ms": 84.2,
  "image": {"width": 1280, "height": 960},
  "model": "yolo11s.pt",
  "mode": "accurate",
  "imgsz": 640
}
```

Box coordinates are normalized (0–1) so the frontend can scale them to
any display size.

## Privacy, in one paragraph

Frames and uploaded photos are sent to the server, processed in
memory, and discarded — never written to disk, never shared. Captures
stay in your browser. Preferences (theme, model, confidence, camera)
live in local storage. No accounts, analytics, or tracking. Full text
on the site's Privacy page.

## License & credits

Built by **Michael** ([@MikeyMadeIt](https://github.com/MikeyMadeIt)).

- Ultralytics YOLO is **AGPL-3.0** — fine for personal and open-source
  use; a closed-source commercial deployment needs an Ultralytics
  enterprise license or a different model/runtime.
- Models are pretrained on the **COCO** dataset (80 classes).
- Fonts: Archivo + IBM Plex Mono (SIL OFL 1.1, via Google Fonts).

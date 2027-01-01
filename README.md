# Tagit

Point your camera. Tagit names the thing.

Real-time object detection in the browser: webcam frames go to a Flask
backend, OpenCV decodes them, a YOLO model spots 80 everyday objects, and
the page draws labeled bounding boxes with confidence scores — live.
Capture screenshots with the boxes baked in, or upload a photo instead.

## Run it locally

```bash
cd tagit
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# CPU-only PyTorch (much smaller than the default CUDA build)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

python app.py
```

Open http://127.0.0.1:5000 and allow camera access.
First run downloads the YOLO11n weights (~6 MB) automatically.

> Webcam access needs a secure context: `localhost` works; a deployed
> copy must be served over HTTPS.

## API

| Endpoint | What it does |
| --- | --- |
| `GET /` | Web UI |
| `GET /api/health` | Model name, class count, device |
| `GET /api/classes` | The 80 COCO classes Tagit can spot |
| `POST /api/detect` | Image in (multipart field `image`, or JSON `{"image": "<base64>"}`), detections out. Optional `conf` (0.05–0.95, default 0.25), `model` (`fast`|`accurate`), `quality` (`live`|`photo`). |

Response:

```json
{
  "detections": [
    {"label": "person", "confidence": 0.93, "x1": 0.21, "y1": 0.08, "x2": 0.55, "y2": 0.97}
  ],
  "inference_ms": 84.2,
  "image": {"width": 640, "height": 360},
  "model": "yolo11s.pt",
  "mode": "accurate",
  "imgsz": 768
}
```

Box coordinates are normalized (0–1) so the frontend can scale them to
any display size.

## Notes

- **Models:** YOLO11s (**Accurate**, default) and YOLO11n (**Fast**) via
  Ultralytics, pretrained on COCO — 80 everyday object classes. Switch in
  the UI; only one model is kept in memory at a time. Default mode via
  `TAGIT_MODEL_MODE=fast|accurate`.
- **Privacy:** frames are processed in memory on the server and never
  written to disk. Captures stay in your browser until you download them.
- **License heads-up:** Ultralytics YOLO is **AGPL-3.0**. Fine for
  personal and open-source use; a closed-source commercial deployment
  would need an Ultralytics enterprise license or a different model/runtime.
- **Performance:** frames are sent at up to 960px on the longest side.
  On a small free-tier CPU, Accurate runs around 1 detection/sec (boxes
  are smoothed between frames); Fast is roughly 2–3x quicker. A laptop
  CPU is much faster, a GPU makes it fly.

Built by Michael.

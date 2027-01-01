"""Tagit — real-time object detection (Flask + OpenCV + YOLO).

Serves the frontend and a small JSON API:
  GET  /              -> web UI
  GET  /api/health    -> model info + status
  GET  /api/classes   -> the 80 COCO classes the model can spot
  POST /api/detect    -> image frame in, detections out
                         multipart file field "image", or JSON {"image": "<base64>"}
                         optional "conf"    threshold (0.05-0.95, default 0.25)
                         optional "model"   fast (YOLO11n) | accurate (YOLO11s)
                         optional "quality" live | photo (photo = bigger imgsz)

Only one model is kept in memory at a time (Render free tier is 512 MB;
measured RSS ~345 MB with YOLO11n, ~415 MB with YOLO11s). Switching
models unloads the previous one; first use of a model downloads its
weights (~6 MB fast, ~19 MB accurate) in a background thread.

Frames are processed in memory and never written to disk.
"""
import base64
import gc
import os
import threading
import time

import cv2
import numpy as np
from flask import Flask, jsonify, render_template, request

MODELS = {"fast": "yolo11n.pt", "accurate": "yolo11s.pt"}
DEFAULT_MODE = os.environ.get("TAGIT_MODEL_MODE", "accurate")
if DEFAULT_MODE not in MODELS:
    DEFAULT_MODE = "accurate"
# Inference resolution (longest side, letterboxed). Portrait phone frames
# used to be squeezed to an effective ~360px wide; 768 keeps small objects.
IMGSZ = {("fast", "live"): 640, ("accurate", "live"): 640,
         ("fast", "photo"): 768, ("accurate", "photo"): 960}
MAX_IMAGE_BYTES = 8 * 1024 * 1024  # 8 MB per frame, plenty for webcam JPEGs

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_IMAGE_BYTES

_model = None
_model_mode = None        # which mode _model currently is
_model_lock = threading.Lock()  # serializes inference + model swaps
_load_lock = threading.Lock()   # guards load-state transitions
_model_error = None
_model_state = "not_loaded"  # not_loaded | loading | ready | error
_loading_mode = None
_model_ready = threading.Event()


class ModelNotReady(Exception):
    """Model is still downloading/loading; caller should retry shortly."""


def _model_path(mode):
    """Where weights live. Must be writable by the (non-root) server user."""
    name = MODELS[mode]
    candidates = [os.environ.get("TAGIT_MODEL_DIR"), os.getcwd(), "/tmp/tagit-models"]
    for directory in candidates:
        if not directory:
            continue
        try:
            os.makedirs(directory, exist_ok=True)
            if os.access(directory, os.W_OK):
                return os.path.join(directory, name)
        except OSError:
            continue
    return name


def _load_model(mode):
    """Download (first use) + load YOLO for `mode`. Background thread.

    Caller must hold _model_lock via ensure_model_loading's swap protocol:
    we unload the previous model first so two models never sit in RAM.
    """
    global _model, _model_mode, _model_error, _model_state
    try:
        import torch
        from ultralytics import YOLO

        torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
        with _model_lock:  # wait for in-flight inference, block new ones
            _model = None
            _model_mode = None
            gc.collect()
            model = YOLO(_model_path(mode))  # downloads weights here if missing
            model.predict(np.zeros((64, 64, 3), dtype=np.uint8), verbose=False)
            _model = model
            _model_mode = mode
        _model_state = "ready"
        _model_error = None
    except Exception as exc:  # keep server up, report via /api/health
        _model_error = f"{type(exc).__name__}: {exc}"
        _model_state = "error"
    finally:
        _model_ready.set()


def ensure_model_loading(mode=DEFAULT_MODE):
    """Start loading `mode` if it isn't the loaded/loading one."""
    global _model_state, _loading_mode
    with _load_lock:
        if _model_state == "ready" and _model_mode == mode:
            return
        if _model_state == "loading" and _loading_mode == mode:
            return
        _model_state = "loading"
        _loading_mode = mode
        _model_ready.clear()
        threading.Thread(target=_load_model, args=(mode,), daemon=True).start()


def get_model(mode=DEFAULT_MODE, wait_seconds=0):
    """Return the loaded model for `mode`, optionally waiting for load.

    Raises ModelNotReady if still loading after the wait, or RuntimeError
    if loading failed.
    """
    ensure_model_loading(mode)
    if not (_model_state == "ready" and _model_mode == mode) and wait_seconds > 0:
        _model_ready.wait(wait_seconds)
    if _model_state == "ready" and _model_mode == mode:
        return _model
    if _model_state == "error":
        raise RuntimeError(_model_error or "Model failed to load.")
    raise ModelNotReady("Model is still loading (first use downloads the YOLO weights).")


PAGES = {"detect": "/", "guide": "/guide", "about": "/about",
         "privacy": "/privacy", "terms": "/terms"}


@app.get("/")
@app.get("/guide")
@app.get("/about")
@app.get("/privacy")
@app.get("/terms")
def index():
    # One template, client-side page switching with real URLs:
    # deep links and the back button work, camera stops off-Detect.
    page = request.path.strip("/") or "detect"
    return render_template("index.html", page=page)


@app.get("/api/health")
def health():
    # Non-blocking: hosts (Render) health-check this during boot, while the
    # weights may still be downloading. Report "loading" honestly with 200
    # so the service counts as up; only a real load failure is a 503.
    # Don't force the default mode here: if the user switched to Fast,
    # a health poll must not swap the model back underneath them.
    ensure_model_loading(_model_mode or _loading_mode or DEFAULT_MODE)
    mode = _model_mode or _loading_mode or DEFAULT_MODE
    if _model_state == "ready":
        return jsonify(
            status="ok",
            model=MODELS[mode],
            mode=mode,
            classes=len(_model.names),
            device=str(_model.device),
        )
    if _model_state == "error":
        return jsonify(status="model_error", model=MODELS[mode], mode=mode,
                       error=_model_error), 503
    return jsonify(status="loading", model=MODELS[mode], mode=mode,
                   classes=None, device=None)


@app.get("/api/classes")
def classes():
    try:
        model = get_model(_model_mode or _loading_mode or DEFAULT_MODE, wait_seconds=30)
    except ModelNotReady as exc:
        return jsonify(error=str(exc), retry=True), 503
    except Exception:
        return jsonify(error="Model unavailable", detail=_model_error), 503
    names = [model.names[i] for i in sorted(model.names)]
    return jsonify(classes=names, count=len(names))


def _decode_frame():
    """Return (bgr_image, conf, mode, quality) or raise ValueError."""
    conf, mode, quality, raw = 0.25, DEFAULT_MODE, "live", None
    if request.files.get("image"):
        raw = request.files["image"].read()
        conf = float(request.form.get("conf", conf))
        mode = request.form.get("model", mode)
        quality = request.form.get("quality", quality)
    elif request.is_json:
        payload = request.get_json(silent=True) or {}
        data = payload.get("image", "")
        if "," in data:  # strip data: URL prefix
            data = data.split(",", 1)[1]
        raw = base64.b64decode(data, validate=False) if data else None
        conf = float(payload.get("conf", conf))
        mode = payload.get("model", mode)
        quality = payload.get("quality", quality)
    if mode not in MODELS:
        mode = DEFAULT_MODE
    if quality not in ("live", "photo"):
        quality = "live"
    if not raw:
        raise ValueError("No image supplied (multipart field 'image' or JSON {'image': base64}).")
    if len(raw) > MAX_IMAGE_BYTES:
        raise ValueError("Image too large (max 8 MB).")
    img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Could not decode image.")
    return img, min(max(conf, 0.05), 0.95), mode, quality


@app.post("/api/detect")
def detect():
    try:
        img, conf, mode, quality = _decode_frame()
    except (ValueError, TypeError) as exc:
        return jsonify(error=str(exc)), 400
    try:
        # First frame after a cold boot / model switch may wait for download.
        model = get_model(mode, wait_seconds=90)
    except ModelNotReady as exc:
        return jsonify(error=f"{exc} Try again in a few seconds.", retry=True), 503
    except Exception:
        return jsonify(error="Model unavailable", detail=_model_error), 503

    h, w = img.shape[:2]
    imgsz = IMGSZ[(mode, quality)]
    start = time.perf_counter()
    # Ultralytics models aren't documented thread-safe; serialize inference.
    # Re-check identity under the lock in case a swap raced us.
    with _model_lock:
        if _model is not model:
            return jsonify(error="Model is switching, retry.", retry=True), 503
        # Photo + Accurate gets test-time augmentation: bench showed
        # bus 0.80->0.93 and tie 0.42->0.76 for ~3x latency, fine for a
        # one-off photo, too slow for live frames.
        result = model.predict(img, conf=conf, imgsz=imgsz, iou=0.5,
                               max_det=60, verbose=False,
                               augment=(quality == "photo" and mode == "accurate"))[0]
    inference_ms = round((time.perf_counter() - start) * 1000, 1)

    detections = []
    for box in result.boxes:
        x1, y1, x2, y2 = (float(v) for v in box.xyxy[0].tolist())
        detections.append(
            {
                "label": model.names[int(box.cls[0])],
                "confidence": round(float(box.conf[0]), 4),
                "x1": round(x1 / w, 5),
                "y1": round(y1 / h, 5),
                "x2": round(x2 / w, 5),
                "y2": round(y2 / h, 5),
            }
        )
    detections.sort(key=lambda d: d["confidence"], reverse=True)
    # Drop near-duplicate same-label boxes (TTA can emit twins);
    # keeps labels stable and the list honest.
    kept = []
    for d in detections:
        dup = False
        for k in kept:
            if k["label"] != d["label"]:
                continue
            ix = max(0.0, min(k["x2"], d["x2"]) - max(k["x1"], d["x1"]))
            iy = max(0.0, min(k["y2"], d["y2"]) - max(k["y1"], d["y1"]))
            inter = ix * iy
            union = ((k["x2"]-k["x1"])*(k["y2"]-k["y1"]) +
                     (d["x2"]-d["x1"])*(d["y2"]-d["y1"]) - inter)
            if union > 0 and inter / union > 0.7:
                dup = True
                break
        if not dup:
            kept.append(d)
    detections = kept
    return jsonify(
        detections=detections,
        inference_ms=inference_ms,
        image={"width": w, "height": h},
        model=MODELS[mode],
        mode=mode,
        imgsz=imgsz,
    )


@app.errorhandler(413)
def too_large(_):
    return jsonify(error="Image too large (max 8 MB)."), 413


# In production (Docker/Render) TAGIT_WARMUP=1 downloads + loads the default
# model at boot in the background so the first visitor doesn't wait for it.
if os.environ.get("TAGIT_WARMUP") == "1":
    ensure_model_loading()


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    host = "0.0.0.0" if "PORT" in os.environ else "127.0.0.1"
    print(f"Tagit running at http://{host}:{port}  (default model: {MODELS[DEFAULT_MODE]})")
    app.run(host=host, port=port, threaded=True)

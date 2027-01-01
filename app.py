"""Tagit — real-time object detection (Flask + OpenCV + YOLO).

Serves the frontend and a small JSON API:
  GET  /              -> web UI
  GET  /api/health    -> model info + status
  GET  /api/classes   -> the 80 COCO classes the model can spot
  POST /api/detect    -> image frame in, detections out
                         multipart file field "image", or JSON {"image": "<base64>"}
                         optional "conf" threshold (0.05-0.95, default 0.35)

Frames are processed in memory and never written to disk.
"""
import base64
import os
import threading
import time

import cv2
import numpy as np
from flask import Flask, jsonify, render_template, request

MODEL_NAME = os.environ.get("TAGIT_MODEL", "yolo11n.pt")
MAX_IMAGE_BYTES = 8 * 1024 * 1024  # 8 MB per frame, plenty for webcam JPEGs

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_IMAGE_BYTES

_model = None
_model_lock = threading.Lock()  # serializes inference
_load_lock = threading.Lock()  # guards load-state transitions
_model_error = None
_model_state = "not_loaded"  # not_loaded | loading | ready | error
_model_ready = threading.Event()


class ModelNotReady(Exception):
    """Model is still downloading/loading; caller should retry shortly."""


def _model_path():
    """Where weights live. Must be writable by the (non-root) server user.

    TAGIT_MODEL may be a plain name (yolo11n.pt) or a path. Plain names go
    into TAGIT_MODEL_DIR (Docker sets it under the app dir, owned by
    user 1000), else the current directory, else /tmp.
    """
    if os.path.dirname(MODEL_NAME):
        return MODEL_NAME
    candidates = [os.environ.get("TAGIT_MODEL_DIR"), os.getcwd(), "/tmp/tagit-models"]
    for directory in candidates:
        if not directory:
            continue
        try:
            os.makedirs(directory, exist_ok=True)
            if os.access(directory, os.W_OK):
                return os.path.join(directory, MODEL_NAME)
        except OSError:
            continue
    return MODEL_NAME


def _load_model():
    """Download (first run, ~6 MB) + load YOLO. Runs in a background thread."""
    global _model, _model_error, _model_state
    try:
        import torch
        from ultralytics import YOLO

        # Small free-tier CPUs: cap threads to avoid oversubscription
        # and memory spikes (inference is serialized anyway).
        torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
        model = YOLO(_model_path())  # downloads weights here if missing
        # Warm up so the first real frame isn't the slow one.
        model.predict(np.zeros((64, 64, 3), dtype=np.uint8), verbose=False)
        _model = model
        _model_state = "ready"
    except Exception as exc:  # keep server up, report via /api/health
        _model_error = f"{type(exc).__name__}: {exc}"
        _model_state = "error"
    finally:
        _model_ready.set()


def ensure_model_loading():
    """Start the background load once; safe to call from any request."""
    global _model_state
    with _load_lock:
        if _model_state in ("loading", "ready"):
            return
        _model_state = "loading"
        _model_ready.clear()
        threading.Thread(target=_load_model, daemon=True).start()


def get_model(wait_seconds=0):
    """Return the loaded model, optionally waiting for the download/load.

    Raises ModelNotReady if still loading after the wait, or RuntimeError
    if loading failed.
    """
    ensure_model_loading()
    if _model_state != "ready" and wait_seconds > 0:
        _model_ready.wait(wait_seconds)
    if _model_state == "ready":
        return _model
    if _model_state == "error":
        raise RuntimeError(_model_error or "Model failed to load.")
    raise ModelNotReady("Model is still loading (first boot downloads the YOLO weights).")


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/health")
def health():
    # Non-blocking: hosts (Render) health-check this during boot, while the
    # weights may still be downloading. Report "loading" honestly with 200
    # so the service counts as up; only a real load failure is a 503.
    ensure_model_loading()
    if _model_state == "ready":
        return jsonify(
            status="ok",
            model=MODEL_NAME,
            classes=len(_model.names),
            device=str(_model.device),
        )
    if _model_state == "error":
        return jsonify(status="model_error", model=MODEL_NAME, error=_model_error), 503
    return jsonify(status="loading", model=MODEL_NAME, classes=None, device=None)


@app.get("/api/classes")
def classes():
    try:
        model = get_model(wait_seconds=30)
    except ModelNotReady as exc:
        return jsonify(error=str(exc), retry=True), 503
    except Exception:
        return jsonify(error="Model unavailable", detail=_model_error), 503
    names = [model.names[i] for i in sorted(model.names)]
    return jsonify(classes=names, count=len(names))


def _decode_frame():
    """Return (bgr_image, conf) from multipart or base64 JSON, or raise ValueError."""
    conf = 0.35
    raw = None
    if request.files.get("image"):
        raw = request.files["image"].read()
        conf = float(request.form.get("conf", conf))
    elif request.is_json:
        payload = request.get_json(silent=True) or {}
        data = payload.get("image", "")
        if "," in data:  # strip data: URL prefix
            data = data.split(",", 1)[1]
        raw = base64.b64decode(data, validate=False) if data else None
        conf = float(payload.get("conf", conf))
    if not raw:
        raise ValueError("No image supplied (multipart field 'image' or JSON {'image': base64}).")
    if len(raw) > MAX_IMAGE_BYTES:
        raise ValueError("Image too large (max 8 MB).")
    img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Could not decode image.")
    return img, min(max(conf, 0.05), 0.95)


@app.post("/api/detect")
def detect():
    try:
        img, conf = _decode_frame()
    except (ValueError, TypeError) as exc:
        return jsonify(error=str(exc)), 400
    try:
        # First frame after a cold boot may wait for the weights download.
        model = get_model(wait_seconds=90)
    except ModelNotReady as exc:
        return jsonify(error=f"{exc} Try again in a few seconds.", retry=True), 503
    except Exception:
        return jsonify(error="Model unavailable", detail=_model_error), 503

    h, w = img.shape[:2]
    start = time.perf_counter()
    # Ultralytics models aren't documented thread-safe; serialize inference.
    with _model_lock:
        result = model.predict(img, conf=conf, verbose=False)[0]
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
    return jsonify(
        detections=detections,
        inference_ms=inference_ms,
        image={"width": w, "height": h},
        model=MODEL_NAME,
    )


@app.errorhandler(413)
def too_large(_):
    return jsonify(error="Image too large (max 8 MB)."), 413


# In production (Docker/Render) TAGIT_WARMUP=1 downloads + loads the model
# at boot in the background so the first visitor doesn't wait for it.
# Locally it stays lazy (first request triggers the same background load).
if os.environ.get("TAGIT_WARMUP") == "1":
    ensure_model_loading()


if __name__ == "__main__":
    # Local default stays 5000 on localhost. When a host sets PORT
    # (Dockerfile sets 7860), bind all interfaces so it's reachable.
    port = int(os.environ.get("PORT", "5000"))
    host = "0.0.0.0" if "PORT" in os.environ else "127.0.0.1"
    print(f"Tagit running at http://{host}:{port}  (model: {MODEL_NAME})")
    app.run(host=host, port=port, threaded=True)

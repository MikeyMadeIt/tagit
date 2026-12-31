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
_model_lock = threading.Lock()
_model_error = None


def get_model():
    """Load YOLO once, lazily. Weights auto-download on first use (~6 MB)."""
    global _model, _model_error
    if _model is not None:
        return _model
    with _model_lock:
        if _model is None:
            try:
                import torch
                from ultralytics import YOLO

                # Small free-tier CPUs: cap threads to avoid oversubscription
                # and memory spikes (inference is serialized anyway).
                torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
                _model = YOLO(MODEL_NAME)
                # Warm up so the first real frame isn't the slow one.
                _model.predict(np.zeros((64, 64, 3), dtype=np.uint8), verbose=False)
            except Exception as exc:  # keep server up, report via /api/health
                _model_error = f"{type(exc).__name__}: {exc}"
                raise
    return _model


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/health")
def health():
    try:
        model = get_model()
        return jsonify(
            status="ok",
            model=MODEL_NAME,
            classes=len(model.names),
            device=str(model.device),
        )
    except Exception:
        return jsonify(status="model_error", model=MODEL_NAME, error=_model_error), 503


@app.get("/api/classes")
def classes():
    try:
        model = get_model()
        names = [model.names[i] for i in sorted(model.names)]
        return jsonify(classes=names, count=len(names))
    except Exception:
        return jsonify(error="Model unavailable", detail=_model_error), 503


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
        model = get_model()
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


def _safe_warmup():
    try:
        get_model()
    except Exception:
        pass  # error surfaces via /api/health


# In production (Docker/HF/Render) TAGIT_WARMUP=1 loads the model at boot so
# the first visitor doesn't wait for it. Locally it stays lazy.
if os.environ.get("TAGIT_WARMUP") == "1":
    threading.Thread(target=_safe_warmup, daemon=True).start()


if __name__ == "__main__":
    # Local default stays 5000 on localhost. When a host sets PORT
    # (Dockerfile sets 7860), bind all interfaces so it's reachable.
    port = int(os.environ.get("PORT", "5000"))
    host = "0.0.0.0" if "PORT" in os.environ else "127.0.0.1"
    print(f"Tagit running at http://{host}:{port}  (model: {MODEL_NAME})")
    app.run(host=host, port=port, threaded=True)

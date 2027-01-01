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

Only one model is kept in memory at a time (Render free tier is 512 MB).
Local profiling (2027-01-01): fast live peak ~273 MB, accurate live
~353 MB, accurate photo at imgsz 960 + TTA ~405 MB — and RSS does NOT
return to the OS after unloading (allocator arenas), so a model swap or
a second concurrent frame on top of that peak OOM-killed the worker
(Render 502s). Defenses: server-side frame downscale before inference,
smaller photo imgsz, no held model references across swaps, malloc_trim
after swaps/photo inference, 2 torch threads, serialized inference with
a bounded wait (503 JSON instead of a crash), and client-side photo
downscale. Switching models unloads the previous one; first use of a
model downloads its weights (~6 MB fast, ~19 MB accurate).

Frames are processed in memory and never written to disk.
"""
import base64
import ctypes
import gc
import os
import threading
import time

import cv2
import numpy as np
from flask import Flask, jsonify, render_template, request

cv2.setNumThreads(1)  # decode/resize don't need thread arenas on 512 MB

MODELS = {"fast": "yolo11n.pt", "accurate": "yolo11s.pt"}
DEFAULT_MODE = os.environ.get("TAGIT_MODEL_MODE", "accurate")
if DEFAULT_MODE not in MODELS:
    DEFAULT_MODE = "accurate"
# Inference resolution (longest side, letterboxed). Photo Accurate used
# 960 + TTA; that peaked ~405 MB locally and OOM-killed Render's 512 MB
# worker once arenas/concurrency stacked on top. Fresh-process bench:
# 640+TTA peak 334 MB with the BEST accuracy (bus .93, tie .79, no
# duplicate ties) vs 768 no-TTA 333 MB (bus .91, tie .66 + dupes).
IMGSZ = {("fast", "live"): 640, ("accurate", "live"): 640,
         ("fast", "photo"): 768, ("accurate", "photo"): 768}
# Server-side cap on decoded frame size (longest side) BEFORE inference,
# so a full-res phone photo can't blow up decode/letterbox memory.
FRAME_CAP = {"live": 1024, "photo": 1280}
MAX_IMAGE_BYTES = 8 * 1024 * 1024  # 8 MB per frame, plenty for webcam JPEGs
# COCO class names are identical for both models; cache them so health/
# classes never need to hold a model reference across a swap.
CLASS_NAMES = None


def _rss_mb():
    try:
        with open("/proc/self/status") as fh:
            for line in fh:
                if line.startswith("VmRSS"):
                    return int(line.split()[1]) // 1024
    except Exception:
        pass
    return 0


def _trim_memory():
    """Return freed allocator arenas to the OS (RSS otherwise never drops)."""
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass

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
    global _model, _model_mode, _model_error, _model_state, CLASS_NAMES
    try:
        import torch
        from ultralytics import YOLO

        # Render free CPU is fractional (Dockerfile sets 1 thread):
        # more threads only add allocator arenas/activation buffers.
        torch.set_num_threads(max(1, int(os.environ.get("TAGIT_TORCH_THREADS", "2"))))
        try:
            torch.set_num_interop_threads(1)
        except Exception:
            pass
        with _model_lock:  # wait for in-flight inference, block new ones
            _model = None
            _model_mode = None
            _trim_memory()  # actually release the old model's arenas
            model = YOLO(_model_path(mode))  # downloads weights here if missing
            model.predict(np.zeros((320, 320, 3), dtype=np.uint8),
                          imgsz=320, verbose=False)
            if CLASS_NAMES is None:
                CLASS_NAMES = [model.names[i] for i in sorted(model.names)]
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
            classes=len(CLASS_NAMES) if CLASS_NAMES else 80,
            device="cpu",
        )
    if _model_state == "error":
        return jsonify(status="model_error", model=MODELS[mode], mode=mode,
                       error=_model_error), 503
    return jsonify(status="loading", model=MODELS[mode], mode=mode,
                   classes=None, device=None)


@app.get("/api/classes")
def classes():
    if CLASS_NAMES:
        return jsonify(classes=CLASS_NAMES, count=len(CLASS_NAMES))
    try:
        get_model(_model_mode or _loading_mode or DEFAULT_MODE, wait_seconds=30)
    except ModelNotReady as exc:
        return jsonify(error=str(exc), retry=True), 503
    except Exception:
        return jsonify(error="Model unavailable", detail=_model_error), 503
    names = CLASS_NAMES or []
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
    del raw
    if img is None:
        raise ValueError("Could not decode image.")
    # Downscale BEFORE inference: coordinates are normalized, so boxes
    # still map to the original frame, but letterbox/activation memory
    # stays bounded no matter what the client uploads.
    h, w = img.shape[:2]
    cap = FRAME_CAP[quality]
    if max(h, w) > cap:
        scale = cap / max(h, w)
        img = cv2.resize(img, (round(w * scale), round(h * scale)),
                         interpolation=cv2.INTER_AREA)
    return img, min(max(conf, 0.05), 0.95), mode, quality


@app.post("/api/detect")
def detect():
    try:
        img, conf, mode, quality = _decode_frame()
    except (ValueError, TypeError) as exc:
        return jsonify(error=str(exc)), 400
    try:
        # First frame after a cold boot / model switch may wait for download.
        # NOTE: don't keep the returned reference — holding it across a
        # swap keeps BOTH models resident. We re-read the global under
        # the inference lock below.
        get_model(mode, wait_seconds=90)
    except ModelNotReady as exc:
        return jsonify(error=f"{exc} Try again in a few seconds.", retry=True), 503
    except Exception:
        return jsonify(error="Model unavailable", detail=_model_error), 503

    h, w = img.shape[:2]
    imgsz = IMGSZ[(mode, quality)]
    # Serialize inference (thread-safety + memory: two concurrent
    # inferences double activation memory and OOM the 512 MB worker).
    # Bounded wait: answer 503 JSON the client can retry instead of
    # piling decoded frames up in memory behind a slow inference.
    if not _model_lock.acquire(timeout=25):
        return jsonify(error="Server busy detecting, retry.", retry=True), 503
    try:
        if _model is None or _model_mode != mode:
            return jsonify(error="Model is switching, retry.", retry=True), 503
        model = _model
        start = time.perf_counter()  # inference only, not load/queue wait
        # NO test-time augmentation: even at imgsz 640 it OOM-killed
        # Render's 512 MB worker when it ran after an Accurate live
        # frame + model swap (live-verified 502, 2027-01-01). Photo
        # Accurate at imgsz 768 without TTA benched bus .91 / tie .66.
        # Reliability first.
        result = model.predict(img, conf=conf, imgsz=imgsz, iou=0.5,
                               max_det=40, verbose=False,
                               augment=False)[0]
        names = model.names
        boxes = [(names[int(b.cls[0])], float(b.conf[0]),
                  [float(v) for v in b.xyxy[0].tolist()]) for b in result.boxes]
        del result, model
    except Exception as exc:  # never 502-crash on an inference error
        return jsonify(error=f"Detection failed: {type(exc).__name__}",
                       retry=True), 503
    finally:
        _model_lock.release()
        del img
        # Keep arenas from creeping toward the 512 MB ceiling.
        if quality == "photo" or _rss_mb() > 400:
            _trim_memory()
    inference_ms = round((time.perf_counter() - start) * 1000, 1)

    detections = []
    for label, conf_v, (x1, y1, x2, y2) in boxes:
        detections.append(
            {
                "label": label,
                "confidence": round(conf_v, 4),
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

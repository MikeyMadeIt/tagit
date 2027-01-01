# Tagit — works on Hugging Face Spaces (Docker SDK, port 7860) and any
# generic Docker host (Render, Railway, Fly.io...). The host may override
# PORT; Hugging Face expects 7860, which is the default here.
FROM python:3.12-slim

# HF Spaces runs containers as user 1000; create that user up front.
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    PORT=7860 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    YOLO_CONFIG_DIR=/tmp/Ultralytics \
    MPLCONFIGDIR=/tmp/matplotlib \
    TAGIT_MODEL_DIR=/home/user/app/models \
    TAGIT_WARMUP=1 \
    TAGIT_TORCH_THREADS=1 \
    MALLOC_ARENA_MAX=2 \
    MALLOC_TRIM_THRESHOLD_=65536 \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1
WORKDIR /home/user/app

# CPU-only PyTorch first (much smaller than the CUDA build), then app deps.
# Ultralytics pulls in GUI opencv-python alongside our headless build; the
# GUI build wins the cv2 namespace and crashes on boot in slim images
# (ImportError: libxcb.so.1). Remove it and force headless-only, then
# import-check cv2 at build time so this fails the build, not runtime.
COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir --user torch torchvision --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir --user -r requirements.txt \
 && pip uninstall -y opencv-python opencv-contrib-python \
 && pip install --no-cache-dir --user --force-reinstall "opencv-python-headless>=4.8" \
 && python -c "import cv2; print('cv2', cv2.__version__)"

COPY --chown=user app.py ./
COPY --chown=user templates ./templates
COPY --chown=user static ./static

# NOTE: YOLO weights are NOT downloaded at build time. Render's build
# environment failed that step (network restricted during build), which
# killed the whole deploy. Instead app.py downloads the weights (YOLO11s ~19 MB default,
# YOLO11n ~6 MB for Fast mode)
# at runtime into TAGIT_MODEL_DIR (writable by user 1000) during the
# warmup thread; /api/health reports "loading" until it's ready.

EXPOSE 7860
# One worker: the model is loaded once and inference is serialized in app.py.
# 2 threads: health/UI stay responsive during a frame without extra
# per-thread arenas. max-requests recycles the worker periodically so
# allocator bloat can never accumulate into an OOM (weights stay on disk).
CMD ["sh", "-c", "gunicorn --bind 0.0.0.0:${PORT:-7860} --workers 1 --threads 2 --timeout 120 --max-requests 400 --max-requests-jitter 60 app:app"]

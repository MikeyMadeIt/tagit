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
    TAGIT_WARMUP=1
WORKDIR /home/user/app

# CPU-only PyTorch first (much smaller than the CUDA build), then app deps.
COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir --user torch torchvision --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir --user -r requirements.txt

COPY --chown=user app.py ./
COPY --chown=user templates ./templates
COPY --chown=user static ./static

# NOTE: YOLO weights are NOT downloaded at build time. Render's build
# environment failed that step (network restricted during build), which
# killed the whole deploy. Instead app.py downloads yolo11n.pt (~6 MB)
# at runtime into TAGIT_MODEL_DIR (writable by user 1000) during the
# warmup thread; /api/health reports "loading" until it's ready.

EXPOSE 7860
# One worker: the model is ~loaded once and inference is serialized in app.py.
# Threads let health/UI requests through while a frame is being processed.
CMD ["sh", "-c", "gunicorn --bind 0.0.0.0:${PORT:-7860} --workers 1 --threads 4 --timeout 120 app:app"]

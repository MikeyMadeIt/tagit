# Deploying Tagit — live link options

Tagit is a Flask + OpenCV + YOLO11n app. It needs a host that runs a real
Python server (not Vercel). Two free paths are prepared in this repo:

| Host | Free tier reality | Verdict |
|---|---|---|
| Render (Docker, `render.yaml`) | Free: **512 MB RAM**, spins down after 15 min idle, ~50s cold start. Measured locally: worker RSS ~390 MB after inference, so it *might* fit, but spikes during model load/concurrent frames can OOM-restart it. | ✅ **Free path** — upgrade RAM if it OOMs. |
| **Hugging Face Spaces** (Docker) | As of 2027-01-01, Gradio/Docker Spaces **require a paid PRO plan** (only Static Spaces are free), so this is no longer a free option. | ⚠️ Only if you already pay for HF PRO. |

Webcam note: browsers only allow camera access on HTTPS (or localhost).
Both hosts serve HTTPS, so the webcam works on the live link.

---

## Option A — Hugging Face Spaces (paid PRO required for Docker)

1. Create a free account at https://huggingface.co/join (if you don't have one).
2. Go to https://huggingface.co/new-space
   - **Space name:** `tagit`
   - **License:** `agpl-3.0` (matches Ultralytics YOLO)
   - **Select the Space SDK:** **Docker** → **Blank**
   - **Space hardware:** CPU basic (free)
   - Visibility: Public (or Private if you only want it for yourself)
   - Click **Create Space**.
3. On the new Space page, open the **Files** tab. You need these files from
   this repo in the Space repo: `Dockerfile`, `app.py`, `requirements.txt`,
   `templates/index.html`, `static/app.js`, `static/style.css`.
   Easiest way: clone the Space repo and copy the files in, or use
   **Add file → Upload files** in the web UI.
   - Clone URL looks like: `https://huggingface.co/spaces/<your-username>/tagit`
4. The Space repo's `README.md` **must** start with this frontmatter
   (this is how HF knows to build the Dockerfile on port 7860):

   ```markdown
   ---
   title: Tagit
   emoji: 🏷️
   colorFrom: red
   colorTo: gray
   sdk: docker
   app_port: 7860
   pinned: false
   license: agpl-3.0
   ---

   # Tagit — object detection, live

   Real-time object detection in your browser: Flask + OpenCV + YOLO11n.
   Point your webcam at everyday objects and Tagit draws labeled boxes
   with confidence scores. Frames are processed in memory, never stored.
   ```

5. Commit/push. HF builds the Docker image automatically (first build
   ~5–10 min: it installs CPU PyTorch; YOLO weights download at runtime
   on first boot, not at build time).
   Watch progress in the Space's **Logs** tab.
6. When status is **Running**, your live link is:
   `https://huggingface.co/spaces/<your-username>/tagit`
   (direct app URL: `https://<your-username>-tagit.hf.space`)

Updating later: push changes to the Space repo; it rebuilds automatically.
Note the Space repo is separate from GitHub — changes must be copied to both,
or set up a GitHub Action later to sync.

## Option B — Render (uses `render.yaml` in this repo)

1. Create a free account at https://render.com and connect your GitHub.
2. **New → Blueprint**, pick the `MikeyMadeIt/tagit` repo. Render reads
   `render.yaml` and creates the `tagit` web service (Docker, free plan).
3. Click **Apply**. First build ~5–10 min.
4. Live link: `https://tagit.onrender.com` (or similar, shown in dashboard).
5. If it keeps restarting with "Out of memory", that's the 512 MB limit —
   switch to Option A or upgrade the Render instance.

## Option C — any Docker host

```bash
docker build -t tagit .
docker run -p 7860:7860 tagit
# open http://127.0.0.1:7860
```

The container binds `0.0.0.0:$PORT` (default 7860), runs as non-root
user 1000, one gunicorn worker with 4 threads, and warms up the model
on boot (`TAGIT_WARMUP=1`).

## Local (no Docker)

See README.md — `python app.py` still defaults to http://127.0.0.1:5000.

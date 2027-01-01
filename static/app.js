"use strict";
/* Tagit frontend: webcam/upload -> POST /api/detect -> smoothed boxes on overlay. */

const $ = (id) => document.getElementById(id);
const stage = $("stage"), video = $("video"), overlay = $("overlay"), ctx = overlay.getContext("2d");
const uploadImg = $("upload-img"), stageEmpty = $("stage-empty"), scanline = $("scanline");
const btnToggle = $("btn-toggle"), btnCapture = $("btn-capture"), btnStartEmpty = $("btn-start-empty");
const confInput = $("conf"), confOut = $("conf-out"), errorBanner = $("error-banner");

const GROUPS = {
  "People & animals": ["person","bird","cat","dog","horse","sheep","cow","elephant","bear","zebra","giraffe"],
  "Vehicles": ["bicycle","car","motorcycle","airplane","bus","train","truck","boat"],
  "Street & outdoors": ["traffic light","fire hydrant","stop sign","parking meter","bench","umbrella","kite","skis","snowboard","surfboard"],
  "Sports & play": ["frisbee","sports ball","baseball bat","baseball glove","skateboard","tennis racket"],
  "Bags & accessories": ["backpack","handbag","tie","suitcase"],
  "Home": ["chair","couch","potted plant","bed","dining table","toilet","sink","refrigerator","oven","microwave","toaster"],
  "Tech": ["tv","laptop","mouse","remote","keyboard","cell phone","clock"],
  "Kitchen & food": ["bottle","wine glass","cup","fork","knife","spoon","bowl","banana","apple","sandwich","orange","broccoli","carrot","hot dog","pizza","donut","cake"],
  "Small stuff": ["book","scissors","teddy bear","hair drier","toothbrush","vase"],
};

/* localStorage can throw (private mode / blocked cookies): never let
   a preference read/write kill the whole app. */
const store = {
  get(k) { try { return localStorage.getItem(k); } catch { return null; } },
  set(k, v) { try { localStorage.setItem(k, v); } catch { /* ignore */ } },
};

let stream = null, running = false, inFlight = false, mode = "idle"; // idle | live | upload
let facing = store.get("tagit-facing") === "environment" ? "environment" : "user";           // front camera first: he wants to see himself
let modelMode = store.get("tagit-model") === "fast" ? "fast" : "accurate";    // fast = YOLO11n, accurate = YOLO11s
let lastDetections = [], frameTimes = [], captures = 0;
let tracks = [];               // smoothed boxes: {label,conf,x1,y1,x2,y2,tx1..,alpha,seen}
let rafId = null, latencyEma = 700; // adaptive frame cap input
let failStreak = 0;                 // consecutive live detection failures

const mirrored = () => mode === "live" && facing === "user";

function colorFor(label) {
  let h = 0;
  for (const c of label) h = (h * 31 + c.charCodeAt(0)) % 360;
  return `hsl(${h} 85% 55%)`;
}
function showError(msg) {
  errorBanner.textContent = msg;
  errorBanner.hidden = !msg;
}
let toastTimer = null;
function showToast(msg) {
  const toast = $("toast");
  toast.textContent = msg;
  toast.hidden = false;
  requestAnimationFrame(() => toast.classList.add("show"));
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => {
    toast.classList.remove("show");
    setTimeout(() => { toast.hidden = true; }, 300);
  }, 3600);
}
function setHud() {
  $("hud-mode").textContent = mode === "live" ? "● LIVE" : mode === "upload" ? "PHOTO" : "STANDBY";
  $("hud-mode").classList.toggle("live", mode === "live");
  $("hud-count").textContent = `${lastDetections.length} object${lastDetections.length === 1 ? "" : "s"}`;
  $("hud-cam").hidden = mode !== "live";
  $("hud-cam-text").textContent = facing === "user" ? "FRONT CAM" : "BACK CAM";
}

/* ---------- stage sizing: follow the stream, don't letterbox it away ---------- */
function fitStageToMedia(mw, mh) {
  if (!mw || !mh) return;
  stage.style.aspectRatio = `${mw} / ${mh}`;
  stage.style.width = `min(100%, calc(82dvh * ${mw} / ${mh}))`;
  stage.classList.toggle("portrait", mh > mw);
}
function mediaRect() {
  const sw = overlay.width, sh = overlay.height;
  const mw = mode === "upload" ? uploadImg.naturalWidth : video.videoWidth;
  const mh = mode === "upload" ? uploadImg.naturalHeight : video.videoHeight;
  if (!mw || !mh) return { x: 0, y: 0, w: sw, h: sh };
  const scale = Math.min(sw / mw, sh / mh); // stage matches media aspect; contain == cover
  const w = mw * scale, h = mh * scale;
  return { x: (sw - w) / 2, y: (sh - h) / 2, w, h };
}

/* ---------- smoothed box drawing (kills flicker at ~1 FPS) ---------- */
function iou(a, b) {
  const x1 = Math.max(a.x1, b.x1), y1 = Math.max(a.y1, b.y1);
  const x2 = Math.min(a.x2, b.x2), y2 = Math.min(a.y2, b.y2);
  const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  const union = (a.x2-a.x1)*(a.y2-a.y1) + (b.x2-b.x1)*(b.y2-b.y1) - inter;
  return union > 0 ? inter / union : 0;
}
function ingestDetections(dets) {
  const now = performance.now();
  const used = new Set();
  for (const d of dets) {
    let best = null, bestIou = 0.25;
    for (const t of tracks) {
      if (used.has(t) || t.label !== d.label) continue;
      const v = iou(t, d);
      if (v > bestIou) { bestIou = v; best = t; }
    }
    if (best) {
      const dt = Math.max(1, now - best.seen) / 1000;
      best.vx = ((d.x1 + d.x2) / 2 - (best.tx1 + best.tx2) / 2) / dt;
      best.vy = ((d.y1 + d.y2) / 2 - (best.ty1 + best.ty2) / 2) / dt;
      Object.assign(best, { tx1: d.x1, ty1: d.y1, tx2: d.x2, ty2: d.y2,
                            tconf: d.confidence, seen: now, hits: (best.hits || 1) + 1 });
      used.add(best);
    } else {
      const t = { label: d.label, conf: d.confidence, tconf: d.confidence,
                  x1: d.x1, y1: d.y1, x2: d.x2, y2: d.y2,
                  tx1: d.x1, ty1: d.y1, tx2: d.x2, ty2: d.y2,
                  alpha: 0, seen: now, vx: 0, vy: 0, hits: 1 };
      tracks.push(t); used.add(t);
    }
  }
  startDrawLoop();
}
function startDrawLoop() {
  if (rafId) return;
  const step = () => {
    const now = performance.now();
    let alive = false;
    for (const t of tracks) {
      const fresh = mode === "upload" || now - t.seen < 1600; // photo boxes persist
      t.alpha += ((fresh ? 1 : 0) - t.alpha) * 0.18;
      // Lead the subject a little using measured velocity (capped), so
      // boxes don't trail behind at ~1 FPS. Only for confirmed tracks.
      const lead = mode === "live" && t.hits >= 2 ? Math.min(0.45, (now - t.seen) / 1000) : 0;
      const px = Math.max(-0.06, Math.min(0.06, (t.vx || 0) * lead));
      const py = Math.max(-0.06, Math.min(0.06, (t.vy || 0) * lead));
      t.x1 += (t.tx1 + px - t.x1) * 0.35; t.x2 += (t.tx2 + px - t.x2) * 0.35;
      t.y1 += (t.ty1 + py - t.y1) * 0.35; t.y2 += (t.ty2 + py - t.y2) * 0.35;
      t.conf += (t.tconf - t.conf) * 0.35;
      if (t.alpha > 0.02) alive = true;
    }
    tracks = tracks.filter((t) => mode === "upload" || t.alpha > 0.02 || now - t.seen < 1600);
    drawBoxes();
    rafId = alive || mode === "live" ? requestAnimationFrame(step) : null;
    if (!rafId) drawBoxes();
  };
  rafId = requestAnimationFrame(step);
}
function drawBoxes() {
  const r = overlay.getBoundingClientRect();
  const W = Math.round(r.width * devicePixelRatio), H = Math.round(r.height * devicePixelRatio);
  if (overlay.width !== W || overlay.height !== H) { overlay.width = W; overlay.height = H; }
  const { x, y, w, h } = mediaRect();
  ctx.clearRect(0, 0, W, H);
  const lw = Math.max(2, W / 380);
  const fontPx = Math.max(13, W / 46);
  ctx.lineWidth = lw;
  ctx.font = `600 ${fontPx}px "IBM Plex Mono", monospace`;
  for (const t of tracks) {
    // Preview is mirrored for the front camera; flip box x to stay glued.
    const nx1 = mirrored() ? 1 - t.x2 : t.x1;
    const nx2 = mirrored() ? 1 - t.x1 : t.x2;
    const bx = x + nx1 * w, by = y + t.y1 * h;
    const bw = (nx2 - nx1) * w, bh = (t.y2 - t.y1) * h;
    const color = colorFor(t.label);
    ctx.globalAlpha = t.alpha;
    ctx.strokeStyle = color;
    ctx.strokeRect(bx, by, bw, bh);
    // corner ticks make boxes read as viewfinder brackets
    const tick = Math.min(18, bw / 4, bh / 4);
    ctx.lineWidth = lw * 1.8;
    ctx.beginPath();
    for (const [cx, cy, dx, dy] of [[bx,by,1,1],[bx+bw,by,-1,1],[bx,by+bh,1,-1],[bx+bw,by+bh,-1,-1]]) {
      ctx.moveTo(cx + dx * tick, cy); ctx.lineTo(cx, cy); ctx.lineTo(cx, cy + dy * tick);
    }
    ctx.stroke();
    ctx.lineWidth = lw;
    const tag = `${t.label} ${Math.round(t.conf * 100)}%`;
    const tw = ctx.measureText(tag).width + 16, th = fontPx + 12;
    const ty = by - th < 0 ? by : by - th;
    const tx = Math.min(bx - lw / 2, W - tw);
    ctx.fillStyle = color;
    ctx.fillRect(tx, ty, tw, th);
    ctx.fillStyle = "#101214";
    ctx.textBaseline = "middle";
    ctx.fillText(tag, tx + 8, ty + th / 2 + 1);
  }
  ctx.globalAlpha = 1;
}
let lastListSig = "";
function renderList() {
  const list = $("detection-list");
  const sig = mode + "|" + lastDetections.map((d) => `${d.label}:${Math.round(d.confidence * 20)}`).sort().join(",");
  if (sig === lastListSig) return;
  lastListSig = sig;
  const byLabel = new Map();
  for (const d of lastDetections) {
    const e = byLabel.get(d.label) || { n: 0, best: 0 };
    e.n++; e.best = Math.max(e.best, d.confidence);
    byLabel.set(d.label, e);
  }
  $("detections-count").textContent = lastDetections.length;
  if (!byLabel.size) {
    list.innerHTML = `<li class="detection-empty">${mode === "idle"
      ? "Nothing tagged yet. Start the camera or upload a photo."
      : "No objects above the confidence threshold. Try lowering it, or get closer with better light."}</li>`;
    return;
  }
  list.innerHTML = [...byLabel.entries()]
    .sort((a, b) => b[1].best - a[1].best)
    .map(([label, e]) => `<li>
      <span class="swatch" style="background:${colorFor(label)}"></span>
      <span class="detection-main">
        <span class="detection-top"><span class="detection-label">${label}</span>
        <span class="detection-n">×${e.n}</span>
        <span class="detection-conf">${Math.round(e.best * 100)}%</span></span>
        <span class="conf-bar"><span style="width:${Math.round(e.best * 100)}%;background:${colorFor(label)}"></span></span>
      </span></li>`)
    .join("");
}
function applyResult(data) {
  lastDetections = data.detections || [];
  if (data.model) {
    $("meta-model").textContent = data.model.replace(".pt", "").toUpperCase();
    $("footer-model").textContent = data.model.replace(".pt", "").toUpperCase();
  }
  $("hud-ms").textContent = `${Math.round(data.inference_ms)} ms`;
  ingestDetections(lastDetections);
  renderList(); setHud();
}

/* ---------- detection calls ---------- */
async function detectBlob(blob, quality, attempt = 0) {
  const form = new FormData();
  form.append("image", blob, "frame.jpg");
  form.append("conf", confInput.value / 100);
  form.append("model", modelMode);
  form.append("quality", quality); // live | photo
  let res, data;
  try {
    res = await fetch("/api/detect", { method: "POST", body: form });
    data = await res.json().catch(() => ({}));
  } catch (err) {
    // Network drop / server restarting (free-tier OOM or sleep wake):
    // retry with backoff instead of dying on the first failure.
    if (attempt < 3) {
      await sleep(1000 * 2 ** attempt);
      return detectBlob(blob, quality, attempt + 1);
    }
    throw new Error("Can't reach the detection server — it may be waking up. Try again in a few seconds.");
  }
  if (!res.ok) {
    // 502/503 = worker busy/restarting/switching model: retryable.
    if ((res.status === 502 || res.status === 503) && attempt < 3) {
      $("status-text").textContent = "server busy, retrying…";
      await sleep(1200 * 2 ** attempt);
      return detectBlob(blob, quality, attempt + 1);
    }
    throw new Error(data.error || `Detection failed (${res.status}).`);
  }
  if ($("status-text").textContent !== "ready") {
    $("status-dot").className = "status-dot ok";
    $("status-text").textContent = "ready";
  }
  return data;
}
const grabCanvas = document.createElement("canvas");
async function liveLoop() {
  if (!running) return;
  if (!inFlight && video.videoWidth) {
    inFlight = true;
    // Cap the LONGEST side at 1024: imgsz is 640, and smaller frames
    // keep the free-tier server's decode memory bounded (reliability).
    const cap = latencyEma > 1600 ? 768 : latencyEma > 1000 ? 896 : 1024;
    const scale = Math.min(1, cap / Math.max(video.videoWidth, video.videoHeight));
    grabCanvas.width = Math.round(video.videoWidth * scale);
    grabCanvas.height = Math.round(video.videoHeight * scale);
    grabCanvas.getContext("2d").drawImage(video, 0, 0, grabCanvas.width, grabCanvas.height);
    grabCanvas.toBlob(async (blob) => {
      try {
        const result = await detectBlob(blob, "live");
        failStreak = 0;
        latencyEma = latencyEma * 0.65 + result.inference_ms * 0.35;
        applyResult(result);
        showError("");
        const now = performance.now();
        frameTimes = [...frameTimes.filter((t) => now - t < 3000), now];
        $("hud-fps").textContent = `${(frameTimes.length / 3).toFixed(1)} FPS`;
      } catch (err) {
        // Back off instead of hammering a struggling server every frame;
        // the loop auto-recovers once detection succeeds again.
        failStreak++;
        showError(failStreak >= 3
          ? `Detection error: ${err.message} Retrying automatically…`
          : "");
        await sleep(Math.min(6000, 800 * 2 ** failStreak));
      } finally {
        inFlight = false;
        if (running) requestAnimationFrame(liveLoop);
      }
    }, "image/jpeg", latencyEma > 1600 ? 0.8 : 0.86);
  } else {
    requestAnimationFrame(liveLoop);
  }
}

/* ---------- camera ----------
   Flip used to fail on phones for two reasons: the new stream was
   requested while the old one was still running (many Android cameras
   refuse a second open -> NotReadableError), and facingMode:{ideal}
   happily returns the front camera again. Now: stop tracks FIRST,
   then walk a constraint ladder, verifying what we actually got. */
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const SIZE = { width: { ideal: 1280 }, height: { ideal: 960 }, frameRate: { ideal: 30, max: 30 } };

/* Best-effort camera extras: continuous focus/exposure, torch and zoom
   buttons only when the device actually supports them. */
let torchOn = false, zoomSteps = [], zoomIdx = 0;
async function applyCameraCapabilities() {
  const track = stream?.getVideoTracks?.()[0];
  const torchBtn = $("btn-torch"), zoomBtn = $("btn-zoom");
  torchOn = false; torchBtn.classList.remove("on");
  if (!track?.getCapabilities) { torchBtn.hidden = true; zoomBtn.hidden = true; return; }
  const caps = track.getCapabilities();
  const advanced = [];
  if (caps.focusMode?.includes("continuous")) advanced.push({ focusMode: "continuous" });
  if (caps.exposureMode?.includes("continuous")) advanced.push({ exposureMode: "continuous" });
  if (caps.whiteBalanceMode?.includes("continuous")) advanced.push({ whiteBalanceMode: "continuous" });
  if (advanced.length) {
    try { await track.applyConstraints({ advanced }); } catch { /* optional */ }
  }
  torchBtn.hidden = !caps.torch;
  if (caps.zoom && caps.zoom.max > caps.zoom.min) {
    const { min, max } = caps.zoom;
    zoomSteps = [min, Math.min(max, min * 2), Math.min(max, min * 3)]
      .filter((v, i, a) => a.indexOf(v) === i);
    zoomIdx = 0;
    $("zoom-label").textContent = "1×";
    zoomBtn.hidden = zoomSteps.length < 2;
  } else {
    zoomBtn.hidden = true;
  }
}
$("btn-torch").addEventListener("click", async () => {
  const track = stream?.getVideoTracks?.()[0];
  if (!track) return;
  try {
    torchOn = !torchOn;
    await track.applyConstraints({ advanced: [{ torch: torchOn }] });
    $("btn-torch").classList.toggle("on", torchOn);
  } catch { showToast("Flashlight not available on this camera."); }
});
$("btn-zoom").addEventListener("click", async () => {
  const track = stream?.getVideoTracks?.()[0];
  if (!track || zoomSteps.length < 2) return;
  zoomIdx = (zoomIdx + 1) % zoomSteps.length;
  try {
    await track.applyConstraints({ advanced: [{ zoom: zoomSteps[zoomIdx] }] });
    $("zoom-label").textContent = `${zoomIdx + 1}×`;
  } catch { /* zoom unsupported mid-stream: ignore */ }
});
/* Tap the stage to focus there (where supported) + show a focus ring. */
stage.addEventListener("click", async (e) => {
  if (mode !== "live" || e.target.closest("button")) return;
  const rect = stage.getBoundingClientRect();
  const x = (e.clientX - rect.left) / rect.width;
  const y = (e.clientY - rect.top) / rect.height;
  const ring = document.createElement("div");
  ring.className = "focus-ring";
  ring.style.left = `${x * 100}%`; ring.style.top = `${y * 100}%`;
  stage.appendChild(ring);
  setTimeout(() => ring.remove(), 700);
  const track = stream?.getVideoTracks?.()[0];
  const caps = track?.getCapabilities?.();
  if (caps?.focusMode?.includes("single-shot") || caps?.pointsOfInterest) {
    try {
      await track.applyConstraints({ advanced: [{ pointsOfInterest: [{ x, y }], focusMode: "single-shot" }] });
      setTimeout(() => track.applyConstraints({ advanced: [{ focusMode: "continuous" }] }).catch(() => {}), 1200);
    } catch { /* tap focus is best-effort */ }
  }
});

function trackFacing(streamObj) {
  const track = streamObj?.getVideoTracks?.()[0];
  if (!track) return null;
  const fm = track.getSettings?.().facingMode;
  if (fm === "user" || fm === "environment") return fm;
  const label = (track.label || "").toLowerCase();
  if (/back|rear|environment|world/.test(label)) return "environment";
  if (/front|user|facetime|selfie/.test(label)) return "user";
  return null;
}

async function cameraAttempts(target) {
  const attempts = [
    { video: { facingMode: { exact: target }, ...SIZE }, audio: false },
    { video: { facingMode: target, ...SIZE }, audio: false },
  ];
  try {
    const devices = await navigator.mediaDevices.enumerateDevices();
    const cams = devices.filter((d) => d.kind === "videoinput" && d.deviceId);
    const want = target === "environment"
      ? /back|rear|environment|world|camera 0/i
      : /front|user|facetime|selfie|camera 1/i;
    const match = cams.find((d) => want.test(d.label || ""));
    if (match) attempts.push({ video: { deviceId: { exact: match.deviceId }, ...SIZE }, audio: false });
    // Last resort per-device: try each remaining camera explicitly.
    for (const cam of cams) {
      if (cam !== match) attempts.push({ video: { deviceId: { exact: cam.deviceId } }, audio: false });
    }
  } catch { /* enumerateDevices unsupported/blocked: ladder still works */ }
  attempts.push({ video: { ...SIZE }, audio: false });
  attempts.push({ video: true, audio: false });
  return attempts;
}

/* Open `target` facing. Caller must have stopped the old stream.
   Returns {stream, facing} or throws the last error. */
async function openCameraStream(target) {
  const attempts = await cameraAttempts(target);
  let lastErr = null, fallback = null;
  for (const constraints of attempts) {
    let candidate;
    try {
      candidate = await navigator.mediaDevices.getUserMedia(constraints);
    } catch (err) {
      lastErr = err;
      if (err.name === "NotAllowedError" || err.name === "SecurityError") throw err;
      await sleep(120); // let the hardware release between tries
      continue;
    }
    const got = trackFacing(candidate);
    if (got === target || got === null) {
      fallback?.getTracks().forEach((t) => t.stop());
      return { stream: candidate, facing: got || target };
    }
    // Wrong side (ideal facingMode lied): keep as fallback, try harder.
    if (!fallback) fallback = candidate;
    else candidate.getTracks().forEach((t) => t.stop());
    await sleep(120);
  }
  if (fallback) return { stream: fallback, facing: trackFacing(fallback) || target };
  throw lastErr || new Error("No camera available");
}

let cameraBusy = false;
async function startCamera(target = facing, { isFlip = false } = {}) {
  if (cameraBusy) return false;
  cameraBusy = true;
  const flipBtn = $("btn-flip");
  flipBtn.classList.add("loading");
  flipBtn.disabled = true;
  showError("");
  const prevFacing = facing;
  const wasLive = mode === "live" && running;
  // Stop the old stream BEFORE opening the new one (camera-busy fix).
  stream?.getTracks().forEach((t) => t.stop());
  stream = null;
  if (wasLive) await sleep(180); // hardware release on Android
  let opened;
  try {
    opened = await openCameraStream(target);
  } catch (err) {
    if (isFlip && wasLive) {
      // Flip failed: bring the previous camera back instead of black stage.
      try { opened = await openCameraStream(prevFacing); }
      catch { opened = null; }
      if (opened) showToast("Couldn't open the other camera — staying on this one.");
    }
    if (!opened) {
      showError(err.name === "NotAllowedError"
        ? "Camera permission was blocked. Allow camera access in your browser, or upload a photo instead."
        : `Could not open the camera: ${err.message}. You can still upload a photo.`);
      if (wasLive) { running = false; mode = "idle"; stageEmpty.hidden = false; $("stage-controls").hidden = true; $("btn-toggle-label").textContent = "Start camera"; }
      flipBtn.classList.remove("loading"); flipBtn.disabled = false;
      cameraBusy = false;
      return false;
    }
  }
  stream = opened.stream;
  facing = opened.facing;
  store.set("tagit-facing", facing);
  uploadImg.hidden = true;
  video.hidden = false;
  video.muted = true;
  video.playsInline = true;
  video.srcObject = stream;
  video.classList.toggle("mirrored", facing === "user");
  await new Promise((resolve) => {
    if (video.readyState >= 1) return resolve();
    video.addEventListener("loadedmetadata", resolve, { once: true });
    setTimeout(resolve, 1500);
  });
  fitStageToMedia(video.videoWidth, video.videoHeight);
  try { await video.play(); } catch { /* autoplay attr + muted should cover it */ }
  const wasRunning = running;
  mode = "live"; running = true;
  tracks = []; lastDetections = []; lastListSig = "";
  stageEmpty.hidden = true; scanline.hidden = false;
  $("stage-controls").hidden = false;
  $("btn-toggle-label").textContent = "Stop camera";
  btnCapture.disabled = false;
  if (isFlip) {
    stage.classList.remove("flip-anim"); void stage.offsetWidth; stage.classList.add("flip-anim");
    showToast(facing === "environment" ? "Back camera" : "Front camera");
  }
  setHud(); startDrawLoop();
  applyCameraCapabilities();
  if (!wasRunning) liveLoop();
  flipBtn.classList.remove("loading"); flipBtn.disabled = false;
  cameraBusy = false;
  return true;
}
function stopCamera() {
  running = false; mode = "idle";
  stream?.getTracks().forEach((t) => t.stop());
  stream = null; video.srcObject = null;
  lastDetections = []; tracks = []; frameTimes = []; lastListSig = "";
  $("hud-fps").textContent = "-- FPS"; $("hud-ms").textContent = "-- ms";
  stageEmpty.hidden = false; scanline.hidden = true;
  $("stage-controls").hidden = true;
  $("btn-torch").hidden = true; $("btn-zoom").hidden = true; torchOn = false;
  stage.style.aspectRatio = ""; stage.style.width = "";
  stage.classList.remove("portrait");
  $("btn-toggle-label").textContent = "Start camera"; btnCapture.disabled = true;
  drawBoxes(); renderList(); setHud();
}
btnToggle.addEventListener("click", () => (running ? stopCamera() : startCamera(facing)));
btnStartEmpty.addEventListener("click", () => startCamera(facing));
$("btn-stop").addEventListener("click", stopCamera);
$("btn-flip").addEventListener("click", () =>
  startCamera(facing === "user" ? "environment" : "user", { isFlip: true }));

/* ---------- model switch ---------- */
function setModelMode(next) {
  modelMode = next;
  store.set("tagit-model", next);
  for (const m of ["fast", "accurate"]) {
    const btn = $(`model-${m}`);
    btn.classList.toggle("active", m === next);
    btn.setAttribute("aria-pressed", m === next);
  }
  $("model-note").textContent = next === "accurate"
    ? "Accurate uses the bigger YOLO11s model — sharper tags, slower frames."
    : "Fast uses YOLO11n — quicker frames, weaker on small or far objects.";
}
$("model-fast").addEventListener("click", () => setModelMode("fast"));
$("model-accurate").addEventListener("click", () => setModelMode("accurate"));

/* ---------- upload mode ---------- */
$("file-input").addEventListener("change", async (e) => {
  const file = e.target.files[0];
  e.target.value = "";
  if (!file) return;
  if (!file.type.startsWith("image/")) {
    showError("That file isn't an image. Pick a JPG or PNG photo.");
    return;
  }
  stopCamera();
  showError("");
  uploadImg.src = URL.createObjectURL(file);
  await uploadImg.decode().catch(() => {});
  mode = "upload";
  video.hidden = true; uploadImg.hidden = false;
  fitStageToMedia(uploadImg.naturalWidth, uploadImg.naturalHeight);
  stageEmpty.hidden = true; scanline.hidden = true;
  btnCapture.disabled = false;
  setHud();
  $("hud-mode").textContent = "ANALYZING…";
  showToast(modelMode === "accurate" ? "Analyzing photo — Accurate takes a few seconds…" : "Analyzing photo…");
  try {
    applyResult(await detectBlob(await downscalePhoto(file), "photo"));
  } catch (err) {
    showError(`Detection error: ${err.message}`);
  } finally {
    setHud();
  }
});

/* Phone photos are often 4000px+/several MB; sending them raw spikes
   server decode memory. Downscale to 1600px longest side client-side
   (server caps again at 1280). Falls back to the original file. */
async function downscalePhoto(file) {
  try {
    const bmp = await createImageBitmap(file);
    const cap = 1600;
    if (Math.max(bmp.width, bmp.height) <= cap) { bmp.close?.(); return file; }
    const scale = cap / Math.max(bmp.width, bmp.height);
    const c = document.createElement("canvas");
    c.width = Math.round(bmp.width * scale);
    c.height = Math.round(bmp.height * scale);
    c.getContext("2d").drawImage(bmp, 0, 0, c.width, c.height);
    bmp.close?.();
    return await new Promise((r) => c.toBlob((b) => r(b || file), "image/jpeg", 0.88));
  } catch {
    return file;
  }
}

/* ---------- capture ---------- */
function capture() {
  const src = mode === "upload" ? uploadImg : video;
  const mw = mode === "upload" ? uploadImg.naturalWidth : video.videoWidth;
  const mh = mode === "upload" ? uploadImg.naturalHeight : video.videoHeight;
  if (!mw) return;
  const c = document.createElement("canvas");
  c.width = mw; c.height = mh;
  const g = c.getContext("2d");
  if (mirrored()) { g.translate(mw, 0); g.scale(-1, 1); }
  g.drawImage(src, 0, 0, mw, mh);
  g.setTransform(1, 0, 0, 1, 0, 0);
  g.lineWidth = Math.max(3, mw / 320);
  g.font = `600 ${Math.max(16, mw / 44)}px "IBM Plex Mono", monospace`;
  for (const d of lastDetections) {
    const nx1 = mirrored() ? 1 - d.x2 : d.x1, nx2 = mirrored() ? 1 - d.x1 : d.x2;
    const bx = nx1 * mw, by = d.y1 * mh, bw = (nx2 - nx1) * mw, bh = (d.y2 - d.y1) * mh;
    const color = colorFor(d.label);
    g.strokeStyle = color; g.strokeRect(bx, by, bw, bh);
    const tag = `${d.label} ${Math.round(d.confidence * 100)}%`;
    const tw = g.measureText(tag).width + 16, th = Math.max(26, mw / 30);
    const ty = by - th < 0 ? by : by - th;
    g.fillStyle = color; g.fillRect(bx, ty, tw, th);
    g.fillStyle = "#101214"; g.textBaseline = "middle";
    g.fillText(tag, bx + 8, ty + th / 2 + 1);
  }
  const url = c.toDataURL("image/png");
  captures++;
  $("captures-count").textContent = captures;
  const grid = $("capture-grid");
  grid.querySelector(".capture-empty")?.remove();
  const fig = document.createElement("figure");
  fig.className = "capture";
  const name = `tagit-capture-${String(captures).padStart(2, "0")}.png`;
  fig.innerHTML = `<img src="${url}" alt="Capture ${captures} with detection boxes">
    <figcaption><a href="${url}" download="${name}">Download</a>
    <button type="button">Delete</button></figcaption>`;
  fig.querySelector("button").addEventListener("click", () => {
    fig.remove();
    captures--; $("captures-count").textContent = captures;
    if (!captures) grid.innerHTML = `<p class="capture-empty">Screenshots you capture land here, boxes included.</p>`;
  });
  grid.prepend(fig);
  stage.classList.remove("flash"); void stage.offsetWidth; stage.classList.add("flash");
}
btnCapture.addEventListener("click", capture);
$("btn-shutter").addEventListener("click", capture);

/* ---------- misc ---------- */
function syncConf() {
  confOut.textContent = `${confInput.value}%`;
  const pct = ((confInput.value - confInput.min) / (confInput.max - confInput.min)) * 100;
  confInput.style.setProperty("--fill", `${pct}%`);
}
confInput.addEventListener("input", () => { syncConf(); store.set("tagit-conf", confInput.value); });
const savedConf = Number(store.get("tagit-conf"));
if (savedConf >= 5 && savedConf <= 95) confInput.value = savedConf;
syncConf();
window.addEventListener("resize", drawBoxes);

async function init() {
  $("guide-groups").innerHTML = Object.entries(GROUPS).map(([name, items]) =>
    `<div class="guide-group"><h3>${name}</h3><ul>${[...new Set(items)].map((i) => `<li>${i}</li>`).join("")}</ul></div>`
  ).join("");
  setModelMode(modelMode);
  for (let attempt = 0; attempt < 40; attempt++) {
    try {
      const res = await fetch("/api/health");
      const data = await res.json();
      if (data.model) {
        $("meta-model").textContent = data.model.replace(".pt", "").toUpperCase();
        $("footer-model").textContent = data.model.replace(".pt", "").toUpperCase();
      }
      if (res.ok && data.status === "ok") {
        $("status-dot").className = "status-dot ok";
        $("status-text").textContent = "ready";
        if (errorBanner.textContent.includes("waking")) showError("");
        break;
      }
      if (res.ok && data.status === "loading") {
        $("status-dot").className = "status-dot";
        $("status-text").textContent = "loading model…";
        await new Promise((r) => setTimeout(r, 3000));
        continue;
      }
      throw new Error(data.error || "model error");
    } catch (err) {
      // Server may be waking from free-tier sleep: keep polling and
      // recover on our own instead of giving up with a dead banner.
      $("status-dot").className = "status-dot bad";
      $("status-text").textContent = "waking server…";
      if (attempt > 3) showError("Server is waking up (free hosting sleeps when idle). This can take about a minute — detection will start working on its own.");
      await new Promise((r) => setTimeout(r, 4000));
      continue;
    }
  }
  setHud();
  if (new URLSearchParams(location.search).has("autostart")) startCamera(facing);
}
init();

window.__tagit = { cameraAttempts, openCameraStream, trackFacing };

/* ---------- theme ---------- */
function setTheme(theme) {
  document.documentElement.dataset.theme = theme;
  store.set("tagit-theme", theme);
  document.querySelector('meta[name="theme-color"]')
    ?.setAttribute("content", theme === "dark" ? "#0d0f10" : "#f3efe6");
}
$("theme-toggle").addEventListener("click", () =>
  setTheme(document.documentElement.dataset.theme === "dark" ? "light" : "dark"));
setTheme(document.documentElement.dataset.theme || "light");

/* ---------- pages: real URLs, back button, camera stops off-Detect ---------- */
const ROUTES = { detect: "/", guide: "/guide", about: "/about", privacy: "/privacy", terms: "/terms" };
const TITLES = { detect: "Tagit — point your camera, name the thing", guide: "Guide · Tagit",
  about: "About · Tagit", privacy: "Privacy · Tagit", terms: "Terms · Tagit" };
let currentPage = "detect";
function showPage(page, { push = false } = {}) {
  if (!ROUTES[page]) page = "detect";
  if (page !== "detect" && running) stopCamera();
  currentPage = page;
  document.querySelectorAll("[data-page]").forEach((el) => { el.hidden = el.dataset.page !== page; });
  document.querySelectorAll("[data-route]").forEach((a) => {
    const active = a.dataset.route === page;
    a.classList.toggle("active", active);
    if (active) a.setAttribute("aria-current", "page"); else a.removeAttribute("aria-current");
  });
  document.title = TITLES[page];
  if (push && location.pathname !== ROUTES[page]) history.pushState({ page }, "", ROUTES[page]);
  window.scrollTo({ top: 0, behavior: "instant" });
  if (page === "detect") drawBoxes();
}
document.addEventListener("click", (e) => {
  const link = e.target.closest("[data-route]");
  if (!link) return;
  e.preventDefault();
  showPage(link.dataset.route, { push: true });
});
window.addEventListener("popstate", () => {
  const page = Object.keys(ROUTES).find((k) => ROUTES[k] === location.pathname) || "detect";
  showPage(page);
});
showPage(document.body.dataset.initialPage ||
  Object.keys(ROUTES).find((k) => ROUTES[k] === location.pathname) || "detect");

/* ---------- keyboard shortcuts (desktop) ---------- */
document.addEventListener("keydown", (e) => {
  if (e.metaKey || e.ctrlKey || e.altKey) return;
  const tag = document.activeElement?.tagName;
  if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
  const key = e.key.toLowerCase();
  if (key === "t") setTheme(document.documentElement.dataset.theme === "dark" ? "light" : "dark");
  else if (["1","2","3","4","5"].includes(key)) showPage(Object.keys(ROUTES)[Number(key) - 1], { push: true });
  else if (currentPage !== "detect") return;
  else if (key === " " && tag !== "BUTTON") { e.preventDefault(); running ? stopCamera() : startCamera(facing); }
  else if (key === "c" && !btnCapture.disabled) capture();
  else if (key === "f" && running) startCamera(facing === "user" ? "environment" : "user", { isFlip: true });
});

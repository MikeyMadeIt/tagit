"use strict";
/* Tagit frontend: webcam/upload -> POST /api/detect -> draw boxes on overlay. */

const $ = (id) => document.getElementById(id);
const video = $("video"), overlay = $("overlay"), ctx = overlay.getContext("2d");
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

let stream = null, running = false, inFlight = false, mode = "idle"; // idle | live | upload
let lastDetections = [], frameTimes = [], captures = 0;

function colorFor(label) {
  let h = 0;
  for (const c of label) h = (h * 31 + c.charCodeAt(0)) % 360;
  return `hsl(${h} 85% 55%)`;
}
function showError(msg) {
  errorBanner.textContent = msg;
  errorBanner.hidden = !msg;
}
function setHud() {
  $("hud-mode").textContent = mode === "live" ? "● LIVE" : mode === "upload" ? "PHOTO" : "STANDBY";
  $("hud-mode").classList.toggle("live", mode === "live");
  $("hud-count").textContent = `${lastDetections.length} object${lastDetections.length === 1 ? "" : "s"}`;
}

/* ---------- drawing ---------- */
function fitOverlay() {
  const r = overlay.getBoundingClientRect();
  overlay.width = Math.round(r.width * devicePixelRatio);
  overlay.height = Math.round(r.height * devicePixelRatio);
}
function mediaRect() {
  // Where the media actually renders inside the stage (object-fit aware).
  const sw = overlay.width, sh = overlay.height;
  const mw = mode === "upload" ? uploadImg.naturalWidth : video.videoWidth;
  const mh = mode === "upload" ? uploadImg.naturalHeight : video.videoHeight;
  if (!mw || !mh) return { x: 0, y: 0, w: sw, h: sh };
  const scale = mode === "upload" ? Math.min(sw / mw, sh / mh) : Math.max(sw / mw, sh / mh);
  const w = mw * scale, h = mh * scale;
  return { x: (sw - w) / 2, y: (sh - h) / 2, w, h };
}
function drawBoxes() {
  fitOverlay();
  const { x, y, w, h } = mediaRect();
  ctx.clearRect(0, 0, overlay.width, overlay.height);
  const lw = Math.max(2, overlay.width / 420);
  ctx.lineWidth = lw;
  ctx.font = `600 ${Math.max(13, overlay.width / 52)}px "IBM Plex Mono", monospace`;
  for (const d of lastDetections) {
    const bx = x + d.x1 * w, by = y + d.y1 * h;
    const bw = (d.x2 - d.x1) * w, bh = (d.y2 - d.y1) * h;
    const color = colorFor(d.label);
    ctx.strokeStyle = color;
    ctx.strokeRect(bx, by, bw, bh);
    const tag = `${d.label} ${Math.round(d.confidence * 100)}%`;
    const tw = ctx.measureText(tag).width + 14, th = Math.max(22, overlay.width / 34);
    const ty = by - th < 0 ? by : by - th;
    ctx.fillStyle = color;
    ctx.fillRect(bx - lw / 2, ty, tw, th);
    ctx.fillStyle = "#101214";
    ctx.textBaseline = "middle";
    ctx.fillText(tag, bx + 7, ty + th / 2 + 1);
  }
}
function renderList() {
  const list = $("detection-list");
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
      : "No objects above the confidence threshold. Try lowering it."}</li>`;
    return;
  }
  list.innerHTML = [...byLabel.entries()]
    .sort((a, b) => b[1].best - a[1].best)
    .map(([label, e]) => `<li>
      <span class="swatch" style="background:${colorFor(label)}"></span>
      <span class="detection-label">${label}</span>
      <span class="detection-n">×${e.n}</span>
      <span class="detection-conf">${Math.round(e.best * 100)}%</span></li>`)
    .join("");
}
function applyResult(data) {
  lastDetections = data.detections || [];
  $("hud-ms").textContent = `${Math.round(data.inference_ms)} ms`;
  drawBoxes(); renderList(); setHud();
}

/* ---------- detection calls ---------- */
async function detectBlob(blob) {
  const form = new FormData();
  form.append("image", blob, "frame.jpg");
  form.append("conf", confInput.value / 100);
  const res = await fetch("/api/detect", { method: "POST", body: form });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.error || `Detection failed (${res.status}).`);
  return data;
}
const grabCanvas = document.createElement("canvas");
async function liveLoop() {
  if (!running) return;
  if (!inFlight && video.videoWidth) {
    inFlight = true;
    const scale = Math.min(1, 640 / video.videoWidth);
    grabCanvas.width = Math.round(video.videoWidth * scale);
    grabCanvas.height = Math.round(video.videoHeight * scale);
    grabCanvas.getContext("2d").drawImage(video, 0, 0, grabCanvas.width, grabCanvas.height);
    grabCanvas.toBlob(async (blob) => {
      try {
        applyResult(await detectBlob(blob));
        showError("");
        const now = performance.now();
        frameTimes = [...frameTimes.filter((t) => now - t < 2000), now];
        $("hud-fps").textContent = `${(frameTimes.length / 2).toFixed(1)} FPS`;
      } catch (err) {
        showError(`Detection error: ${err.message}`);
      } finally {
        inFlight = false;
        if (running) requestAnimationFrame(liveLoop);
      }
    }, "image/jpeg", 0.72);
  } else {
    requestAnimationFrame(liveLoop);
  }
}

/* ---------- camera ---------- */
async function startCamera() {
  showError("");
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: "environment" },
      audio: false,
    });
  } catch (err) {
    showError(err.name === "NotAllowedError"
      ? "Camera permission was blocked. Allow camera access in your browser, or upload a photo instead."
      : `Could not open the camera: ${err.message}. You can still upload a photo.`);
    return;
  }
  video.srcObject = stream;
  await video.play();
  mode = "live"; running = true;
  uploadImg.hidden = true; video.hidden = false;
  stageEmpty.hidden = true; scanline.hidden = false;
  btnToggle.textContent = "Stop camera";
  btnToggle.disabled = false; btnCapture.disabled = false;
  setHud(); liveLoop();
}
function stopCamera() {
  running = false; mode = "idle";
  stream?.getTracks().forEach((t) => t.stop());
  stream = null; video.srcObject = null;
  lastDetections = []; frameTimes = [];
  $("hud-fps").textContent = "-- FPS"; $("hud-ms").textContent = "-- ms";
  stageEmpty.hidden = false; scanline.hidden = true;
  btnToggle.textContent = "Start camera"; btnCapture.disabled = true;
  drawBoxes(); renderList(); setHud();
}
btnToggle.addEventListener("click", () => (running ? stopCamera() : startCamera()));
btnStartEmpty.addEventListener("click", startCamera);

/* ---------- upload mode ---------- */
$("file-input").addEventListener("change", async (e) => {
  const file = e.target.files[0];
  e.target.value = "";
  if (!file) return;
  stopCamera();
  showError("");
  uploadImg.src = URL.createObjectURL(file);
  await uploadImg.decode().catch(() => {});
  mode = "upload";
  video.hidden = true; uploadImg.hidden = false;
  stageEmpty.hidden = true; scanline.hidden = true;
  btnCapture.disabled = false;
  setHud();
  try {
    applyResult(await detectBlob(file));
  } catch (err) {
    showError(`Detection error: ${err.message}`);
  }
});

/* ---------- capture ---------- */
btnCapture.addEventListener("click", () => {
  const src = mode === "upload" ? uploadImg : video;
  const mw = mode === "upload" ? uploadImg.naturalWidth : video.videoWidth;
  const mh = mode === "upload" ? uploadImg.naturalHeight : video.videoHeight;
  if (!mw) return;
  const c = document.createElement("canvas");
  c.width = mw; c.height = mh;
  const g = c.getContext("2d");
  g.drawImage(src, 0, 0, mw, mh);
  g.lineWidth = Math.max(3, mw / 320);
  g.font = `600 ${Math.max(16, mw / 44)}px "IBM Plex Mono", monospace`;
  for (const d of lastDetections) {
    const bx = d.x1 * mw, by = d.y1 * mh, bw = (d.x2 - d.x1) * mw, bh = (d.y2 - d.y1) * mh;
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
});

/* ---------- misc ---------- */
confInput.addEventListener("input", () => { confOut.textContent = `${confInput.value}%`; });
window.addEventListener("resize", drawBoxes);

async function init() {
  // Guide (static groups; counts verified against /api/classes when backend is up)
  $("guide-groups").innerHTML = Object.entries(GROUPS).map(([name, items]) =>
    `<div class="guide-group"><h3>${name}</h3><ul>${[...new Set(items)].map((i) => `<li>${i}</li>`).join("")}</ul></div>`
  ).join("");
  btnToggle.disabled = false;
  // Poll health: on a cold boot the server downloads/loads the model in the
  // background and reports "loading" — that's normal, not an error.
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
      $("status-dot").className = "status-dot bad";
      $("status-text").textContent = "backend issue";
      showError(`Backend/model problem: ${err.message}. Check that the Flask server is running.`);
      break;
    }
  }
  setHud();
}
init();

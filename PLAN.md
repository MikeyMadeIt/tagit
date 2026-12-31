# Tagit — plan

Real-time object detection website. Flask + OpenCV + YOLO.
Name picked by Michael (2027-01-01) knowing "Tagit" collisions exist
(AI data-annotation company, RFID company) — accepted for a personal project.

## Identity
Viewfinder instrument: dark camera stage with corner brackets + HUD mono
readouts, paper panels, one signal-red accent, Archivo + IBM Plex Mono,
small radius, depth via layered panels/shadow, tasteful motion
(scanline, row-in, button press; reduced-motion respected).
Distinct from Terravora (editorial atlas), proofuni, bigohno, zibit.
Dials: variance 6, motion 5, density 6.

## v1 (this build)
- Flask backend: `/`, `/api/health`, `/api/classes`, `POST /api/detect`
  (multipart or base64, conf param, normalized boxes, inference ms)
- YOLO11n via Ultralytics (AGPL-3.0 — noted in README), weights
  auto-download, gitignored
- Frontend vanilla HTML/CSS/JS: webcam live detection, canvas overlay
  boxes+labels+confidence, FPS/ms HUD, confidence slider, detection
  list with counts, capture PNG + gallery download/delete, upload-photo
  mode, 80-class object guide, privacy note, error states, responsive

## Later
- Deploy: Render / Railway / Hugging Face Spaces (HTTPS required for
  webcam; Vercel unsuitable for YOLO). Free tiers sleep/slow — set
  expectations.
- Ideas: object tracking IDs, count history chart, sound on new object,
  bigger model toggle, Tagalog labels toggle.

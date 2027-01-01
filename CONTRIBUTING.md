# Contributing to Tagit

Thanks for looking! Tagit is a small Flask + OpenCV + YOLO app with a
vanilla frontend — no build step.

## Setup

Follow "Run it locally" in the README. CPU-only PyTorch keeps the
install small.

## Ground rules

- Keep the frontend dependency-free (vanilla JS/CSS) unless there's a
  strong reason.
- Frames must never be stored — privacy is a feature, see the Privacy
  page.
- Only one YOLO model in memory at a time (free-tier 512 MB limit).
- Test camera changes on a real phone if you can; headless fake-stream
  checks miss Android camera quirks.
- Note: Ultralytics is AGPL-3.0 — contributions are under the same
  terms as the project.

## Reporting bugs

Use the issue templates. For detection problems, include the model
(Fast/Accurate), confidence setting, and a capture if possible.

# Depth model evaluation (NYU Depth V2)

Date: 2026-11-30. Hardware: RTX 5070 Ti Laptop GPU.

## Question

Which Depth Anything V2 Metric Indoor checkpoint gives the most accurate *object* distances in the way WorldLens actually measures them, and is a correction needed?

## Method

- Ground truth: NYU Depth V2 validation images with laser (Kinect) depth, from the Hugging Face `sayakpaul/nyu_depth_v2` Parquet export (`partial-validation/0001.parquet`).
- Objects: the server's own YOLO-World detector and thresholds (`Analyzer.analyze(fast=True)` + `reliable_objects`).
- Distance: the server's own `sample_object()` on the predicted depth. Ground truth for the same object is `sample_object()` applied to the laser depth in the same box; objects whose true depth is itself ambiguous are skipped.
- Correction fitted on images 0–149, then measured on images 150–299 (different images, never used for fitting).

## Results

Raw model output, images 0–149 (≈620 objects):

| Model | Mean error | Within 20% | Time per frame |
|---|---|---|---|
| Small | 16.1% | 69% | 28 ms |
| Base | 19.4% | 55% | 66 ms |
| Large | 17.2% | 66% | 192 ms |

Flip test-time augmentation changed nothing measurable, so it is not used.

All models over-estimate distance (they report objects farther away than they are), most strongly up close: below 1.5 m, by about 25–30%. A single multiplier corrects most of it. A power-law curve fitted no better.

Held-out images 150–299 (≈490 objects):

| Setup | Mean error | Median error | Within 20% | Worst |
|---|---|---|---|---|
| Small, uncorrected (previous default) | 17.7% | 16.4% | 62% | 108% |
| Small × 0.892 | 11.1% | 8.5% | 87% | 86% |
| **Large × 0.865 (new default on a GPU)** | **7.9%** | **6.1%** | **96%** | 52% |

End to end through the real `DepthEstimator` worker on the held-out images: Large/CUDA 8.0% mean error (17.8% before correction), 176 ms median inference; Small/CPU fallback 9.3% mean error on the first 20 images, 807 ms.

## What changed

- `server/depth.py` accepts the official Small and Large checkpoints (Base rejected: least accurate). Each has a measured default correction (`DEFAULT_SCALE`) used when `DEPTH_SCALE` is not set.
- `server/config.py` uses Large when `models/depth-anything-v2-metric-indoor-large` exists. Without a usable GPU the worker loads Small instead.
- `scripts/setup_depth.py --large` installs the pinned Large checkpoint.

## Limits

- NYU was captured with a Kinect camera. A phone's lens has a different field of view, which shifts the scale. The NYU correction is a better starting point than none, but the phone should be checked with a tape measure (`scripts/probe_distance.py`, `calibration/README.md`); a fitted `DEPTH_SCALE` then replaces the default.
- Numbers are for indoor scenes at roughly 1–6 m. Accuracy outdoors or beyond that range is not established.
- A distance is an estimate for a detected box, not a safe-path guarantee.

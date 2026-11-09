# Presentation content: WorldLens

This is a slide outline for preparing the course presentation. The existing PowerPoint was not updated. Replace any stale claims in it before presenting, and do not claim unmeasured performance or untested device support.

## Slide 1 — Title and goal

**WorldLens: An AI That Describes the World Out Loud**

- Multimedia Database and Image Processing, 2026–2027
- Goal: describe selected camera evidence and provide spoken, camera-relative observations.
- Safety boundary: a camera view cannot verify that a route is safe; use a white cane or guide dog as appropriate.

## Slide 2 — System architecture

Diagram the real flow:

`Phone/browser camera → HTTPS + WebRTC → Python server → YOLO-World → database / dashboard / obstacle observations`

Show separate optional/background paths:

- Recent image + detector hints → configured image-capable VLM for scene questions.
- Retained frame → OCR and semantic indexing.
- Voice recording → local Faster-Whisper; answer → browser/OS speech synthesis.

Clarify that the VLM path timed out in the observed local test and that OCR was unavailable without Tesseract.

## Slide 3 — Technologies

- Python server and existing APIs; MySQL database.
- Ultralytics YOLO-World for prompted object detection.
- WebRTC browser camera path; native Android client is also present.
- Optional image-capable Qwen-compatible endpoint; local OCR/Whisper and client-side speech paths.
- Existing beige/cream web interface and device dashboard.

Verify exact versions and deployment configuration from the environment used for the live demo.

## Slide 4 — Recognition pipeline and door case

- Generic object prompts initially favored “wall” on a closed-door sample.
- Added door/doorway/frame/handle prompts, class-specific thresholds, alias merging, and detector-disagreement handling.
- Door queries attach the actual selected image; detector labels are hints, not a replacement for pixels.
- Show the measured spot-check scores from [TEST_RESULTS.md](TEST_RESULTS.md).
- State the open-door miss and that scores are not calibrated probabilities.

## Slide 5 — Data and processing

- Frames and associated object/OCR/time/device evidence use the existing persistence path.
- Live detector queue is bounded and coalesces waiting work to the newest frame per device.
- OCR and embeddings are separated from the live detection lane.
- Describe only the schema and operations demonstrated against the configured database; integration tests were blocked by test-database privileges.

## Slide 6 — Voice, dashboard, and obstacle observations

- English/French/Arabic paths are implemented, subject to model and OS voice availability.
- Dashboard exposes device selection, streams/history, recent live detections, and diagnostics.
- Obstacle messages use left/center/right image position and cooldowns.
- Position is not distance; no route is certified safe.

## Slide 7 — Verification and limitations

- Report automated checks exactly: focused tests **34 passed, 3 deselected**; full suite **43 passed, 25 MySQL fixture setup errors**.
- Include the YOLO door/wall spot checks and the open-door failure.
- Qwen image request timed out at 45 seconds; Tesseract, physical phones, multi-device throughput, and participant feedback were not verified.
- Do not describe the six-device configured cap as tested capacity.

## Slide 8 — Lessons and next steps

- Prompt coverage can expose candidates but does not replace a representative labeled evaluation.
- Separate real-time detection from slower OCR and VLM work.
- Preserve uncertainty when image evidence conflicts or is insufficient.
- Priorities: grant isolated MySQL test-database permissions; validate with consented Android/iPhone sessions; measure latency/search and door-state accuracy on held-out scenes; add per-user authorization before exposing multiple users; rehearse the phone-to-server demonstration.

## Team responsibilities

Use the existing [TEAM_RESPONSIBILITIES.md](TEAM_RESPONSIBILITIES.md) and fill in names and contributions only from the team's own records. No identities or individual contributions are inferred here.

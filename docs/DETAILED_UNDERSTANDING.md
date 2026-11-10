# Detailed scene understanding: stages and limits

## Stage 1: coverage

The continuous detector loads `models/yolov8s-worldv2.pt` through Ultralytics YOLO-World and prompts it with the COCO labels plus architectural and indoor classes. Door prompts include hinged/open/closed/partially-open/wooden/glass door, door-panel, inward-opened door, doorway, frame and handle variants; duplicate prompt detections are canonicalized and overlapping aliases merged. Inference retains door cues from 0.10 confidence, selected room-detail classes from 0.18, and other classes from 0.25. These are detector scores, not calibrated probabilities. `detector-classes.json` and earlier YOLOv8n measurements are not validation results for these prompts. A wall prediction is retained as a possible obstruction, but must not be treated as proof that no door is present.

Door questions prefer the configured image-capable vision endpoint (including Qwen3-VL-compatible endpoints) even when a local detail model is also configured. The request includes the selected camera image as image content plus detector labels, confidence scores and boxes as fallible hints. The model must inspect door leaves, frames, handles and openings and return a door state only when visible evidence supports it. Missing or contradictory evidence yields unknown/uncertain; a door state never establishes a safe passage. Without a configured vision endpoint, the existing local detail path remains experimental.

No custom training was added. YOLO-World expands the prompted object vocabulary, while the separate local vision path remains experimental and may mislabel details or abstain. Upload/import stores inference evidence; it never optimizes weights or retrains either model.

## Stage 2: two processing paths

The continuous worker runs the existing YOLO detector and positional tracker without synchronous OCR or embeddings. A separate bounded background queue reads retained camera samples roughly every eight seconds, then updates OCR text and search embeddings in SQLite. Its work runs outside the detector lock and checks the device generation before updating memory. Memory OCR is best effort under load. Dataset imports retain the prior OCR/object analysis behavior.

Question processing has Automatic / Fast / Detailed controls. When configured, the image-capable vision endpoint receives the selected recent image for door, scene-description and obstacle questions; the detector metadata supplements but never replaces that image. Vision requests use a bounded 15-second read timeout and log preprocessing, request, parse, model and route-stage timings. Failed or incomplete responses fall back to local evidence and remain explicitly uncertain; a failed door assessment is `unknown` and does not invoke the slower detail-model fallback. Safety questions describe visible obstructions and always append a fixed statement that route safety cannot be verified. Fast mode can retain detector-only observations. Identity protection precedes both paths. Responses support English, French and Arabic, subject to the installed model and browser voices. Captured images are copied under the existing retention lock; slow OCR/vision calls run outside it and do not pause the live YOLO/obstacle lane. Detailed answers describe captured evidence, not a continuously updated scene. HTTPS, camera switching, device generation checks, access code, deletion and retention are retained.

The local vision worker is an isolated, bounded subprocess, restarted for each question. It uses CPU only, four Torch threads, float32, a 512-pixel image, no image splitting, greedy generation and a 96-token limit. Reloading per question adds latency but releases model RAM afterwards and lets a 90-second timeout terminate inference. No image is written to a temporary file or uploaded for local inference; bytes travel through stdin. No models download during a question. Shared CPU/RAM contention may still affect alerts: test both lanes together on your phone.

## Stage 3: OCR and product/medicine grounding

`server/ocr.py` respects TESSERACT_CMD and discovers conventional machine/user installation directories. It reports actual available language packs. Detailed OCR uses grayscale/autocontrast, upscales small images, and filters word confidences below 60. Confidence is an OCR heuristic, not verification. Glare, curved bottles, small labels, scripts and mixed objects can produce omissions and wrong text. Keep one product centered with its front label filling the image.

Product type is derived only from readable label terms: drinking/mineral/spring/purified water; perfume/parfum/eau de toilette; deodorant/antiperspirant. Conflicting or absent terms produce unknown. It reports that text suggests packaging type, not verified contents. Brand-only or unreadable labels may remain unknown. The VLM cannot override this with a guess from shape/color. Packaging text may refer to a different object in a cluttered view; verify the label and object association.

Medication questions or medication-related OCR bypass generative identification. The response quotes visible text with an OCR warning and leaves identity, strength and dosage unconfirmed. Packaging strength text may be transcribed; no dosing advice is supplied. An unidentified medicine whose packaging is not readable remains unknown. Ask a pharmacist/trusted person to verify. This is software behavior, not a medical identification service.

## Stage 4: doors, mirrors and glass

Door responses include `door_state` in exactly open / closed / partially open / unknown. The configured vision model returns a structured assessment tied to the attached image; malformed responses, no visible door, ambiguous glass/reflections, or missing evidence become unknown. A high-confidence wall prediction that conflicts with the image assessment is surfaced as disagreement and uncertainty rather than overriding the visual evidence. Other known states remain explicitly unverified visual estimates. An open door never establishes a safe passage. Absence of a YOLO detection does not establish absence of a door or a clear path.

The mirror and stained-glass samples test reflective/transmissive surfaces separately. Reflection can duplicate objects or look like an opening; transparency can hide a closed barrier. Add clear glass doors, frameless mirrors, windows in darkness, backlighting and partial occlusion to physical evaluation. A small convenience sample cannot establish reliable glass/mirror recognition.

## Stage 5: model and sample provenance

Candidate: [SmolVLM-500M-Instruct](https://huggingface.co/HuggingFaceTB/SmolVLM-500M-Instruct), revision a7da5b986cb59b408707209984f360a5f4ad7e47, Apache-2.0, approximately 1.015 GB fp16 weights. CPU runtime uses float32 and additional memory. This model was chosen for a measured trial on the i7-1260P/16 GB laptop, not assumed accurate or fast. Actual benchmark/activation decisions are recorded separately; LOCAL_DETAIL_MODEL remains empty unless explicitly enabled.

Public photo provenance, photographer and per-image license are recorded in [scene-samples.json](scene-samples.json). Wikimedia photos have individual CC/CC0 licenses; two stock photos use the [Pexels License](https://www.pexels.com/license/). Local images live under ignored datasets/scene-samples, not Git. Public availability is not evidence that images were absent from model pretraining. This is a convenience diagnostic set, not a guaranteed held-out benchmark. Synthetic packaging labels isolate OCR/rule behavior and do not measure performance on real labels.

For actual held-out evaluation, collect consented phone sequences that were not used in model choice or prompt development; split by room, product instance, recording and lighting. Label target objects and door states independently before scoring. Include a second annotator for ambiguous door/glass cases. Report door-state confusion/abstention, per-category misses and wrong labels, label-transcription error and end-to-end latency. If later training a detector, document the dataset's source/license, labels, splits and optimized weights; use untouched test sequences. Neither adding images to a dashboard nor these benchmarks performs training.

## Commands

From the existing project folder:

```powershell
Set-Location 'C:\Users\User\Downloads\multiproj (1)\multiproj'
.\.venv\Scripts\python.exe scripts/doctor.py
.\.venv\Scripts\python.exe -m pytest -q
node --check client/camera.js
```

For a fresh machine only, install OCR with the free Windows package and restart the terminal:

```powershell
winget install --id UB-Mannheim.TesseractOCR --exact
```

For other languages, install matching eng/fra/ara traineddata. The Python wrapper alone is insufficient. Auto-discovery means no .env overwrite is needed.

Optional public model download and local benchmark:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-detail.txt
.\.venv\Scripts\python.exe scripts/setup_details.py
.\.venv\Scripts\python.exe scripts/fetch_scene_samples.py
.\.venv\Scripts\python.exe scripts/benchmark_scene.py --vision
```

This benchmark runs the same bounded worker as the application, records wall latency including process reload, OCR and postprocessing, and leaves metrics/provenance in docs. Check misses and wrong answers before enabling anything. Candidate models and photos are never committed.

After a successful measured trial, explicitly opt in for a server session:

```powershell
$env:LOCAL_DETAIL_MODEL=(Resolve-Path '.\models\smolvlm-500m').Path
$env:ALLOW_REMOTE_AI='false'
.\.venv\Scripts\python.exe run.py --host 0.0.0.0 --port 8000 --cert certs/local.pem --key certs/local-key.pem
```

The certificate filenames above match this workspace. Stop the older server with Ctrl+C in its terminal before restarting; do not run two servers on port 8000. Existing certs/private keys are retained. Remove the optional setting with `Remove-Item Env:LOCAL_DETAIL_MODEL` before restarting to disable the VLM. Fresh OCR still runs for detailed questions.

## Physical checks still required

Hard-refresh the phone page. Repeat the previously successful chair/bottle tests with continuous alerts enabled, then ask detailed questions. Verify the actual front/rear camera on both phone platforms. Place water, perfume and deodorant products one at a time with readable, blurred and hidden labels; verify that hidden labels yield unknown rather than guessed contents. Medication tests must quote visible text only. Test all four door states and a closed glass door, window and mirror with reflections. Time ten questions from submission to speech onset, and count delayed/dropped/duplicate continuous alerts during inference. Check cancellation/timeout, Wi-Fi loss, stop/switch/delete during a question and memory text search after background OCR. Record phone/browser, lighting, true state, answer/state, wrong labels/misses, abstention and latency. Physical tests cannot be inferred from automated test success.

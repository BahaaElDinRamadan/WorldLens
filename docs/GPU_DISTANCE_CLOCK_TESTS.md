# GPU laptop: distance and clock acceptance tests

Use the existing models and camera settings. These are physical correctness checks, not benchmarks on the current laptop. Restart the backend after deploying these changes; the running server was not restarted during implementation.

## Readiness and recovery

Inspect authenticated GET /api/status:
- depth must report ready and the actual selected device. Confirm CUDA on an NVIDIA deployment; a GPU alone does not establish PyTorch compatibility.
- depth_diagnostics includes model directory, requested device, initialization stage, load time, attempts, maximum attempts and last error.
- DEPTH_INIT_TIMEOUT_SECONDS defaults to 45.
- DEPTH_INIT_MAX_ATTEMPTS defaults to 3 TOTAL attempts, including startup.
- DEPTH_RETRY_COOLDOWN_SECONDS defaults to 60. A valid distance/probe request after failure and cooldown may schedule one background retry. It returns unavailable immediately, never waits for model loading. There is no automatic retry loop. Budget exhaustion requires backend restart.
- DEPTH_MAX_AGE_SECONDS remains 3 before inference; DEPTH_ANSWER_MAX_AGE_SECONDS defaults to 5 when answering, with a separate heartbeat/session check.
- DETAIL_IMAGE_MAX_EDGE defaults to 1600 for on-demand requests only. It never upscales or alters streaming.
- DETAIL_FRAME_MAX_AGE_SECONDS defaults to 15 for live clock answers, with heartbeat/session/quality checks.

In an isolated setup, test failure, a request during cooldown, a permitted retry and exhaustion. Record the stage/error before restarting. Choose deployment timeouts from the intended machine, not current-laptop CPU performance.

## Physical distance calibration

1. Use the actual phone, camera lens, zoom and stream. Do not mix devices/lenses in a CSV.
2. Confirm depth and YOLO readiness. Start streaming. Center one clearly detected opaque object in an uncluttered view.
3. Measure from the lens to the visible front surface at 1, 2, 3 and 5 meters. Keep the phone level. Optical-axis depth is not general off-axis straight-line distance.
4. Collect at least three independent readings at EACH range, at least three seconds apart. Avoid glass, mirrors, chair openings, competing detections and background-dominated boxes.
5. Run from WorldLens on the GPU laptop:

~~~powershell
.\.venv\Scripts\python.exe scripts/probe_distance.py --url https://localhost:8000 --ca certs/phone-rootCA.crt --code-file data/.access-code --label chair --true 2.0
~~~

Use --device when multiple cameras are live. If APP_TOKEN is configured instead, omit --code-file and enter that code at the prompt. Codes are not printed.

6. Generate the report without changing settings:

~~~powershell
.\.venv\Scripts\python.exe scripts/calibrate_depth.py report calibration/phone-results.csv
~~~

New rows record raw depth, applied scale, device/session/capture identity, image dimensions and frame ages. Duplicate captures cannot count twice. Archive older-format CSVs; incompatible headers are refused.

Eligibility requires three centered readings at each range, known raw depth or applied scale, one device, per-range scales within 20%, individual scales within 25%, and a total scale within 0.5..2.0. These checks are not accuracy guarantees. The recommendation is TOTAL DEPTH_SCALE, never another multiplier to compound. Validate on independent shots/objects before changing .env manually. Do not fit one scale to inconsistent bias.

Saved photos: calibration/manifest.csv uses file,label,true_m[,x1,y1,x2,y2]. Manual boxes are EXIF-oriented ORIGINAL pixel coordinates. The helper applies server quality checks, brightness enhancement and the 960x720 size bound, and rescales boxes with the image. Run scripts/calibrate_depth.py images only on the intended machine. Live calibration is preferable because it includes actual stream/camera characteristics.

Record mean/worst absolute error, relative error, rejected readings and frame ages. Test:
- How far away is the chair?
- How far away is the person in front of me? Put a closer person at the side.
- How far is the chair on the left/right? How far is the closest chair?
- What is the closest object? Put a bottle nearer than furniture.
- What is the closest obstacle? Confirm the hazard category restriction.
- How far away is the door? Distinguish a door surface from doorway space.
- How many meters away is the chair?
- How far is it? Multiple chairs without qualifiers should request clarification.
- Probe a chair, then ask about another object in the same frame: no cache identity collision.
- Disconnect/reconnect during inference: no previous-session result.

Answers describe approximate monocular indoor meters. Detector confidence/depth spread are not calibrated ranging confidence. Frame age starts at server receipt, not synchronized phone exposure. A detailed distance question may send the aligned protected frame and validated structured measurements to Gemma for restricted visual confirmation. Generated numbers/prose never replace deterministic measured values. Ordinary distance answers do not wait for Gemma.

## Watch and clock reading

Set displayed times DIFFERENT from the laptop clock and record visible ground truth. Include saved photos.

Test digital 00:07, 07:35, 12:59, 23:48 and analog 01:07, 03:15, 06:30, 09:45, 10:10, 11:58:
- Printed, LCD, LED/seven-segment displays; analog dials with and without second hands.
- Rotations 0/90/180/270, oblique wrist angles, and large/medium/small dials.
- Clear, dark, glare, overexposure, motion blur and occluded/ambiguous hands.
- Multiple clocks: left/right/center; unspecified references must request clarification.
- Both "Read the time on this analog watch" and "What time does this watch show?" use clock intent before generic OCR.
- Aligned YOLO boxes may provide the crop. Otherwise Gemma locates a normalized region in the protected full frame before reading the crop.
- Full-frame face filtering MUST precede cropping/localization. Simulate filter failure in an isolated test: no image reaches Gemma/OCR. There is no new public image/crop endpoint.
- Analog uses Gemma, never OCR dial numerals as time. Digital OCR supports Gemma; conflicts abstain, uncorroborated digital reads are explicitly uncertain.
- Invalid times, missing image-evidence attribution, unreadable/uncertain responses and unsupported analog AM/PM are rejected.
- Switch/reconnect the camera during reading; reject the old answer. Verify clock_frame device, generation and timestamp.
- Verify independent preview and finite User-panel snapshots stay responsive during requests.

Record exact hour/minute accuracy, minute error, confident wrong answers, abstentions and answer age. A valid time format or model confidence cannot prove the hands were interpreted correctly. Evaluate before considering OpenCV hand geometry or another model.

## Lightweight regression command

~~~powershell
.\.venv\Scripts\python.exe -X utf8 -B -m pytest -q -p no:cacheprovider tests/test_depth_reliability.py tests/test_clocks.py tests/test_calibration.py tests/test_depth.py tests/test_ocr.py tests/test_vision_failures.py tests/test_live_assistance.py tests/test_yolo_world.py tests/test_scene.py tests/test_privacy.py tests/test_preview.py tests/test_preview_privacy.py tests/test_voice_pipeline.py tests/test_testing.py -k "not depth_worker_stops_quietly"
~~~

Real two-camera YOLO/WebRTC inference is a separate GPU acceptance check. SQL-backed suites require their separately provisioned test schema; never point them at production.

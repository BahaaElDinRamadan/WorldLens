# Face privacy: boundaries, setup and measured verification

Verified on 11 November 2026. This feature detects and obscures faces; it does not recognize, identify or track people.

## Installed components and model

Inspection found OpenCV 5.0.0.93 (including the FaceDetectorYN API) and ONNX Runtime 1.31.1. No working face weights, Haar cascades, existing face-blurring implementation, MediaPipe, dlib, InsightFace or face-recognition package was found in the project environment. The global Python environment also had OpenCV, without a separate face package.

Only the missing official YuNet checkpoint was downloaded:

- Path: `models/privacy/face_detection_yunet_2026may.onnx`
- Size: **229,738 bytes**; MIT license, stored with the download.
- SHA-256: `ebafce4e3c118d6554634be5c27ab333b4c047a9a8c3faf1d7cf93101c22f0f0`
- Source: [OpenCV Zoo YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet).
- No Python package, large model or dataset was downloaded for this change.

The model runs with the installed ONNX Runtime **CPUExecutionProvider**, one intra-op thread, one inter-op thread and spinning disabled. OpenCV performs non-maximum suppression. This retains YuNet's bounding-box decoding while avoiding the broad CPU thread pool of OpenCV's default DNN engine. The [ONNX Runtime threading documentation](https://onnxruntime.ai/docs/performance/tune-performance/threading.html) describes these controls. The model session is loaded once and shared across storage, previews, exports and AI image requests.

Face detection uses a 640-pixel maximum input edge, confidence threshold 0.5 and NMS threshold 0.3. Each region receives 30% horizontal / 35% vertical padding plus four pixels, is reduced to at most 4x4 cells, expanded, then strongly Gaussian-blurred. Image size and pixels outside the padded regions are preserved before normal JPEG encoding and existing brightness enhancement. Original EXIF/GPS and embedded metadata are discarded. No face embeddings, identity labels, landmark outputs or person IDs are retained.

## Where filtering happens

~~~mermaid
flowchart LR
    Camera["Phone / browser camera"] --> RAM["Raw frame in local server RAM"]
    RAM --> YOLO["Existing YOLO worker"]
    YOLO --> Alerts["Obstacle tracking and urgent speech"]
    YOLO --> Queue["Bounded privacy queue"]
    Queue --> Filter["YuNet CPU + pixelation / blur"]
    Filter --> Files["Filtered JPEG files + MySQL path records"]
    Filter --> Preview["Filtered server preview"]
    RAM --> OCR["Local OCR in memory"]
    RAM --> Guard["On-demand image privacy gate"]
    Files --> Guard
    Legacy["Historical image files"] --> Guard
    Guard --> AI["Gemma / local detail model / permitted external AI"]
~~~

The detector publishes obstacle observations before queuing persistence. A separate bounded worker processes the latest waiting candidate per device. Face inference holds neither the detector lock nor the shared retention/work lock. Slow or failed face filtering cannot hold up the next YOLO analysis or its obstacle event. Imports likewise perform face inference outside the shared work lock. Queue pressure drops waiting image candidates rather than saving raw images.

Only a `ProtectedImage` result can enter the storage method. Its filtered JPEG is written **before** its metadata/path is inserted into MySQL. MySQL stores image paths, not image blobs. The same filtered bytes feed the server preview. Gallery thumbnails, timeline images and evidence snapshots use the guarded image endpoint. Optional annotated YOLO test exports also pass through filtering.

Missing models, inference exceptions, unsuccessful detector returns, non-finite/malformed results and invalid regions block image release. Import and image-read requests return HTTP 503; camera privacy failures stop that device's image persistence/preview and expose a blocked status. YOLO detections and local observations can continue. Already-filtered cached copies remain safe to reuse.

The server preview now follows accepted, face-filtered analysis samples (approximately 1 Hz per device, subject to load), rather than forwarding raw 5 Hz preview frames. The local phone video remains smooth and unblurred, and both preview types are explicitly labelled.

## Raw-image and historical-data boundaries

**The local camera preview and incoming camera upload are unblurred.** Filtering runs on the server after capture; this feature does not alter transport encryption. Use the existing secure connection configuration.

Raw frames remain in local capture/JPEG buffers, the latest-frame memory slot, the bounded YOLO/privacy queues and local OCR processing. YOLO and OCR use these local originals to preserve object/text quality. Tesseract receives PNG over stdin; it does not create an image temporary file. Android JPEG capture uses a ByteArrayOutputStream, not an image file. Browser MediaStream video is a local camera preview.

Image imports use a bounded multipart parser whose memory-spool threshold exceeds the permitted request size. This prevents an unfiltered upload from rolling to a temporary disk file before the endpoint can filter it. Both current and older Starlette spool attribute names are covered. Audio-upload handling is unchanged.

The face cache stores bounded image digests and **filtered JPEGs**, not raw images. Identical pixel/byte inputs reuse prior filtering. API responses retain `Cache-Control: no-store`. Logging includes statuses, counts/timings and device IDs, not face crops or image/base64 payloads.

Both configured Gemma/OpenAI-compatible requests and the local detail-model worker have a mandatory image privacy gate before image serialization or transmission. A caller cannot bypass it with an "already protected" request flag. The gate runs before image downscaling, so small faces are not discarded by a thumbnail resize first.

**Existing historical JPEGs and input dataset/source files were not destructively rewritten.** Historical images are filtered when served or sent to AI, but their original on-disk contents may still contain faces. This change does not erase historical copies or backups. Newly retained WorldLens images are filtered before writing. Rewriting or removing historical originals requires a separate deliberate migration.

## Setup and configuration

The inspected laptop already has the required packages. Teammates with missing dependencies should install the project requirements in their existing environment; `requirements.txt` now explicitly includes OpenCV, ONNX Runtime and the supported Starlette parser version.

~~~powershell
# Only if project dependencies are missing:
.\.venv\Scripts\python.exe -m pip install -r requirements-vision.txt

# Small model only; verifies size/SHA-256 and preserves a matching existing file:
.\.venv\Scripts\python.exe scripts/setup_privacy.py
.\.venv\Scripts\python.exe scripts/doctor.py
~~~

`scripts/setup_models.py` also ensures the small privacy model is present. The working `.env` was preserved. The optional override in `.env.example` is:

~~~dotenv
FACE_DETECTOR_MODEL=models/privacy/face_detection_yunet_2026may.onnx
~~~

Relative paths resolve against the WorldLens root. The override must be a compatible YuNet model. There is no image-persistence bypass when the model is missing. Restart the server after changing model configuration. `models/privacy/`, private data and test artifacts are ignored by Git.

## Tests and CPU measurements

**90 focused Python tests passed, four deselected.** Coverage includes:

- Face masks, multiple regions, no-face behavior, malformed/failed detector results, cache/model reuse and metadata removal.
- Imported file contents and actual real-model two-face storage; served bytes match the protected file.
- Legacy-image read filtering without overwriting the original.
- Large raw uploads staying in memory, verified by failing the test if a spool rollover occurs.
- Camera failure blocking both files/database rows and the server preview.
- Protected MJPEG payloads, external vision JSON payloads and local model-worker payloads.
- Continued obstacle updates while face processing is deliberately stalled.
- Existing OCR/question/history, scene/Gemma routing and YOLO lifecycle behavior.
- Two simultaneous loopback WebRTC sources using the real YOLO-World and real face filter.

**Seven existing browser speech tests passed**, including French/Arabic language selection and urgent alerts during question processing. Python syntax, JavaScript syntax, `git diff --check`, model checksum and Git-ignore checks passed.

The four exclusions are the earlier three API tests requiring an isolated MySQL schema and the pre-existing Gemma-concurrency fixture failure that omits a current detector snapshot. Persistence tests here use temporary JPEG files and an in-memory database fixture; no production database test writes were made.

The real-image test source is the public `zidane.jpg` already bundled with installed Ultralytics. Tests use its original two faces, a single-face crop, a resized face (roughly 30 pixels across), a 20-degree rotation, and a generated no-face text scene. Crops/rotations are deterministic derivatives of a real photograph, not new physical-phone captures. Only filtered outputs are saved under ignored `.test-runtime/privacy/`. Visual inspection confirmed the tested facial details were obscured.

Measured with one reused session and ten uncached repetitions per case. Times include detection, pixelation/blur, metadata-free image construction and JPEG encoding:

| Case | Detected faces | Median filtering + JPEG | P95 | JPEG-only baseline | Cached |
|---|---:|---:|---:|---:|---:|
| one-face | 1 | 8.44 ms | 8.78 ms | 0.38 ms | 0.58 ms |
| two-faces | 2 | 38.22 ms | 85.3 ms | 2.75 ms | 10.6 ms |
| small-face | 1 | 14.65 ms | 15.82 ms | 0.6 ms | 1.81 ms |
| angled-face | 1 | 12.36 ms | 13.61 ms | 0.58 ms | 1.59 ms |
| no-face | 0 | 14.98 ms | 20.9 ms | 0.64 ms | 2.05 ms |

Initial face-runtime load was approximately 277.55 ms. Windows process-CPU timing is coarse; detailed measurements are in `.test-runtime/privacy/results.json`. These are convenience samples, not a held-out recall benchmark. Actual camera images are capped at 960x720, while the two-face benchmark uses the full 1280x720 source.

A live request to the installed local `gemma3:4b` and a shorter retry both hit the existing 60-second read timeout. The retry spent about 0.50 seconds preprocessing and 60.4 seconds waiting for the model request. Gemma payload redaction, JSON routing and fallback tests pass; a successful live Gemma scene answer was **not** verified. Gemma settings and timeouts were preserved. No private camera image was used for those requests.

No new physical-phone session, physical speaker test, sustained multi-phone capacity test or production MySQL write verification was performed.

Reproduce focused checks:

~~~powershell
.\.venv\Scripts\python.exe -B scripts/benchmark_privacy.py --repeats 10
.\.venv\Scripts\python.exe -B -m pytest -q -p no:cacheprovider tests/test_privacy.py
node --test tests/handsfree_voice.test.js
~~~

## Limits

Operational failures block images, but an ordinary detector miss can look like a successful "no faces" result. Tiny, obscured, profile, heavily rotated, masked or poorly illuminated faces can be missed. Padding and strong pixelation reduce facial detail only in detected regions; they can also obscure nearby text or objects. Clothing, body shape, text and backgrounds remain visible. This is face filtering, not a guarantee of complete anonymization.

The application cannot prevent screenshots of the unblurred local preview, or remove historical raw originals/backups automatically. Unblurred local buffers may remain until replaced/cleaned up. Review your actual phone scenes and privacy needs before relying on this detector.

## Files changed for this face-privacy update

- `server/privacy.py`: shared CPU detector, redaction, cache and privacy errors.
- `server/main.py`: separate persistence worker, guarded storage/previews/legacy reads and memory-only image uploads.
- `server/config.py`: default/override model path.
- `server/assistant.py`, `server/scene.py`: image gates before AI requests.
- `client/camera.js`, `client/dashboard.js`, `client/index.html`, `client/dashboard.html`: privacy status and preview labels.
- `scripts/setup_privacy.py`, `scripts/benchmark_privacy.py`: small-model setup and verification.
- `scripts/setup_models.py`, `scripts/doctor.py`, `scripts/test_yolo_world.py`: setup, diagnostics and protected annotated exports.
- `tests/test_privacy.py`, `tests/test_live_webrtc.py`: privacy coverage and live-test diagnostics.
- `requirements.txt`, `.env.example`, `.gitignore`: dependencies, model path and ignored assets.
- `README.md`, `models/README.md`, `docs/OCR.md`, `docs/PRIVACY.md`: setup, boundaries, measurements and limitations.

Earlier YOLO/OCR work was preserved. No face recognition, database schema change or GitHub push was added.

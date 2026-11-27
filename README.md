# World Lens

For the Java APK and the current laptop setup, start with [Android and backend setup](ANDROID_SETUP.md). This laptop uses CPU inference. See the [current AI integration report and setup](docs/AI_INTEGRATION.md).

A VS Code project for **“An AI That Describes the World Out Loud”**, Multimedia Database and Image Processing, 2026–2027.

Run the Python server on a laptop. Use the responsive web assistant in Android Chrome or iPhone Safari, or the native Android APK documented in [Android and backend setup](ANDROID_SETUP.md). In a supported secure browser, WorldLens attempts to start the camera and microphone after login. A browser may still require a permission prompt or one tap on **Start listening**; this cannot be bypassed. Use **Stop listening** for privacy. This is a classroom prototype, not a mobility or navigation safety system.

## Local assistance update

Continuous camera-relative obstacle alerts, IoU tracking/cooldowns, English/French/Arabic speech, and grounded safety-question observations are implemented. YOLO-World uses the included `yolov8s-worldv2.pt` checkpoint with targeted door/frame/handle, wall, window, mirror and furniture prompts. Live samples coalesce to each device's newest frame while one shared detector worker processes them; the server exposes the six-device demo limit and queue/drop diagnostics. This is not a tested six-phone throughput guarantee. Whisper transcription and browser speech synthesis run locally/on-device; no paid API is required. See [requirements status](docs/REQUIREMENTS_CHECKLIST.md), [measured verification](docs/TEST_RESULTS.md), and the [physical phone checklist](docs/DEMO_CHECKLIST.md). Do not recreate an existing environment or overwrite your working `.env`. On-demand approximate indoor metric distances are implemented; route safety cannot be established. Gemma remains configured, but the current real-image CPU test timed out after 60.6 seconds.

## Start here: Windows + VS Code

**New machine or NVIDIA GPU?** Follow [docs/SETUP_NEW_MACHINE.md](docs/SETUP_NEW_MACHINE.md) (GPU PyTorch, model downloads, per-machine HTTPS).

Use Python **3.12** (64-bit) and the VS Code Python extension. Extract the ZIP, then **File → Open Folder → multiproj**. All commands below run in that folder's VS Code terminal. These commands do not require activating a virtual environment or changing PowerShell execution policy.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements-depth.txt
if (!(Test-Path .env)) { Copy-Item .env.example .env }
.\.venv\Scripts\python.exe scripts/setup_models.py
.\.venv\Scripts\python.exe scripts/setup_depth.py
.\.venv\Scripts\python.exe run.py
```

Model download is a one-time operation. It downloads approximately 600 MB for multilingual search. YOLO-World and standard YOLO weights are included in the ZIP. `setup_models.py` can download model assets if you clone the Git repository instead. The first faster-whisper transcription downloads its local base model if it is not already cached.

Open **http://127.0.0.1:8000**. Enter `APP_TOKEN` from your local `.env`, or the generated `data/.access-code` when no token is configured. Press **Start camera**. Open **http://127.0.0.1:8000/dashboard** in another tab. Select the camera device in the dashboard dropdown.

For a smaller installation that runs before model setup, install `requirements.txt`. The dashboard reports which features are unavailable. Without the vision packages, object detection and semantic search are unavailable; keyword search and installed Tesseract OCR still work.

In VS Code, use **Python: Select Interpreter** and select `.venv`. The supplied launch profiles support laptop HTTP and phone HTTPS. Do not use Live Server or open the HTML file directly: the Python server hosts both the interface and API.

### macOS / Linux

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-vision.txt
cp .env.example .env
python scripts/setup_models.py
python run.py
```

On Linux CPU-only machines, installing CPU PyTorch first as shown in the Windows sequence can avoid large CUDA dependency downloads. A GPU is optional. Model speed and memory usage depend on the laptop.

## OCR installation

`pytesseract` is a Python wrapper. Install the **Tesseract executable** separately, plus `eng`, `fra`, and `ara` language data.

- Windows: use an installer linked from https://tesseract-ocr.github.io/tessdoc/Installation.html. Select English, French and Arabic language data. If Tesseract is not on PATH, set `TESSERACT_CMD=C:\Program Files\Tesseract-OCR\tesseract.exe` in `.env`.
- Ubuntu/Debian: `sudo apt install tesseract-ocr tesseract-ocr-eng tesseract-ocr-fra tesseract-ocr-ara`
- macOS with Homebrew: `brew install tesseract tesseract-lang`

Check `tesseract --list-langs`. Missing languages appear in the session's OCR status as only the languages actually available. Restart the server after changing installations or `.env`.

If the Windows installer has only English, run `.\.venv\Scripts\python.exe scripts\setup_ocr.py` to install the local English, French, and Arabic `tessdata_fast` files under the ignored `models\ocr` directory. `scripts\doctor.py` reports the languages the application actually detects.

## Phone setup: HTTPS on the same Wi-Fi

Camera permission requires a secure browser context. Laptop `localhost` works over HTTP. A phone visiting an HTTP LAN IP does not receive the localhost exception. Use a **trusted HTTPS certificate**.

1. Put laptop and phone on the same normal Wi-Fi, not an isolated guest network. Find the laptop's IPv4 address with `ipconfig` on Windows. The example below uses `192.168.1.20`; replace it with yours.
2. Install `mkcert` from https://github.com/FiloSottile/mkcert. On Windows, the official README lists supported installation methods and release binaries.
3. Create the certificate in the project folder:

```powershell
mkdir certs
mkcert -install
mkcert -cert-file certs/cert.pem -key-file certs/key.pem localhost 127.0.0.1 192.168.1.20
mkcert -CAROOT
```

4. The last command prints the CA directory. Transfer **only `rootCA.pem`** to your own phone and install it as a trusted certificate. Never share `rootCA-key.pem` or `certs/key.pem`.
   - iPhone: install the downloaded profile, then enable full trust under Settings → General → About → Certificate Trust Settings. Use Safari.
   - Android: install the CA certificate using your device's security/certificate settings. Menu names and managed-device restrictions vary. Use Chrome and verify the page loads without a certificate warning.
   - Follow mkcert's mobile instructions if your OS presents different prompts. Remove the test CA when you no longer need it.
5. Start HTTPS:

```powershell
.\.venv\Scripts\python.exe run.py --host 0.0.0.0 --cert certs/cert.pem --key certs/key.pem
```

6. On the phone, open **https://192.168.1.20:8000**, enter the terminal's access code, and grant camera and microphone access when asked. Previously granted permissions start hands-free automatically. If the browser blocks audio activation, tap **Start listening** once; the control then becomes **Stop listening**. On the laptop use **https://localhost:8000/dashboard**.
7. Allow the Python application through your firewall on **private networks**. WebRTC uses UDP in addition to the HTTPS port. If the page loads but video does not, check firewall rules, VPNs, Wi-Fi client isolation and the selected device.

Switch front/back uses exact facing constraints and releases the current camera first. A camera dropdown gives an additional device-selection path. A laptop with only one webcam cannot produce a rear camera. Phones may expose multiple lenses; test the actual selected camera. Only one camera streams per browser tab.

**An HTTPS tunnel by itself does not relay WebRTC media.** For different networks, configure a TURN service in `ICE_SERVERS` for both browser and server (the app distributes this configuration). Keep this demo on the same Wi-Fi unless you have tested TURN. No TURN account or public hosting is included.

## Enable visual AI answers

Without a vision-language model, the app gives explicitly labelled OCR/object observations and says it cannot fully answer the question. It does not pretend to perform visual reasoning.

### Local option: Ollama, no API key

Install Ollama from https://ollama.com and fetch a vision-capable model:

```bash
ollama pull gemma3:4b
```

Keep Ollama running. Set these values in `.env` and restart World Lens:

```dotenv
VLM_BASE_URL=http://127.0.0.1:11434/v1
VLM_MODEL=gemma3:4b
VLM_API_KEY=
ALLOW_REMOTE_AI=false
```

Gemma 3 **4B** accepts images; its smaller 1B/270M variants are text-only. The model download is several GB, and additional RAM is needed for inference. CPU generation can be slow; use a capable GPU or a hosted endpoint if necessary. This integration uses Ollama's native chat endpoint for local inference and the OpenAI-compatible chat-completions format for hosted endpoints; it does not add an OpenAI-specific dependency.

### Hosted option: your image-capable endpoint

For example, use Hugging Face Inference Providers with an available vision model that your account can access:

```dotenv
VLM_BASE_URL=https://router.huggingface.co/v1
VLM_MODEL=YOUR_AVAILABLE_VISION_MODEL_ID
VLM_API_KEY=YOUR_TOKEN
ALLOW_REMOTE_AI=true
```

Select the model from the provider's current supported list. Your original hard-coded Gemma endpoint was replaced with configuration because hosted availability varies. Remote mode sends the question and up to three selected frames to that provider. Tokens stay on the server. Accounts may have quotas or costs. No credential is included, and no hosted generation has been claimed as tested.

The app sends actual face-filtered image pixels to the configured `gemma3:4b` tag, requests a short question-specific JSON answer in English, French or Arabic, and records its engine and timing. Local CPU requests send one latest image, use a 2048-token context and retain the existing 60-second read bound. The 14 November test sent one real image and timed out after 60.6 seconds; no usable Gemma answer was returned. Spoken failures now explicitly say the model could not answer. No alternate model is selected automatically. English/French/Arabic prompt and response routing passes mocked tests; successful multilingual Gemma inference remains unverified. See the [measured report](docs/AI_INTEGRATION.md) for evidence and practical improvements.

## Approximate indoor distances

Install `requirements-depth.txt`, run `scripts/setup_depth.py`, and set `ENABLE_DEPTH=true`. This downloads only the official Small indoor metric checkpoint (99,173,660-byte safetensors), pinned to its source revision. Existing compatible packages need no reinstall. The separate CPU worker loads once; estimation runs on demand, at most once every two seconds, on the same frame and coordinates used by YOLO. Results expire after three seconds. No continuous depth inference is enabled.

Ask “How far is the chair?”, “How far is the door?”, “What is the closest obstacle?” or “How far is the object in front of me?”. French and Arabic equivalents use the same direct path. Urgent distance/safety questions bypass Gemma's question lock. The Android client has a separate urgent request executor and keeps voice input available during a pending visual answer. Newer answers take precedence over late older responses.

Depth predictions remain metric floats, resize to the captured image dimensions, and use inset, trimmed sampling with invalid/mixed-depth rejection. Distances are approximate indoor camera-depth estimates, without ground-truth calibration or reliable outdoor/transparent/reflective-object performance. No detection or distance answer establishes that a path is safe. See [model setup and verification](docs/AI_INTEGRATION.md).


## Camera, speech and memory

- **Live view:** only a recent, clear frame from the currently active selected device. A stopped camera, stale frame, or latest blurry/exposed frame produces uncertainty.
- **Recent frames:** up to three latest retained frames from that device.
- **Search memory:** multilingual text embeddings over OCR and object labels plus keyword overlap. Time bounds are available on the dashboard. Empty or weak search results produce uncertainty.
- **Speech:** English, French or Arabic recognition and output when the browser/OS supports them. Voice input may use the browser vendor's online service. The recognized question is shown before processing; speech failure or interruption returns the voice card to Ready while leaving the text answer visible. The transcript is editable before submission. Typed input always works. Install system voices for the languages you need.
- **Privacy and roles:** the access code is the **admin** login for the dashboard. Each phone pairs once (QR code on the dashboard) and gets its own token, which only reaches its own camera, questions and history. See [Users, pairing and the admin dashboard](docs/PAIRING_AND_ADMIN.md). Admin sessions expire after 12 hours and on restart/logout; phone tokens persist until the admin removes the phone.
- **Retention:** frames and question history expire after 10 minutes by default. The cleanup task runs every 30 seconds, with physical deletion delayed while an answer is using evidence. `MAX_FRAMES` caps stored frames. Downloaded source datasets and exported JSON files are outside automatic retention.
- **Delete history:** stops the selected stream, deletes its retained images/questions and invalidates queued frames. The user must restart that camera to record again.

## Dataset included and recommended evaluation

The ZIP contains **COCO8**, eight annotated COCO images maintained by Ultralytics. It is a small integration/smoke-test dataset, **not an accuracy benchmark**. Its train/val folders do not establish held-out evaluation for a pretrained COCO detector.

1. Open `/dashboard`, use **Try a dataset image**, and select an image from `datasets/coco8/images/train` or `val`.
2. Choose device `dataset`, set question scope to **Recent frames**, then ask about it.
3. Batch import with the live server running:

```powershell
.\.venv\Scripts\python.exe scripts/import_dataset.py datasets/coco8/images --limit 8
```

The script prompts for the server code and imports through the real API. With HTTPS use `--url https://localhost:8000` and configure your Python trust store for the CA if necessary; do not disable certificate verification. To re-download the sample:

```powershell
.\.venv\Scripts\python.exe scripts/download_dataset.py
```

For your graded tests, add:

- **COCO 2017 validation** images and annotations: https://cocodataset.org/#download. Choose and document a fixed sample, e.g. 50–100 images. Keep it separate from any fine-tuning.
- **TextVQA validation**: https://textvqa.org/dataset/. It contains questions and reference answers about text in images. Its questions are English, so use your own consented French/Arabic sign images to evaluate those languages.
- **Your own phone/laptop test scenes:** signs, labels, an empty view, motion blur, dim light, repeated scenes, several cameras and two simultaneous devices. Do not collect face identities.

See `docs/DATASETS.md`, `docs/evaluation-cases.example.json` and `docs/DEMO_CHECKLIST.md`. Dataset terms and source credits remain applicable. No dataset ground-truth labels are injected into the live recognition pipeline.

## Tests and measured results

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe scripts/doctor.py
```

The test fixture uses only `MYSQL_TEST_DATABASE` (default `worldlens_test`) and refuses to fall back to `MYSQL_DATABASE`. Have a database administrator create that separate schema and a dedicated test account; grant the account `CREATE`, `SELECT`, `INSERT`, `UPDATE`, and `DELETE` on `worldlens_test.*` only. Put its credentials in `MYSQL_TEST_USER` and `MYSQL_TEST_PASSWORD`. Do not grant the test account access to the application database. The fixture serializes test runs and clears only its two WorldLens tables in the test schema.

`TEST_RESULTS.md` distinguishes automated verification, real local model measurements, and outstanding hardware/model-provider tests. `scripts/evaluate.py` runs labelled questions and records retrieval hit rate, recall and latency. Human judgement is required for answer accuracy:

```powershell
.\.venv\Scripts\python.exe scripts/evaluate.py docs/evaluation-cases.example.json --mode search --output evaluation-results.json
```

Edit the example cases and expected answers for your real images before using results in a report. Import all cases, then ask them while retention is still active. Do not report smoke-test timings as phone-to-answer latency or keyword checks as model accuracy.

## Architecture and source map

| Path | Responsibility |
|---|---|
| `server/main.py` | WebRTC receiver, latest-frame analysis queue, API, auth, lifecycle, retention |
| `server/preview.py` | Bounded conversion/face-filter lanes, dedicated preview executors, lazy raw evidence JPEGs |
| `server/database.py` | MySQL frames/questions, device/time indices, deletion |
| `server/imaging.py` | Sharpness/exposure gates, duplicate gate, brightness enhancement |
| `server/analysis.py` | YOLO-World indoor/object prompts and confidence filtering |
| `server/retrieval.py` | Device/time filtering, semantic and keyword ranking |
| `server/assistant.py` | Vision endpoint, uncertainty, policy, local fallback |
| `client/` | Accessible responsive assistant and dashboard, native browser APIs |
| `android/` | Native Android app and sampled authenticated camera upload |
| `scripts/` | Model setup, dataset download/import, evaluation, diagnostics |
| `tests/` | API, policies, lifecycle and real loopback WebRTC integration |
| `docs/` | Presentation, responsibilities, evaluation protocol and demo checklist |

Browser WebRTC delivers live video to aiortc; the native Android app posts sampled JPEG frames over its authenticated session. Reception continuously drains decoded frames into an overwrite slot. Independent per-camera conversion and face-filter workers publish the newest protected JPEG directly to an in-memory preview cache, without waiting for model readiness, analysis sampling, AI requests, or persistence. Each worker has its own executor and at most one waiting frame. Analysis still samples at most once per second per device through the existing bounded, fair detection queue; one YOLO model still serializes analysis across devices. Raw RGB images are shared read-only, and raw evidence JPEGs are encoded only when a question needs them.

Frame gate defaults: reject mean brightness below 15 or above 245, reject Laplacian variance below 45, reject nearly unchanged frames except a 1-second refresh. These are tunable heuristics, not universal quality thresholds. Enhancement brightens moderately dark accepted frames; it does not reconstruct unreadable text or reverse motion blur.

Search considers the latest 500 frames within the retention/time range. Cross-language retrieval depends on the optional semantic model being loaded. Live object embedding and OCR run in a separate background lane so they do not hold up the detector; frames with no OCR or object labels have no text embedding. This is not image-vector search.

The browser UI supports Android Chrome and iPhone Safari when the operating system/browser permits camera, microphone, speech and WebRTC. The native Android APK uses sampled JPEG upload rather than WebRTC; iOS uses the browser. The dashboard uses an authenticated MJPEG preview of the selected stream. Automated tests do not establish physical-device compatibility or six-device performance.

### Live preview and GPU-laptop verification

The selected large view uses one authenticated MJPEG connection. Users thumbnails request finite JPEG snapshots every Users refresh (about 3 seconds), with at most one request in flight per card. Both endpoints reuse the same already face-filtered JPEG; viewers trigger no filtering, resizing, encoding, or persistence. Snapshots are cached **on the server**, with private responses still marked `no-store`.

`PREVIEW_MAX_FPS=0` (default) follows the incoming frame rate. A positive value such as `15` or `30` limits only protected preview publication. Restart the server after changing it. The former 200 ms receive throttle and 200 ms MJPEG polling delay are removed. Existing 960x720 preprocessing bounds, camera constraints, analysis sampling, AI settings, and native Android upload limits are unchanged. A 15 FPS browser camera is the initial target, not a throughput guarantee; face filtering, CPU/GPU contention, decoding, and network capacity still bound actual FPS.

Face filtering remains mandatory on every published frame. The independent privacy worker applies the original quality checks on every selected frame: mean brightness below 15 or above 245, or Laplacian variance below 45, rejects the frame. Accepted frames with brightness below 70 use the original 1.35x brightness enhancement and 1% autocontrast for **detector input only**, before the unchanged detector resize. The existing padded face regions, pixelation, and Gaussian blur are applied to the corresponding original RGB image, preserving its natural appearance. One detector pass and one protected JPEG encode are used; identical inputs can reuse cached protection. Rejected frames publish nothing and never refresh an older protected frame's timestamp; the existing five-second freshness limit still applies. Reception continues and overwrite slots remain bounded, although poor capture quality deliberately reduces displayed FPS.

Each camera uses a separate instance of the same YuNet filter, so AI evidence filtering cannot hold its lock. Actual filtering failure removes the live cache; `/snapshot` and new `/preview` requests return 503 until protection succeeds again. Stopped/replaced sessions cannot publish an in-flight result. Stored images keep their original protection, preprocessing, cache keys, and retention behavior.

On the intended GPU laptop:

1. Keep the existing model selections, thresholds, input dimensions, and AI device configuration. Record hardware, GPU driver, configuration, browser version, and actual inference device. First verify the project starts normally.
2. Use a **browser camera** targeting 15 FPS; the native Android app still uploads at its existing sampled rate. Open the dashboard once and select that device. In browser DevTools, verify one persistent `/preview` request and finite `/snapshot` requests, including when five/six Users cards are visible. Switching the selected camera must close its previous large stream. Repeated `/api/ping` requests must continue completing while all thumbnails refresh.
3. In the authenticated dashboard console, run the following two-point sample. It measures server publications/reception, not frames rendered by the browser:

   `const sample = async () => (await (await fetch('/api/status')).json()).devices; const before = await sample(); const started = performance.now(); await new Promise(r => setTimeout(r, 10000)); const after = await sample(); const seconds = (performance.now()-started)/1000; console.table(Object.keys(after).map(device => ({device, received_fps: (after[device].received-(before[device]?.received||0))/seconds, preview_fps: ((after[device].preview?.published||0)-(before[device]?.preview?.published||0))/seconds, ...after[device].preview})));`

4. Check `conversion_pending` and `filter_pending` never exceed one. Under overload, `conversion_dropped`/`filter_dropped` should increase while recent motion stays current, rather than accumulating delayed video. `convert_ms`, `filter_ms`, and `receive_to_publish_ms` expose backend stage timing. Preview `quality`, `quality_rejected`, `brightness`, `sharpness`, `detector_enhanced`, `inspection_ms`, and `enhancement_ms` distinguish quality rejection from processing/network delay. The receive_to_publish_ms value starts at application reception and excludes camera capture, upstream WebRTC decoding/backlog, network delivery, and rendering.
5. Measure actual displayed latency by filming a millisecond clock or a flashing LED beside the dashboard using a second camera. Collect median/p95 delay at the start and after 10, 30, and 60 minutes. Use browser WebRTC diagnostics to record transmitted FPS/resolution, bitrate, packet loss, jitter, RTT, and encoding time. The MJPEG part header `X-Frame-Received-At` is a server receive timestamp, not a synchronized source capture timestamp.
6. Repeat with one, two, then the intended number of cameras; multiple dashboard viewers; active YOLO; a pending Gemma question; OCR/depth requests; and history/gallery activity. Compare with an AI-disabled **test configuration**, without changing production model choices. Also test Wi-Fi interruption, stop/restart, device switching, and privacy-filter failure/recovery. Watch RAM, GPU/CPU load, API responsiveness, and whether delay grows.
7. Optional caps: repeat at `PREVIEW_MAX_FPS=5` and `15`, then restore `0`. The cap should affect preview publications without stopping reception or changing the existing analysis interval.
8. Privacy conditions: test normal light, moderately low light, severe darkness, saturation, and motion blur. Verify original quality decisions, no fresh publications for rejected frames, unchanged receive timestamps for held images, natural background appearance, and resumed publication when capture improves. Test reconnection while preprocessing/filtering is in flight. Compare detector inputs/boxes against the original enhanced-input path and record false negatives on representative labeled footage. Measure preprocessing overhead on this deployment machine; YuNet remains on its existing CPU provider even when other AI runs on GPU.

Lightweight preview regressions (fake AI/privacy engines, real asynchronous scheduling and a real loopback RTC transport test; no AI throughput benchmark):

`.\.venv\Scripts\python.exe -m pytest -q tests/test_preview.py tests/test_preview_privacy.py tests/test_privacy.py tests/test_live_assistance.py tests/test_voice_pipeline.py tests/test_vision_failures.py -p no:cacheprovider`

`node --test tests/users_snapshots.test.js tests/handsfree_voice.test.js`

## Git and submission

The ZIP includes a local Git repository and an initial commit. No remote repository has been created. After your own changes, commit them from the extracted folder:

```bash
git add .
git commit -m "Update World Lens project"
```

Create your team's remote repository and push it yourself. `.env`, access codes, recordings, large model files, downloaded datasets and certificates are ignored. On a fresh clone, run the setup scripts. Keep sources and attribution in the repository. Fill `docs/TEAM_RESPONSIBILITIES.md` with real team names and work performed. Rehearse with `docs/DEMO_CHECKLIST.md`, then add your actual hardware and answer-accuracy results.

## Troubleshooting

| Symptom | What to check |
|---|---|
| No camera API on phone | Trusted HTTPS, not an HTTP LAN IP or file opened directly |
| Wrong/back camera unavailable | Camera dropdown, hardware availability, browser permissions; stop other camera apps |
| Page works but stream stays connecting | Same Wi-Fi, firewall allows Python UDP, guest isolation, VPN, TURN for remote networks |
| Speech input unavailable | Browser support, mic permission and internet; type the question |
| Arabic/French not spoken | Install an OS/browser voice for that language |
| No OCR | Tesseract executable path and language packs; inspect status |
| Object detector unavailable | Install vision requirements; verify `models/yolov8s-worldv2.pt` |
| Keyword fallback displayed | Run model setup and restart; check `models/semantic` |
| Uncertain live answer | Camera stopped, blurred, overexposed, stale evidence or models still loading |
| Vision endpoint fallback | Model accepts images, endpoint URL, token, quota, JSON support, remote opt-in |
| CPU model times out | Smaller/faster supported model, GPU or hosted provider |
| Dataset disappears from timeline | Retention expired; re-import from the unchanged source dataset |

## References

- The professor's official assignment PDF was not found in this repository or the course folder searched; the checklist is based on the requirements supplied in the project request. Confirm against the official document before submission.
- Browser camera access and switching: https://developer.mozilla.org/en-US/docs/Web/API/MediaDevices/getUserMedia
- aiortc: https://aiortc.readthedocs.io/en/latest/
- COCO8: https://docs.ultralytics.com/datasets/detect/coco8/
- COCO: https://cocodataset.org/ and its terms of use.
- TextVQA: https://textvqa.org/
- Multilingual embeddings: https://sbert.net/docs/sentence_transformer/pretrained_models.html
- Local certificates: https://github.com/FiloSottile/mkcert
- Gemma 3 vision: https://ollama.com/library/gemma3
- Ollama compatible API: https://docs.ollama.com/api/openai-compatibility
- Hugging Face inference: https://huggingface.co/docs/huggingface_hub/guides/inference

## OCR and multilingual reading

OCR reuses the installed Tesseract English/French/Arabic packs, OpenCV preprocessing and system orientation data. Camera OCR stays in the separate background lane; text questions use literal transcription and the existing speech system. See [OCR configuration, measured tests and limitations](docs/OCR.md), including the distinction between generated fixtures and retained camera photographs and the missing local Arabic speech voice.

## Automatic face filtering

Newly retained images are face-filtered before JPEG storage and MySQL path insertion. A separate CPU worker applies strong pixelation and Gaussian blur to detected faces; YOLO obstacle observations continue independently. Server previews, timeline/evidence images and AI image requests use filtered pixels. The local camera preview and incoming upload remain unblurred, and historical files are filtered on read without rewriting their originals.

Run `python scripts/setup_privacy.py` for the official 230 KB YuNet model, then restart WorldLens. Missing/failed face filtering blocks image storage and sharing. See [face privacy setup, measured performance and limitations](docs/PRIVACY.md). Detection can miss faces. The live Gemma CPU check hit its existing timeout; image-payload privacy and fallback tests passed.

## Current verification and Android certificate

The Android app no longer needs a CA bundled into the APK or a certificate for one fixed IP: it pins the server certificate it receives when pairing and follows the laptop across USB, Wi-Fi and tethering. Start the server with `python run.py` (HTTPS on all networks by default) and pair from the dashboard; see [docs/PAIRING_AND_ADMIN.md](docs/PAIRING_AND_ADMIN.md). Physical-phone testing is still required.

Server startup and helpers no longer print access codes into logs. Use your local `.env` `APP_TOKEN`, or `data/.access-code` when no token is configured.

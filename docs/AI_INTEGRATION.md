# WorldLens AI integration audit — 14 November 2026

The application now integrates on-demand metric depth with the existing camera, detector, OCR, privacy and voice paths. The current Gemma 3 4B CPU request did **not** return a usable answer within its 60-second bound. A successful APK build and protocol tests do **not** establish physical-phone operation. Reinstall the rebuilt APK and complete the phone checks below.

## Evidence and environment

This machine has an Intel Core i7-1260P (16 logical processors), about 15.6 GiB usable RAM, Python 3.12.10, PyTorch 2.15.0, Transformers 5.22.2, Ultralytics 8.4.207, ONNX Runtime 1.31.1, pytesseract 0.3.13, faster-whisper 1.2.1 and Ollama 0.40.16. Runtime model status and real inference were checked, rather than inferring readiness from files. Existing packages were compatible with the depth model, so no package upgrades were required.

Read the compact [machine-readable results](ai-integration-results.json). Detailed local reports are in ignored `.test-runtime/ai-integration/`. No credentials, private keys or private camera pictures were added to tracked documentation. The existing database was inspected read-only; full SQL tests used a separate temporary MySQL instance, which was stopped afterward.

## Installed, integrated and exercised

| Component/model | Installed | Application integration and runtime loading | Real inference tested |
|---|---|---|---|
| Ollama `gemma3:4b`, Q4_K_M, 3.9B | Yes | Yes; configured image-capable local VQA, Ollama loads the model on a question | One real-image application call attempted; timed out at 60.6 s, no usable answer |
| YOLO-World v2 Small | Yes | Yes; `models/yolov8s-worldv2.pt`, architecture `yolov8s-worldv2.yaml`; one shared detector, all **119 prompts** preserved | Yes; real door photograph and two actual loopback WebRTC streams; boxes/confidences/positions and repeated-frame warning events |
| Tesseract + `eng`, `fra`, `ara` | Yes | Yes; imports, background camera memory and direct read questions | Yes; six existing clear/small fixtures exact (0 CER), real packaging photo, and trilingual JPEG camera API → OCR → speech fields |
| Depth Anything V2 Metric Indoor Small | Yes, newly downloaded | Yes; one separate CPU process, on-demand only; current frame/YOLO boxes reused | Yes; 543 ms standalone, 1,099 ms concurrent; 3.8 m example is an uncalibrated model estimate |
| YuNet face detector | Yes | Yes; CPU face pixelation/blur before storage, preview or VLM release; fails closed | Yes; one/two/small/angled/no-face samples passed; 6–29 ms in the small focused run |
| Multilingual MiniLM-L12-v2 | Yes | Yes; warm encoder for retained frame/question embeddings and semantic search | Yes; real 384-dimensional multilingual embedding; retrieval correctness covered separately by tests |
| CLIP ViT-B/32 text encoder | Yes | Yes; YOLO-World prompt encoding at detector initialization | Yes, as part of actual 119-prompt initialization/detection |
| faster-whisper `base` | Yes, cached | Yes; lazy CPU/int8 `/api/transcribe` model used by browser microphone uploads | Yes; generated English WAV → endpoint → exact “Where is the chair?”, about 2.7 s; French/Arabic audio not measured |
| `models/yolov8n.pt`, `models/yolov8s.pt` | Yes | No; older baseline/benchmark assets, preserved | Not rerun; current application deliberately uses YOLO-World |
| Ollama `qwen3-vl:2b` | Yes | No; not selected and not used as a replacement | Not rerun |
| Optional TinyCLIP / SmolVLM checkpoints | No local checkpoints found | No; `LOCAL_DETAIL_MODEL` is empty; optional code remains | No |

Installed dependencies are not extra models. Older baseline detectors and Qwen remain unused rather than being loaded unnecessarily. There is no face recognition model or identity feature.

## Routing and concurrency

Native Android camera capture uses the WebRTC camera library and sends sampled JPEGs through authenticated `/api/usb/*` routes even on Wi-Fi. Browser camera ingestion uses `/api/rtc/offer` and the real WebRTC stack. Both reach the shared detector and per-device obstacle tracker.

Reading requests (`Read this text`, `Lis ce texte`, `اقرأ هذا النص`) use literal Tesseract transcription, not Gemma or generic scene descriptions. The responses preserve Unicode, logical Arabic word order, `text_direction=rtl`, actual recognized `spoken_text`, and the selected/detected `speech_lang`. Three generated camera JPEGs completed the actual API reading flow in 0.77–0.91 s with exact expected text. These were simulated camera uploads, not a physical camera session. The actual public deodorant photograph yielded the main printed label with imperfect small print. The file called `stop-sign-clear.jpg` was inspected: it shows a hand gesture rather than a printed traffic sign, so empty OCR on it is not evidence of a failed STOP transcription. Synthetic typography performance is not broad camera accuracy; skew, dim light, motion, tiny print and Arabic orientation remain limitations. Prior broader fixture results are historical in `OCR.md`.

Distance questions match English/French/Arabic intent before general visual routing and bypass Gemma's question lock. They use only a current accepted detector snapshot from the same device/session/frame. Target selection supports chair, door/doorway, closest detected obstacle and center-view obstacle questions. A doorway candidate remains labelled doorway; the model does not silently turn it into a verified door. Unavailable, stale, disconnected, ambiguous or rate-limited results say no current distance is available.

Depth runs in a separate process with two CPU threads. It never acquires the detector lock or holds the retention lock during inference. Dense predictions remain float meters, interpolate to the exact captured image height/width, and sample inset boxes using valid pixels, trimmed medians, minimum sample counts and spread rejection. This reduces edge/background contamination but cannot remove all background from sparse chairs or transparent/reflective objects. It is approximate indoor camera-axis depth, not calibrated Euclidean ranging or outdoor navigation. The standalone photograph had no measured ground-truth distance.

The model loads once (about 7.1 s here), is warmed separately from detector startup, and then estimates only when asked. `DEPTH_MIN_INTERVAL_SECONDS=2` limits work; identical frame/session results can be cached; `DEPTH_MAX_AGE_SECONDS=3` rejects stale capture times before and after inference. There is an eight-second inference deadline and a bounded 45-second initialization deadline; a timed-out process is stopped. Unavailable workers return promptly instead of cold-loading during an urgent request; restart the backend to reload after a failure. Old camera sessions/generations cannot supply new answers. Raw depth frames expire from memory and are never saved or transmitted externally. Fresh same-frame cached measurements may supply timestamped indoor context to Gemma; no additional depth work is started for a VLM question, and generated numeric distance claims are rejected in favor of the measured path.

During the **single real Gemma request**, the server received **192 additional frames**, current detections advanced, the distance endpoint answered in **1.217 s** (1.099 s depth inference), and a live safety question answered in **11 ms**. These timings include real camera JPEG ingestion/AI/privacy paths with an explicitly labelled in-memory persistence test double. Separate automated tests exercised real MySQL and real WebRTC. They do not establish six-phone capacity or phone speaker latency.

Android now keeps listening available during a visual request and sends urgent distance/safety questions through a separate executor. Older late responses cannot overwrite a newer answer. Alerts remain available during pending questions and can interrupt ordinary answer speech. This Java code compiled into the final APK, but its actual microphone, speaker and interaction behavior still needs phone testing.

No object/distance result or empty detection establishes a safe walking path. Safety questions use conservative current observations and a mobility-aid warning, independently of Gemma.

## Gemma: actual failure and implications

Ollama lists `gemma3:4b` with vision capability, Q4_K_M quantization, digest `68ceab7e468a31c988b44d5a4984a0e21f58c4f7158c6ce29c1804babac38df7`. The application sends base64 JPEG pixels through native `/api/chat`, following face filtering. It sends the user's specific question, requests a short structured answer in the selected language, uses one latest image, a 2048-token context and two inference threads, and keeps the existing **60-second read timeout**. The generic output budget is 128 tokens; the structured door assessment retains 256. The native protocol, requested/returned model checks, French/Arabic language prompts and response validation are covered by mocked tests.

One actual English request asked about the main visible surface's color. It timed out after about **60,617 ms** (HTTP model request about 60,540 ms), returned engine `local evidence`, and did not provide a usable generated answer. Ollama logs show CPU execution, the Gemma vision encoder's fixed **896×896** input and an image-encoding task; the request was cancelled at the client's bound. Thus an image reached the multimodal runner, but successful question-specific or multilingual Gemma generation was **not** established. The laptop showed roughly **84% memory use / 2.4 GiB available** afterward. These are observed constraints, not a controlled diagnosis proving one bottleneck.

The timeout was not increased and Gemma was not replaced. A phone's `/ask` transport allowance is now 70 seconds so the backend's bounded failure can reach the app; this does not lengthen Gemma's own deadline. Spoken failures explicitly state that the image model could not answer, so a detector fallback cannot masquerade as Gemma. The fallback display still labels local detector observations and uncertainty.

For practical improvement, first free RAM/CPU and compare one bounded warm-model test against cold loading; keep only necessary Ollama models resident. Test a small CPU thread adjustment separately while measuring YOLO warning latency. Reducing the transmitted JPEG below 256 pixels does not remove the model's fixed 896-pixel encoder work. More RAM, faster hardware or a supported accelerator may help; no CUDA stack was installed on this CPU laptop. A different smaller VLM would require an explicit model choice and a fresh accuracy/latency benchmark; the already installed Qwen was not silently substituted. Until a successful bounded test establishes acceptable latency, treat Gemma VQA as an unresolved performance limitation, and rely on the direct OCR/detection/distance paths for their supported questions.

## Privacy, storage and database

The shared YuNet CPU component filters images before new storage/shared previews and before local or opted-in external image-model requests. Missing models, invalid outputs and inference failures block image release; regression tests cover those boundaries. Existing retained files are filtered again before sharing, including legacy images. Raw camera pixels remain in bounded local memory for detection/OCR/depth. Detection/blur can miss faces, so passing a face detector is not a guarantee of complete anonymization. No face identity matching was introduced.

The existing database uses `utf8mb4`, stores OCR/objects/embeddings and records the actual answer engine. No schema migration was necessary. The production database connection was checked read-only. The original account lacks access to `worldlens_test`; `scripts/test_isolated.py` therefore initializes a separate new loopback-only instance of the installed MySQL 8.0 binary and supplies temporary test credentials only through the child environment. The original MySQL server, application credentials and rows are not test fixtures. Access codes/API keys are redacted in settings representations and no longer printed by startup into logs.

## Certificate and APK

The certificate already on disk includes `192.168.1.8`, `127.0.0.1` and `localhost`, so the reported older SAN mismatch was not reproduced with that file. `scripts/setup_tls.py --address 192.168.1.8` validates the SAN, issuer signature, expiry and key match, issuing a replacement through mkcert only if needed. It exports only the public CA into an ignored debug resource and `certs/phone-rootCA.crt`. The certificate SHA-256 verified on a real TLS connection was `463d26a4ae954c9108aaa613cba1c99f61d4e28491b0741242eb2a66c4ed9f87`.

A temporary HTTPS transport probe bound to the laptop's actual `192.168.1.8` interface verified both the bundled public CA and Windows system trust; `192.168.1.9` as a hostname was rejected. It did not test Android's trust store or the real FastAPI server on the phone. Normal Android TLS/hostname verification remains enabled; local cleartext remains restricted to debug ADB loopback. Restart a backend still serving an older certificate with the current cert/key files.

`android/app/build/outputs/apk/debug/app-debug.apk` was rebuilt successfully with the trust and voice/alert changes. **Reinstall it on the Samsung phone.** No ADB device was attached and no physical-phone camera/microphone/speaker or HTTPS session was performed. Check [Android setup](../ANDROID_SETUP.md) for the exact startup/reinstall steps and phone checklist.

## Reproduce and teammate setup

Read [model assets and exact downloads](../models/README.md), [the CPU setup](../README.md) and [Android HTTPS setup](../ANDROID_SETUP.md). The official depth checkpoint is [Depth Anything V2 Metric Indoor Small](https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf), trained for indoor metric depth. Its pinned revision is `8078d68a9c75a972131914f6afd0c1723be0da7f`; safetensors is **99,173,660 bytes**. Setup downloads only its config, preprocessing, weights and model card, validates metric/20 m/Small dimensions, and records provenance. Runtime loading is local-only and never fetches a different architecture.

From the existing environment (expensive inference is opt-in):

```powershell
.\.venv\Scripts\python.exe scripts/doctor.py
.\.venv\Scripts\python.exe scripts/test_isolated.py -q
node --test tests/handsfree_voice.test.js
.\.venv\Scripts\python.exe scripts/verify_depth.py
.\.venv\Scripts\python.exe scripts/verify_ai.py --ocr
.\.venv\Scripts\python.exe scripts/verify_speech_ocr.py
.\.venv\Scripts\python.exe scripts/benchmark_privacy.py --repeats 1
.\.venv\Scripts\python.exe scripts/setup_tls.py --address 192.168.1.8
.\.venv\Scripts\python.exe scripts/verify_tls.py
# Makes one bounded real Gemma image call; do not run repeatedly without a reason:
.\.venv\Scripts\python.exe scripts/verify_ai.py --gemma
```

OCR verifier fixtures must already exist; `scripts/verify_ocr.py` can generate them. The speech verifier optionally uses `.test-runtime/ai-integration/english-question.wav`, generated with a local Windows English TTS voice in this session. Standalone depth and integration scripts require the existing licensed scene-sample images. `test_isolated.py --mysqld PATH` selects an installed MySQL binary. Optional depth loading is disabled by default inside mocked tests; real inference scripts opt in explicitly.

Final checks: **165 Python tests passed**, including real SQL persistence, real two-stream WebRTC/YOLO, privacy failure boundaries, trilingual OCR routing, detector initialization, distance freshness/selection and urgent-request concurrency. **Seven browser speech tests passed.** Android debug build passed. The one PyTorch JIT deprecation warning comes from the existing Ultralytics CLIP loader. Full French/Arabic speech-model accuracy, successful Gemma output and physical-phone behavior remain unverified.

Official implementation references: the [metric model card](https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf) describes the checkpoint and interpolation; [Ollama chat API](https://docs.ollama.com/api/chat) describes image messages/timings; [Android network security configuration](https://developer.android.com/privacy-and-security/security-config) describes debug trust anchors. Measured values above come from this repository's local tests, not those documents.

Final artifact: debug APK SHA-256 `258181f93727208621b9eae176b454b91b44b66e4ffc7bdb20cdda1e2d54c907` (48,818,668 bytes). Depth weights SHA-256 `e990eb82fbf11b05b7813261196a2b841bdcf5a05f64396724a8987fa90504a3`. The bundled public CA was checked byte-for-byte against the setup output. Final Python syntax parsing and `git diff --check` passed.

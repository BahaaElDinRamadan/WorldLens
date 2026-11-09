# Local obstacle assistance: implementation and verification

## Stage 1: environment and diagnosis

Inspected the repository, Android/browser clients, Python server, database, tests, datasets and presentation. The professor's official assignment PDF was not found in the repository or the searched multimedia-course folder; [REQUIREMENTS_CHECKLIST.md](REQUIREMENTS_CHECKLIST.md) is therefore mapped to the requirements supplied in the project request, not claimed as a line-by-line PDF audit. Full compliance needs comparison with the official PDF. Phone testing, held-out evaluation and real team work logs still need evidence.

Hardware observed 2026-11-01: Windows, Python 3.10.7 environment, Intel i7-1260P (12 cores / 16 logical processors), 16,774,152,192 bytes RAM, Intel Iris Xe; approximately 4.3 GiB free during inspection. No NVIDIA GPU. Existing .venv is retained. No paid endpoint was added. Neither Ollama nor Tesseract was found on PATH, and Tesseract was absent at its conventional Program Files location. Python pytesseract alone cannot read text. The app continues detecting objects without OCR.

From PowerShell, enter the project (do not recreate .venv or overwrite .env):

```powershell
Set-Location 'C:\Users\User\Downloads\multiproj (1)\multiproj'
.\.venv\Scripts\python.exe scripts/doctor.py
```

Doctor may print the existing server access code; keep its output private.

Pipeline: browser getUserMedia -> send-only WebRTC -> aiortc receiver -> JPEG preview at up to 5 Hz -> latest-per-device fair analysis queue sampled at about 1 Hz -> quality/duplicate gate -> brightness enhancement -> YOLO-World -> spatial metadata -> obstacle tracker -> authenticated assistance polling -> speech. MySQL stores JPEG paths, object labels/confidences/boxes, OCR, text embeddings, timestamps, device IDs, and question history. OCR and semantic embedding run in a separate background lane; they do not hold the live detector. Browser voice capture sends recordings to local Whisper on the server, and speech synthesis runs on the client.

Original uncertainty causes: safety questions returned before evidence was examined; local fallback always said it could not fully answer; positions were discarded in answers; every fallback had uncertain=true; unchanged frames skipped eight seconds; no unsolicited speech implementation existed. The uncertain flag remains true for limited local evidence; the useful supported observations are now spoken directly. It does not quantify accuracy.

## Stage 2: implemented behavior and automated checks

Camera frames receive left/center/right from bounding-box horizontal center, plus image-area fraction. Neither is a distance estimate. Central objects then larger image regions receive priority; this is a heuristic, not a collision prediction. All supported YOLO COCO labels are eligible, including ordinary objects. Doors, stairs, curbs, holes and transparent obstacles are not reliably covered by this pretrained detector.

IoU matching uses same-label boxes with overlap > .25. Two observations within the four-second track lifetime confirm a candidate. One alert every four seconds at most; each track repeats after 20 seconds, or after five seconds if its image region changes. Matching is deliberately lightweight; occlusion, camera motion and label changes may create new tracks. Alerts expire after five seconds. Switching/stopping resets tracking and queued frame generations. This does not estimate object motion or identity.

The authenticated assistance route reports disconnected after five seconds without received frames, unusable on blur/exposure/error, unavailable if detection fails, and waiting after six seconds without analyzed evidence. Duplicate refresh is one second. Queue status exposes active devices, queued devices and the six-device demo cap. A busy device's waiting sample is replaced by its newest frame; the single YOLO model remains serialized, and six-device throughput has not been stress-tested. The browser polls once per second, queues alerts around conversational speech, and pauses recording during playback. Alerts follow English/French/Arabic where translations are available. Browser speech may require one user gesture and installed OS voices. Keep the page visible and phone unlocked for assistance.

Questions about walking/crossing now include local observations plus the mobility-aid boundary. No detections produces exactly: "No obstacle detected in the camera view; path safety is unconfirmed." Identity questions still decline identification. Unsupported questions receive observations rather than invented reasoning. Recent/search observations refer to stored evidence, not guaranteed current surroundings.

Vision calls snapshot image bytes while retention is locked, then release the lock during generation, so a slow model does not freeze continuous processing. Stop/delete/switch during an answer invalidates its result. Existing HTTPS configuration, auth, mobile constraints, access-code and retention mechanisms are retained. No secret files or personal captures were read into reports or committed.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest -q
node --check client/camera.js
.\.venv\Scripts\python.exe scripts/benchmark_obstacles.py
```

Node is only a syntax checker; the application does not require Node. Automated result: 29 passed, including authenticated APIs, quality gates, stale evidence, tracker confirmation/cooldown/priority/expiry and actual loopback WebRTC transport using a generated pattern video. This synthetic video does not validate YOLO on real moving obstacles or physical phone behavior.

## Stage 3: model evidence and limitations

The stored obstacle-benchmark.json is an older YOLOv8n/COCO8 smoke test and is not a measurement of the current YOLO-World prompt set. Current local scene prompt/threshold observations and focused regression results are recorded in [TEST_RESULTS.md](TEST_RESULTS.md). They are not held-out accuracy or mobility-safety measurements. Exact speed depends on CPU/GPU, image size and concurrent devices; live images are capped at 960x720.

Misses include five people and an elephant group in image 61, dog in image 42, and small people in image 49. Image 42 was visually inspected: a curled dog amid shoes was missed, and a suitcase prediction was unmatched to supplied labels. Image 49 has an unmatched dog prediction. Unmatched predictions may be false detections or missing annotations; counts alone cannot settle that. Box area does not establish physical proximity.

The tracker was exercised with synthetic unit sequences and the transport with generated video. No physical-phone or participant test was run here. End-to-end phone-to-speech latency is unmeasured. At one sampled frame per second, confirmation generally requires repeated samples plus inference, polling and speech. OCR/embedding work is now outside the object-detection worker; stale-analysis warnings still expose delayed detection. Multiple devices share one YOLO model and CPU/GPU. This is a prototype, not real-time navigation.

## Stage 4: physical phone checks you must perform

```powershell
.\.venv\Scripts\python.exe run.py --host 0.0.0.0 --cert certs/cert.pem --key certs/key.pem
```

Use your existing trusted HTTPS laptop address and access code. Hard-refresh the camera page to load new JavaScript. Keep your usual cane/mobility aid and a sighted helper; test stationary scenes first.

1. Start with a supported chair/person/bottle in each third of the rear-camera image. Expect a spoken label and camera-relative region after two analyses. Measure from showing the object to speech onset with a stopwatch; repeat ten times and record median/worst time.
2. Hold a scene for 30 seconds: no constant repetition; an ongoing track may remind after 20 seconds. Add a second central object and verify priority. Move slowly across regions and check region changes. Record duplicate/missed announcements.
3. Switch front/rear ten times on Android Chrome and iPhone Safari. Confirm the actual lens, selected label and lack of old-camera alerts. Left/right refer to the transmitted image, not travel direction; check front-camera mirroring explicitly.
4. Cover lens, show a smooth blank wall, induce motion blur and point at a bright lamp. Expect unusable or stale-analysis warnings. Disconnect Wi-Fi, stop server, revoke camera permission and reconnect. Verify audible loss warnings and recovery; unavailable OS speech must remain visibly reported.
5. Ask "What is in front of me?" and "Is it safe to walk?" with a visible chair. Both should mention observed objects; neither should authorize walking. Empty view must retain the exact unconfirmed-safety sentence. Test no-detection scenes containing a stair/curb: record missed hazards explicitly.
6. Ask and listen while alerts are active; verify no overlapping queue. Stop speech, disable automatic alerts, then re-enable. Lock/background the phone to document browser limitations. Check two devices, auth/logout, dashboard imports, memory search and delete history.

Record scene, phone/browser/lens, lighting, true objects, spoken labels/regions, missed/false alerts, duplicate count and stopwatch latency. Do not include personal captures in Git. Actual phone tests remain pending; do not claim them from unit-test success.

## Stage 5: optional free local models and datasets

Depth Anything V2 Small is a CPU candidate (about 24.8M parameters) producing relative depth: https://huggingface.co/depth-anything/Depth-Anything-V2-Small . Relative depth is not calibrated meters and can fail on transparent surfaces, textureless regions, thin obstacles and domain shifts. No depth model is installed or benchmarked in this change. With only ~4.3 GiB currently free and no measured depth latency, it is deliberately outside the continuous path. Before enabling one, benchmark lower-resolution inference alongside YOLO on the laptop and validate near/far ordering on consented scenes. A metric model still needs camera/domain validation; never convert normalized depth to arbitrary meters.

Gemma3:4b is an available local vision option; its Ollama tag lists a 3.4 GB download with image support: https://ollama.com/library/gemma3/tags . Runtime RAM exceeds weights and competes with Windows, browser and semantic search. On 16 GB total it may be practical after closing applications, with a small context, for occasional questions. Current free RAM makes it a poor continuous companion. CPU response latency is not measured here; allow seconds to tens of seconds or timeouts rather than promising a rate. No Ollama install/model download was performed. It can hallucinate objects/text and cannot certify path safety. Smaller Gemma3 1B/270M variants do not provide image input.

Optional after installing Ollama locally and freeing memory:

```powershell
ollama pull gemma3:4b
$env:VLM_BASE_URL='http://127.0.0.1:11434/v1'
$env:VLM_MODEL='gemma3:4b'
$env:ALLOW_REMOTE_AI='false'
.\.venv\Scripts\python.exe run.py --host 0.0.0.0 --cert certs/cert.pem --key certs/key.pem
```

Environment values apply to that terminal; no .env overwrite is needed. Benchmark actual question response using displayed latency. The existing client timeout is 45 seconds and failed/unsafe output falls back to object observations. Continuous alerts use YOLO, not this model.

Use a fixed documented COCO 2017 validation subset for supported-object evaluation, plus consented local phone obstacle sequences for the actual assistive task. https://cocodataset.org/#download and https://cocodataset.org/dataset/detection-eval.htm . Include explicit negatives, clutter, stairs, glass, curbs, low light and mobility-relevant misses; COCO does not cover all hazards. TextVQA remains appropriate for text questions. Cityscapes can supplement outdoor semantic scene evaluation (https://www.cityscapes-dataset.com/), but its segmentation annotations require a suitable segmentation pipeline or documented conversion, and street-car viewpoints differ from handheld phones.

Pretrained inference loads existing weights; evaluation compares predictions with held-out labels; training actually optimizes model weights on labelled training examples. Dashboard image import only stores/analyzes evidence. It never retrains YOLO. COCO8 is eight smoke-test images, not an adequate training set or accuracy benchmark. If actual training is required by the missing rubric, create/annotate a sufficiently varied consented obstacle dataset, split by recording/site to avoid leakage, train separately and evaluate on untouched sequences; CPU fine-tuning may be slow. Do not claim that training has been performed.

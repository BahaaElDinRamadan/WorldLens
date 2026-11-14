> Latest integration audit: [14 November 2026](docs/AI_INTEGRATION.md). Results below describe earlier verification and may differ from the current configuration.

# WorldLens comprehensive audit and improvement plan

Audit date: 6 November 2026 (Asia/Beirut). Scope: the current `WorldLens/` application only. This is an audit, not an implementation change or a certification of safety.

## 1. Executive summary

WorldLens is a substantial native Android, browser, and Python application with a coherent visual-memory pipeline. It is considerably more than a mobile-web prototype. The backend uses MySQL, not SQLite. Its strongest engineering choices include authenticated media, parameterized SQL, bounded processing queues, device/time filtering, generation checks, local inference options, explicit remote-AI opt-in, and conservative product/medication rules.

It is **not yet demonstrated to be submission-ready**. This audit ran **32 existing tests successfully in 6.06 seconds**, checked Python and JavaScript syntax, verified available OCR languages, and successfully transcribed one synthetic English sign using the real OCR executable. These results establish limited components, not an operational phone-to-answer system. A read-only connection to configured MySQL failed with `OperationalError 2003`. No database server or application was started to overcome that limitation.

The most urgent findings are:

1. **Unsupported safety language can pass the detailed-answer output filter.** A mocked model response saying that a passage is clear and free of danger was included in spoken output.
2. **Retention is fragile:** an exception terminates its background task, and file deletion occurs after database rows are committed as deleted, leaving no automatic retry record if unlink fails.
3. **A transient detector failure permanently poisons status** until warmup/restart, even after subsequent detection succeeds.
4. **Android ignores degraded assistance states**, so unavailable or unusable analysis can become silent loss of assistance.
5. **Memory quality is incomplete:** repeated frames are saved at the normal sampling interval, OCR is sampled at eight-second intervals, and ordinary spoken memory summaries omit capture age.
6. **The native transport differs from the stated protocol:** Android uses JPEG POSTs for both USB and HTTPS, while the browser implements WebRTC. The assignment names WebRTC, RTSP, or HLS.
7. Submission evidence is incomplete: no `.git` directory was found in the application or project root, team assignments remain placeholders, and existing evaluation results do not establish current answer accuracy or user feedback.

**Estimated evidence-backed completion/readiness: 42%**, calculated as 11.75 / 28 requirement points below. This deliberately discounts untested implementations and includes mandatory submission deliverables. It is not an estimate that only 42% of source code has been written, nor a predicted grade. The application has broad implementation coverage; physical and integration verification could materially increase this score without equivalent new coding effort.

No application source, configuration, installed dependency, model, APK, stored data, custom skill, or original ZIP was changed. Only this report and necessary temporary audit/test output were created.

## 2. Scope, evidence, and completion methodology

### Authoritative material and boundaries

- Application root: `C:/Users/ramad/Desktop/Soft/uni/MDIP/Project/WorldLens`.
- Request: the user's pasted audit instructions, read from the supplied attachment.
- Assignment: `C:/Users/ramad/Downloads/Project Multimedia Database and Image Processing 2026 - 2027.pdf`, two pages. Text was extracted with pypdf and both pages were rendered with PDFium and visually inspected. The project-root copy has the same SHA-256: `9d4eeb6db7af91a700615436de990a2c040d60946bb9b5a4456e35b8ff6ed47f`.
- Applied existing skills: project-auditor, multimedia-ai-reviewer, accessibility-ux-reviewer, integration-test-engineer, plus PDF reading guidance. None was rewritten. No applicable AGENTS.md was found in the searched project paths; `.pytest_cache` was access-restricted and excluded.
- `multiproj (2).zip` was neither opened for comparison nor modified. No older-version finding is attributed to this application.

### Review coverage

Read all authored Python modules in `server/`, all Python scripts in `scripts/`, all three test modules, `run.py`, both PowerShell launchers, all four Android Java classes, main manifest, main/debug network policies, Gradle build/settings/wrapper properties, all six client HTML/JS/CSS files, requirements files, pytest configuration, `.gitignore`, `.env.example`, README, Android setup, and the Markdown documentation. Reviewed the structure and selected contents of historical JSON/XML evaluation records. The wrapper launch script is generated tooling, not application logic.

Excluded from exhaustive content review: virtual environment/dependency source, Gradle caches and generated build products, model binaries, private certificates/keys, live media/database files, and the original ZIP. The APK and presentation were inventoried, not reverse-engineered or rendered; their content and correspondence to current source remain unverified. Configuration was read through `Settings` with only non-secret feature flags reported. Credentials and private captures were not printed.

All line references below are relative to `WorldLens/` and refer to the source inspected on the audit date. “Confirmed/static” means a reachable behavior follows from code; it is not a claim that the symptom was observed on the phone. “Reproduced” identifies an executed isolated check. Historical metrics are not current results.

### Scoring

The PDF gives no numeric grading weights. This audit groups repeated objectives/workflow descriptions into 28 equally weighted mandatory requirements, with bonuses excluded:

- 1.00: the requirement can be established by the evidence appropriate to it, without an identified gap.
- 0.75: meaningful real component execution, with important integration/generalization still unverified.
- 0.50: substantial implementation traced; runtime/user acceptance unverified or limited component tests only.
- 0.25: incomplete/defective implementation or incomplete deliverable evidence.
- 0.00: no verified deliverable or demonstration evidence.

Statuses are independent of scores: **Complete**, **Partial**, **Missing**, **Unverified**. In particular, Unverified does not mean absent. The no-face-recognition row is Complete for the inspected implementation, not a guarantee about every possible generative utterance. Only 1/28 rows is fully established at its stated scope. Total partial credit is 11.75/28 = **41.96%, rounded to 42%**. Equal weighting is transparent but subjective; a professor's actual weights should replace it when supplied.

## 3. Current architecture and technology stack

```text
Native Android Java
  Camera2 via WebRTC SDK -> I420/NV21 -> JPEG POST /api/usb/frame
  USB: ADB reverse + debug loopback HTTP; Wi-Fi: HTTPS API
  SpeechRecognizer -> question -> /api/ask -> Android TextToSpeech

Browser assistant
  getUserMedia -> send-only WebRTC -> aiortc -> received video
  browser speech recognition/synthesis; typed transcript alternative

FastAPI Service
  authentication -> per-device preview + ~1 Hz analysis sampling
  bounded queue (4), one detector worker -> quality/enhancement/YOLO
  JPEG on disk + MySQL metadata/text/objects/time/embedding
  separate OCR queue (2), sample >=8 seconds per device
  retrieval -> OCR / object guidance / local VLM / optional endpoint
  result + evidence IDs -> question history -> phone/browser
  retention task -> old rows and files; dashboard -> MJPEG + polling
```

The native `CameraStream` class does not establish an RTC peer: it uses the WebRTC SDK only for capture, then attaches `CameraPreview`. The dashboard stream is MJPEG, derived from incoming frames. This is a legitimate preview implementation, but it must not be described as proof that the Android phone transports WebRTC media.

Observed interpreter: Python 3.12.14, using existing `.venv/Scripts/python.exe`. Installed package metadata: FastAPI 0.162.0, aiortc 1.15.0, PyMySQL 1.2.3, Pillow 12.3.0, NumPy 2.5.4, pytest 9.2.0, Torch 2.11.0+cu128, Transformers 5.22.1, Ultralytics 8.4.202, sentence-transformers 5.7.0. Installed CUDA-tagged Torch does not establish GPU availability or measured inference performance.

Android source declares Java/native UI, minimum API 26, compile SDK 36, target SDK 35, versionCode 1/versionName 0.1; Android Gradle plugin 9.2.1, wrapper Gradle 9.4.1, WebRTC SDK 144.7559.15. These are manifest/build declarations, not a successful build result. No build was run and no replacement APK was generated.

Sanitized effective configuration: vision and semantic search enabled; local detail model configured and its directory exists; its config reports model_type `idefics3`; external VLM endpoint not configured; remote AI disabled; retention 10 minutes; maximum frames 1500. YOLO weights and semantic model directory exist. Tesseract reports `eng+fra+ara`. File existence and configuration do not prove loaded model correctness.

## 4. Professor's requirements compliance matrix

Page 1 contains objectives, the mobile/streaming and image/database requirements, and the safety boundary. Page 2 contains assistant/dashboard requirements, ground rules, the four-stage workflow, deliverables, and bonuses. No training, particular database vendor, detector brand, numeric FPS, or accuracy threshold is mandated. Native Android is an explicit user requirement; the PDF itself says accessible mobile app.

| ID | Requirement / PDF source | Status; score | Actual implementation evidence | Testing / remaining work |
|---|---|---|---|---|
| R01 | Live phone camera using WebRTC, RTSP, or HLS; p1 | Partial; .50 | `client/camera.js:startCamera`; `server/main.py:424 offer`; Android `CameraPreview.java:54` uses JPEG POST | Browser RTC exists; native path differs. No physical streaming test. Resolve native protocol compliance. |
| R02 | Accessible mobile app; p1 | Partial; .50 | Native `MainActivity.java` labels, headings, large buttons, typed input, RTL; browser semantic HTML | Native source is real. TalkBack, large fonts, permission flows unverified; F05/F11. |
| R03 | Listen to questions / STT; pp1-2 | Unverified; .50 | `MainActivity.java:460 dictate`; `client/camera.js:setupSpeech` | Recognition API wiring only; no physical microphone/provider accuracy test. |
| R04 | Short spoken answers / TTS; pp1-2 | Partial; .50 | `MainActivity.java:449 speak`; browser `speak` | Actual voices/onset unverified; uncertainty and age do not consistently survive speech. |
| R05 | Keep sharp, new, informative frames; p1 | Partial; .25 | `imaging.py:inspect/changed`; `main.py:79 process` | Gate test passes; repeated-frame reproduction fails intended novelty behavior. No explicit informativeness score. |
| R06 | Read signs/labels using OCR; p1 | Partial; .75 | `ocr.py:read_label`; `main.py:149 memory_worker`; `assistant.py:read_evidence` | Real synthetic English OCR passed. Three language packs found. Real signs, mixed scripts, passing signs unverified. |
| R07 | Spot objects in frames; p1 | Unverified; .50 | `analysis.py:61 analyze`, YOLOv8n local weights | Deterministic detector stubs pass; no fresh real-detector accuracy run. Sticky error defect. |
| R08 | Store image/text/objects/timestamps; p1 | Unverified; .50 | `database.py:10/38`, `main.py:79`; JPEG paths plus MySQL JSON | Actual MySQL connection failed. No round-trip/integrity test performed. |
| R09 | Search by time; p1 | Unverified; .50 | `database.py:57 frames`; `retrieval.py:9`; dashboard filters | SQL bounds and indexes defined in source; live schema not inspected. |
| R10 | Find frames by meaning / relevance; pp1-2 | Unverified; .50 | `retrieval.py:9`, `analysis.py:55 encode` | Text embeddings plus lexical score; no fresh held-out hit/recall measurement. |
| R11 | VLM generates short visual answer; p2 | Unverified; .50 | `assistant.py:103 answer`; `scene.py:93`; `local_vlm.py:41 infer` | Local Idefics3 config exists. Mocked rules tested; actual local generation not executed. TinyCLIP alternative is not generation. |
| R12 | Answers based only on camera evidence; p2 | Partial; .25 | Selected image snapshots `main.py:538`, prompt and OCR/product rules | Model-output safety gap; old memory age omitted; live OCR preview can lack retained evidence ID. |
| R13 | Admit uncertainty when evidence weak; pp1-2 | Partial; .50 | `UNCERTAIN`, empty/weak retrieval handling, scene/product policy | Policy/scene tests pass; `uncertain` metadata alone is not a spoken admission; F07/F10. |
| R14 | At least two of English/French/Arabic; p2 | Partial; .50 | `languages.py`, `assistant.py`, Android language/RTL controls | Packs and translated code exist; two-language physical speech/answer quality unverified; detailed path is English. |
| R15 | Dashboard live status; p2 | Unverified; .50 | `main.py:320 status`; `dashboard.js:refresh` | Static contract reviewed; browser runtime not exercised. |
| R16 | Stored-frame timeline; p2 | Unverified; .50 | `/api/frames`; `dashboard.js:showFrames` | Static evidence; no live DB-backed rendering check. |
| R17 | Past questions and answers; p2 | Unverified; .50 | `database.py:89/94`; `dashboard.js:showHistory` | History exists in design; evidence timestamps are rendered incorrectly, F09. |
| R18 | Display device live stream; p2 | Unverified; .50 | `/devices/{device}/preview`, MJPEG; dashboard live image | Neither native upload nor browser-to-server preview tested physically. |
| R19 | No face recognition; p2 | Complete at inspected scope; 1.00 | Object-category detection only; identity policy in `assistant.py:103`; no face embedding/identity pipeline found | Identity tests passed. Generative identity hallucination still requires negative testing; no identities should be collected. |
| R20 | Never assert an environment/passage is safe; p1 | Partial; .25 | Policy gates and output regexes | Existing tests pass selected phrases, but isolated paraphrase bypass reproduced (F01). |
| R21 | Helper, not cane/guide-dog replacement; p1 | Partial; .50 | README, browser boundary and safety replies | Native startup lacks equivalent prominent boundary/consent explanation. Preserve spoken caution. |
| R22 | Minimize storage and delete old frames; p2 | Partial; .25 | `main.py:168 retain`; `database.py:99 purge` | TTL/cap code exists; exception propagation reproduced with a stub; filesystem recovery gap. Actual deletion not run. |
| R23 | Test only with consenting people; p2 | Partial; .25 | Browser boundary; dataset/demo docs | No consented physical-session record found in reviewed evidence; native UI omits reminder. Consent remains a human practice, not a checkbox guarantee. |
| R24 | Code in Git repository with README; p2 | Partial; .25 | README exists; `.gitignore` exists | No `.git` in inspected project/application root; remote repository not verified. README incorrectly claims local Git included. |
| R25 | Short presentation: design, stack, built/learned; p2 | Unverified; .25 | `docs/World_Lens_Presentation.pptx` exists | Slides not rendered/content-reviewed; update against actual native/MySQL architecture and verified results. |
| R26 | Results: speed, search quality, accuracy, feedback; p2 | Partial; .25 | `scripts/evaluate.py`; historical JSON/XML; current component results below | Old two-case retrieval sample has null human accuracy; fresh phone timing, answer scoring, feedback absent. |
| R27 | Live demo and questions for every member; p2 | Unverified; .00 | `docs/DEMO_CHECKLIST.md` protocol | No observed rehearsal or member Q&A; checklist is not a completed demonstration. |
| R28 | Member leads, integration, named responsibilities; pp1-2 | Missing as completed deliverable; .00 | `docs/TEAM_RESPONSIBILITIES.md:7` | All four member entries say “To assign”; work log empty. Fill with actual contributions. |
| B01 | Unprompted warnings, e.g. closed door; p2 bonus | Partial; excluded | `obstacles.py:ObstacleTracker`; assistance polling | Tracker rules tested. General object cues exist; continuous closed-door classifier not implemented. |
| B02 | Improve blurry/dark images before analysis; p2 bonus; enhancement also p1 objective | Partial; excluded | `imaging.py:enhance`, OCR autocontrast/upscaling | Moderate-dark brightening exists. Very dark/blurred frames rejected; no deblurring. No measured real-world improvement. |

The Stream → Remember → Ask → Answer workflow spans R01–R14 and R18; it is not double-counted as an additional point. Its complete physical execution remains unverified.

## 5. Implemented feature inventory

| Component | Implemented capability | Important limit |
|---|---|---|
| Authentication | Shared code, random per-login cookies, 12-hour expiration, logout invalidation, failed-login throttle | Shared team trust boundary; not per-person authorization |
| API hardening | Device validation, upload/image bounds, same-host Origin check, CSP and no-store headers | No external security test; proxy scheme issue below |
| Browser capture | Camera choice, front/back switching, permission messages, ICE setup/timeout, send-only RTC | Actual lens/network recovery unverified |
| Native capture | Rear-camera preference, 640x480 at requested 15 FPS, JPEG upload at up to 4 Hz, one in-flight upload | No native front/back selector or RTC transport |
| Session lifecycle | Per-device generations, stale USB session rejection, stop/history endpoints, stale live-evidence checks | In-flight stop race needs regression coverage |
| Processing | Exposure/sharpness rejection, grayscale novelty signature, modest dark enhancement, detector positions/area | Novelty effectively bypassed at normal cadence; positions are image-relative |
| Visual memory | JPEG files, MySQL metadata/JSON embeddings, OCR enrichment, per-device/time filtering | Not image-vector search; mostly textless frames can be unsearchable by text |
| Answers | Live/recent/search, OCR reads, two-object overview, object finding, optional local/remote VLM, evidence IDs | Not a verified general scene reasoner |
| Guidance | English/French/Arabic object names, remembered sightings, same-session heading cues | No translation/displacement sensing, distance, occupancy or path model |
| Speech/UI | Android STT/TTS, hands-free commands, repeat/stop, typed input, large controls, RTL | Services/voices depend on phone; degraded states insufficiently announced |
| Dashboard | Device selection, MJPEG, frame metrics, timeline, OCR/labels, time/meaning filters, Q&A, import/export/delete | History is latest 50; timeline defaults to 40; no pagination; browser behavior unverified |
| Privacy | Local default, remote opt-in, automatic TTL/cap, history deletion, media auth, no native backup | Deletion failures, retained copies/exports, provider-specific speech behavior need attention |
| Tooling | Setup/download, diagnostics, evaluation, loopback RTC test, synthetic browser test, scene/detector smoke scripts | Several scripts mutate data or overwrite historical output and were not run |

## 6. Missing and incomplete functionality

Mandatory work is concentrated in verification and robustness rather than absent screens. Missing completed deliverables include member attribution and current physical/user/accuracy evidence. Native use of an assignment-listed streaming protocol needs resolution. New/ informative frame selection is incomplete, and sparse OCR cannot reliably support remembering every briefly passed sign. Reliable deletion recovery and comprehensive spoken uncertainty are incomplete.

Not required by the PDF: a particular AI model/vendor, custom training, native iOS, cloud hosting, a vector database, face recognition, metric depth, or guaranteed obstacle avoidance. These must not be invented as mandatory gaps. Native Android remains fundamental because the user explicitly requires it.

## 7. Confirmed defects and actionable findings

Complexity: Small = focused change and regression; Medium = several components or failure-state testing; Large = hardware/data/protocol integration. Estimates are relative effort, not promised dates. No Critical-severity exploit was demonstrated; High severity is used where essential behavior, privacy, or the stated safety boundary is affected.

### F01 — Detailed output permits unsupported passage-safety paraphrases

- **Severity / confidence:** High; reproduced with mocked generation, not observed real-model behavior.
- **Location:** `server/scene.py:141–149`, `server/assistant.py:26,157`; Android consumes `spoken_text` at `MainActivity.java:433`.
- **Trigger/evidence:** Stub local output `The passage is clear and free of danger.` for an ordinary description question. Returned speech: `Possible detail: The passage is clear and free of danger.` The local regex matches neither “passage is clear” nor “free of danger.” The remote filter is different and also is not an exhaustive semantic validator.
- **Root cause:** Safety depends on lexical deny lists and prompts; “Possible detail” does not neutralize an unsafe claim.
- **Recommendation/benefit:** Use a common structured output policy for both engines; only voice supported descriptive observations, reject navigation/safety conclusions, and retain uncertainty. Expand adversarial multilingual tests; do not claim a regex can certify arbitrary generation. This addresses a mandatory boundary.
- **Complexity / verification:** Medium. Inject paraphrases, prompt-like OCR, negative/positive safety language and ambiguous scenes across all answer routes; assert both display and speech abstain without suppressing legitimate quotations unnecessarily.

### F02 — A cleanup exception permanently stops retention

- **Severity / confidence:** High; exception propagation reproduced with AsyncMock in place of thread execution.
- **Location:** `server/main.py:168–186,260`; `server/database.py:99–110`.
- **Trigger/evidence:** Raise OSError from purge. `retain()` exits. There is no retry/supervisor or health field, and lifespan holds an unsupervised task until shutdown. Database outages have the same uncaught path.
- **Root cause:** Infinite-loop task assumes every purge succeeds. An access TTL check may hide expired records without physically removing them.
- **Recommendation/benefit:** Catch recoverable failures per iteration, retry with bounded backoff, expose last success/error and overdue cleanup, supervise the task. Restores enforceable retention.
- **Complexity / verification:** Medium. Fault-inject database and filesystem failures; restore availability; verify task stays alive, retries, deletes overdue material, and reports degraded health. Real deletion tests were not executed here.

### F03 — File deletion failures leave untracked private images

- **Severity / confidence:** High; confirmed/static failure ordering.
- **Location:** `server/database.py:99–120`, both `purge` and `clear_device`.
- **Trigger/evidence:** SQL deletes commit when `connect()` exits; only afterwards does `Path.unlink()` run. If the first unlink raises, remaining paths are neither deleted nor retained in SQL for the next cleanup.
- **Root cause:** No durable delete-pending state across database/filesystem boundaries.
- **Recommendation/benefit:** Retain deletion jobs/tombstones until each owned file is removed; add safe orphan reconciliation scoped to managed frame storage. Do not attempt to solve this merely by reversing operations, which creates a different missing-file inconsistency.
- **Complexity / verification:** Medium. Simulate locked/unwritable files, interruption after commit, and retry/restart with test-owned media. Ensure no user dataset/source file is touched.

### F04 — Transient detection errors never clear

- **Severity / confidence:** High; reproduced in memory.
- **Location:** `server/analysis.py:70–76`; `server/main.py:91–94,331–332`.
- **Trigger/evidence:** Detector raises once, then returns a successful empty result. `status['objects']` remains `detection error: RuntimeError`. `process()` continues setting `analysis error`, and assistance remains unavailable.
- **Root cause:** Success does not restore ready state; availability is encoded as a sticky descriptive string.
- **Recommendation/benefit:** Separate model-loaded state, latest inference outcome, and last error; clear transient failure on successful inference. Apply the same pattern to OCR status.
- **Complexity / verification:** Small. Failure → success → actual detections test must restore assistance and live evidence; retain diagnostic history separately.

### F05 — Native app silently drops assistance degradation

- **Severity / confidence:** High; confirmed/static.
- **Location:** `MainActivity.java:386–412`, especially line 396; `server/main.py:326–336`.
- **Trigger/evidence:** Backend returns disconnected, waiting, unusable, or unavailable with explanatory text. Android returns without displaying or voicing that text; network exceptions are also swallowed. Camera upload errors only update a normal TextView.
- **Root cause:** Poller consumes only active events; no accessible state-transition channel.
- **Recommendation/benefit:** Display and announce localized degradation once per transition, with a cooldown/recovery message and coordination with recognition, TTS and TalkBack. A blind user needs to distinguish silence from functioning assistance.
- **Complexity / verification:** Medium. Mock state transitions then test lens cover, stopped backend, Wi-Fi loss and detector failure on a physical phone; check audible recovery and no repetitive error loop.

### F06 — Normal sampling defeats duplicate suppression

- **Severity / confidence:** Medium; reproduced in memory with filesystem/database writes stubbed.
- **Location:** `main.py:85`, sampling at `218–220` and `418–420`; `imaging.py:changed`.
- **Trigger/evidence:** Process the same accepted image at timestamps 100, 101 and 102. Three inserts occur. The only unchanged-frame rejection requires elapsed time `<1`, but both capture paths sample at intervals `>=1`.
- **Root cause:** One-second refresh allowance coincides with the analysis cadence. It may intentionally keep tracking fresh, but it does not minimize persistent memory.
- **Recommendation/benefit:** Separate continuous detection/alert refresh from persistent-memory selection; retain novelty/information gains and a longer heartbeat. Reduces duplicate JPEGs, embeddings and retention pressure without starving alerts.
- **Complexity / verification:** Medium. Repeat a scene for 30 seconds, introduce a brief new sign, and verify limited storage while timely alert confirmation remains intact.

### F07 — Stored-scene summaries omit age in spoken output

- **Severity / confidence:** High; reproduced component behavior with reachable recent/search callers.
- **Location:** `assistant.py:80–100,115–121`; `main.py:528–545`; Android `MainActivity.java:433–435`.
- **Trigger/evidence:** A frame with an old timestamp and chair detection returns `A chair on the left.` for `What is here?`. Recent/search routes pass retained frames to this same method, which does not include their capture age. The 1970 timestamp used in the isolated test proves timestamp non-use, not that the API accepts arbitrarily expired frames.
- **Root cause:** Answer code lacks explicit temporal scope except specialized guidance/remote prompts; `uncertain=true` is metadata, not spoken text.
- **Recommendation/benefit:** Pass scope and evidence age into rendering; speak “In a frame from …” for memory and uncertainty when applicable. Avoid suggesting an old object remains beside the user.
- **Complexity / verification:** Small-to-Medium. Contrast current and 40-second-old retained scenes in all languages; check actual spoken string and history.

### F08 — Background OCR can miss the sign the user just passed

- **Severity / confidence:** High for the core memory use case; confirmed/static scheduling limitation, frequency unmeasured.
- **Location:** `main.py:138–140,149–163`; `analysis.py:65`; `retrieval.py:15–26`.
- **Trigger/evidence:** Camera analysis uses `fast=True`, skipping OCR; a retained frame is queued for OCR no more than once every eight seconds per device. A sign visible between these samples may never gain searchable text. On-demand OCR uses selected evidence and cannot recover a frame already missed by semantic retrieval.
- **Root cause:** Time-only OCR sampling, bounded best-effort queue and text-dependent retrieval.
- **Recommendation/benefit:** Prioritize newly visible text/novel scenes, maintain explicit OCR-pending/failed state, and permit bounded retrospective OCR candidates. Preserve the independent detector lane. This improves “what did that sign say?” memory.
- **Complexity / verification:** Medium. Controlled sign appearances lasting 1–3 seconds, independent transcriptions and time labels, concurrent device load; score memory hit rate and OCR latency.

### F09 — History labels evidence with question time

- **Severity / confidence:** Medium; confirmed/static contract defect.
- **Location:** `client/dashboard.js:37`; `client/common.js:evidenceLinks`; `database.py:89`.
- **Trigger/evidence:** History creates each frame link with `ts:q.ts`; helper alt text says “Evidence captured …”. A question about an older image is therefore assigned a false image-capture time.
- **Root cause:** History stores only frame IDs and the client substitutes question timestamp for missing frame metadata.
- **Recommendation/benefit:** Return retained frame timestamps or say “Evidence for question asked …”; explicitly show expired evidence. Restores provenance and avoids misleading screen-reader text.
- **Complexity / verification:** Small. Ask about an older frame; compare timeline capture time, question time, and link accessible name.

### F10 — Spoken detail drops important qualifiers

- **Severity / confidence:** Medium; confirmed/static.
- **Location:** `scene.py:132–134,149–153`; `MainActivity.java:433`; browser `camera.js` answer handler.
- **Trigger/evidence:** Door display includes unverified assessment and passage-safety uncertainty; Android speaks only “Door appears open.” Reflection caveats appended to full text are not appended to `spoken_text`. Browser instead reads full `text`, producing inconsistent experiences.
- **Root cause:** Display and speech policies are maintained separately.
- **Recommendation/benefit:** Build concise speech from the same evidence/uncertainty structure; preserve essential age and safety limitations while avoiding unnecessary repetition.
- **Complexity / verification:** Small. Snapshot both fields for door/glass/medicine/memory cases; then verify native speech duration and clarity with users.

### F11 — Native consent/boundary and accessible failure feedback are incomplete

- **Severity / confidence:** Medium; confirmed source omission, TalkBack impact unverified.
- **Location:** `MainActivity.java:72–80,142,284–294,321,354,452,463,495,521`.
- **Trigger/evidence:** Native startup explains connection and stop commands but omits the browser's consent/mobility-aid boundary. Error/status updates are ordinary `setText`; there is no status live-region configuration, although start success explicitly announces and focuses the speech button. Several errors remain English after language switching.
- **Recommendation/benefit:** Add concise localized consent/retention/boundary information and accessible state announcements. Preserve focus and typed recovery when speech fails. Do not continuously announce counters.
- **Complexity / verification:** Medium. TalkBack and large-font tests for permission denial, missing voices, connect failure and language change; inspect announcement order and input preservation.

### F12 — Native streaming and setup documentation disagree

- **Severity / confidence:** High for assignment compliance; confirmed/static.
- **Location:** `CameraStream.java:25–41`; `CameraPreview.java:54–57`; `ANDROID_SETUP.md:24`; `README.md:202`.
- **Evidence:** There is no PeerConnection/offer/ICE negotiation in the native transport. HTTPS does not select a different implementation. The browser does use WebRTC. README's broad “not a native … package” statement is obsolete.
- **Recommendation/benefit:** Correct docs immediately when changes are approved; either implement native WebRTC using the existing server contract or explicitly obtain acceptance of JPEG-over-HTTPS for the native demonstration. Do not silently equate a capture SDK with a streaming protocol.
- **Complexity / verification:** Documentation Small; native RTC Medium-to-Large. Test actual signaling/media plus USB/Wi-Fi, failure/reconnect and shutdown on the phone.

### F13 — Submission documentation and evidence are stale/incomplete

- **Severity / confidence:** Medium technically; P0 submission work because deliverables are mandatory.
- **Locations:** `README.md:172,194,200,202,206`; `docs/DETAILED_UNDERSTANDING.md:11–15`; `docs/TEAM_RESPONSIBILITIES.md:7–10`; historical evaluation JSON/XML.
- **Evidence:** README references absent `TEST_RESULTS.md` and `java/`, says search uses 500 frames although retrieval requests no limit, and claims a local Git repository not present in inspected roots. Detailed docs still describe SQLite, CPU-only per-question workers and 96 tokens/90 seconds; code uses MySQL, reusable spawned worker, device selection, 48 tokens/45 seconds. Model decision JSON says disabled/incomplete while effective configuration enables a local Idefics3 model. This does not prove that model successfully loads. Team names and work log remain blank.
- **Recommendation/benefit:** Publish one dated architecture/setup/test source of truth, retain historical reports explicitly marked historical, link actual Git evidence, fill real contributions, and review slides. Makes the submission defensible and reproducible.
- **Complexity / verification:** Small-to-Medium. Check every command/link/file, audit settings without secrets, reconcile slides against source, and have each member explain their work.

## 8. Security, privacy, and accessibility assessment

### Verified design strengths

The protected router includes media, preview, frames, questions, imports and mutations. Session cookies are random rather than the access code; comparisons use `compare_digest`; authentication errors and upload/device validation are present. Database values use SQL parameters. UI inserts OCR/answers using `textContent`, reducing direct HTML injection exposure. Local model files load with `local_files_only=True` and `trust_remote_code=False`. Remote frames require explicit configuration and opt-in. Native release networking disallows cleartext, with debug loopback exception; application backup is disabled. No face recognition subsystem was found.

These are source findings; the auth/SQL/media integration tests were not run this audit. The shared code intentionally permits any authenticated team client to inspect/control any device. README documents that limitation; do not describe it as per-user privacy or an authorization bypass relative to its stated design.

### Additional risks requiring targeted verification

| Risk | Evidence and confidence | Impact; proposed control; validation |
|---|---|---|
| RISK01: TLS gateway loses backend scheme | `scripts/wifi_gateway.py:64` relays raw decrypted HTTP to loopback; `main.py:308` chooses Secure from backend scheme. Confirmed code path; browser cookie not captured | LAN TLS remains encrypted, but backend likely emits cookie without Secure. Medium. Make proxy trust/scheme explicit or enforce secure cookies for the TLS deployment. Inspect Set-Cookie through gateway; preserve debug loopback behavior. |
| RISK02: stop/restart during in-flight analysis | `worker` checks generation only before `to_thread(process)`; `stop_peer` changes generation without `work_lock`; `process` mutates tracker and saves before return | Medium/High suspected race, not executed. Old in-flight work may write after stop or recreate tracking. History deletion waits for work lock and clears data, so do not equate ordinary stop with deletion failure. Use barrier-driven regressions and separate analysis result from generation-checked commit. |
| RISK03: startup worker can die before ready | `analysis.py:24–29` catches ImportError only; `compute.py` can raise ValueError/RuntimeError for invalid/unavailable requested device; `main.py:128` has no warmup exception handler | Medium static failure path; current GPU not tested. Report explicit degraded startup rather than permanent “loading”; validate forced invalid/CPU/CUDA cases offline. |
| RISK04: long MySQL operations hold work | `database.py:14` sets connect_timeout only; work/retention uses global lock | Medium suspected operational risk. Configure read/write time budgets and failure handling; measure outage recovery with disposable data. No live stall was injected. |
| RISK05: generated identity/instruction hallucinations | Identity input regex and prompts exist, but arbitrary generated identities are not structurally validated; local prompt lacks remote prompt's explicit treatment of OCR/question as untrusted | High potential policy risk, not an observed real-model incident. Adversarial negative set and constrained answer schema before broader deployment. |
| RISK06: native session does not renew | `CameraPreview` keeps one USB session, reports upload failures without restarting it; backend removes stale USB sessions after inactivity; API cookie expires after 12 hours | Medium confirmed recovery limitation, physical impact unverified. A prolonged loss can require manual stop/start. Add bounded reauthentication/reconnect with generation protection; test server restart/Wi-Fi loss. |
| RISK07: private key packaging | `certs/wifi` contains CA/server private-key filenames; `.gitignore` excludes certs but manual ZIP packaging may not | High if distributed, no evidence of disclosure. Use explicit submission allowlist; never distribute private keys, `.env`, access codes or personal data. No key contents were read. |

Accessibility is promising at source level: native label associations, headings, 56dp button minimums, 80dp speech button, RTL; browser labels/landmarks/live regions/focus outlines and responsive CSS. No WCAG or Android accessibility conformance is claimed. Contrast was not measured, and TalkBack/keyboard/font scaling was not exercised. Dashboard replacement of whole galleries/history and rebuilding select options every four seconds (`dashboard.js:17,32,49`) merits a focused test for lost focus or interrupted screen-reader navigation. Treat that as a suspected UX risk until exercised.

## 9. Native Android assessment

`MainActivity`, `Api`, `CameraStream`, and `CameraPreview` form a genuine native Java application, not a WebView wrapper. Permissions include Internet, camera, microphone and network state; recognizer/TTS service queries exist. Camera and speech permission results are handled. Capture stops in `onStop`; recognizer/TTS/executors are released on destruction. Capture uses a dedicated executor, questions another, and alerts a scheduled executor. Generation/session checks suppress many stale UI callbacks. JPEG sender permits one outstanding frame, limiting backlog.

Limitations: rear camera is selected automatically with no native switch UI; no evidence thumbnails/time selectors/history deletion screen are exposed natively; camera/session failures do not automatically reconnect; offline speech is a preference, not a verified guarantee; there is no user-facing disclosure equivalent to the browser's possible online recognition notice. These are capability/UX gaps, not all mandatory features. Rotation/background recreation intentionally stops capture; state restoration, battery use, thermal behavior, camera orientation and heading accuracy require phone tests.

API payloads inspected match backend fields for login, USB session/frame/stop, ask and assistance. The native API expects JSON objects, which matches the endpoints it calls; it does not call the array-returning frame/device endpoints. Errors reduce backend detail to HTTP code/path, making 409/429 recovery hard to understand.

`WorldLens-Tester.apk` SHA-256: `375ef44e510e607fd6695512dc0d09a19efd7639872dc9dabd900c2781d38b66`. No connected-device inventory, installed-package version/hash, certificate inspection, APK install, Gradle build or physical interaction was performed. Therefore no claim is made that the installed phone app matches this APK or source. Record build commit/version, APK hash, installed package version and signing certificate before the final demo; this audit did not generate a new APK.

## 10. Backend and database assessment

MySQL is authoritative. `frames` stores ID/device/time/path/OCR/objects/quality/brightness/enhanced/text/embedding/source; `questions` stores question/language/mode/answer/evidence IDs/engine/latency/uncertainty. Defined indexes cover device/time and global time. JSON and utf8mb4 are suitable for mixed scripts. Image content lives on disk, referenced from SQL; this is a multimedia database architecture, not SQL image blobs.

Search loads all retained frames for the selected device/window and computes lexical/cosine scores in Python. It is O(n) in retained frame count, bounded operationally by the global 1500-frame cap if retention works. No vector index, connection pool or batched query embedding cache exists. Do not add a vector database before measuring this small dataset; better selection and fewer duplicate frames are likely higher-value work.

The single work lock protects generation-sensitive updates and retention; global ask lock returns 429 for overlapping questions across all devices. The six-device cap is a demo guard, not evidence of six-device throughput. Imported image processing holds work_lock during OCR/model work. Each database operation opens a new connection. These design choices simplify correctness but need concurrency measurements before claiming smooth multi-device use.

Frame insert rolls back its newly written JPEG on SQL failure, a useful safeguard. Question evidence IDs are JSON references without foreign keys; retained questions can outlive referenced frames under frame-count eviction. Display expired evidence honestly rather than treating broken image links as unexplained errors. File reads for answer snapshots happen synchronously under the event-loop lock (`main.py:538`); with three small local images the impact may be modest, but it is unmeasured.

Read-only schema inspection was attempted with `START TRANSACTION READ ONLY`, then planned version/table/index queries; connection failed before any SQL ran. Database availability/integrity cannot be inferred from source definitions.

## 11. Computer vision, OCR, retrieval and AI assessment

Frame quality uses grayscale Laplacian variance on a thumbnail, mean brightness, and a 24x24 grayscale difference signature. Thresholds are heuristics; blank but readable signs, low-texture walls, motion, noise and camera shifts need labelled tests. Quality is measured before enhancement. Enhancement brightens moderately dark accepted images and applies autocontrast; it does not restore lost detail. Background OCR receives a copy of the original sampled image, rather than the stored brightness-enhanced image, although `read_label` separately performs autocontrast.

YOLOv8n detection threshold is .45; object positions are box-center thirds and area ratios. They are not distance or collision measurements. The documented 80-class set excludes doors/windows/mirrors/stairs; closed-door bonus warnings cannot be claimed from generic object alerts. IoU tracking confirms repeated observations and suppresses repeated cues; tested synthetic tracks do not measure missed hazards in real motion.

Real OCR check: a locally drawn `EXIT ROOM 204` sign, Arial 56 at 1000x300, produced exactly `EXIT ROOM 204` with `ready: eng+fra+ara`. This is one synthetic English example, not French/Arabic accuracy, confidence calibration, CER, or real-label robustness. Language pack discovery is not language proficiency validation.

Semantic retrieval embeds OCR plus detector labels, not pixels. A frame with no detected labels or OCR has no meaningful text embedding. Lexical overlap is simple token overlap with no stop-word/query intent treatment; unrelated frames may pass thresholds through generic terms. Cross-language matching depends on the loaded encoder. Current `.20` semantic/.08 lexical thresholds and cosine scores are not calibrated probabilities. Measure recall@3, hit@3, false retrieval and abstention on independent relevance labels.

Local generative inference uses cached model loading in a spawned worker, four Torch threads, float32, a 512-pixel processing size and 48 generated tokens. Timeout is 45 seconds. **Timeout handling was explicitly checked and is correct at the tested boundary:** TimeoutError subclasses OSError, so the handler closes/terminates the worker and raises RuntimeError for fallback. An initial audit suspicion of stale responses after timeout was disproved and is not a finding. TinyCLIP is an alternate relative candidate matcher and reloads its model each call (`local_vlm.py:64–69`); cache it only if that branch is actually used and benchmarked. Current config identifies Idefics3, not TinyCLIP.

Product rules derive water/perfume/deodorant from recognized text and leave contents uncertain; medication rules bypass appearance-based generation. These are good boundaries. They do not associate a label with a particular object in a cluttered frame, and language coverage is uneven: many specialized patterns and detailed output are English. Prompting and output filters reduce risk, not establish factual accuracy.

## 12. Web dashboard and mobile-browser assessment

The dashboard implements live MJPEG, status, device selection, time/semantic filters, frame OCR/object/quality metadata, Q&A with evidence, dataset import, JSON export and confirmed history deletion. No dynamic HTML interpolation of recognized text was found. Native and browser paths share the server, but browser speech/RTC behavior cannot stand in for native Android verification.

Important limits: history shows the latest 50 questions; timeline defaults to 40 frames, with no pagination; time controls filter frames/questions submitted for answering but not the historical question list. These are product limitations, not necessarily assignment failures. Gallery updates can replace focused links. A settled preview connection may need retry behavior tested under temporary network failure. Browser alerts are explicitly English, independent of selected answer language. Answer `dir` changes for Arabic but language metadata/whole-interface localization are not comprehensive.

Static CSS provides mobile breakpoints and focus styles; no visual/runtime responsive or screen-reader check was completed. Existing `check_ui.py` uses synthetic camera/mocked RTC and disposable MySQL, so it was not run under the no-data-mutation restriction. Its existence is not proof of live browser/phone operation.

## 13. Actual tests, commands, outcomes and exclusions

### Executed existing tests

Working directory: `WorldLens`. To suppress bytecode/cache output and unrelated plugin loading, the audit used process-local environment flags:

```powershell
$env:PYTHONDONTWRITEBYTECODE='1'
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'
& ./.venv/Scripts/python.exe -B -m pytest -p no:cacheprovider -q `
  tests/test_scene.py `
  tests/test_project.py::test_policy_gate `
  tests/test_project.py::test_bad_quality_and_duplicate_detection `
  tests/test_project.py::test_remote_ai_requires_optin `
  tests/test_project.py::test_model_output_guard `
  tests/test_obstacles.py::test_positions_and_no_distance_claim `
  tests/test_obstacles.py::test_confirmation_cooldown_priority_and_expiry `
  tests/test_obstacles.py::test_grounded_safety_observation `
  tests/test_obstacles.py::test_identity_and_safety_combination_keeps_identity_boundary `
  tests/test_obstacles.py::test_side_chair_is_quiet_until_requested_and_stationary_cue_does_not_repeat
```

| Test group / procedure | Expected | Actual | Status / scope |
|---|---|---|---|
| `test_scene.py`, 18 parametrized cases | Product/door/medicine boundaries, fast path and embedding cache, grounded fallback | 18 passed | Pass; OCR/generation/detection are stubbed in relevant cases |
| Four selected `test_project` functions, 9 parametrized cases | Policy, basic quality/duplicate predicate, remote opt-in, invalid model-output fallback | 9 passed | Pass; no DB fixture invoked; endpoint output mocked |
| Five selected `test_obstacles` cases | Positions, tracking/cooldown, identity precedence and safety observation | 5 passed | Pass; synthetic objects, no physical obstacles |
| Combined pytest run | All selected tests succeed | **32 passed in 6.06s**, exit 0 | Pass; not full integration suite |
| Python AST parsing | All authored Python parses | 32 files parsed successfully | Pass; no module execution or compile/build guarantee |
| Node `--check client/camera.js`, `dashboard.js`, `common.js` | Valid JavaScript syntax | All returned without syntax errors | Pass; no browser execution |
| `python -B scripts/doctor.py` | Sanitized environment/readiness inventory | Packages/weights/directories found; OCR eng+fra+ara; local vision + OCR; expected certs/cert.pem and key.pem absent | Pass as diagnostic; actual certs/wifi path exists, so missing legacy filenames alone do not prove TLS broken |
| Real `read_label` on synthetic English sign | EXIT and 204 recognized | Exact text `EXIT ROOM 204` | Pass, one synthetic image only |
| Read-only PyMySQL connect, 3s connect/read/write limits | Connect, then inspect version/tables/indexes without writes | `OperationalError 2003` before SQL | Fail: configured DB unreachable from audit context; no schema inspection |
| VisionWorker timeout with mocked process/pipe | Terminate and clear timed-out worker | terminate called once, process cleared | Pass; disproves initial timeout concern |
| Detector error then successful empty detection | Status recovers | Still `detection error: RuntimeError` | Fail; F04 reproduced |
| Same image at 100,101,102, save/DB mocked | Novelty would suppress persistent duplicates | Three inserts | Fail against useful/new-frame objective; F06 |
| Unsafe local output injected via mocked `local_model` | No unsupported safety statement in speech | Statement passed in `spoken_text` | Fail; F01, not a real model hallucination measurement |
| Old-frame overview, local inference disabled | Memory age represented in spoken answer | `A chair on the left.` with generic notice | Fail for temporal provenance; F07 |
| Purge error via AsyncMock replacing to_thread | Retention survives recoverable error | OSError propagated out of coroutine | Fail; F02, no real filesystem/DB mutation |

The helper inventory script initially constructed a parent path from `Path('.')`, failed locating the project-root PDF, and was rerun with `Path.cwd()` successfully; this is an audit-helper error, not an application defect. Two multiline diagnostic invocations produced no result and were interrupted. A later combined reproduction printed F04/F06/F01 results but stalled entering its threaded retention check and was interrupted; retention was then reproduced separately with an AsyncMock and the old-frame check separately. No pass is assigned to interrupted portions. A first timeout probe expected TimeoutError and instead received the correct wrapped RuntimeError; the corrected test passed.

### Not executed

| Test/procedure | Expected eventual verification | Status and reason |
|---|---|---|
| Full `pytest -q`, all app/client fixtures | Auth, CRUD, Unicode, retention, isolation, USB, loopback RTC | Not Executed. `server/testing.py:15,21` creates/drops schemas; request prohibits database alteration/deletion. MySQL also unreachable. |
| `test_real_webrtc_video_ingestion` | Real loopback SDP/ICE/media decode with synthetic video | Not Executed; same database fixture. Would still not prove phone transport. |
| `scripts/check_ui.py` | Synthetic browser flows/responsiveness | Not Executed; creates disposable schema and imports/deletes data; no dependency installation allowed. |
| `scripts/evaluate.py`, `import_dataset.py` | Current retrieval/latency/answer evidence | Not Executed; writes into live application storage/question history. |
| `verify_models.py`, `benchmark_scene.py`, `benchmark_obstacles.py` | Real model smoke outputs/timings | Not Executed; overwrite existing report paths and/or initialize substantial model state. No current detector/VLM accuracy claimed. |
| Setup/download/fetch scripts | Model/dataset provisioning | Not Executed; writes/downloads outside audit scope. |
| Live FastAPI startup / retention / clear-history | Runtime integration and actual cleanup | Not Executed; startup prepares storage/schema and launches automatic deletion. |
| Gradle assemble/install | Compile/APK compatibility | Not Executed; user prohibits replacement APK; no build changes/downloads. |
| Android hardware and installed APK comparison | Camera, mic, TTS, TLS, lifecycle, permissions, recovery | Not Executed; no physical-device interaction/installed-package inspection. |
| Multi-device real end-to-end workflow | Independent capture/search/answers under load | Not Executed; depends on authorized isolated DB/runtime and devices. |
| TalkBack/browser screen reader/visual UX | Focus, announcements, contrast, scaling, RTL | Not Executed; static assessment only. |
| French/Arabic OCR/STT/TTS quality, actual semantic/VLM accuracy | Independent labelled multilingual performance | Not Executed; language packs/code are insufficient evidence. |

### Historical evidence

`docs/automated-tests.xml` records 22 tests with zero failures, dated 28 October 2026 on a different host; it was not regenerated. `docs/ASSISTANCE_STAGES.md` reports another historical 29-test run and detector smoke timings. `docs/example-evaluation-results.json` contains two cases, hit@3=1, and null human accuracy/comments. `docs/test-environment.json` describes Linux CPU packages, not this Windows source/environment observation. These are useful provenance but cannot be merged into the current 32-pass result or treated as current hardware/accuracy evidence.

## 14. Performance and reliability findings

No fresh end-to-end latency, FPS, battery, GPU throughput, search quality or model accuracy benchmark was measured. The 6.06-second figure is test-suite elapsed time only. Code-derived limits are not measurements:

- Native JPEG sending: minimum 250 ms spacing, one in flight; actual rate falls with encoding/network delays.
- Browser preview preparation: at most every .2 seconds; analysis sampling at most every second per device.
- Analysis queue: 4, one worker; OCR queue: 2, one worker; OCR selection at least 8 seconds apart per device.
- Alert confirmation: two matching observations; overall cooldown four seconds; neither establishes realtime collision avoidance.
- One global question at a time; remote VLM timeout 45 seconds, local worker timeout 45 seconds, OCR read_label timeout 8 seconds. Native ordinary API read timeout 60 seconds. Combined/queued work needs end-to-end timeout tests.
- Global cap 1500 frames and default 10-minute retention, cleanup every 30 seconds if healthy. Six devices at one saved frame/second could produce 3600 frames in ten minutes before eviction; this arithmetic shows the cap can shorten effective memory, not observed throughput.
- Model startup and inference compete for CPU/GPU/RAM; persistent generative model caching differs from old CPU-only reload documentation. Do not optimize from those stale measurements.

Highest-value performance work: persist fewer duplicates, prioritize useful OCR, recover inference failures, then measure queue age and question/speech latency. Avoid replacing frameworks or adding a vector service before profiling.

## 15. Recommended improvements and realistic feature additions

| Recommendation | Why it fits existing architecture | Benefit / limitation |
|---|---|---|
| Shared evidence/speech response structure | Existing text, spoken_text, notice, timestamps and evidence IDs already exist | Consistent age, uncertainty and source attribution across Android/browser |
| Text-aware memory scheduling | Existing separate OCR queue and quality signatures | Better brief-sign recall without blocking detection; validate selection independently |
| Health and retention diagnostics | Existing `/status` and native assistance polling | Expose last successful analysis/cleanup, queue age and recovery; avoid overwhelming users |
| Native reconnect state machine | Existing generation/session API and single-flight sender | Recover network/session expiry without old-camera leakage |
| Exportable evaluation/session summary | Existing question JSON export and scripts | Reproducible demo evidence with device/build/model metadata and human scoring |
| Optional closed-door observation bonus | Existing experimental door-state request path | Could support conservative proactive observations after validation; YOLO alone cannot supply it |
| OCR orientation/region trials | Existing Pillow/Tesseract pipeline | Improve signage/label readability; benchmark before adding every preprocessing variant |
| Better timeline navigation/expired evidence | Existing frame IDs and filters | Keyboard/screen-reader stability and honest evidence lifecycle |

Do not add face recognition, safety guarantees, arbitrary depth-to-meter conversion, medication dosing, or an unvalidated “clear path” feature. Broad new detection/training/depth projects are lower priority than completing the current demonstrable workflow. No feature above was implemented.

## 16. Prioritized P0–P3 roadmap

Order within each stage reflects dependencies. All work below requires a later implementation phase; this audit stops at recommendations.

| Order / priority | Component/files; proposed change and reason | Benefit; complexity | Dependencies / regression risks | Validation strategy |
|---|---|---|---|---|
| 1 / P0 | `assistant.py`, `scene.py`, clients: F01/F07/F10 shared evidence, safety and speech policy | Mandatory grounded/uncertain output; Medium | Agree supported observations; risk over-refusal or excessively long speech | Mock adversarial outputs in 3 languages, compare display/speech, then consented physical scenes |
| 2 / P0 | `database.py`, `main.py`: F02/F03 durable cleanup/retry/health | Reliable mandatory deletion; Medium | Disposable storage authorization needed; risk accidental deletion or orphan rows | Locked-file/DB outage/restart tests against strictly test-owned schema/files |
| 3 / P0 | Android camera classes + `main.py` and setup docs: F12 resolve native protocol compliance | Demonstrable required streaming; Medium-to-Large | Retain tested fallback if approved; risk ICE/TLS/lifecycle regressions | Real phone RTC negotiation/media plus USB/Wi-Fi failure and stop tests |
| 4 / P0 | README, responsibilities, presentation, evaluation records: F13 deliverable completion | Defensible submission; Small-to-Medium | Actual member input, Git location, physical results; risk presenting historical data as current | Verify links/commit/build hashes, fill real names, review slides and rehearse Q&A |
| 5 / P1 | `analysis.py`, `compute.py`, worker health: F04/RISK03 recovery | Restores essential analysis after transient failures; Small-to-Medium | Preserve detailed errors; risk masking persistent faults | Failure-success sequences; missing model/CPU/CUDA config tests |
| 6 / P1 | `MainActivity.java`, `CameraPreview.java`, `Api.java`: F05/F11/RISK06 state feedback and reconnect | Accessible reliable use; Medium | Shared response policy and transport; risk speech loops/stale reconnect | TalkBack, permissions, network loss, missing voice, reauth, language and lifecycle matrix |
| 7 / P1 | `main.py`, `imaging.py`, `ocr.py`, `retrieval.py`: F06/F08 memory selection | Useful memory, lower load; Medium | Separate detection freshness from storage; risk missed scene changes | Controlled repeated/new/brief-sign sequences; recall/latency/storage counts |
| 8 / P1 | `main.py` lifecycle and `database.py` I/O: RISK02/RISK04 | Prevent stale writes and long stalls; Medium | Isolated integration setup; risk deadlock/starvation | Barrier-controlled stop/restart/delete races, query timeout/recovery, two-device tests |
| 9 / P1 | `wifi_gateway.py`, login/config, submission packaging | Secure cookie semantics and private artifact separation; Small-to-Medium | Distinguish debug loopback/TLS; risk breaking USB login | Inspect actual TLS cookie flags, certificate trust and clean submission allowlist |
| 10 / P1 | `scripts/evaluate.py`, tests, docs: independent perception/retrieval/answer evaluation | Honest accuracy and speed evidence; Medium | Consented labelled data and working isolated runtime; risk data leakage | Split by recording/site/product, report denominators, abstention, cold/warm p50/p95 and user feedback |
| 11 / P2 | `dashboard.js`, history API, HTML: F09 and stable timeline navigation | Correct provenance and accessible inspection; Small-to-Medium | Evidence metadata/expiry contract; risk API compatibility | Older-frame question timestamps, expired evidence, keyboard focus across refresh |
| 12 / P2 | Scene/OCR/alert scheduler: optional door and text-priority bonus | More useful demonstrations; Medium-to-Large | P0 safety policy and labelled validation; risk extra latency/false alerts | Glass/reflection/occlusion negatives, alert load and abstention; no route-safety wording |
| 13 / P2 | Native options/localization, browser language metadata | Broader multilingual and camera control UX; Medium | Physical lens/voice support; risk layout/recognition regressions | Arabic RTL, long French labels, large fonts, front/back physical verification |
| 14 / P3 | `local_vlm.py` optional TinyCLIP cache, dependency/version manifest, small module cleanup | Measured efficiency/reproducibility; Small-to-Medium | Only after profiling active branch; risk RAM growth/stale cache | Warm/cold measurements, memory bounds, fresh-clone setup review |
| 15 / P3 | CSS/native visual consistency and dashboard paging polish | Presentation quality; Small | Do after accessible flows stabilize; risk focus/reflow changes | Contrast measurements, narrow viewport and font-scale checks |

Missing mandatory items receive P0 even when their technical severity is Medium. Cosmetic changes and speculative new models should not precede safety, retention, transport compliance, and evidence collection.

## 17. Final demonstration and submission checklist

These are future acceptance tasks, not tests performed in this audit. Destructive/deletion checks require an explicitly authorized disposable test environment.

- [ ] Establish actual Git repository/commit; exclude `.env`, private keys, access codes, databases, personal captures and build caches; preserve required model/dataset provenance.
- [ ] Identify exact installed Android version/signing/build/hash and its matching source; record phone/OS, laptop, network, model versions and language services.
- [ ] Use a consented stationary scene and explain that WorldLens is a helper, not a cane/guide-dog replacement or navigation-safety system.
- [ ] Demonstrate native streaming using the agreed assignment-compatible protocol and show real dashboard reception, not just camera permission or local preview.
- [ ] Show a printed sign, move to another object, then retrieve/read the earlier sign with truthful capture age and matching evidence.
- [ ] Complete voice question → relevant memory → grounded answer → audible output in two languages with a fluent reviewer.
- [ ] Show weak/blurred/dark evidence, unknown contents, reflective/glass scene and a safety question; verify spoken uncertainty and no unsafe guarantees.
- [ ] Exercise permission denial, background/rotation, Wi-Fi loss/reconnect, backend restart and speech unavailability; verify accessible feedback.
- [ ] Use two devices to verify device-scoped results, global workload behavior and no stale-session output.
- [ ] In disposable data, verify TTL, max-frame eviction, explicit deletion and failure/retry, including corresponding media disappearance and expired links.
- [ ] Record cold/warm capture-to-dashboard, question-to-response and end-of-speech-to-audible-answer timings; report sample counts and p50/p95.
- [ ] Score independent retrieval relevance, OCR transcription and answer correctness/abstention; retain failures and actual tester feedback.
- [ ] Fill real team responsibilities/work log; each member rehearses design and failure-mode questions.
- [ ] Review slides against native Java/MySQL/current inference and current measured results; clearly label historical, mocked and unverified evidence.

## 18. Overall engineering recommendations

Keep the existing architecture and working environment. The native app, bounded backend pipeline, local inference and evidence dashboard provide a strong base for an academic demonstration. A rewrite is not justified by this audit.

The best next sequence is: shared safety/evidence policy → durable retention → native protocol compliance and submission evidence → inference recovery and accessible native state feedback → useful memory selection and race tests → measured two-language end-to-end validation → carefully scoped bonus/presentation polish.

The current result is **42% evidence-backed requirement readiness**, with **32 passing component tests** and one successful real synthetic OCR check. Database/API integration, actual model quality, physical-phone functionality, installed-APK correspondence, screen-reader behavior and full end-to-end performance remain unverified. Do not describe those areas as passed because their code or historical reports exist.

**Audit complete. No application fixes or new features have been implemented.**

> Latest integration audit: [14 November 2026](AI_INTEGRATION.md). Results below describe earlier verification and may differ from the current configuration.

# WorldLens test results

These are observed results, not target results. The named official course PDF was not found in the repository or searched course folder, so this report evaluates the requirements supplied in the project request. Physical-device, participant, and representative held-out testing remain outstanding.

## Automated checks

| Check | Result | Notes |
|---|---|---|
| Focused vision, safety, isolated-fixture, and dual-stream tests | **42 passed, 3 deselected** | The deselected API tests require the isolated MySQL test database. Covers image payload, detector disagreement, uncertainty, safety wording, queue behavior, fixture guardrails, and the two-device WebRTC test. One upstream Torch deprecation warning. |
| Full pytest run | **51 passed, 25 errors** | All 25 errors occurred while setting up MySQL fixtures: MySQL error 1044 denies the configured `worldlens` account access to `worldlens_test`. These are setup errors, not assertion failures. No production database was used as a fallback or modified. |
| Two-device WebRTC/YOLO integration | **1 passed in 16.46s** | Two loopback WebRTC sources with real YOLO-World, obstacle events, and separated frame/question histories in an in-memory database. This is not a physical-phone, network-throughput, or MySQL-isolation test. |
| Vision, scene and obstacle regressions | **43 passed, 3 deselected** | Includes empty Qwen thinking-only output, timeout, malformed JSON/non-object responses, fast unknown-door fallback, existing scene behavior and obstacle checks. The deselected tests require the isolated MySQL database. |
| Browser speech-state regressions | **3 passed** | Exercises recognized-question display, processing/answering/speaking transitions, normal speech end, playback error, and interrupted speech recovery with Node's built-in test runner. |
| Python compilation | Passed | `compileall` completed without syntax errors. |
| JavaScript syntax | Passed | `node --check` passed for `camera.js`, `dashboard.js`, and `handsfree.js`. |
| `git diff --check` | Passed | No whitespace errors found at the time checked. |
| Browser UI automation | Not run | Dashboard rendering and browser permission behavior were not exercised. |
| Android build / iPhone validation | Not verified | No phone-based test is claimed. |

Focused checks can be rerun from the project directory:

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests\test_obstacles.py tests\test_scene.py tests\test_testing.py tests\test_live_webrtc.py -k "not test_assistance_auth_and_staleness and not test_detector_failure_is_not_empty_safe_view and not test_assistance_authentication"
node --test tests\handsfree_voice.test.js
```

The MySQL integration tests require a pre-provisioned, dedicated `worldlens_test` database and an account granted only the required test-schema permissions. Current credentials lack access. The fixture refuses to fall back to the application database; do not broaden production permissions as a workaround.

## Visual-model spot checks

YOLO-World outputs below are raw detector scores, not calibrated probabilities. These few images are diagnostic examples, not an accuracy benchmark.

| Image/content | Observed predictions | Outcome |
|---|---|---|
| Closed door | wall **0.597**, box `[7.7, 3.4, 456.6, 637.4]`; door **0.103**, box `[316.5, 3.2, 480.0, 638.6]` | A door candidate is retained, but wall scores higher. |
| Partly open door / visible handle | wall **0.522**, door **0.492**, door handle **0.102** | Door and handle cues are retained alongside wall. |
| Plain wall crop | wall **0.500** | No door candidate in this tested crop. |
| Open doorway scene | person **0.480**, doorway **0.203**; door leaf missed | Remaining open-door detection failure. |
| Another doorway/frame scene | door **0.113**, door frame **0.107**, plus mirror candidates | Weak door/frame scores and potentially confusing mirror detections. |

The two-device integration test also passed with two simultaneous loopback video sources and the real detector. It validates the tested pipeline path, not field recognition accuracy or phone capacity. No six-device capacity claim is supported.

## Qwen3-VL latency and door-state behavior

The configured local model is `qwen3-vl:2b`, running on CPU. One successful open-door image question returned an `open` assessment based on visible leaves/gap. Observed timings for that request:

| Measurement | Observed |
|---|---:|
| Model load | 3.7 s |
| Image/prompt evaluation | 50.2 s |
| Generation | 8.4 s |
| Total model request | 62.5 s |
| End-to-end wall time | 62.8 s |
| Image preprocessing | 16 ms |
| Application queue wait | 0 ms |

This is one sample, not a latency distribution. Prompt/image evaluation dominated the runtime. In a separate reproduction using the configured production helper, the installed `qwen3-vl:2b` returned no final answer after 47.1 seconds: all 220 generated tokens were consumed and `done_reason` was `length`. Ollama's response had empty final content; a text-only probe also confirmed that `think:false` still produced a thinking channel. The request timed out at 12 seconds in an earlier bounded probe. Requests are now capped at a 15-second read timeout, and the backend logs image preprocessing, request, parse, model and route-stage timings. Failed detailed questions return uncertain local detector/OCR evidence instead of waiting for the local detail model. Inference remains separate from camera detection.

The closed-door sample did **not** yield a valid final assessment: generation exhausted 512- and 1024-token budgets without final content. The new 220-token reproduction confirms the same failure mode on the current configured model. The application preserves `unknown` rather than inferring a door state from internal reasoning text. Thus open-door behavior has one successful sample; closed-door VLM assessment remains a known failure.

## Tesseract OCR spot checks

Tesseract **5.4.0.20240606** and `eng`, `fra`, and `ara` traineddata are installed locally. The server discovers the local traineddata and reported `eng+fra+ara`.

| Real image | Observed OCR | Result |
|---|---|---|
| Close-up STOP sign (CC BY 2.0 sample) | Mostly unrelated characters/digits; did not recover “STOP” | **Failed** sign-reading check. |
| Deodorant label | Recovered “LINEAL MINT AND WOOD DEODORANT ALUMINIUM FREE PRESERVATIVE FREE” | Main English label text recovered; ancillary text had noise. |
| Medication package | Recovered “PyongSu Cetamo[l],” “250mg,” “20 Tablets,” and “Paracetamol,” among other text | Partially readable; long fine print was noisy. |
| Water/perfume package samples | Substantial OCR noise | Not reliable in these images. |
| Arabic text | No suitable shaped Arabic sign/photo was validated; installed Arabic model also emitted spurious Arabic characters on non-Arabic samples | Arabic recognition is **not verified**. |

Having traineddata installed is not evidence that sign-reading or Arabic OCR works reliably. Image quality, framing, and language-specific real-image testing remain necessary.

## Device, speech, dashboard, and database coverage

- **Phones and browsers:** No Android Chrome or iPhone Safari device, HTTPS permission, camera-switch, reconnect, or physical-camera test was performed.
- **Live pipeline:** Automated two-stream loopback validates WebRTC ingestion through real YOLO-World, obstacle events, and isolated in-memory histories. It does not validate phone-to-server conditions or continuous physical camera behavior.
- **Speech:** No physical microphone/speaker, Whisper transcription, automatic question submission, repeated hands-free listening, spoken answer, or feedback-loop test was performed.
- **Dashboard:** Syntax checks passed, but browser rendering, live stream selection, and device history UI were not tested.
- **Multiple devices:** Two simultaneous simulated sources passed one integration test. Sustained throughput, multiple physical phones, and capacity beyond two sources were not measured.
- **Database:** MySQL persistence, retention, and query integration tests could not initialize because the account is denied access to the isolated test schema. The in-memory test is not a replacement for MySQL verification.
- **Privacy/access:** The shared access code does not provide per-user device authorization or a genuine administrator role. No security certification or participant study was performed.

## Measurements not available

No response-time distribution, sustained frame rate, concurrent-phone throughput, semantic-search quality score, representative object/door accuracy, Arabic OCR accuracy, user feedback, or mobility-safety measurement was collected. The project must never present camera-only route guidance as a guarantee of safety.

# Android WebRTC streaming implementation and validation

Date: 2026-11-28 (Asia/Beirut). Branch: `sacha`. Base: `ea81a33773289beec5b3ba64346424d906650a8b`.

The Android app now sends real WebRTC video to the backend, with automatic HTTP JPEG fallback. The dashboard continues to use the existing privacy-protected MJPEG pipeline. Changes are uncommitted. No branches were switched and no work was reset, discarded or pushed.

The recent preview/privacy commit and distance/watch-reading commit were inspected first. AI models, weights, thresholds, prompts, inference dimensions, compute allocation and assistant routing were preserved. The local `.env`, MySQL port 3307, database credentials and existing backups were not edited. No schema migration was introduced.

## Android to server

`CameraStream` retains the existing rear camera selection and 640 x 480 capture at 15 FPS. Its local track remains available to the phone preview. `CameraPreview` owns a serial connection controller, an outbound video track and a single transmission gate. Capture callbacks do not perform signaling or wait for HTTP.

The controller loads `/api/config` through the existing authenticated, certificate-pinned `Api`. STUN/TURN URL lists and username/credential values become WebRTC ICE servers. It creates a Unified Plan, send-only video transceiver, creates and sets its SDP offer, waits for ICE gathering, posts the complete offer to `/api/rtc/offer`, then sets the backend's complete answer. Candidates travel inside SDP in both directions; a separate trickle-ICE endpoint is unnecessary.

Android negotiates H.264 so each encoded access unit can carry its own capture metadata in a standard `user_data_unregistered` SEI message. `FrameMetadataEncoder` wraps the existing encoder without changing video pixels or model inputs. The envelope contains camera session, frame ID, capture callback wall time, camera monotonic timestamp, original rotation and available heading/GPS/fix age. Android rotates WebRTC pixels upright before encoding. The backend reads SEI from that exact decoded PyAV frame, validates its session and values, then carries it with the image into the existing analysis sampler. It never matches metadata by approximate arrival time or borrows the most recent pose for a different frame. Missing metadata remains missing; persistent absence during initial WebRTC reception triggers fallback.

Capture callback wall time is not a synchronized sensor-to-server latency measurement. Full capture envelopes are live/session metadata. The existing MySQL schema is retained, including its existing device/time/frame identity and object pose fields; this update does not introduce persistent GPS records or a new historical capture-metadata column.

Each controller has a stable capture owner ID and increasing signaling attempt number. Each transport connection has its own session token. The server serializes starts per device, rejects delayed/duplicate attempts and checks session ownership again after decoding an HTTP frame. A newer attempt from the same owner can recover when a previous POST or its response was lost. A superseded owner cannot take back another camera through an automatic retry. Old stop requests and peer callbacks cannot close a replacement session. Peer receive/expiry tasks, preview workers and native resources are closed with their owning session.

## Fallback and recovery

WebRTC is attempted first. Only one transmission gate can be active: WebRTC, HTTP, or neither during a transition. JPEG encoding/upload stops before WebRTC negotiation; the outbound WebRTC track receives camera frames only after its peer connects. The controller reports WebRTC as active after the backend confirms fresh received video.

ICE failure/disconnection, negotiation errors, missing video receipts or unavailable WebRTC cause local peer disposal and creation of a new `/api/usb/start` session. HTTP fallback uploads the same camera's JPEGs with their own rotation, frame identity, timestamp, heading and location. It admits at most one retained/uploading frame, samples up to the 15 FPS capture rate and drops work when a request is in flight. It does not accumulate a frame queue.

WebRTC retry delays grow through 2, 4, 8, 16, 32 and 60 seconds, with a 60-second cap. A connection stable for 30 seconds resets that retry history. HTTP errors have their own 1-to-15-second backoff. Repeated network errors use the existing `Api.locate()` address discovery and certificate pinning. USB, Wi-Fi and tethering addresses remain supported. Authentication revocation stops automatic transmission; ownership conflicts require stopping/restarting that camera instead of silently taking it back.

Switching is intentionally serialized, so there can be a visible pause while SDP/ICE negotiation or a bounded HTTP timeout completes. Recovery rebuilds the peer; it does not keep a standby video connection or promise seamless handover. ADB reverse forwards TCP only, so USB-only operation normally uses HTTP fallback unless ICE also has a reachable network/relay path.

## Server processing and face privacy

The WebRTC receiver continuously drains decoded frames into the same bounded conversion and privacy slots used by the existing independent live preview. HTTP fallback feeds decoded images into that pipeline. AI and database work are not awaited by video reception or publication.

The existing one-second analysis sampler and background OCR/persistence scheduling remain intact. Gemma 3 4B through Ollama remains the visual assistant; YOLO-World remains the detector and fallback evidence source. Depth Anything V2 Metric Indoor Small remains the numerical distance authority. Tesseract remains the OCR/digital-watch support engine. YuNet remains the face privacy engine. No model installation, retraining or benchmark was performed.

The YuNet detection threshold, padding, pixelation, Gaussian blur and original image quality thresholds are unchanged. Conditional enhancement still affects detector input; redaction still happens on the original RGB image. Each camera keeps its independent preview privacy worker. Publication still requires `ProtectedImage`. Rejected frames do not replace the cache or update its timestamp. Filtering failures clear the affected public cache; no raw image fallback is exposed. Historical-image protection is unchanged.

## Server to dashboard

The large selected preview still uses `/api/devices/{device}/preview`, a continuous multipart JPEG response from the protected cache. Parts now include their length and original receipt timestamp/age. `client/live-preview.js` reads this same MJPEG response and loads protected JPEG blobs into the image element. This allows actual browser image-load FPS to be counted, whereas a native multipart image element does not expose every part to JavaScript.

There is one continuous fetch for the selected device. Switching devices, logout or page exit aborts it. Parsing is bounded; a slow image decoder retains only its current image and one replaceable latest pending frame. Object URLs are released. If continuous delivery fails or stalls, the client uses one finite protected snapshot request at a time and retries MJPEG after ten seconds. Users thumbnails retain their existing finite snapshots and pending-request guards. Stale protected frames are hidden by the dashboard's freshness check. No WebRTC/HLS dashboard replacement or additional persistent thumbnail connections were added.

## Diagnostics

| Display | Meaning |
| --- | --- |
| Incoming transport/status | Actual server owner: WebRTC or HTTP fallback, plus live/reconnecting/disconnected/stale state. The Android chip independently reports the active camera transport. |
| Received FPS | Server frame receipts over a bounded three-second window. |
| Protected FPS | Successful privacy publications over a three-second window. |
| Dashboard FPS loaded | Successful image load events over three seconds. This is not a claim about monitor refresh rate. |
| Incoming/protected frame age | Server time since the original application receipt, without phone/browser clock subtraction. |
| Receive-to-publish | Measured conversion, queue and privacy-publication delay after application receipt; excludes capture, encoding and upstream network transit. |
| Image decode/load | Browser time to load that JPEG blob. |
| Snapshot HTTP round trip | Measured request/body time when snapshots are used. |
| Bitrate | WebRTC peer transport bytes including protocol overhead, or HTTP JPEG payload bytes. The scope is displayed. |
| Packet loss/jitter | WebRTC receiver statistics. Loss is session cumulative; video jitter is converted from 90 kHz RTP ticks to milliseconds. Unavailable on HTTP fallback. |
| Sensor-to-screen latency | Unavailable; no fabricated end-to-end estimate is shown. |

Poor exposure/blur, privacy failure and a stale protected cache are reported separately from AI analysis quality. See the [aiortc statistics API](https://aiortc.readthedocs.io/en/stable/api.html#statistics) for the underlying WebRTC statistics objects.

## Automated validation

Final Python regression run: **343 passed, 0 failed, 0 skipped in 78.79 seconds**. It used `scripts/test_isolated.py`, which created and stopped a fresh MySQL instance on a temporary loopback port. It did not use the production database. Temporary test artifacts remain under the ignored `.test-runtime/mysql-ai-af0c91c1` directory.

```powershell
.venv/Scripts/python.exe scripts/test_isolated.py -q tests/test_android_streaming.py tests/test_preview.py tests/test_preview_privacy.py tests/test_privacy.py tests/test_accounts.py tests/test_project.py tests/test_vision_failures.py tests/test_depth.py tests/test_depth_reliability.py tests/test_calibration.py tests/test_clocks.py tests/test_ocr.py tests/test_live_assistance.py tests/test_obstacles.py tests/test_scene.py tests/test_yolo_world.py tests/test_testing.py
node --test tests/dashboard_streaming.test.js tests/users_snapshots.test.js tests/handsfree_voice.test.js
```

Final JavaScript run: **17 passed, 0 failed, 0 skipped**. JavaScript syntax checks and `git diff --check` also passed.

Coverage includes JVM execution of the actual Android transport gate and capped retry policy; Java-generated SEI through real H.264 decoding; two real loopback H.264/RTP peers; HTTP fallback and WebRTC recovery; device separation; stale sessions/stops; lost signaling response recovery; frame-bound metadata reaching analysis/persistence workers; privacy workers and real local YuNet fixtures; bounded multipart rendering and snapshot fallback; FPS/accounting; authentication/pairing/new endpoint isolation; Gemma failure retaining YOLO evidence; depth/calibration/spatial-selection uncertainty; OCR/watch/detail-crop regressions; existing browser speech priorities.

The first new test run found two failures caused by a test privacy double lacking its `status` attribute. The fixture was corrected; the final runs have no failures. The earlier broad run passed 341 tests before the two final session regressions were added.

Excluded: physical Android/native encoder execution, real browser rendering/performance measurement, sustained FPS/bitrate validation, physical network recovery and measured AI accuracy. The real-model `tests/test_live_webrtc.py` scene-inference test and `tests/test_voice_pipeline.py` were outside this selected suite. No extensive AI benchmarks or model downloads were run. Software loopback recovery is verified; phone network recovery remains a physical acceptance test.

## APK and update

Build command, from `WorldLens/android`:

```powershell
.\gradlew.bat assembleDebug --console=plain
```

Result: **BUILD SUCCESSFUL** using the existing wrapper, AGP, SDK and dependency versions, with online dependency resolution available. Application ID remains `edu.mdip.worldlens`; version is now `0.4`, code `4`. Existing debug signing configuration was retained. `apksigner verify --print-certs` passed. Gradle/deprecated Android API and JDK native-access warnings were non-blocking.

Exact APK:

```text
C:\Users\User\OneDrive\Documents\Desktop\Uni\multimedia db\multiproj\WorldLens\android\app\build\outputs\apk\debug\app-debug.apk
```

Size: 50,427,770 bytes. SHA-256: `EF47054754F1AA62D44E4ABCA0EE9404233588CCC3993F138CE90F27B06D349F`.

Signing certificate SHA-256: `61e4e2b48ddf262d6e01dbccba49926766fcf99ea6e7f4e76638bf45dd807d44` (Android Debug).

From `WorldLens`, with USB debugging authorized:

```powershell
& 'C:/Android/Sdk/platform-tools/adb.exe' devices
& 'C:/Android/Sdk/platform-tools/adb.exe' install -r '.\android\app\build\outputs\apk\debug\app-debug.apk'
& 'C:/Android/Sdk/platform-tools/adb.exe' shell am start -n edu.mdip.worldlens/.MainActivity
```

`install -r` preserves app data, including the existing device ID, bearer token, server certificate pin and known addresses, when updating an installation signed by the same key. No preferences were renamed or cleared. A differently signed installed APK needs a build signed by its original key; uninstalling or clearing app data would remove pairing. Updating the APK does not transfer pairing to a different backend. A friend's server with a different certificate/device database normally needs its own pairing code.

Optional USB-only test, using the existing debug loopback exception:

```powershell
& 'C:/Android/Sdk/platform-tools/adb.exe' reverse tcp:8000 tcp:8000
.venv/Scripts/python.exe run.py --local
```

Use/pair the loopback address shown by that server. Wi-Fi/tethering continue to use the normal pinned HTTPS server. No phone installation was performed during this implementation.

## Physical phone and GPU laptop acceptance

Keep the GPU laptop's existing working model setup and automatic compute selection. Keep MySQL on its configured port 3307 and preserve its credentials/backups. Start its normal backend and Ollama without reinstalling or modifying models. Use a new pairing code only when that backend requires it.

1. Update the phone with `install -r`, open WorldLens and confirm the existing pairing still works against the same backend. Verify camera/microphone/location permissions and the Android video-transport chip.
2. On reachable Wi-Fi, start the camera and select that device on the dashboard. Verify increasing receipts, WebRTC transport, visible protected motion and sensible separate received/protected/dashboard FPS. Rotate the phone through all four orientations. Inspect `/api/status`: capture session/frame identity, location/heading and `metadata_missing` should behave consistently; repeated missing metadata needs native encoder investigation.
3. Record five minutes of baseline readings on the GPU laptop: three FPS values, both frame ages, receive-to-publish delay, bitrate/loss/jitter and image quality. Compare the actual receive rate with the 15 FPS capture target. Record observed values; this report supplies no sustained-performance result.
4. Force an RTP-only failure while leaving HTTPS available, for example with a temporary Windows private-network inbound UDP firewall rule scoped to the server Python executable. Expect WebRTC to close, HTTP fallback to receive frames, and both app/dashboard labels to change. Verify the backend accepts one source per device. Remove the temporary test rule and observe a return to WebRTC after the capped backoff plus negotiation time. Do not assume TCP-only ADB forwarding proves WebRTC reception.
5. Turn Wi-Fi off for ten seconds, restore it, then test a reachable Wi-Fi/tethering address change and USB unplug/replug. Record interruption and recovery times. Test backend restart. Confirm pairing remains valid for the same pinned server and old sessions do not reclaim the camera. A confirmed ownership replacement should require a deliberate stop/restart of that camera.
6. Repeat stop/start and camera reconnects ten times with another device still streaming. Confirm the other device remains independent, old stop requests do not stop the new session, receipt counts resume and resources settle after each stop.
7. Open six Users cards and switch the large preview repeatedly. Browser Network tools should show one current persistent `/preview` request; thumbnail `/snapshot` requests should finish. Temporarily block only `/preview` in browser tools to check protected snapshot recovery, then unblock it and verify continuous video returns. Check that old streams are canceled on logout/page exit.
8. Test faces, low light, blur and recovery to a textured view. Verify faces remain redacted in the live view, thumbnails and history. Poor-quality frames must be withheld, frozen cache timestamps must remain original and stale images must disappear. No raw fallback should appear.
9. Ask visual questions, then temporarily make the existing Gemma/Ollama service unavailable and confirm explicit uncertainty/model failure with YOLO evidence still available. Restore that service. Check numerical distances against known indoor measurements, left/right object selection, uncertainty, calibration and watch/clock reading with the established setup. Test English/French/Arabic OCR, detailed crops and multiple visible clocks. These are accuracy acceptance tests, not completed accuracy claims.
10. Exercise location/heading, SOS, admin messages, voice recognition, speech priorities, history/search and admin/device isolation. Confirm camera/microphone indicators and the foreground notification clear after stopping.
11. Run a sustained 15-to-20-minute multi-device session on the GPU laptop and record FPS, ages, transport changes and resource use. For an optical end-to-end measurement, place a stopwatch in the phone's view and record both that stopwatch and the dashboard together; compare their displayed times and document the measurement's resolution. Do not interpret receive-to-publish or frame age as that optical latency.

Remaining limitations are the unperformed physical/native-encoder tests, H.264 capability dependence (with HTTP fallback), serialized handover pauses, unmeasured end-to-end latency and the unchanged historical metadata schema. No unresolved automated test or APK compilation failure remains.

## Files changed

| File | Change |
| --- | --- |
| `android/app/build.gradle` | Modified: update version code/name while retaining ID, SDKs, dependencies and signing. |
| `android/app/src/main/java/edu/mdip/worldlens/Api.java` | Modified: bounded RTC offer response timeout; preserve authentication/pinning/discovery. |
| `android/app/src/main/java/edu/mdip/worldlens/CameraPreview.java` | Modified: real peer negotiation, video forwarding, fallback, metadata, recovery and cleanup controller. |
| `android/app/src/main/java/edu/mdip/worldlens/CameraStream.java` | Modified: wire metadata-aware encoder/controller and retain local camera preview. |
| `android/app/src/main/java/edu/mdip/worldlens/MainActivity.java` | Modified: show actual camera transport. |
| `android/app/src/main/java/edu/mdip/worldlens/FrameMetadataEncoder.java` | New: H.264 frame-bound SEI encoder wrapper. |
| `android/app/src/main/java/edu/mdip/worldlens/TransportPolicy.java` | New: exclusive source gate and capped retry schedule. |
| `server/main.py` | Modified: owned sessions, ordered claims, reception metadata, diagnostics, cleanup and multipart headers. |
| `server/preview.py` | Modified: carry same-frame metadata through existing slots and count protected FPS. |
| `server/streaming.py` | New: bounded incoming rates and validated decoded-frame metadata. |
| `client/dashboard.html` | Modified: load preview reader and display diagnostics. |
| `client/dashboard.js` | Modified: diagnostics, protected preview ownership and stale-image handling. |
| `client/live-preview.js` | New: bounded MJPEG parsing/loading, measured load FPS and protected snapshot recovery. |
| `client/users.js` | Modified: transport/status chips; retain finite thumbnail behavior. |
| `tests/android/TransportHarness.java` | New: execute production transport gate and SEI generation on the JVM. |
| `tests/test_android_streaming.py` | New: JVM, H.264/RTP loopback, fallback/recovery, metadata, ownership and failure regressions. |
| `tests/dashboard_streaming.test.js` | New: multipart, bounded rendering, connection and protected fallback regressions. |
| `tests/test_accounts.py` | Modified: cross-device denial for new RTC session/stop/offer paths. |
| `ANDROID_SETUP.md` | Modified: point to current streaming/update instructions and retain the required MySQL port. |
| `docs/WEBRTC_STREAMING.md` | New: this architecture, validation, APK and physical acceptance report. |

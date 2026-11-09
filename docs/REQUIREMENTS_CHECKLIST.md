# WorldLens requirements checklist

The official assignment PDF named in the project request was not found in the repository or the searched course folder. This checklist maps the requirements supplied in the request; it is not a verified line-by-line audit of the PDF.

Status meanings: **Implemented and tested**, **Implemented but not tested**, **Partially implemented**, and **Missing**. "Tested" refers only to the evidence stated here and in [TEST_RESULTS.md](TEST_RESULTS.md), not broad field validation.

## Live camera detection

| Requirement | Status | Evidence / limitation |
|---|---|---|
| Continuously analyze fresh live camera frames with YOLO-World | Implemented and tested | Focused pipeline tests and a local inference spot check; no phone-camera session was tested. |
| Detect common objects and approximate image-relative positions | Implemented and tested | Detector metadata and left/center/right positions are covered by automated tests; position is not distance. |
| Show live detections and diagnostics on the dashboard | Implemented but not tested | Dashboard displays recent labels, confidence, positions, quality rejects, queue and drops; no browser UI test was run. |
| Speak supported automatic obstacle observations | Implemented but not tested | Alert logic and cooldown behavior have automated coverage; physical speech behavior was not tested. |
| Diagnose low confidence, bad/duplicate frames, and dropped or stale work | Implemented and tested | Focused tests cover quality/stale handling; hardware/load diagnostics were not benchmarked. |
| Keep OCR and embedding work off the live detection lane | Implemented but not tested | Separate background processing path is implemented; concurrent-load timing was not measured. |
| Detect doors, door frames, handles, and doorways without converting wall labels into doors | Partially implemented | Targeted prompts, lower thresholds, aliases, conflict reporting, and image-grounded Qwen path exist. Spot checks still miss open door leaves; prompts are not a calibrated detector. |
| Determine open, closed, partially open, or unknown from visible evidence | Partially implemented | Image-capable question path and conservative fallback exist; actual configured Qwen requests timed out in testing. |
| Improve common indoor-object coverage | Partially implemented | Prompts include doors, walls, windows, mirrors, and furniture; no representative accuracy evaluation exists. |

## Mobile streaming and devices

| Requirement | Status | Evidence / limitation |
|---|---|---|
| Stream a live camera from a mobile browser using WebRTC | Implemented and tested | Automated two-source loopback WebRTC integration reached real YOLO-World and obstacle events; no physical phone was used. |
| Support Android Chrome and iPhone Safari over HTTPS | Implemented but not tested | Browser camera flow and setup instructions exist; neither physical device was available for validation. |
| Start the camera automatically when permissions allow | Implemented but not tested | Existing browser lifecycle attempts startup; actual permission/activation UX was not tested. |
| Reconnect after camera interruption and switch front/back cameras | Implemented but not tested | Bounded reconnection and camera-switch code exists; no phone test was run. |
| Detect stopped, disconnected, and stale streams | Implemented and tested | Automated tests cover stale evidence and transport behavior; device/network failure cases remain untested. |
| Keep per-device streams, stored frames, and question history separate | Partially implemented | Two simulated WebRTC devices passed a test with distinct in-memory frames/histories. MySQL isolation is blocked by test-schema permissions, and shared access-code authentication is not per-user isolation. |
| Support multiple devices on one network with verified capacity | Partially implemented | Two simultaneous loopback streams passed one YOLO/obstacle integration test. Physical phones, sustained throughput, and capacity beyond two sources were not measured; no six-device capacity claim is verified. |

## Multimedia database

| Requirement | Status | Evidence / limitation |
|---|---|---|
| Store useful image frames, labels, confidence, OCR, and timestamps | Implemented but not tested | MySQL persistence path exists; database integration tests are blocked because the test account is denied access to the isolated `worldlens_test` schema. |
| Associate each frame and question with the correct device | Partially implemented | Device association exists in the schema and API, but the shared access code does not isolate users. |
| Avoid duplicate frames and retrieve by time | Implemented and tested | Duplicate/quality handling and retrieval logic have focused coverage; MySQL persistence integration is blocked. |
| Retrieve stored evidence semantically | Partially implemented | Embedding/search code exists and runs outside the detector lane; end-to-end search quality and DB integration were not verified. |
| Automatically expire old stored data | Implemented but not tested | Retention path exists; no dedicated retention integration test ran in this environment. |

## Image processing and OCR

| Requirement | Status | Evidence / limitation |
|---|---|---|
| Assess image sharpness, duplicates, darkness, and exposure | Implemented and tested | Quality-gate tests exercise blur and duplicate rejection; physical lighting tests were not run. |
| Enhance images when useful | Implemented but not tested | Brightness enhancement path exists; no image-quality comparison study was performed. |
| Read English, French, and Arabic text using available OCR | Partially implemented | Tesseract 5.4.0 with `eng`, `fra`, and `ara` data is installed. A deodorant label was substantially recovered and medication text partially recovered, but the real STOP sign failed and Arabic was not validated on a suitable Arabic image. |
| Answer sign, door, and label questions from actual stored evidence | Partially implemented | OCR/history grounding and image attachment are implemented. The tested STOP sign was not read; long label text was noisy, and Qwen's closed-door response exhausted its generation budget. |
| Avoid inventing unreadable text | Implemented but not tested | Fallbacks report unavailable/uncertain evidence; no participant study was run. |

## Voice assistant

| Requirement | Status | Evidence / limitation |
|---|---|---|
| Transcribe spoken questions with Whisper and detect language | Implemented but not tested | Server speech path uses Faster-Whisper; microphone and multilingual transcription were not physically tested. |
| Support hands-free question submission while active | Implemented but not tested | Browser/Android capture and submission code exists; browser activation restrictions still apply. |
| Speak answers and resume listening while preventing feedback | Implemented but not tested | Client speech and listening lifecycle code exists; no physical microphone/speaker test was run. |
| Report microphone and speech-recognition failures clearly | Implemented but not tested | Status/error paths exist; real permission-denial behavior was not validated. |
| English, French, and Arabic spoken interaction | Partially implemented | Translations and language selection exist; available OS voices and speech accuracy vary and were not tested. |

## Visual understanding and obstacle assistance

| Requirement | Status | Evidence / limitation |
|---|---|---|
| Send the recent camera image to the configured vision-language model | Implemented and tested | Focused tests verify image bytes are included in the request. |
| Describe a broad scene and answer questions about current/recent views | Partially implemented | Image-grounded endpoint and stored-evidence paths exist. One open-door question returned a visual assessment in 62.5 s; a closed-door request exhausted both 512- and 1024-token generation budgets without a valid answer. |
| Surface disagreement and uncertainty instead of forcing a label | Implemented and tested | Focused tests cover detector disagreement, uncertainty, and conservative door-state fallback. |
| Identify visible obstacles and describe their left/center/right image position | Implemented and tested | Automated tracker/position tests pass; detection reliability and distance are not established. |
| Avoid repeated identical alerts | Implemented and tested | Cooldown and track behavior have unit coverage; field behavior was not tested. |
| Never certify a route as safe | Implemented and tested | Safety-response regression tests assert the route-safety warning. The product remains an aid, not a cane or guide dog replacement. |

## Dashboard, privacy, and security

| Requirement | Status | Evidence / limitation |
|---|---|---|
| Dashboard shows live status, frame history, questions/answers, and live streams | Partially implemented | Existing dashboard and stream/history APIs exist; live detections and diagnostics were added. Browser behavior was not tested. |
| Select devices and inspect their histories/streams | Implemented but not tested | Device selection exists; no multi-device browser test was performed. |
| Restrict each user to their own device data and add authenticated administrator roles | Missing | Current shared access code is not an administrator role and grants shared device access. Do not expose this service to untrusted users/networks. |
| Avoid face recognition | Implemented but not tested | No face-recognition feature was added; no dedicated privacy audit/test was run. |
| Minimize stored data and expire old frames | Partially implemented | Retention and deletion mechanisms exist; user-isolation and retention integration checks remain incomplete. |
| Use HTTPS, authentication, and input validation | Partially implemented | Existing access-code, HTTPS configuration, and validation are retained; this is not a security certification or per-user authorization system. |
| Test with consenting participants | Missing | No participant testing or feedback was collected. |

## Project deliverables

| Requirement | Status | Evidence / limitation |
|---|---|---|
| Source repository, README, and setup instructions | Implemented but not tested | Existing README and setup guide were updated; no clean-machine installation was completed. |
| Presentation covering architecture, stack, implementation, and lessons | Partially implemented | Slide-by-slide content is in [PRESENTATION_CONTENT.md](PRESENTATION_CONTENT.md). The existing PowerPoint was not updated. |
| Honest test results, speed, search quality, accuracy, and user feedback | Partially implemented | Automated/model observations are documented in [TEST_RESULTS.md](TEST_RESULTS.md); response speed, representative accuracy, and user feedback are unavailable. |
| Demonstrable phone-to-server-to-AI workflow | Partially implemented | Setup and demo steps are documented; physical phones and the configured Qwen endpoint were not verified end to end. |
| Accurate team-responsibility record | Missing | Team identities and contribution evidence were not provided; do not infer them from code history. |

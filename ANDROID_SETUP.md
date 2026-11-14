# WorldLens Android and Windows CPU setup

Run commands from `WorldLens`. Preserve the existing `.env` and secrets. The laptop currently uses Wi-Fi address `192.168.1.8`, Python 3.12, an Intel i7-1260P, and CPU inference. See [AI integration and measured results](docs/AI_INTEGRATION.md).

## Models and database

Install the CPU PyTorch wheels and `requirements-depth.txt` when preparing another machine; do not recreate a working environment. Run `scripts/setup_models.py`, `scripts/setup_ocr.py`, and `scripts/setup_depth.py` for the exact model assets. Install Ollama and run `ollama pull gemma3:4b`. Keep Ollama running locally. `models/README.md` lists every asset and its purpose.

Provision MySQL, create the `worldlens` database and account, and set the real `MYSQL_*` values in `.env`. The current configuration connects on port 3306. Old references to a separate 33316 instance and MySQL 9.6 describe an earlier environment. Integration tests can use `python scripts/test_isolated.py` with an installed MySQL binary; they do not require changing production grants or tables.

## Trusted HTTPS on Wi-Fi

Install mkcert and initialize its development CA once with `mkcert -install`. Then:

```powershell
.\.venv\Scripts\python.exe scripts/setup_tls.py --address 192.168.1.8
.\.venv\Scripts\python.exe run.py --host 0.0.0.0 --cert certs/cert.pem --key certs/key.pem
```

The setup checks the SAN, issuer signature, expiry and private-key match. It regenerates a mismatched certificate using the local CA and copies only the public CA into the ignored `android/app/src/debug/res/raw/worldlens_local_ca.pem` resource. This makes debug builds trust that CA while retaining Android's normal certificate and hostname verification. Never copy a private CA/server key to the phone or use a permissive trust manager/hostname verifier.

The current certificate on disk already includes `192.168.1.8`, `127.0.0.1` and `localhost`. A previous hostname error may come from an older running server certificate. Restart the backend with the files above and reinstall the rebuilt APK. Use `python scripts/verify_tls.py` on this laptop to test the actual LAN interface, public CA trust and rejection of `192.168.1.9`. This transport probe does not test the physical phone or FastAPI routes.

Enter `https://192.168.1.8:8000` in the app, with `APP_TOKEN` from the local `.env` (or `data/.access-code` when no token is configured). Allow Python through the firewall on private networks. The phone and laptop must share a reachable private network. If the laptop IP changes, rerun certificate setup for the new IP, restart HTTPS, rebuild and reinstall.

For the web client, install only `certs/phone-rootCA.crt` as a user CA on the phone and confirm HTTPS loads without a warning. Release APKs require their own deliberate trust configuration; the bundled CA is debug-only.

## Build and reinstall

The existing Gradle 9.4.1 wrapper configuration is preserved. This environment built successfully with JDK 24, AGP 9.2.1, SDK 36 and the existing WebRTC dependency.

```powershell
cd android
.\gradlew.bat assembleDebug --console=plain
```

Install `android/app/build/outputs/apk/debug/app-debug.apk` on the Samsung phone, or use `adb install -r` with an authorized attached phone. The APK needs reinstalling because Java and debug trust resources changed. No phone was attached during this verification.

The native app captures frames through the WebRTC camera library and uploads sampled JPEGs through the authenticated HTTPS `/api/usb/*` endpoints, on Wi-Fi as well as ADB. Browser camera streaming uses the real WebRTC `/api/rtc/offer` path. Do not assume the native APK transports its frames through WebRTC merely because it uses the camera library.

## Voice and urgent requests

Allow camera and microphone access. Select English, French or Arabic and install suitable Android recognition/TTS voices. Android recognition uses the phone's speech service with an offline preference; provider behavior may vary. The browser uses the local Whisper transcription endpoint. Server tests do not establish physical microphone/speaker behavior.

Ask reading questions, object questions and indoor distance questions through the existing voice/text controls. While a visual question is pending, listening and urgent distance/safety questions remain available through a separate executor. Later answers do not get overwritten by old visual replies. Obstacle alerts can interrupt spoken answers and remain active while Gemma is busy. A failed Gemma answer is spoken as a model failure, rather than silently voiced as a successful VLM answer.

Verify these on the actual phone after reinstalling: HTTPS login, sustained camera counts, microphone permission, reading in all three languages (Arabic RTL), a distance question indoors, obstacle alerts during a long visual question, a new distance question while that visual request is pending, and camera/microphone release when leaving the app. Do not treat an absent warning as proof of a safe path.

## Optional ADB transport

The debug APK retains the loopback-only cleartext exception for authorized ADB forwarding:

```powershell
& 'C:/Android/Sdk/platform-tools/adb.exe' reverse tcp:8000 tcp:8000
.\.venv\Scripts\python.exe run.py
```

Use `http://127.0.0.1:8000` in that mode. LAN addresses still require HTTPS. `Start-WorldLens.ps1` is the loopback helper; `Start-WorldLens-WiFi.ps1` is the older optional 8443 TLS gateway and uses a separate tester CA. Use direct HTTPS on port 8000 for the configuration above.

## Voice questions (hands-free)

The app records one question at a time with `AudioRecord` (16 kHz mono, foreground only; the screen stays on while recording), finds the end of speech with `UtteranceDetector`, and uploads the WAV to the server's existing `/api/transcribe` (faster-whisper, en/fr/ar). The recognized text is shown under **Your question**, sent to `/api/ask`, and the answer is spoken with Android TextToSpeech. The microphone stays closed while the app speaks, so it never records its own answers. **Stop listening** / **Speak now** is the single control that pauses and resumes listening; **Stop recording** ends the whole session. Android's own `SpeechRecognizer` is used only if the server reports that Whisper is unavailable (HTTP 503).

Diagnose on a phone with `adb logcat -s WorldLensVoice` (stages: permission, microphone, speech, transcribe, ask, tts; no audio or transcripts are logged). Server side: logger `worldlens.voice`. Offline checks: `python scripts/verify_voice_pipeline.py` (real Whisper, Windows voices) and `java` harness `tests/android/VadHarness.java`.

## Speech priorities, distance and door state

`SpeechQueue` decides what is spoken: **urgent warning > answer > guidance > ordinary object announcement**. Answers are queued whole in sentence-sized parts; only an urgent warning (a large central person/vehicle/stairs/curb/barrier, or any hazard closing in fast; the server marks it `urgent`) can cut one, and the cut part is restarted afterwards. Ordinary chairs/doors/tables are announced only when nothing else is happening, never while a question is being heard, transcribed or answered, and not again for the same object within 30 s. The microphone stays closed until the queue is idle. `adb logcat -s WorldLensVoice` shows `answer started/completed/interrupted`, `urgent warning`, `object announcement suppressed`.

Server logs (`worldlens`): `Distance available/unavailable/rejected` with the reason, `Safety distance …`, `Door state: … evidence=…`. Distance uses the freshest frame (last 3 s) that contains the object; a frame must be fresh when the question is asked. Door open/closed comes from depth geometry (space visible behind the door plane = open; a flat surface filling most of the view = closed; otherwise uncertain), never from the detector's "door" label, and never waits for Gemma.
Checks: `python scripts/verify_live_distance.py [image] --questions ... [--with-speech]` (real YOLO-World + Depth Anything), `tests/android/SpeechQueueHarness.java` (JVM).

# Physical-phone test procedure (Samsung)

Run on the laptop: `Start-WorldLens-WiFi.ps1 -Address <laptop-ip>`; install the new APK; keep `adb logcat -s WorldLensVoice` open.
The server log line `Question processed ... route=... ` and the app's `latency:` line are the evidence for everything below.

0. **Is the new server running?** Every answer carries `route` and `server_build` (`2026-11-14-r3`). The app's `latency:` line prints
   `build OLD-SERVER` if the server was not restarted. `GET /api/diagnostics` shows build, depth/Whisper/image-model state.
1. **Latency.** Ask five questions ("What is in front of me?", "How far is the chair?", "Read this text.", "Can I walk?", "Is the door open?").
   For each, copy the `latency:` line: `upload+whisper`, `ask`, `tts start`, `TOTAL last word->speech`, `route`.
2. **Distance accuracy.** Follow `calibration/README.md` (1, 2, 3, 5 m x 3 shots). Send me `calibration/phone-results.csv` and the report.
3. **Door.** Stand 1-2 m from (a) an open door with a room behind it, (b) a closed door filling the view, (c) a half-open door, (d) a glass door.
   Ask "Is the door open?" each time. Expected: open -> "appears open, but I cannot confirm the passage is unobstructed"; others
   -> "appears closed" only when the door fills the view, otherwise "cannot reliably determine". Note any wrong *confident* answer.
   Server log `Door state: ... evidence=... metrics=...` explains each decision.
4. **Can I walk?** Ask facing a chair, a clear corridor, and a wall. It must name what is visible and where, give distances only when
   the server logged `Safety distance available`, and always say it cannot confirm safety.
5. **Alerts.** Walk towards a person/stairs: an urgent warning must interrupt anything. Stand still facing a chair/door/table: it is
   announced once, then silent for 30 s. After an answer, at most one fresh object cue may follow (`alert: after-answer cue`).
6. **Echo.** During an answer the log must show no `microphone: recording started` until `tts: idle`.

## Limits (cannot be fixed with this hardware/model)
* A monocular network estimates scale from appearance; indoors it is typically off by 10-25 % and worse for small, reflective or
  glass objects, far objects (> 5 m) and unusual rooms. It is not a ranging sensor. Use the numbers as "about", never for stopping distance.
* Reported distance is along the camera's optical axis, not the straight line; off-centre objects are really up to ~15-20 % farther.
* Whisper `base` on CPU needs ~2.5-4 s per question while YOLO/depth run; Gemma 3 4B on CPU does not answer image questions within 60 s here.
* Door "closed" cannot be proven from depth: a flat surface could be a wall or a partly-open door. Open doors with space behind are detectable.
* Better options: ARCore Depth API (Samsung phones that support it give hardware-assisted metric depth on the phone itself, fast and calibrated);
  a LiDAR/ToF-equipped phone; a purpose-trained door-state classifier (fine-tuned on a door dataset); a GPU for Whisper/Gemma.
  None is installed or downloaded without your approval.

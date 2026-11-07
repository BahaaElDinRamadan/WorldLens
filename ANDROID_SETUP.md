# World Lens on Android

Open the android folder in Android Studio. The app module is written in Java. Use Run with an Android 8.0 or newer phone, or build the debug APK with gradlew.bat assembleDebug from that folder.

## Start the installed project

From PowerShell in WorldLens, run `.\Start-WorldLens.ps1`. This starts the project MySQL instance and the Python backend if needed, then restores API port forwarding when one authorized Android device is connected. Re-running it reuses the existing server. Open the printed dashboard address.

## MySQL and USB on this laptop

The project database is **worldlens** on MySQL at 127.0.0.1:33316. Project credentials live in the ignored .env file. The isolated instance uses the installed MySQL 9.6 server binary. After restarting Windows, run the following in PowerShell from WorldLens to start that instance if it is stopped.

```powershell
$ini = (Resolve-Path data/mysql.ini).Path
Start-Process 'C:/Program Files/MySQL/MySQL Server 9.6/bin/mysqld.exe' -ArgumentList ('"--defaults-file=' + $ini + '"') -WindowStyle Hidden
```

Start the Python server as described below. For the debug APK, connect an authorized Android phone with USB debugging enabled and forward the port.

```powershell
& "$env:LOCALAPPDATA/Android/Sdk/platform-tools/adb.exe" reverse tcp:8000 tcp:8000
```

Use http://127.0.0.1:8000 in the phone app and the code in data/.access-code. In USB mode the app sends JPEG previews over the same authenticated ADB connection, up to four per second. The phone shows the laptop’s received and saved counts. The backend samples roughly one frame per second for quality checks and saves accepted frames in visual memory. For Wi-Fi, an HTTPS address selects WebRTC streaming instead.

For another machine, provision a MySQL database and user, set the MYSQL_* entries from .env.example, then start the backend. Integration tests create and remove disposable schemas prefixed with wltest_ and require permission for that prefix.

## Laptop dashboard

From the WorldLens folder, run the following in PowerShell.

```powershell
.\.venv\Scripts\python.exe run.py
```

Open http://127.0.0.1:8000/dashboard and sign in using the access code printed in your terminal. The Python FastAPI server serves the web dashboard and manages MySQL, image storage, WebRTC and search. HTML and JavaScript render the live view in the browser. This base installation can be tested before installing the AI extras.

## Phone over Wi-Fi

1. Connect the laptop and phone to the same private Wi-Fi. Follow the trusted HTTPS certificate steps in README.md, using your laptop's current LAN address. Generate a fresh laptop certificate. Install only the public root CA certificate on the phone.
2. Stop the loopback server if running. Run the command below from WorldLens after creating the certificates.

```powershell
.\.venv\Scripts\python.exe run.py --host 0.0.0.0 --cert certs/cert.pem --key certs/key.pem
```

3. Enter the laptop HTTPS address including port 8000 and the access code in the APK. Tap Connect and start camera. The debug APK trusts user-installed CAs. Allow camera permission. Open the laptop dashboard over HTTPS and select the android device.
4. Choose the answer language and Live camera or Recent memory. Tap Ask by voice and speak. The app submits the transcript and reads the answer aloud. For a typed question, tap Ask and speak answer. Camera capture stops when leaving the app. Android speech recognition and voices depend on the phone's installed services.

## Enable vision on the NVIDIA GPU

The Windows setup uses PyTorch 2.11 with CUDA 12.8. To reproduce the environment, run:

```powershell
.\.venv\Scripts\python.exe -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r requirements-vision.txt
.\.venv\Scripts\python.exe -c "import torch; print(torch.cuda.get_device_name(0)); print(torch.ones(1,device='cuda').sum().item())"
$env:INFERENCE_DEVICE = 'cuda'
```

The packaged Tesseract runtime supports English, French and Arabic on this laptop. Configure a vision-language model using the README before evaluating generative answers. Restart the server in the same terminal. In auto mode model inference uses CUDA when available. No training is part of this baseline.

## Verification

Run .\.venv\Scripts\python.exe -m pytest -q from WorldLens. On the physical phone, verify camera streaming, login, microphone permission, two-language answers, background camera release and memory retrieval. Measure end of dictation to first audible answer separately from server processing time.


## Short spoken cues

With a live camera, ask “Where is the chair?”, “I want to sit”, or “Where was the person?”. The English guide uses detections from this phone. It gives the camera-relative side from a fresh frame or the side and age of a stored sighting. Asking for a chair in live mode enables one minute of chair cues while you scan. Repeated views of a stationary object are quiet. The Android checkbox controls spoken alerts.

“Chair ahead” means a chair appeared near the center of the image. This version has no wall detector, distance calibration, walking-path measurement or seat-occupancy check.

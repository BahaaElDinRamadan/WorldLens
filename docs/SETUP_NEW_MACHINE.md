# Running WorldLens on a new machine (e.g. Core Ultra 9 + RTX 5070 Ti)

Nothing in the repo is tied to one laptop. Models, certificates, `.env` and `data/` are git-ignored, so each machine creates its own.
Device choice is automatic: **NVIDIA GPU if it really works, CPU otherwise** (YOLO-World, Depth Anything, Whisper). The server never
fails because a GPU library is missing; it logs a warning and uses the CPU.

## 1. Install (PowerShell, in the project folder)
```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
# RTX 50-series (Blackwell) needs the CUDA 12.8 PyTorch build:
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r requirements-depth.txt
# GPU speech recognition (faster-whisper / CTranslate2 needs CUDA 12 cuBLAS + cuDNN 9):
.\.venv\Scripts\python.exe -m pip install nvidia-cublas-cu12 "nvidia-cudnn-cu12==9.*"
Copy-Item .env.example .env
```
Without an NVIDIA GPU, use the CPU wheel from README.md instead (`.../whl/cpu`) and skip the two `nvidia-*` packages.

## 2. Models (one-time downloads, each machine)
```powershell
.\.venv\Scripts\python.exe scripts/setup_models.py     # YOLO-World, multilingual search
.\.venv\Scripts\python.exe scripts/setup_depth.py      # Depth Anything V2 Metric Indoor Small
.\.venv\Scripts\python.exe scripts/setup_privacy.py    # face blur model (images are blocked without it)
.\.venv\Scripts\python.exe scripts/setup_ocr.py        # Tesseract language data (install Tesseract itself first)
ollama pull gemma3:4b                                    # image questions; Ollama uses the GPU automatically
```
Whisper `base` downloads itself on first use. For better accuracy on a GPU you may set `WHISPER_MODEL=small` or `medium` in `.env`
(a larger download; your choice).

## 3. Database, token, HTTPS for the phone
* MySQL: create database/user as in `.env.example` and fill `MYSQL_*` in `.env`.
* `APP_TOKEN` in `.env` (or leave empty: a code is generated in `data/.access-code`).
* Phone needs HTTPS on the laptop's own LAN address: `python scripts/setup_tls.py --address <this-laptop-ip>`, then rebuild/install the
  APK (`android/`, `gradlew assembleDebug`); the certificate is per machine. See ANDROID_SETUP.md.

## 4. Check the GPU is used
```powershell
.\.venv\Scripts\python.exe run.py
```
In the log look for `Speech model "base" running on the GPU (float16)`; `GET /api/diagnostics` shows `depth: ready (CUDA ...)`.
`.\.venv\Scripts\python.exe scripts/doctor.py` lists what is installed. Force a device with `INFERENCE_DEVICE`, `WHISPER_DEVICE`,
`DEPTH_DEVICE` = `auto|cuda|cpu` in `.env`.

## 5. Expectations
The numbers in docs/PHONE_TEST.md (Whisper ~3 s, depth ~2-3 s, Gemma too slow) were measured on a CPU-only laptop. On a 5070 Ti they
should drop sharply, but they were not measured there. Distance accuracy is unaffected by the GPU: calibrate with
`calibration/README.md` before trusting the meters.

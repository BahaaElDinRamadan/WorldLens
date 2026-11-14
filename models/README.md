# Model assets

WorldLens uses `models/yolov8s-worldv2.pt`: Ultralytics YOLOv8s-World v2 (Small), architecture `yolov8s-worldv2.yaml`. The local checkpoint is 25,923,032 bytes, was saved with Ultralytics 8.1.21, and has SHA-256 `9b2c17ab6124a913e9b3a5c170617920d91b0f01111a8479da69f00e2cf27792`. The installed inference library can be newer than the checkpoint's save version.

The shared path is defined in `server/config.py`. `server/analysis.py` loads one detector per service, encodes the existing custom prompts once, and serializes camera inference. On this Windows laptop, automatic device selection uses CPU with float32 inference at image size 640. The older `yolov8n.pt` and `yolov8s.pt` files are not loaded by the application. Older standalone `benchmark_scene.py` and `benchmark_obstacles.py` scripts still explicitly measure YOLOv8n; their historical reports do not measure the current detector.

Install `requirements-vision.txt` into the existing environment. `python scripts/setup_models.py` preserves existing weights, downloads YOLO-World v2 only if missing, and downloads multilingual MiniLM into `models/semantic` if needed. Custom prompt encoding also needs the Ultralytics CLIP text encoder, cached locally after its initial download; it is not another YOLO detector.

Run `python scripts/test_yolo_world.py` for a CPU-compatible smoke test using the real bus photograph bundled with Ultralytics, or pass a local image path. It uses the application's prompts and thresholds and reports boxes, confidences, image positions, timings and a repeated-image obstacle event. Add `--output test_result.jpg` to save annotations. Continuous camera and physical speech behavior require separate testing.

Model files are excluded from Git. Preserve upstream licenses and cite Ultralytics and Sentence Transformers in your report. See the [Ultralytics YOLO-World documentation](https://docs.ultralytics.com/models/yolo-world/) and [license](https://www.ultralytics.com/license) for your intended distribution.

Face privacy uses `models/privacy/face_detection_yunet_2026may.onnx` (229,738 bytes, MIT), installed and checksum-verified by `scripts/setup_privacy.py`. The installed ONNX Runtime runs it on one CPU thread; no face recognition model is used. Missing/failed detection blocks new image release. Downloaded model/license/provenance assets are ignored by Git. See [privacy setup and verification](../docs/PRIVACY.md).

## Metric depth: official Small indoor checkpoint

`python scripts/setup_depth.py` downloads only `depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf` at revision `8078d68a9c75a972131914f6afd0c1723be0da7f`. Files: `config.json`, `preprocessor_config.json`, `model.safetensors` (99,173,660 bytes), and the upstream model card. The local `source.json` records provenance. The script checks the metric/20 m/DINOv2 Small/384-dimensional configuration before downloading weights; Base, Large, relative-depth and outdoor checkpoints are not selected.

Install `requirements-depth.txt`. This laptop already had compatible Transformers 5.22.2, PyTorch 2.15.0 CPU and safetensors; no package upgrade was needed. Set `ENABLE_DEPTH=true` and `INFERENCE_DEVICE=cpu`. The model is loaded once in a separate two-thread CPU process, with offline/local-only loading at runtime. Inference is on demand; the native camera frame and YOLO coordinates are reused. See [measured behavior, setup and limitations](../docs/AI_INTEGRATION.md) and the [official model card](https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf).

## Other model downloads

- **Gemma:** install Ollama, run `ollama pull gemma3:4b`, and keep Ollama running. Set `VLM_BASE_URL=http://127.0.0.1:11434/v1`, `VLM_MODEL=gemma3:4b` and `ALLOW_REMOTE_AI=false`. The current model is Q4_K_M, 3.9B, with vision capability. The current CPU image test timed out; installed/configured does not mean usable latency. No alternate model is selected automatically.
- **OCR:** install Tesseract itself (the Python package is not the engine), then run `python scripts/setup_ocr.py` for the official `tessdata_fast` `eng`, `fra` and `ara` packs. Existing packs are preserved. `OCR_LANGS=eng+fra+ara` selects them; `TESSERACT_CMD` and `TESSDATA_DIR` are optional real overrides.
- **Search:** `python scripts/setup_models.py` downloads `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` into `models/semantic`. `ENABLE_SEMANTIC=true` loads it for frame/question embeddings and semantic retrieval. The real verification produced 384-dimensional multilingual embeddings.
- **Speech:** `faster-whisper` uses `Systran/faster-whisper-base` on CPU/int8, loaded lazily once by `/api/transcribe`. Run `python -c "from server.speech import get_speech_model; get_speech_model()"` once with network access to populate its Hugging Face cache on a teammate's machine. It is already cached here. Android's native recognizer does not call Whisper.
- **CLIP:** YOLO-World's custom prompt encoding needs the Ultralytics `ViT-B-32` CLIP text encoder (local `weights/clip/ViT-B-32.pt` here). Let `setup_models.py`/the first YOLO warmup populate the cache while online, then verify with `scripts/test_yolo_world.py`. It is a text encoder used with the one detector, not another detector.

The older `models/yolov8n.pt`, `models/yolov8s.pt`, and Ollama `qwen3-vl:2b` are installed but unused by the app. They are preserved. Optional TinyCLIP/SmolVLM code paths have no installed checkpoints or selected `LOCAL_DETAIL_MODEL` in this environment.

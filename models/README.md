# Model assets

WorldLens uses `models/yolov8s-worldv2.pt`: Ultralytics YOLOv8s-World v2 (Small), architecture `yolov8s-worldv2.yaml`. The local checkpoint is 25,923,032 bytes, was saved with Ultralytics 8.1.21, and has SHA-256 `9b2c17ab6124a913e9b3a5c170617920d91b0f01111a8479da69f00e2cf27792`. The installed inference library can be newer than the checkpoint's save version.

The shared path is defined in `server/config.py`. `server/analysis.py` loads one detector per service, encodes the existing custom prompts once, and serializes camera inference. On this Windows laptop, automatic device selection uses CPU with float32 inference at image size 640. The older `yolov8n.pt` and `yolov8s.pt` files are not loaded by the application. Older standalone `benchmark_scene.py` and `benchmark_obstacles.py` scripts still explicitly measure YOLOv8n; their historical reports do not measure the current detector.

Install `requirements-vision.txt` into the existing environment. `python scripts/setup_models.py` preserves existing weights, downloads YOLO-World v2 only if missing, and downloads multilingual MiniLM into `models/semantic` if needed. Custom prompt encoding also needs the Ultralytics CLIP text encoder, cached locally after its initial download; it is not another YOLO detector.

Run `python scripts/test_yolo_world.py` for a CPU-compatible smoke test using the real bus photograph bundled with Ultralytics, or pass a local image path. It uses the application's prompts and thresholds and reports boxes, confidences, image positions, timings and a repeated-image obstacle event. Add `--output test_result.jpg` to save annotations. Continuous camera and physical speech behavior require separate testing.

Model files are excluded from Git. Preserve upstream licenses and cite Ultralytics and Sentence Transformers in your report. See the [Ultralytics YOLO-World documentation](https://docs.ultralytics.com/models/yolo-world/) and [license](https://www.ultralytics.com/license) for your intended distribution.

Face privacy uses `models/privacy/face_detection_yunet_2026may.onnx` (229,738 bytes, MIT), installed and checksum-verified by `scripts/setup_privacy.py`. The installed ONNX Runtime runs it on one CPU thread; no face recognition model is used. Missing/failed detection blocks new image release. Downloaded model/license/provenance assets are ignored by Git. See [privacy setup and verification](../docs/PRIVACY.md).

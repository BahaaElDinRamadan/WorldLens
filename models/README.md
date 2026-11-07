# Model assets

`yolov8n.pt` is copied from your original ZIP. Install `requirements-vision.txt` to use it. The checkpoint name is consistent with Ultralytics YOLOv8 nano; detection behavior is verified separately in TEST_RESULTS.md.

`python scripts/setup_models.py` downloads a multilingual MiniLM encoder into `models/semantic`. Model files are excluded from Git. Preserve the upstream licenses and cite Ultralytics and Sentence Transformers in your report. Ultralytics code/models may carry AGPL or commercial-license obligations; see https://www.ultralytics.com/license for your intended distribution.

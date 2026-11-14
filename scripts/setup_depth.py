"""Download only the official, pinned Metric Indoor Small checkpoint (~99 MB)."""
import json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from server.depth import MODEL_ID, MODEL_REVISION, validate_config

def main():
    from huggingface_hub import hf_hub_download, snapshot_download
    target = ROOT/'models/depth-anything-v2-metric-indoor-small'
    config = hf_hub_download(MODEL_ID, 'config.json', revision=MODEL_REVISION)
    validate_config(json.loads(Path(config).read_text(encoding='utf-8')))
    snapshot_download(MODEL_ID, revision=MODEL_REVISION, local_dir=target,
                      allow_patterns=['config.json', 'preprocessor_config.json', 'model.safetensors', 'README.md'])
    (target/'source.json').write_text(json.dumps({'model': MODEL_ID, 'revision': MODEL_REVISION}, indent=2))
    print('Installed:', MODEL_ID, 'revision', MODEL_REVISION)

if __name__ == '__main__':
    main()

"""Download an official, pinned Metric Indoor checkpoint.

    python scripts/setup_depth.py           # Small (~99 MB): works on any computer
    python scripts/setup_depth.py --large   # Large (~1.3 GB): more accurate, needs an NVIDIA GPU

When the Large model is present the server uses it automatically (see docs/DEPTH_EVALUATION.md);
a computer without a usable GPU falls back to Small, so install Small too.
"""
import json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from server.depth import MODEL_IDS, validate_config

REVISIONS = {'small': '8078d68a9c75a972131914f6afd0c1723be0da7f',
             'large': 'd2fc6a93601aabb1139a3bf0ebfcb4e89c67817f'}


def install(size):
    from huggingface_hub import hf_hub_download, snapshot_download
    model_id, revision = MODEL_IDS[size], REVISIONS[size]
    target = ROOT/f'models/depth-anything-v2-metric-indoor-{size}'
    config = hf_hub_download(model_id, 'config.json', revision=revision)
    if validate_config(json.loads(Path(config).read_text(encoding='utf-8'))) != size:
        raise ValueError(f'{model_id} is not the expected {size} checkpoint')
    snapshot_download(model_id, revision=revision, local_dir=target,
                      allow_patterns=['config.json', 'preprocessor_config.json', 'model.safetensors', 'README.md'])
    (target/'source.json').write_text(json.dumps({'model': model_id, 'revision': revision}, indent=2))
    print('Installed:', model_id, 'revision', revision)


def main():
    install('small')
    if '--large' in sys.argv[1:]:
        install('large')


if __name__ == '__main__':
    main()

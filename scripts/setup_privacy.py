"""Install only the official 230 KB YuNet weights; never starts a camera."""
import hashlib
import json
from pathlib import Path
import sys
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from server.config import DEFAULT_FACE_MODEL

SHA256 = 'ebafce4e3c118d6554634be5c27ab333b4c047a9a8c3faf1d7cf93101c22f0f0'
SIZE = 229738
SOURCE = 'https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/'
LICENSE = 'https://raw.githubusercontent.com/opencv/opencv_zoo/main/models/face_detection_yunet/LICENSE'


def ensure_model():
    target = DEFAULT_FACE_MODEL
    if target.is_file():
        data = target.read_bytes()
    else:
        with urlopen(SOURCE + target.name, timeout=30) as response:
            data = response.read(SIZE + 1)
        if len(data) != SIZE or hashlib.sha256(data).hexdigest() != SHA256:
            raise RuntimeError('YuNet size/checksum mismatch; model was not installed')
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    if len(data) != SIZE or hashlib.sha256(data).hexdigest() != SHA256:
        raise RuntimeError('Existing YuNet checksum mismatch; inspect the model before replacing it')
    if not (target.parent / 'LICENSE').is_file():
        with urlopen(LICENSE, timeout=15) as response:
            (target.parent / 'LICENSE').write_bytes(response.read(10000))
    (target.parent / 'source.json').write_text(json.dumps({
        'url': SOURCE + target.name, 'sha256': SHA256, 'bytes': SIZE, 'license': 'MIT',
    }, indent=2), encoding='utf-8')
    print('Face privacy model:', target, f'({SIZE:,} bytes; SHA-256 verified)')
    return target


if __name__ == '__main__':
    ensure_model()

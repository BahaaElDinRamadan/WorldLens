"""Download local fast English, French, and Arabic Tesseract data."""
from pathlib import Path
import os
import tempfile

import requests


ROOT = Path(__file__).resolve().parents[1]
DESTINATION = ROOT / 'models' / 'ocr' / 'tessdata'
SOURCE = 'https://raw.githubusercontent.com/tesseract-ocr/tessdata_fast/main'


def main():
    DESTINATION.mkdir(parents=True, exist_ok=True)
    for language in ('eng', 'fra', 'ara'):
        target = DESTINATION / f'{language}.traineddata'
        if target.is_file() and target.stat().st_size > 100_000:
            print(f'{language}: already installed')
            continue
        response = requests.get(f'{SOURCE}/{language}.traineddata', timeout=60)
        response.raise_for_status()
        if len(response.content) <= 100_000:
            raise RuntimeError(f'Downloaded {language} OCR data is unexpectedly small.')
        with tempfile.NamedTemporaryFile(
            dir=DESTINATION, prefix=language, suffix='.tmp', delete=False
        ) as temporary:
            temporary.write(response.content)
            temporary_path = Path(temporary.name)
        os.replace(temporary_path, target)
        print(f'{language}: installed ({target.stat().st_size:,} bytes)')

    print('OCR language data is stored locally in the ignored models/ocr directory.')
    print('Run scripts/doctor.py to verify Tesseract and language availability.')


if __name__ == '__main__':
    main()

"""Download the PP-OCRv3 English text detector (2.4 MB) used for "Writing ahead" alerts.

It only finds WHERE text is (it reads nothing); see server/writing.py and docs/WRITING_ALERTS.md.
Without it the server runs normally, just without writing alerts.
"""
from pathlib import Path
import shutil
import sys
ROOT = Path(__file__).resolve().parents[1]
FILE = 'models/text_detection_ppocr/text_detection_en_ppocrv3_2023may.onnx'


def main():
    from huggingface_hub import hf_hub_download
    target = ROOT/'models/textdet'/Path(FILE).name
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(hf_hub_download('opencv/opencv_zoo', FILE), target)
    print('Installed:', target)


if __name__ == '__main__':
    sys.exit(main())

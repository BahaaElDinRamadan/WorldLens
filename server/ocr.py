"""Local OCR discovery and confidence-filtered text. No identity/content inference."""
import os
import shutil
from pathlib import Path
import pytesseract
from PIL import ImageOps
from .config import ROOT

_TESSDATA_DIR = None


def configure():
    global _TESSDATA_DIR
    configured = os.getenv('TESSERACT_CMD')
    candidates = [configured, shutil.which('tesseract'), str(ROOT/'models/ocr/tesseract.exe')]
    for root in (os.getenv('ProgramFiles'), os.getenv('LOCALAPPDATA')):
        if root:
            candidates.extend([str(Path(root)/'Tesseract-OCR/tesseract.exe'), str(Path(root)/'Programs/Tesseract-OCR/tesseract.exe')])
    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            pytesseract.pytesseract.tesseract_cmd = candidate
            break
    try:
        data_dirs = [
            Path(os.getenv('TESSDATA_DIR', '')),
            ROOT/'models/ocr/tessdata',
        ]
        _TESSDATA_DIR = next(
            (directory for directory in data_dirs if directory.is_dir()
             and any(directory.glob('*.traineddata'))),
            None,
        )
        if _TESSDATA_DIR:
            os.environ['TESSDATA_PREFIX'] = str(_TESSDATA_DIR)
        available = set(pytesseract.get_languages(config=''))
        languages = '+'.join(x for x in os.getenv('OCR_LANGS','eng+fra+ara').split('+') if x in available)
        return languages, languages or 'unavailable: language packs missing'
    except (pytesseract.TesseractNotFoundError, pytesseract.TesseractError,
            OSError):
        return '', 'unavailable: install Tesseract executable'


def read_label(image, languages=None):
    if languages is None:
        languages, status = configure()
    else:
        status = languages or 'unavailable: install Tesseract executable'
    if not languages:
        return {'text':'', 'tokens':[], 'status':status}
    image = ImageOps.autocontrast(image.convert('L'))
    if image.width < 1000:
        image = image.resize((image.width*2, image.height*2))
    try:
        data = pytesseract.image_to_data(
            image,
            lang=languages,
            config='--psm 11',
            timeout=8,
            output_type=pytesseract.Output.DICT,
        )
        tokens = [{'text':text.strip(), 'confidence':float(conf)} for text,conf in zip(data['text'],data['conf']) if text.strip() and float(conf)>=60]
        return {'text':' '.join(t['text'] for t in tokens)[:1600], 'tokens':tokens, 'status':'ready: '+languages}
    except (pytesseract.TesseractNotFoundError, pytesseract.TesseractError,
            RuntimeError, OSError) as e:
        return {'text':'','tokens':[], 'status':'OCR failed: '+type(e).__name__}

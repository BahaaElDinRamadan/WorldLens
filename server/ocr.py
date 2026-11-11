"""Bounded local Tesseract OCR shared by imports, camera memory and text questions."""
from collections import OrderedDict
from copy import deepcopy
from dataclasses import dataclass
from functools import lru_cache
import csv
import hashlib
import io
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import threading
import time
import unicodedata

import numpy as np
import pytesseract
from PIL import Image, ImageFilter, ImageOps
from .config import ROOT

_CACHE = OrderedDict()
_LOCK = threading.Lock()
_CACHE_SECONDS = 60
_CACHE_SIZE = 32
_MAX_EDGE = 1600
_LANG_CODES = {'en': 'eng', 'fr': 'fra', 'ar': 'ara'}


@dataclass(frozen=True)
class Runtime:
    executable: str
    data_dir: Path | None
    osd_dir: Path | None
    languages: str
    status: str


@lru_cache(maxsize=1)
def runtime():
    configured = os.getenv('TESSERACT_CMD')
    candidates = [configured] if configured else [
        shutil.which('tesseract'), str(ROOT / 'models/ocr/tesseract.exe'),
    ]
    if not configured:
        for root in (os.getenv('ProgramFiles'), os.getenv('LOCALAPPDATA')):
            if root:
                candidates.extend([
                    str(Path(root) / 'Tesseract-OCR/tesseract.exe'),
                    str(Path(root) / 'Programs/Tesseract-OCR/tesseract.exe'),
                ])
    executable = next((str(Path(p).resolve()) for p in candidates if p and Path(p).is_file()), '')
    if not executable:
        return Runtime('', None, None, '', 'unavailable: install Tesseract executable')
    pytesseract.pytesseract.tesseract_cmd = executable
    explicit = os.getenv('TESSDATA_DIR')
    directories = [Path(p) for p in (
        explicit, str(ROOT / 'models/ocr/tessdata'), os.getenv('TESSDATA_PREFIX'),
        str(Path(executable).parent / 'tessdata'),
    ) if p]
    requested = list(dict.fromkeys(
        p.strip() for p in os.getenv('OCR_LANGS', 'eng+fra+ara').split('+') if p.strip()
    ))
    installed = {
        directory: {p.stem for p in directory.glob('*.traineddata')}
        for directory in directories if directory.is_dir()
    }
    if explicit:
        data_dir = Path(explicit)
    else:
        data_dir = max(installed, key=lambda p: len(set(requested) & installed[p]), default=None)
    available = installed.get(data_dir, set())
    languages = '+'.join(code for code in requested if code in available)
    missing = [code for code in requested if code not in available]
    status = 'ready: ' + languages if languages else 'unavailable: language packs missing'
    if missing:
        status += '; missing: ' + ', '.join(missing)
    osd_dir = next((p for p, codes in installed.items() if 'osd' in codes), None)
    return Runtime(executable, data_dir, osd_dir, languages, status)


def configure():
    engine = runtime()
    return engine.languages, engine.status


def clear_cache():
    with _LOCK:
        _CACHE.clear()


def requested_language(question):
    value = unicodedata.normalize('NFKC', question).casefold()
    patterns = {
        'fr': r'\b(?:french|fran[cç]ais(?:e)?)\b|بالفرنسية|فرنسي',
        'ar': r'\b(?:arabic|arabe)\b|بالعربية|عربي',
        'en': r'\b(?:english|anglais(?:e)?)\b|بالإنجليزية|بالانجليزية|انجليزي',
    }
    return next((code for code, pattern in patterns.items() if re.search(pattern, value)), None)


def text_language(text, fallback='en'):
    # Arabic script is distinctive; English/French short labels can be ambiguous.
    letters = [c for c in text if c.isalpha()]
    arabic = sum('\u0600' <= c <= '\u06ff' for c in letters)
    if arabic >= 2 and arabic >= len(letters) * .35:
        return 'ar'
    words = set(re.findall(r"[^\W\d_]+", text.casefold()))
    french = {'bonjour', 'merci', 'sortie', 'entrée', 'accès', 'réservé', 'français',
              'veuillez', 'fermé', 'interdit', 'étudiants', 'les', 'des', 'une', 'vous', 'votre'}
    english = {'hello', 'please', 'students', 'exit', 'entrance', 'open', 'closed',
               'the', 'your', 'thank', 'read', 'text', 'outside', 'food', 'no', 'smoking'}
    if re.search('[àâçéèêëîïôùûüÿœ]', text.casefold()) or len(words & french) >= 2:
        return 'fr'
    if len(words & english) >= 2:
        return 'en'
    return fallback


def _run(image, engine, languages, psm, timeout, *, osd=False):
    output = io.BytesIO()
    image.save(output, format='PNG')
    command = [
        engine.executable, 'stdin', 'stdout', '--tessdata-dir',
        str(engine.osd_dir if osd else engine.data_dir),
        '-l', 'osd' if osd else languages, '--psm', str(psm),
    ]
    if not osd:
        command.extend(['--oem', '1', '-c', 'user_defined_dpi=300', '-c', 'tessedit_create_tsv=1'])
    # Limit only the OCR child, leaving YOLO/Gemma thread settings untouched.
    environment = dict(os.environ, OMP_THREAD_LIMIT='1')
    result = subprocess.run(
        command, input=output.getvalue(), stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        timeout=max(.05, timeout), env=environment,
        creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
    )
    if result.returncode:
        raise RuntimeError('Tesseract could not recognize this image')
    return result.stdout.decode('utf-8', errors='strict')


def _prepare(image):
    image = ImageOps.exif_transpose(image)
    if image.mode in ('RGBA', 'LA') or 'transparency' in image.info:
        rgba = image.convert('RGBA')
        image = Image.alpha_composite(Image.new('RGBA', rgba.size, 'white'), rgba)
    gray = image.convert('L')
    gray.thumbnail((_MAX_EDGE, _MAX_EDGE), Image.Resampling.LANCZOS)
    factor = min(2, _MAX_EDGE / max(gray.size))
    if factor > 1:
        gray = gray.resize(tuple(round(n * factor) for n in gray.size), Image.Resampling.LANCZOS)
    return ImageOps.autocontrast(gray, cutoff=1)


def _enhance(image):
    try:
        import cv2
        pixels = np.asarray(image)
        pixels = cv2.createCLAHE(clipLimit=2, tileGridSize=(8, 8)).apply(pixels)
        binary = cv2.adaptiveThreshold(
            pixels, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 11,
        )
        # Estimate modest skew from several horizontal text edges, not a single edge.
        edges = cv2.Canny(binary, 50, 150)
        lines = cv2.HoughLinesP(
            edges, 1, np.pi / 180, threshold=35,
            minLineLength=max(25, image.width // 15), maxLineGap=12,
        )
        angles = []
        if lines is not None:
            for x1, y1, x2, y2 in lines.reshape(-1, 4):
                angle = math.degrees(math.atan2(int(y2) - int(y1), int(x2) - int(x1)))
                if abs(angle) <= 12:
                    angles.append(angle)
        if len(angles) >= 3:
            angle = float(np.median(angles))
            if .5 <= abs(angle) <= 12:
                height, width = binary.shape
                matrix = cv2.getRotationMatrix2D((width / 2, height / 2), angle, 1)
                binary = cv2.warpAffine(binary, matrix, (width, height), borderValue=255)
        return Image.fromarray(binary)
    except ImportError:
        return image.filter(ImageFilter.UnsharpMask(radius=1, percent=120, threshold=3))


def _alternate_scale(image):
    factor = .5
    try:
        import cv2
        _, ink = cv2.threshold(np.asarray(image), 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        stats = cv2.connectedComponentsWithStats(ink)[2][1:]
        heights = stats[(stats[:, 4] > 30) & (stats[:, 3] >= 10) & (stats[:, 2] >= 3), 3]
        if heights.size:
            factor = min(1, max(.25, 15 / float(np.median(heights))))
    except ImportError:
        pass
    return image.resize(tuple(max(1, round(n * factor)) for n in image.size), Image.Resampling.BICUBIC)


def _arabic_lines(lines):
    """Join nearby RTL fragments that sparse-page segmentation split into blocks."""
    records = []
    for words in lines:
        boxes = [word['_box'] for word in words]
        bounds = (min(b[0] for b in boxes), min(b[1] for b in boxes),
                  max(b[0] + b[2] for b in boxes), max(b[1] + b[3] for b in boxes))
        letters = [c for word in words for c in word['text'] if c.isalpha()]
        arabic = bool(letters) and sum('\u0600' <= c <= '\u06ff' for c in letters) > len(letters) / 2
        records.append(dict(parts=[(bounds[0], words)], bounds=bounds, arabic=arabic))
    for index, record in enumerate(records):
        if not record['parts'] or not record['arabic']:
            continue
        for other in records[index + 1:]:
            if not other['parts'] or not other['arabic']:
                continue
            a, b = record['bounds'], other['bounds']
            overlap = min(a[3], b[3]) - max(a[1], b[1])
            height = min(a[3] - a[1], b[3] - b[1])
            gap = max(a[0], b[0]) - min(a[2], b[2])
            if height > 0 and overlap >= height * .5 and 0 <= gap <= height * 3:
                record['parts'].extend(other['parts'])
                record['bounds'] = (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))
                other['parts'] = []
    return [
        [word for _, part in sorted(record['parts'], key=lambda p: p[0], reverse=True) for word in part]
        for record in records if record['parts']
    ]


def _parse(tsv):
    lines = OrderedDict()
    rejected = False
    for row in csv.DictReader(io.StringIO(tsv), delimiter='\t', quoting=csv.QUOTE_NONE):
        text = unicodedata.normalize('NFC', row.get('text') or '').strip()
        if not text:
            continue
        confidence = float(row.get('conf', -1))
        if confidence < 60 or not any(c.isalnum() for c in text):
            rejected = True
            continue
        key = tuple(row.get(k, '0') for k in ('page_num', 'block_num', 'par_num', 'line_num'))
        box = tuple(int(row.get(k, 0)) for k in ('left', 'top', 'width', 'height'))
        lines.setdefault(key, []).append({'text': text, 'confidence': confidence, '_box': box})
    tokens, output = [], []
    for words in _arabic_lines(lines.values()):
        length = sum(sum(c.isalnum() for c in w['text']) for w in words)
        confidence = sum(w['confidence'] for w in words) / len(words)
        short_latin = (length == 2 and len(words) == 1
                       and words[0]['text'].isascii()
                       and words[0]['text'].isalpha()
                       and words[0]['text'].casefold() not in {'no', 'go', 'on', 'in', 'le', 'la', 'un', 'de', 'du', 'et'})
        coherent = any(
            sum(c.isalpha() for c in word['text']) >= 3
            or sum(c.isalpha() and '\u0600' <= c <= '\u06ff' for c in word['text']) >= 2
            or sum(c.isdigit() for c in word['text']) >= 2
            for word in words
        ) or (len(words) == 1 and not short_latin and length == 2)
        if length < 2 or confidence < 70 or short_latin or not coherent:
            rejected = True
            continue
        # Tesseract's iterator already returns logical RTL word order.
        output.append(' '.join(w['text'] for w in words))
        tokens.extend({'text': word['text'], 'confidence': word['confidence']} for word in words)
    text = '\n'.join(output)[:3000]
    confidence = sum(t['confidence'] for t in tokens) / max(1, len(tokens))
    score = confidence + min(sum(c.isalnum() for c in text), 100) * .20 if text else 0
    return dict(text=text, tokens=tokens, confidence=round(confidence, 1), partial=rejected, _score=score)


def _recognize(image, engine, languages, deadline):
    rotation = 0
    if engine.osd_dir and time.monotonic() < deadline:
        try:
            osd = _run(image, engine, languages, 0, min(1, deadline - time.monotonic()), osd=True)
            angle = re.search(r'Rotate:\s*(\d+)', osd)
            confidence = re.search(r'Orientation confidence:\s*([\d.]+)', osd)
            if angle and confidence and float(confidence[1]) >= 3:
                rotation = int(angle[1])
                image = image.rotate(-rotation, expand=True, fillcolor=255)
        except (RuntimeError, subprocess.TimeoutExpired):
            pass
    best = dict(text='', tokens=[], confidence=0, partial=False, _score=0)
    best_rotation = rotation
    attempts = [(image, 11, rotation)]
    short_votes = {}
    smaller = _alternate_scale(image)
    # Compare preprocessing and scale before trying additional orientations.
    for index in range(6):
        if time.monotonic() >= deadline:
            break
        if index == 1:
            attempts.append((_enhance(image), 6, rotation))
        elif index == 2:
            # Oversized Arabic glyphs can lose complete lines in the LSTM decoder.
            attempts.append((smaller, 6, rotation))
        elif index >= 3:
            angle = (90, 270, 180)[index - 3]
            attempts.append((smaller.rotate(angle, expand=True, fillcolor=255), 11, (rotation - angle) % 360))
        candidate, psm, candidate_rotation = attempts[index]
        try:
            result = _parse(_run(
                ImageOps.expand(candidate, border=10, fill=255), engine, languages, psm,
                min(2.5, deadline - time.monotonic()),
            ))
        except subprocess.TimeoutExpired:
            continue
        signature = ' '.join(result['text'].casefold().split())
        length = sum(c.isalnum() for c in signature)
        if signature:
            short_votes[signature] = short_votes.get(signature, 0) + 1
        # Tiny fragments on textured camera backgrounds need repeat agreement.
        if 0 < length < 5 and short_votes[signature] < 2:
            continue
        if result['_score'] > best['_score']:
            best, best_rotation = result, candidate_rotation
        if index >= 2 and best['confidence'] >= 88 and sum(c.isalnum() for c in best['text']) >= 5:
            break
    best.pop('_score')
    best['rotation'] = best_rotation
    return best


def read_label(image, languages=None, *, language_hint=None):
    engine = runtime()
    languages = engine.languages if languages is None else '+'.join(
        code for code in languages.split('+') if code in engine.languages.split('+')
    )
    empty = dict(text='', tokens=[], confidence=0, partial=False, language=None, direction='auto', cached=False)
    if not languages:
        return dict(empty, status=engine.status)
    preferred = _LANG_CODES.get(language_hint)
    if preferred in languages.split('+'):
        languages = '+'.join([preferred] + [p for p in languages.split('+') if p != preferred])
    started = time.monotonic()
    timeout = min(15, max(1, float(os.getenv('OCR_TIMEOUT_SECONDS', '6'))))
    image = _prepare(image)
    digest = hashlib.sha256(image.tobytes()).digest()
    key = (str(engine.data_dir), languages, image.size, digest)
    if not _LOCK.acquire(timeout=timeout):
        return dict(empty, status='OCR busy; try again')
    try:
        cached = _CACHE.get(key)
        if cached and started - cached[0] < _CACHE_SECONDS:
            _CACHE.move_to_end(key)
            return dict(deepcopy(cached[1]), cached=True)
        # A flat frame has no recoverable text. Cache this negative result too.
        if np.asarray(image).std() < 2:
            result = dict(empty, status='ready: ' + languages)
        else:
            result = _recognize(image, engine, languages, time.monotonic() + timeout)
            result.update(
                status='ready: ' + languages, cached=False,
                language=text_language(result['text'], language_hint or 'en') if result['text'] else None,
            )
            result['direction'] = 'rtl' if result['language'] == 'ar' else 'auto'
        _CACHE[key] = (time.monotonic(), deepcopy(result))
        _CACHE.move_to_end(key)
        while len(_CACHE) > _CACHE_SIZE:
            _CACHE.popitem(last=False)
        return result
    except (OSError, RuntimeError, ValueError, subprocess.TimeoutExpired) as exc:
        return dict(empty, status='OCR failed: ' + type(exc).__name__)
    finally:
        _LOCK.release()

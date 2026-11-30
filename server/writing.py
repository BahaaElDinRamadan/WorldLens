"""Tell a blind user when writing is in view ("Writing ahead. Ask me to read it.").

Two stages, measured on 100 NYU Depth V2 rooms with and without an added sign
(docs/WRITING_ALERTS.md):
  1. PP-OCRv3 DB text detector (OpenCV DNN, 2.4 MB, ~30 ms on the CPU) finds where text may be.
     Alone it also fires on patterned bedding and picture frames (18/100 rooms).
  2. The candidate region is confirmed by Gemma ("is there legible writing?", ~0.5 s), or by
     Tesseract when no image model is configured. Detector + Gemma found 99/100 added signs with
     about 2/100 false alarms; detector + Tesseract found 66/100 with 1/100.
Nothing is read aloud here; the user asks for the reading, which goes to the normal reading path.
"""
import base64
import io
import json
import logging
from pathlib import Path
from urllib.parse import urlparse

from .config import ROOT

log = logging.getLogger('worldlens')

MODEL = ROOT/'models/textdet/text_detection_en_ppocrv3_2023may.onnx'
MIN_SCORE = .7
MIN_AREA_PX = 120
CONFIRM_PROMPT = ('Is there legible writing (letters, words or numbers that a person could read) in this image? '
                  'Patterns, pictures, frames and textures are not writing. Reply only JSON {"writing": true|false}.')


class TextSpotter:
    def __init__(self, model=MODEL):
        self.model = None
        self.status = 'not loaded'
        try:
            import cv2
            if not Path(model).is_file():
                self.status = 'unavailable: run scripts/setup_textdet.py'
                return
            net = cv2.dnn_TextDetectionModel_DB(cv2.dnn.readNet(str(model)))
            net.setBinaryThreshold(.3).setPolygonThreshold(.5).setMaxCandidates(200).setUnclipRatio(2.0)
            self.model, self.size = net, None
            self.status = 'ready'
        except Exception as exc:  # writing alerts are optional; never break the server
            self.status = f'unavailable: {type(exc).__name__}'
            log.warning('Text detector unavailable: %s', exc)

    def find(self, image):
        """Largest likely text region as (x1, y1, x2, y2), or None. `image` is a PIL RGB image."""
        if self.model is None:
            return None
        import cv2
        import numpy as np
        # The network needs sides that are multiples of 32; keep the frame's orientation.
        size = (max(32, round(image.width/32)*32), max(32, round(image.height/32)*32))
        if size != self.size:
            self.model.setInputParams(1.0/255.0, size, (122.67891434, 116.66876762, 104.00698793))
            self.size = size
        boxes, scores = self.model.detect(cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR))
        regions = [cv2.boundingRect(np.array(b, dtype=np.int32)) for b, s in zip(boxes, scores)
                   if s >= MIN_SCORE and cv2.contourArea(np.array(b, dtype=np.float32)) >= MIN_AREA_PX]
        if not regions:
            return None
        x, y, w, h = max(regions, key=lambda r: r[2]*r[3])
        pad = int(h*.6)+4
        return (max(0, x-pad), max(0, y-pad), min(image.width, x+w+pad), min(image.height, y+h+pad))


def side_of(box, width):
    center = (box[0]+box[2])/2/width
    return 'left' if center < 1/3 else 'right' if center > 2/3 else 'ahead'


def confirm(crop, settings, languages=''):
    """True when the cropped region really carries legible writing."""
    base = urlparse(settings.vlm_base or '')
    if settings.vlm_model and base.hostname in ('localhost', '127.0.0.1', '::1') and base.port == 11434:
        import httpx
        buffer = io.BytesIO()
        crop.save(buffer, 'JPEG', quality=90)
        response = httpx.post(f'{base.scheme}://{base.netloc}/api/chat', timeout=10, json={
            'model': settings.vlm_model, 'stream': False, 'format': 'json',
            'options': {'num_predict': 12, 'temperature': 0},
            'messages': [{'role': 'user', 'content': CONFIRM_PROMPT,
                          'images': [base64.b64encode(buffer.getvalue()).decode('ascii')]}]})
        response.raise_for_status()
        return json.loads(response.json()['message']['content']).get('writing') is True
    from .ocr import read_label
    return has_writing(read_label(crop, languages))


def has_writing(ocr_result):
    """Legible writing per OCR: one confident word of 3+ letters, or 2 confident words."""
    words = [t for t in ocr_result.get('tokens', [])
             if (t.get('confidence') or 0) >= 60 and sum(ch.isalnum() for ch in t.get('text', '')) >= 2]
    return any(sum(ch.isalpha() for ch in t['text']) >= 3 for t in words) or len(words) >= 2

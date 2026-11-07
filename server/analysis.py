from functools import lru_cache
import threading
import numpy as np
import pytesseract
from .config import ROOT
from .compute import inference_device

class Analyzer:
    def __init__(self, settings):
        self.settings = settings
        self.model = None
        self.device = None
        self.encoder = None
        self.languages = ''
        self.lock = threading.Lock()
        self.detector_lock = threading.Lock()
        # Cache only public detector labels. OCR and user questions can contain private text.
        self.encode_labels = lru_cache(maxsize=128)(self.encode)
        self.status = {'ocr':'loading','objects':'loading','search':'loading'}

    def warmup(self):
        from .ocr import configure
        self.languages, self.status['ocr'] = configure()
        if self.settings.vision or self.settings.semantic:
            try:
                self.device = inference_device()
            except ImportError:
                self.device = None
            self.status['compute'] = self.device or 'PyTorch unavailable'
        if self.settings.vision:
            try:
                from ultralytics import YOLO
                weights = ROOT/'models/yolov8n.pt'
                if not weights.exists():
                    raise FileNotFoundError('Run python scripts/setup_models.py')
                self.model = YOLO(str(weights))
                self.status['objects'] = 'YOLOv8n ready'
            except Exception as e:
                self.status['objects'] = f'unavailable: {type(e).__name__}; install requirements-vision.txt'
        else:
            self.status['objects'] = 'disabled'
        if self.settings.semantic:
            try:
                from sentence_transformers import SentenceTransformer
                model_path = ROOT/'models/semantic'
                if not model_path.exists():
                    raise FileNotFoundError('Run setup_models.py')
                self.encoder = SentenceTransformer(str(model_path), device=self.device, local_files_only=True)
                self.status['search'] = 'multilingual semantic + keyword'
            except Exception:
                self.status['search'] = 'keyword fallback; run scripts/setup_models.py for semantic search'
        else:
            self.status['search'] = 'keyword fallback'

    def encode(self, text):
        if not self.encoder or not text.strip():
            return None
        with self.lock:
            return self.encoder.encode(text, normalize_embeddings=True).tolist()

    def analyze(self, image, fast=False):
        text = ''
        objects = []
        if self.languages and not fast:
            try:
                text = ' '.join(pytesseract.image_to_string(image,lang=self.languages,timeout=12).split())[:3000]
            except Exception as e:
                self.status['ocr'] = f'OCR error: {type(e).__name__}'
        if self.model:
            try:
                with self.detector_lock:
                    result = self.model(image,verbose=False,conf=0.45,device=self.device)[0]
                objects = [{'label':self.model.names[int(b.cls.item())], 'confidence':round(float(b.conf.item()),3),
                            'box':[round(float(n),1) for n in b.xyxy[0].tolist()]} for b in result.boxes]
            except Exception as e:
                self.status['objects'] = f'detection error: {type(e).__name__}'
        combined = ' '.join([text]+[o['label'] for o in objects])
        if fast:
            labels = ' '.join(sorted({obj['label'] for obj in objects}))
            embedding = self.encode_labels(labels) if labels else None
        else:
            embedding = self.encode(combined)
        return text, objects, combined, embedding

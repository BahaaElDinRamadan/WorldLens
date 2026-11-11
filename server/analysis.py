import threading
from .ocr import read_label
from .config import ROOT, YOLO_WORLD_WEIGHTS
from .compute import inference_device
from .languages import LABELS


WORLD_CLASSES = tuple(dict.fromkeys((
    *LABELS,
    'door', 'wall', 'stairs', 'steps', 'curb', 'ramp', 'railing',
    'barrier', 'traffic cone', 'box', 'luggage', 'stroller',
    'covered camera lens',
    'hinged door', 'open door', 'closed door', 'wooden door', 'glass door',
    'partially open door', 'door panel', 'a door opened inward', 'doorway',
    'door frame', 'door handle', 'plain wall', 'interior wall', 'window',
    'glass window', 'mirror', 'curtain', 'cabinet', 'cupboard', 'wardrobe',
    'closet', 'bookshelf', 'bookcase', 'sofa', 'armchair', 'dresser',
)))

WORLD_CLASS_ALIASES = {
    'hinged door': 'door',
    'open door': 'door',
    'closed door': 'door',
    'wooden door': 'door',
    'glass door': 'door',
    'partially open door': 'door',
    'door panel': 'door',
    'a door opened inward': 'door',
    'plain wall': 'wall',
    'interior wall': 'wall',
    'glass window': 'window',
    'cupboard': 'cabinet',
    'wardrobe': 'cabinet',
    'closet': 'cabinet',
    'bookcase': 'bookshelf',
    'sofa': 'couch',
    'armchair': 'chair',
}
DOOR_CUE_CLASSES = frozenset({
    'door', 'hinged door', 'open door', 'closed door', 'wooden door',
    'glass door', 'partially open door', 'door panel', 'a door opened inward',
    'doorway', 'door frame', 'door handle',
})
ROOM_DETAIL_CLASSES = frozenset({
    'window', 'glass window', 'mirror', 'curtain', 'cabinet', 'cupboard',
    'wardrobe', 'closet', 'bookshelf', 'bookcase', 'sofa', 'armchair',
    'dresser',
})


def _box_iou(first, second):
    x1 = max(first[0], second[0])
    y1 = max(first[1], second[1])
    x2 = min(first[2], second[2])
    y2 = min(first[3], second[3])
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    first_area = max(0, first[2] - first[0]) * max(0, first[3] - first[1])
    second_area = max(0, second[2] - second[0]) * max(0, second[3] - second[1])
    return intersection / max(1, first_area + second_area - intersection)


def _merge_prompt_aliases(objects):
    merged = []
    for obj in sorted(objects, key=lambda item: item['confidence'], reverse=True):
        if any(
            existing['label'] == obj['label']
            and _box_iou(existing['box'], obj['box']) >= .65
            for existing in merged
        ):
            continue
        merged.append(obj)
    return merged


class Analyzer:
    def __init__(self, settings):
        self.settings = settings
        self.model = None
        self.device = None
        self.encoder = None
        self.languages = ''
        self.lock = threading.Lock()
        self.detector_lock = threading.Lock()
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
                with self.detector_lock:
                    if self.model is None:
                        from ultralytics import YOLOWorld
                        if not YOLO_WORLD_WEIGHTS.is_file():
                            raise FileNotFoundError(f'{YOLO_WORLD_WEIGHTS} is missing')
                        model = YOLOWorld(str(YOLO_WORLD_WEIGHTS))
                        model.to(self.device or 'cpu')
                        # Encode prompts once; every camera shares this detector.
                        model.set_classes(list(WORLD_CLASSES))
                        self.model = model
                    self.status['objects'] = f'YOLO-World ready ({len(WORLD_CLASSES)} classes)'
            except Exception as e:
                self.status['objects'] = f'unavailable: {type(e).__name__}: {str(e)[:160]}'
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
                result = read_label(image, self.languages)
                text = result['text']
                self.status['ocr'] = result['status']
            except Exception as e:
                self.status['ocr'] = f'OCR error: {type(e).__name__}'
        if self.model:
            try:
                with self.detector_lock:
                    result = self.model(image,verbose=False,conf=0.10,imgsz=640,device=self.device,save=False)[0]
                candidates = []
                for box in result.boxes:
                    prompt_label = self.model.names[int(box.cls.item())]
                    confidence = float(box.conf.item())
                    minimum = (
                        .10 if prompt_label in DOOR_CUE_CLASSES else
                        .18 if prompt_label in ROOM_DETAIL_CLASSES else
                        .25
                    )
                    if confidence < minimum:
                        continue
                    candidates.append({
                        'label': WORLD_CLASS_ALIASES.get(prompt_label, prompt_label),
                        'confidence': round(confidence, 3),
                        'box': [round(float(n), 1) for n in box.xyxy[0].tolist()],
                    })
                objects = _merge_prompt_aliases(candidates)
                self.status['objects'] = f'YOLO-World ready ({len(WORLD_CLASSES)} classes)'
            except Exception as e:
                self.status['objects'] = f'detection error: {type(e).__name__}: {str(e)[:160]}'
        combined = ' '.join([text]+[o['label'] for o in objects])
        if fast:
            embedding = None
        else:
            embedding = self.encode(combined)
        return text, objects, combined, embedding

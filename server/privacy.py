"""Fail-closed face redaction. No recognition, identities, or face tracking."""
from collections import OrderedDict
from dataclasses import dataclass, replace
from functools import lru_cache
import hashlib
import io
import math
from pathlib import Path
import threading
import time

import numpy as np
from PIL import Image, ImageFilter, ImageOps

from .config import DEFAULT_FACE_MODEL


class PrivacyError(RuntimeError):
    pass


@dataclass(frozen=True)
class ProtectedImage:
    jpeg: bytes
    boxes: tuple
    elapsed_ms: float
    cached: bool = False


class _YuNetCPU:
    """YuNet's stride-head decoder with one non-spinning CPU inference thread."""
    def __init__(self, model_path):
        import onnxruntime as ort
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.add_session_config_entry('session.intra_op.allow_spinning', '0')
        options.add_session_config_entry('session.inter_op.allow_spinning', '0')
        self.session = ort.InferenceSession(
            str(model_path), sess_options=options, providers=['CPUExecutionProvider'],
        )
        self.size = None

    def setInputSize(self, size):
        self.size = size

    def detect(self, pixels):
        import cv2
        height, width = pixels.shape[:2]
        if (width, height) != self.size:
            raise PrivacyError('Unexpected face detector input dimensions')
        padded_height, padded_width = math.ceil(height/32)*32, math.ceil(width/32)*32
        padded = np.zeros((padded_height, padded_width, 3), dtype=np.float32)
        padded[:height, :width] = pixels
        tensor = np.ascontiguousarray(padded.transpose(2, 0, 1)[None])
        names = [f'{head}_{stride}' for head in ('cls', 'obj', 'bbox') for stride in (8, 16, 32)]
        outputs = dict(zip(names, self.session.run(names, {'input': tensor})))
        boxes, scores = [], []
        for stride in (8, 16, 32):
            cls = outputs[f'cls_{stride}'].reshape(-1)
            obj = outputs[f'obj_{stride}'].reshape(-1)
            bounds = outputs[f'bbox_{stride}'].reshape(-1, 4)
            count = (padded_height//stride)*(padded_width//stride)
            if len(cls) != count or len(obj) != count or len(bounds) != count:
                raise PrivacyError('Invalid YuNet output dimensions')
            if not all(np.isfinite(value).all() for value in (cls, obj, bounds)):
                raise PrivacyError('Invalid YuNet output values')
            confidence = np.sqrt(np.clip(cls, 0, 1)*np.clip(obj, 0, 1))
            selected = np.flatnonzero(confidence >= .5)
            if not selected.size:
                continue
            center = np.column_stack((selected % (padded_width//stride),
                                      selected // (padded_width//stride)))
            center = (center + bounds[selected, :2])*stride
            size = np.exp(bounds[selected, 2:])*stride
            decoded = np.column_stack((center-size/2, size))
            if not np.isfinite(decoded).all() or (size <= 0).any():
                raise PrivacyError('Invalid YuNet bounding boxes')
            boxes.extend(decoded.tolist())
            scores.extend(confidence[selected].tolist())
        if not boxes:
            return 1, None
        # Match the official YuNet NMS; landmarks are neither requested nor retained.
        kept = cv2.dnn.NMSBoxes(np.asarray(boxes).astype(int).tolist(), scores, .5, .3, top_k=5000)
        indices = np.asarray(kept, dtype=int).reshape(-1)
        faces = np.zeros((len(indices), 15), dtype=np.float32)
        for index, chosen in enumerate(indices):
            faces[index, :4] = boxes[chosen]
            faces[index, 14] = scores[chosen]
        return 1, faces


class FacePrivacy:
    def __init__(self, model_path):
        self.model_path = Path(model_path)
        self.model = None
        self.lock = threading.Lock()
        self.cache = OrderedDict()
        self.safe_bytes = OrderedDict()
        self.status = 'loading'

    def _load(self):
        if self.model is None:
            if not self.model_path.is_file():
                raise PrivacyError('Face model missing; run scripts/setup_privacy.py')
            self.model = _YuNetCPU(self.model_path)
            if self.model is None:
                raise PrivacyError('Face detector could not be initialized')
        self.status = 'ready: YuNet face pixelation + Gaussian blur'

    def warmup(self):
        with self.lock:
            try:
                self._load()
            except Exception as exc:
                self.status = 'unavailable: ' + type(exc).__name__
                raise PrivacyError('Face detector unavailable; image release blocked') from exc

    @staticmethod
    def _remember(cache, key, value):
        cache[key] = value
        cache.move_to_end(key)
        while len(cache) > 16:
            cache.popitem(last=False)

    def protect(self, original, *, detector_image=None):
        started = time.perf_counter()
        oriented = ImageOps.exif_transpose(original)
        if oriented.mode in ('RGBA', 'LA') or 'transparency' in oriented.info:
            rgba = oriented.convert('RGBA')
            oriented = Image.alpha_composite(Image.new('RGBA', rgba.size, 'white'), rgba)
        # A fresh image drops source EXIF/GPS and other image metadata.
        image = Image.fromarray(np.asarray(oriented.convert('RGB')).copy())
        if min(image.size) < 1 or image.width * image.height > 16_000_000:
            raise PrivacyError('Invalid image dimensions')
        key = (image.size, hashlib.sha256(image.tobytes()).digest())
        if detector_image is not None:
            # Preview-only photometric preprocessing: detection and redaction
            # retain identical geometry. Default stored-image behavior is unchanged.
            if (not isinstance(detector_image, Image.Image)
                    or detector_image.mode != 'RGB' or detector_image.size != image.size
                    or detector_image.getexif().get(274, 1) != 1):
                raise PrivacyError('Detector input must be oriented RGB matching the original image')
            # Never reuse detections from a different preprocessing input.
            key += ('detector-input-v1', hashlib.sha256(detector_image.tobytes()).digest())
        with self.lock:
            hit = self.cache.get(key)
            if hit and time.monotonic() - hit[0] < 60:
                self.cache.move_to_end(key)
                return replace(hit[1], cached=True, elapsed_ms=round((time.perf_counter()-started)*1000, 2))
            try:
                import cv2
                self._load()
                scale = min(1, 640 / max(image.size))
                size = tuple(max(1, round(n * scale)) for n in image.size)
                detector_source = image if detector_image is None else detector_image
                detection = detector_source.resize(size, Image.Resampling.BILINEAR) if size != image.size else detector_source
                pixels = np.ascontiguousarray(np.asarray(detection)[:, :, ::-1])
                self.model.setInputSize(size)
                success, faces = self.model.detect(pixels)
                if success != 1:
                    raise PrivacyError('Face detector did not complete')
                boxes = []
                if faces is not None:
                    faces = np.asarray(faces)
                    if faces.ndim != 2 or faces.shape[1] != 15 or not np.isfinite(faces).all():
                        raise PrivacyError('Invalid face detector output')
                    for face in faces:
                        x, y, width, height = [float(n) / scale for n in face[:4]]
                        if width <= 0 or height <= 0 or not 0 <= float(face[14]) <= 1:
                            raise PrivacyError('Invalid face region')
                        pad_x, pad_y = width * .30 + 4, height * .35 + 4
                        box = (max(0, math.floor(x-pad_x)), max(0, math.floor(y-pad_y)),
                               min(image.width, math.ceil(x+width+pad_x)),
                               min(image.height, math.ceil(y+height+pad_y)))
                        if box[2] <= box[0] or box[3] <= box[1]:
                            raise PrivacyError('Face region lies outside image')
                        boxes.append(box)
                for box in boxes:
                    region = image.crop(box)
                    cells = min(4, *region.size)
                    region = region.resize((cells, cells), Image.Resampling.BOX).resize(
                        region.size, Image.Resampling.NEAREST,
                    ).filter(ImageFilter.GaussianBlur(radius=max(8, min(region.size)/6)))
                    image.paste(region, box)
                output = io.BytesIO()
                image.save(output, 'JPEG', quality=85)
                protected = ProtectedImage(output.getvalue(), tuple(boxes), round((time.perf_counter()-started)*1000, 2))
                self._remember(self.cache, key, (time.monotonic(), protected))
                self._remember(self.safe_bytes, hashlib.sha256(protected.jpeg).digest(), protected)
                self.status = 'ready: YuNet face pixelation + Gaussian blur'
                return protected
            except Exception as exc:
                self.status = 'unavailable: ' + type(exc).__name__
                if isinstance(exc, PrivacyError):
                    raise
                raise PrivacyError('Face filtering failed; image release blocked') from exc

    def protect_bytes(self, raw):
        digest = hashlib.sha256(raw).digest()
        with self.lock:
            hit = self.safe_bytes.get(digest)
            if hit is not None:
                self.safe_bytes.move_to_end(digest)
                return replace(hit, cached=True, elapsed_ms=0)
        try:
            with Image.open(io.BytesIO(raw)) as original:
                result = self.protect(original)
        except PrivacyError:
            raise
        except Exception as exc:
            raise PrivacyError('Invalid image; image release blocked') from exc
        with self.lock:
            self._remember(self.safe_bytes, digest, result)
        return result


_INSTANCE_LOCK = threading.Lock()


@lru_cache(maxsize=1)
def _instance(resolved_path):
    return FacePrivacy(resolved_path)


def get_privacy(model_path=None):
    if model_path is None:
        import os
        model_path = os.getenv('FACE_DETECTOR_MODEL') or DEFAULT_FACE_MODEL
    path = Path(model_path)
    if not path.is_absolute():
        from .config import ROOT
        path = ROOT / path
    with _INSTANCE_LOCK:
        return _instance(str(path.resolve()))


def protect_bytes(raw, model_path=None):
    return get_privacy(str(model_path) if model_path else None).protect_bytes(raw).jpeg

"""On-demand indoor metric depth. One isolated model worker; no detector locks."""
from collections import OrderedDict
import json
import copy
import logging
import math
import multiprocessing as mp
import re
import threading
import time

import numpy as np
from .config import ROOT
from .languages import LABELS, normalize
from .obstacles import HAZARD_PRIORITY

log = logging.getLogger('worldlens')
MODEL_ID = "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf"
MODEL_REVISION = "8078d68a9c75a972131914f6afd0c1723be0da7f"
DISTANCE_Q = re.compile(r"\b(how far|how close|how distant|how many (?:meters?|metres?|feet)|distance|closest|nearest|far away|a quelle distance|quelle distance|combien de metres|plus proche|a combien)\b|كم يبعد|كم تبعد|ما بعد|المسافة|مسافة|اقرب|بعد الكرسي|بعد الباب", re.I)
CENTER_Q = re.compile(r"\b(front|ahead|devant|center|centre)\b|امامي|امام|قدامي", re.I)
CLOSEST_Q = re.compile(r"\b(closest|nearest|plus proche)\b|اقرب", re.I)


def wants_distance(question):
    return bool(DISTANCE_Q.search(normalize(question)))


# Official V2 Metric Indoor checkpoints accepted, keyed by backbone width. Base is deliberately
# excluded: on NYU Depth V2 it was less accurate than both Small and Large (docs/DEPTH_EVALUATION.md).
SUPPORTED_SIZES = {
    384: ('small', [48, 96, 192, 384]),
    1024: ('large', [256, 512, 1024, 1024]),
}
# Every checkpoint over-estimates indoor distances on real (NYU Depth V2) photos. This is the median
# true/predicted ratio fitted on 150 NYU images and validated on 150 different ones; it applies only
# when DEPTH_SCALE is not set (a tape-measure calibration of the actual phone overrides it).
DEFAULT_SCALE = {'small': 0.892, 'large': 0.865}
MODEL_IDS = {'small': 'depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf',
             'large': 'depth-anything/Depth-Anything-V2-Metric-Indoor-Large-hf'}


def validate_config(config):
    """Return 'small' or 'large' for an official V2 Metric Indoor checkpoint, else raise."""
    hidden = config.get('backbone_config', {}).get('hidden_size')
    size = SUPPORTED_SIZES.get(hidden)
    if not (size
            and config.get('model_type') == 'depth_anything'
            and config.get('depth_estimation_type') == 'metric'
            and config.get('max_depth') == 20
            and config.get('neck_hidden_sizes') == size[1]):
        raise ValueError('Expected the official V2 Metric Indoor Small or Large configuration')
    return size[0]


def sample_object(depth, box):
    """Conservative foreground cluster in an inset box; ambiguity produces no measurement."""
    if len(box) != 4 or not all(math.isfinite(float(v)) for v in box):
        return None
    height, width = depth.shape
    x1, y1, x2, y2 = map(float, box)
    if x2 <= x1 or y2 <= y1:
        return None
    dx, dy = (x2-x1)*.2, (y2-y1)*.2
    left, right = max(0, math.ceil(x1+dx)), min(width, math.floor(x2-dx))
    top, bottom = max(0, math.ceil(y1+dy)), min(height, math.floor(y2-dy))
    if right-left < 4 or bottom-top < 4:
        return None
    pixels = depth[top:bottom, left:right]
    valid = np.isfinite(pixels) & (pixels > .1) & (pixels < 19.8)
    values = np.sort(pixels[valid])
    if values.size < 16 or values.size < pixels.size*.6:
        return None
    # An inset box is not an object mask. Never silently call a dominant far
    # background the object when a smaller, materially nearer surface is present.
    margin = int(values.size*.01)
    cluster_values = values[margin:-margin] if margin else values
    jumps = np.diff(cluster_values)
    cuts = np.flatnonzero(jumps > max(.25, float(np.median(values))*.15))
    foreground = cluster_values
    if cuts.size:
        cut = int(cuts[0])+1
        if cut < cluster_values.size*.65:
            return None
        foreground = cluster_values[:cut]
        central = pixels[pixels.shape[0]//4:3*pixels.shape[0]//4,
                         pixels.shape[1]//4:3*pixels.shape[1]//4]
        if not central.size or np.mean(np.isfinite(central) & (central >= foreground[0]) &
                                       (central <= foreground[-1])) < .6:
            return None
    low, median, high = np.percentile(foreground, [10, 50, 90])
    if high-low > max(.35, median*.35):
        return None
    trimmed = foreground[(foreground >= low) & (foreground <= high)]
    raw = float(np.median(trimmed))
    return {'distance_m': round(raw, 1), 'distance_m_raw': raw,
            'depth_spread_m': round(float(high-low), 2), 'depth_samples': int(values.size),
            'foreground_fraction': round(float(foreground.size/values.size), 3),
            'p10_m': round(float(np.percentile(values, 10)), 2),
            'p25_m': round(float(np.percentile(values, 25)), 2),
            'median_all_m': round(float(np.median(values)), 2),
            'image_size': [int(width), int(height)]}


DOOR_STATE_Q = re.compile(
    r"\b(door|porte|doorway)\b.*\b(open|opened|closed|shut|ouverte?|ferme\w*|locked)\b"
    r"|\b(open|opened|closed|shut|ouverte?|ferme\w*)\b.*\b(door|porte|doorway)\b"
    r"|(باب|بواب).*(مفتوح|مغلق|مقفل|مسكر)|(مفتوح|مغلق|مقفل|مسكر).*(باب|بواب)", re.I)
DOOR_LABELS = ('door', 'doorway')
DOOR_MIN_AREA = .05      # a door smaller than this share of the view is too small to judge
DOOR_CLOSED_AREA = .6    # "closed" needs the door to fill most of the view: no room beside it for an opening
DOOR_OPEN_DEEP = .12     # share of the door region that lies far behind the door plane
DOOR_GAP = .15           # share of the door's columns clearly behind its own plane: a leaf ajar / a gap


def wants_door_state(question):
    return bool(DOOR_STATE_Q.search(normalize(question)))


def door_metrics(depth, boxes):
    """Depth profile of the region covered by door detections. Geometry only: no label is trusted.

    deep_fraction: share of pixels at least 2 m AND twice as far as the nearest plane (10th
    percentile) of the region - i.e. space visible *through* the door area. A closed door is one
    flat surface, so its deep_fraction is ~0 and its depth spread is small.
    """
    boxes = [b for b in boxes if len(b) == 4 and all(math.isfinite(float(v)) for v in b)]
    if not boxes:
        return None
    height, width = depth.shape
    x1 = max(0, min(b[0] for b in boxes)); y1 = max(0, min(b[1] for b in boxes))
    x2 = min(width, max(b[2] for b in boxes)); y2 = min(height, max(b[3] for b in boxes))
    if x2 <= x1 or y2 <= y1:
        return None
    area_ratio = (x2-x1)*(y2-y1)/(width*height)
    dx, dy = (x2-x1)*.15, (y2-y1)*.15
    region = depth[math.ceil(y1+dy):math.floor(y2-dy), math.ceil(x1+dx):math.floor(x2-dx)]
    values = region[np.isfinite(region) & (region > .1) & (region < 19.8)]
    if values.size < 64:
        return None
    near = float(np.percentile(values, 10))
    p5, median, p95 = np.percentile(values, [5, 50, 95])
    # Space visible through the door: at least 1 m and 50 % farther than its nearest plane (a room, a corridor).
    deep = float(np.mean(values >= near + max(1.0, .5*near)))
    # A gap: whole columns of the door region that sit clearly behind the door's own plane (leaf ajar,
    # opening beside a swung leaf). Column medians ignore handles, frames and small objects.
    columns = np.nanmedian(np.where((region > .1) & (region < 19.8), region, np.nan), axis=0)
    columns = columns[np.isfinite(columns)]
    gap = 0.0
    if columns.size >= 8:
        plane = float(np.percentile(columns, 30))
        gap = float(np.mean(columns > plane + max(.25, .1*plane)))
    return {'area_ratio': round(float(area_ratio), 3), 'near_m': round(near, 1), 'median_m': round(float(median), 1),
            'spread_m': round(float(p95-p5), 2), 'deep_fraction': round(deep, 3), 'gap_fraction': round(gap, 3),
            'samples': int(values.size)}


def classify_door(metrics):
    """open / closed / uncertain, with the evidence that decided it."""
    if not metrics:
        return 'uncertain', 'the door region could not be measured'
    if metrics['area_ratio'] < DOOR_MIN_AREA:
        return 'uncertain', 'the door is too small in the view'
    if metrics['deep_fraction'] >= DOOR_OPEN_DEEP:
        return 'open', 'space far behind the door plane is visible through it'
    if metrics.get('gap_fraction', 0) >= DOOR_GAP:
        return 'partially open', 'part of the door area lies clearly behind the door plane (a gap or a leaf ajar)'
    flat = metrics['spread_m'] <= max(.5, .15*metrics['median_m'])
    if flat and metrics['deep_fraction'] < .02 and metrics.get('gap_fraction', 0) < .05 and metrics['area_ratio'] >= DOOR_CLOSED_AREA:
        return 'closed', 'a flat surface fills the door area and nothing lies behind it'
    return 'uncertain', 'the depth evidence is neither a flat closed surface nor an open space'


DOOR_TAIL = {'en': ', but I cannot confirm the passage is unobstructed.',
        'fr': ', mais je ne peux pas confirmer que le passage est d\u00e9gag\u00e9.',
        'ar': '، لكنني لا أستطيع تأكيد أن الممر خالٍ من العوائق.'}
DOOR_TEXT = {
    'open': {'en': 'The door appears open',
             'fr': 'La porte semble ouverte',
             'ar': 'يبدو أن الباب مفتوح'},
    'partially open': {'en': 'The door appears partly open',
                       'fr': 'La porte semble entrouverte',
                       'ar': 'يبدو أن الباب مفتوح جزئياً'},
    'closed': {'en': 'The door appears closed',
               'fr': 'La porte semble ferm\u00e9e',
               'ar': 'يبدو أن الباب مغلق'},
    'uncertain': {'en': 'I can see a door, but I cannot reliably determine whether it is open.',
                  'fr': 'Je vois une porte, mais je ne peux pas d\u00e9terminer de mani\u00e8re fiable si elle est ouverte.',
                  'ar': 'أرى باباً، لكنني لا أستطيع تحديد ما إذا كان مفتوحاً بشكل موثوق.'},
}

# Asked of the vision model when depth is not decisive. Gemma's own verdict often contradicts what it reports
# seeing ("clothes visible inside ... closed"), so the state is decided in code from these observations.
DOOR_CHECK_PROMPT = """You check whether doors in a photo are open. Look at EVERY door leaf in the image (room doors, wardrobe and cupboard doors).
Step 1: is any leaf swung out at an angle (you see its edge or its back), or is there a dark gap between a leaf and the frame or the next leaf?
Step 2: can you see what is behind or inside (another room, clothes, shelves, objects)?
If step 1 or step 2 is yes, the door is "partially open" (or "open" if the opening is wide). Only answer "closed" when every leaf lies flat in its frame with no gap and nothing behind it is visible.
Return only JSON: {"leaf_at_angle": bool, "gap_visible": bool, "inside_visible": bool, "door_state": "open|partially open|closed|unknown", "answer": one short sentence}."""


def combine_door(depth_state, observed):
    """Final state from depth geometry plus the image model's observations (dict or None)."""
    if depth_state == 'open':
        return 'open', 'depth: space far behind the door plane'
    if depth_state == 'partially open':
        return 'partially open', 'depth: part of the door area lies behind its plane'
    if observed:
        seen = [name for name, key in (('a leaf at an angle', 'leaf_at_angle'), ('a gap', 'gap_visible'),
                                       ('the inside or the space behind', 'inside_visible')) if observed.get(key) is True]
        if seen:
            return 'partially open', 'image: ' + ', '.join(seen) + ' visible'
        if observed.get('door_state') == 'closed':
            return 'closed', 'image: every leaf flat in its frame, nothing visible behind'
    return 'uncertain', 'neither depth nor the image was conclusive'


def door_state_reply(state, why, metrics, lang, engine, notice):
    if state in DOOR_TEXT:
        text = DOOR_TEXT[state][lang] + (DOOR_TAIL[lang] if state != 'uncertain' else '')
    else:
        text = DOOR_TEXT['uncertain'][lang]
    return {'text': text, 'spoken_text': text, 'speech_lang': lang, 'text_direction': 'rtl' if lang == 'ar' else 'auto',
            'door_state': state if state in ('open', 'partially open', 'closed') else 'unknown', 'door_evidence': why,
            'door_metrics': metrics, 'engine': engine, 'uncertain': True, 'notice': notice}


def door_reply(question, measurement, lang, found=True):
    """Complete, hedged door-state answer. Never claims a passage is clear or safe."""
    metrics = measurement.get('door') if measurement else None
    if not found:
        text = {'en': 'I do not detect a door in the current camera view; detection can miss things, so I cannot say whether a door is open or closed.',
                'fr': "Je ne d\u00e9tecte pas de porte dans l\u2019image actuelle ; la d\u00e9tection peut en manquer, donc je ne peux pas dire si une porte est ouverte ou ferm\u00e9e.",
                'ar': '\u0644\u0627 \u0623\u0643\u062a\u0634\u0641 \u0628\u0627\u0628\u0627\u064b \u0641\u064a \u0635\u0648\u0631\u0629 \u0627\u0644\u0643\u0627\u0645\u064a\u0631\u0627 \u0627\u0644\u062d\u0627\u0644\u064a\u0629\u060c \u0648\u0642\u062f \u0644\u0627 \u064a\u0643\u062a\u0634\u0641 \u0627\u0644\u0646\u0638\u0627\u0645 \u0643\u0644 \u0634\u064a\u0621\u060c \u0644\u0630\u0644\u0643 \u0644\u0627 \u0623\u0633\u062a\u0637\u064a\u0639 \u062a\u062d\u062f\u064a\u062f \u0647\u0644 \u0627\u0644\u0628\u0627\u0628 \u0645\u0641\u062a\u0648\u062d \u0623\u0645 \u0645\u063a\u0644\u0642.'}[lang]
        state, why = 'not detected', 'no door detection in a fresh frame'
    elif not metrics or measurement.get('error'):
        text = {'en': 'I detect a door, but I cannot measure it well enough right now to say whether it is open or closed. Please move closer or hold the camera steady and ask again.',
                'fr': "Je d\u00e9tecte une porte, mais je ne peux pas la mesurer assez bien pour dire si elle est ouverte ou ferm\u00e9e. Rapprochez-vous ou stabilisez la cam\u00e9ra et r\u00e9essayez.",
                'ar': '\u0623\u0643\u062a\u0634\u0641 \u0628\u0627\u0628\u0627\u064b \u0644\u0643\u0646\u0646\u064a \u0644\u0627 \u0623\u0633\u062a\u0637\u064a\u0639 \u0642\u064a\u0627\u0633\u0647 \u062c\u064a\u062f\u0627\u064b \u0627\u0644\u0622\u0646 \u0644\u0623\u0642\u0648\u0644 \u0647\u0644 \u0647\u0648 \u0645\u0641\u062a\u0648\u062d \u0623\u0645 \u0645\u063a\u0644\u0642. \u0627\u0642\u062a\u0631\u0628 \u0623\u0648 \u062b\u0628\u0651\u062a \u0627\u0644\u0643\u0627\u0645\u064a\u0631\u0627 \u0648\u0627\u0633\u0623\u0644 \u0645\u062c\u062f\u062f\u0627\u064b.'}[lang]
        state, why = 'uncertain', measurement.get('error', 'no depth measurement') if measurement else 'no depth measurement'
    else:
        state, why = classify_door(metrics)
        tail, body = DOOR_TAIL[lang], DOOR_TEXT[state][lang]
        text = body + (tail if state in ('open', 'partially open', 'closed') else '')
    return {'text': text, 'spoken_text': text, 'speech_lang': lang, 'text_direction': 'rtl' if lang == 'ar' else 'auto',
            'door_state': state if state in ('open', 'partially open', 'closed') else 'unknown', 'door_evidence': why, 'door_metrics': metrics,
            'engine': 'YOLO-World + Depth Anything V2 (door geometry)' if metrics else 'door state unavailable',
            'uncertain': True,
            'notice': 'Estimated from depth geometry, not from the detector label alone. A door can look open or closed in depth and still be locked, glass or partly open.'}


def _serve(connection, model_dir, threads, device='auto'):
    """Spawn target: PyTorch thread limits affect only this process."""
    try:
        # Ctrl+C in the server console is delivered to this child too. The parent owns shutdown
        # (it closes the pipe and terminates the worker), so the child must not print a traceback.
        import signal
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        stage = 'importing libraries'
        connection.send({'stage': stage})
        import torch
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation
        torch.set_num_threads(threads)
        torch.set_num_interop_threads(1)
        stage = 'validating local checkpoint'
        connection.send({'stage': stage})
        chosen = 'cuda' if device in ('auto', 'cuda') and torch.cuda.is_available() else 'cpu'
        if device == 'cuda' and chosen != 'cuda':
            raise RuntimeError('DEPTH_DEVICE=cuda but PyTorch cannot access the GPU')
        model_dir = ROOT/model_dir
        size = validate_config(json.loads((model_dir/'config.json').read_text(encoding='utf-8')))
        small_dir = model_dir.parent/'depth-anything-v2-metric-indoor-small'
        if size == 'large' and chosen == 'cpu' and (small_dir/'config.json').is_file():
            # Large takes seconds per frame on a CPU (beyond DEPTH_TIMEOUT_SECONDS); Small stays usable.
            model_dir = small_dir
            size = validate_config(json.loads((model_dir/'config.json').read_text(encoding='utf-8')))
        processor = AutoImageProcessor.from_pretrained(str(model_dir), local_files_only=True, trust_remote_code=False)
        stage = 'loading weights'
        connection.send({'stage': stage})
        model = AutoModelForDepthEstimation.from_pretrained(str(model_dir), local_files_only=True, trust_remote_code=False).eval()
        stage = 'initializing device'
        connection.send({'stage': stage})
        try:
            model = model.to(chosen)
            if chosen == 'cuda':  # prove a real forward pass works before reporting ready
                with torch.inference_mode():
                    model(pixel_values=torch.zeros(1, 3, 518, 518, device='cuda'))
        except Exception:
            if device == 'cuda':
                raise
            chosen = 'cpu'  # e.g. a PyTorch build without kernels for this GPU: fall back, do not fail
            model = model.to('cpu')
        connection.send({'ready': True, 'device': chosen, 'size': size, 'parameters': sum(p.numel() for p in model.parameters()), 'stage': 'ready'})
        while True:
            message = connection.recv()
            stage = 'inference'
            image, objects = message[0], message[1]
            mode = message[2] if len(message) > 2 else 'objects'
            started = time.perf_counter()
            inputs = processor(images=image, return_tensors='pt').to(chosen)
            with torch.inference_mode():
                output = model(**inputs)
                # Keep metric floats. The pipeline's display image is normalized, not meters.
                depth = torch.nn.functional.interpolate(output.predicted_depth.unsqueeze(1), size=(image.height, image.width), mode='bicubic', align_corners=False)[0, 0].cpu().numpy()
            measured = []
            for obj in objects:
                estimate = sample_object(depth, obj.get('box', []))
                if estimate:
                    measured.append({**obj, **estimate})
            door = door_metrics(depth, [obj.get('box', []) for obj in objects]) if mode == 'door' else None
            connection.send({'objects': measured, 'door': door, 'inference_ms': round((time.perf_counter()-started)*1000),
                             'size': list(image.size), 'depth_shape': list(depth.shape),
                             'depth_range_m': [round(float(np.nanmin(depth)), 2), round(float(np.nanmax(depth)), 2)]})
    except (EOFError, BrokenPipeError, KeyboardInterrupt):
        pass  # parent closed the pipe or the console interrupted: normal shutdown
    except Exception as exc:
        try:
            connection.send({'error': type(exc).__name__ + ': ' + str(exc)[:180], 'stage': locals().get('stage', 'inference')})
        except (OSError, EOFError):
            pass
    finally:
        connection.close()


class DepthEstimator:
    def __init__(self, settings):
        self.settings = settings
        self.lock = threading.Lock()
        self.process = self.connection = None
        self.status = 'not loaded (on demand)' if settings.depth_enabled else 'disabled'
        self.cache = OrderedDict()
        self.last_started = -100
        self.closed = False
        self.recovery_thread = None
        self.diagnostics = {'model_dir': str(settings.depth_model_dir), 'requested_device': settings.depth_device,
                            'initialization_timeout_s': settings.depth_init_timeout,
                            'maximum_attempts': settings.depth_init_max_attempts, 'attempts': 0, 'stage': 'not started', 'last_error': None,
                            'retry_after_monotonic': 0, 'load_ms': None}

    def _stop(self):
        if self.connection:
            self.connection.close()
        if self.process:
            if self.process.is_alive():
                self.process.terminate()
            self.process.join(timeout=2)
        self.process = self.connection = None

    def _start(self):
        if self.process and self.process.is_alive():
            return
        self._stop()
        self.status = 'loading'
        started = time.monotonic()
        timeout = self.settings.depth_init_timeout
        self.diagnostics.update(stage='spawning worker', last_error=None)
        context = mp.get_context('spawn')
        self.connection, child = context.Pipe()
        self.process = context.Process(target=_serve, args=(child, self.settings.depth_model_dir,
                                       self.settings.depth_threads, self.settings.depth_device), daemon=True)
        self.process.start()
        child.close()
        deadline = started + timeout
        while True:
            remaining = deadline-time.monotonic()
            if remaining <= 0 or not self.connection.poll(max(0, remaining)):
                stage = self.diagnostics['stage']
                self._stop()
                raise TimeoutError(f'Depth initialization exceeded {timeout:g}s at {stage}')
            result = self.connection.recv()
            self.diagnostics['stage'] = result.get('stage', self.diagnostics['stage'])
            if result.get('error'):
                self._stop()
                raise RuntimeError(result['error'])
            if result.get('ready'):
                break
        self.size = result.get('size', 'small')
        self.diagnostics.update(load_ms=round((time.monotonic()-started)*1000),
                                device=result.get('device'), model_size=self.size,
                                depth_scale=self.scale(), last_error=None)
        self.status = f"ready ({str(result.get('device', 'cpu')).upper()}, {self.size} model, on demand, indoor only)"
        log.info('Depth initialized: %s diagnostics=%s', self.status, self.diagnostics)

    def warmup(self):
        if not self.settings.depth_enabled:
            return
        with self.lock:
            if self.closed or self.diagnostics['attempts'] >= self.settings.depth_init_max_attempts:
                return
            if time.monotonic() < self.diagnostics['retry_after_monotonic']:
                return
            if self.process and self.process.is_alive():
                return
            self.diagnostics['attempts'] += 1
            try:
                self._start()
            except Exception as exc:
                self._stop()
                message = f'{type(exc).__name__}: {exc}'
                self.diagnostics.update(last_error=message,
                    retry_after_monotonic=time.monotonic()+self.settings.depth_retry_cooldown)
                self.status = 'unavailable: '+message
                log.warning('Depth initialization failed: %s diagnostics=%s', message, self.diagnostics)

    def request_recovery(self):
        """Only demand after a failure may schedule a retry; no polling/retry loop."""
        if (self.closed or not self.diagnostics['attempts']
                or self.diagnostics['attempts'] >= self.settings.depth_init_max_attempts
                or time.monotonic() < self.diagnostics['retry_after_monotonic']
                or self.recovery_thread and self.recovery_thread.is_alive()):
            return False
        self.recovery_thread = threading.Thread(target=self.warmup, name='depth-recovery', daemon=True)
        self.recovery_thread.start()
        return True

    def scale(self):
        """DEPTH_SCALE when the user set it (phone calibration), else the loaded model's NYU correction."""
        if self.settings.depth_scale is not None:
            return self.settings.depth_scale
        return DEFAULT_SCALE.get(getattr(self, 'size', 'small'), 1.0)

    @staticmethod
    def object_key(obj):
        return (obj.get('label'), tuple(obj.get('box', ())), obj.get('confidence'), obj.get('position'))

    def estimate(self, device, generation, image, objects, captured_at, mode='objects'):
        settings = self.settings
        if not settings.depth_enabled:
            return {'error': 'disabled'}
        question_age = time.time()-captured_at
        if not 0 <= question_age <= settings.depth_max_age:
            log.info('Distance rejected: stale frame (%.2fs old, limit %.1fs)', question_age, settings.depth_max_age)
            return {'error': 'stale frame'}
        if not objects:
            log.info('Distance rejected: no matching detections in the frame')
            return {'error': 'no matching detections'}
        if not self.lock.acquire(blocking=False):
            log.info('Distance rejected: depth busy or loading'); return {'error': 'depth busy or loading'}
        try:
            key = (device, generation, captured_at, mode, tuple(sorted((self.object_key(o) for o in objects), key=repr)))
            cached = self.cache.get(key)
            if cached:
                return {**copy.deepcopy(cached), 'cached': True, 'frame_age_at_question_s': round(question_age, 2),
                        'frame_age_at_answer_s': round(time.time()-captured_at, 2)}
            if time.monotonic()-self.last_started < settings.depth_min_interval:
                log.info('Distance rejected: depth rate limited; ask again shortly'); return {'error': 'depth rate limited; ask again shortly'}
            if not self.process or not self.process.is_alive():
                self.request_recovery()
                return {'error': 'depth model not ready', 'diagnostics': dict(self.diagnostics)}
            self.last_started = time.monotonic()
            self.connection.send((image, objects, mode))
            if not self.connection.poll(settings.depth_timeout):
                self._stop()
                self.status = 'unavailable: inference timeout; worker stopped'
                self.diagnostics.update(last_error=self.status, retry_after_monotonic=time.monotonic()+settings.depth_retry_cooldown)
                log.info('Distance rejected: depth inference timed out'); return {'error': 'depth inference timed out'}
            result = self.connection.recv()
            scale = self.scale()
            if 'error' not in result:
                result = copy.deepcopy(result)
                for o in result.get('objects', []):
                    raw = o.get('distance_m_raw', o.get('distance_m'))
                    if not isinstance(raw, (int, float)) or not math.isfinite(raw) or raw <= 0:
                        raise ValueError('Invalid metric depth result')
                    o['distance_m_raw'] = raw
                    o['distance_m'] = round(raw*scale, 1)
                    for field in ('p10_m', 'p25_m', 'median_all_m', 'depth_spread_m'):
                        if field in o:
                            o[field+'_raw'] = o[field]
                            o[field] = round(o[field]*scale, 2)
                if result.get('door') and scale != 1.0:
                    for field in ('near_m', 'median_m', 'spread_m'):
                        result['door'][field] = round(result['door'][field]*scale, 2)
                result['depth_scale'] = scale
            if 'error' in result:
                self.status = 'unavailable: inference failed'
                self.diagnostics.update(last_error=result.get('error'),
                    retry_after_monotonic=time.monotonic()+settings.depth_retry_cooldown)
                self._stop()
                log.info('Distance rejected: depth inference failed'); return {'error': 'depth inference failed'}
            if time.time()-captured_at > settings.depth_answer_max_age:
                return {'error': 'measurement expired before answer'}
            result.update(captured_at=captured_at, cached=False, model=MODEL_IDS.get(getattr(self, 'size', 'small'), MODEL_ID), indoor_only=True,
                          frame_age_at_question_s=round(question_age, 2),
                          frame_age_at_answer_s=round(time.time()-captured_at, 2))
            log.info('Distance measured: device=%s objects=%d inference_ms=%s frame_age_at_question=%.2fs at_answer=%.2fs',
                     device, len(result.get('objects', [])), result.get('inference_ms'), question_age, time.time()-captured_at)
            self.cache[key] = copy.deepcopy(result)
            while len(self.cache) > 6:
                self.cache.popitem(last=False)
            return result
        except Exception as exc:
            self.status = 'unavailable: ' + type(exc).__name__
            self.diagnostics.update(last_error=f'{type(exc).__name__}: {exc}',
                retry_after_monotonic=time.monotonic()+settings.depth_retry_cooldown)
            self._stop()
            return {'error': 'depth unavailable'}
        finally:
            self.lock.release()

    def context_for(self, device, generation, captured_at):
        if not 0 <= time.time()-captured_at <= self.settings.depth_max_age:
            return None
        if not self.lock.acquire(blocking=False):
            return None
        try:
            objects = {}
            for key, result in self.cache.items():
                if key[:3] == (device, generation, captured_at):
                    for obj in reliable_objects(result.get('objects', [])):
                        objects[self.object_key(obj)] = dict(obj)
            if not objects:
                return None
            return {'captured_at': captured_at, 'valid_until': captured_at+self.settings.depth_max_age,
                    'indoor_only': True, 'objects': list(objects.values())}
        finally:
            self.lock.release()

    def close(self):
        self.closed = True
        with self.lock:
            self._stop()
            self.cache.clear()


LEFT_Q = re.compile(r"\b(left|gauche|leftmost)\b|يسار|شمال", re.I)
RIGHT_Q = re.compile(r"\b(right|droite|rightmost)\b|يمين", re.I)
OBSTACLE_Q = re.compile(r"\b(obstacles?|hazards?|obstacle|obstacles)\b|عائق|عوائق", re.I)


def select_objects(question, objects):
    from .guidance import OBJECT_NAME, NAMES
    normalized = normalize(question)
    match = OBJECT_NAME.search(normalized)
    result = list(objects)
    if match:
        target = NAMES[match.group()]
        result = [o for o in result if o['label'] == target or (target == 'door' and o['label'] == 'doorway')]
    elif OBSTACLE_Q.search(normalized):
        result = [o for o in result if o['label'] in HAZARD_PRIORITY or o['label'] == 'doorway']
    elif not (CENTER_Q.search(normalized) or LEFT_Q.search(normalized) or RIGHT_Q.search(normalized)
              or CLOSEST_Q.search(normalized)):
        return []
    positions = [name for name, pattern in (('left', LEFT_Q), ('right', RIGHT_Q), ('center', CENTER_Q))
                 if pattern.search(normalized)]
    if len(positions) > 1:
        return []
    if positions:
        result = [o for o in result if o.get('position') == positions[0]]
    if re.search(r'\b(leftmost|rightmost)\b', normalized) and result:
        reverse = 'rightmost' in normalized
        with_boxes = [o for o in result if len(o.get('box', ())) == 4]
        if with_boxes:
            result = sorted(with_boxes, key=lambda o: o['box'][0]+o['box'][2], reverse=reverse)[:1]
    return result


def reliable_objects(objects):
    """Drop low-confidence duplicates of an object kind (e.g. a 0.25 'chair' next to a 0.68 one).

    Measured on a real photo: the nearest of three chair detections was the weakest, 15 px wide, and its
    depth became the spoken answer. Keep detections at least 60% as confident as the best of their kind.
    """
    objects = [o for o in objects if isinstance(o.get('confidence'), (int, float))
               and math.isfinite(o['confidence']) and 0 <= o['confidence'] <= 1]
    best = {}
    for o in objects:
        best[o['label']] = max(best.get(o['label'], 0), o.get('confidence') or 0)
    return [o for o in objects if (o.get('confidence') or 0) >= max(.25, .6 * best[o['label']])]


def needs_clarification(question, objects):
    """Several candidates in different places (a chair left and a chair right) need a choice.

    Several boxes of the same kind in the same place are one thing split by the detector (seen live:
    "How far is the wall?" and "How far is the person?" were answered "Which object do you mean?").
    The nearest of them is answered, the conservative reading for a blind user.
    """
    if len(objects) <= 1 or CLOSEST_Q.search(normalize(question)):
        return False
    return len({(o.get('label'), o.get('position')) for o in objects}) > 1


SPOKEN_DISTANCE = {'en': '{name}, about {value} meters.', 'fr': '{name}, environ {value} mètres.',
                   'ar': '{name}، حوالي {value} متر.'}


def distance_reply(question, measurement, lang):
    measured = reliable_objects(select_objects(question, measurement.get('objects', [])))
    from .guidance import OBJECT_NAME
    q = normalize(question)
    unspecified = not (OBJECT_NAME.search(q) or CLOSEST_Q.search(q) or CENTER_Q.search(q) or LEFT_Q.search(q) or RIGHT_Q.search(q))
    ambiguous = unspecified or measurement.get('error') == 'ambiguous object reference' or needs_clarification(question, measured)
    spoken = None
    if ambiguous:
        text = {'en': 'Which object do you mean? Specify its kind and left, right or center, or ask for the closest one.',
                'fr': 'De quel objet parlez-vous ? Précisez son type et sa position, ou demandez le plus proche.',
                'ar': 'أي جسم تقصد؟ حدد نوعه وموقعه يميناً أو يساراً أو أمامك، أو اسأل عن الأقرب.'}[lang]
    elif measurement.get('error') or not measured:
        text = {'en': 'I cannot give a current distance for that object. Point the camera steadily at it indoors and ask again.',
                'fr': 'Je ne peux pas donner de distance actuelle pour cet objet. Cadrez-le en intérieur et réessayez.',
                'ar': 'لا أستطيع تقدير المسافة الحالية لهذا الجسم. ثبّت الكاميرا عليه داخل المبنى واسأل مجدداً.'}[lang]
    else:
        obj = min(measured, key=lambda o: o['distance_m'])
        name = LABELS.get(obj['label'], {}).get(lang, obj['label'])
        if obj['label'] == 'doorway':
            name = {'en': 'doorway', 'fr': 'ouverture de porte', 'ar': 'فتحة الباب'}[lang]
        value = f"{obj['distance_m']:.1f}"
        text = {'en': f'{name.capitalize()}: approximately {value} meters from the camera. Indoor estimate; it may be inaccurate and does not establish a safe path.',
                'fr': f'{name.capitalize()} : environ {value} mètres de la caméra. Estimation en intérieur, pouvant être inexacte ; elle ne garantit pas un passage sûr.',
                'ar': f'{name}: على مسافة تقريبية {value} متر من الكاميرا. تقدير داخل المبنى وقد يكون غير دقيق ولا يؤكد أن الطريق آمن.'}[lang]
        # The screen keeps the full caveat; speaking it after every number took about 4 s per answer.
        spoken = SPOKEN_DISTANCE[lang].format(name=name.capitalize() if lang != 'ar' else name, value=value)
    return {'text': text, 'spoken_text': spoken or text, 'speech_lang': lang, 'text_direction': 'rtl' if lang == 'ar' else 'auto',
            'engine': ('YOLO-World + Depth Anything V2 Metric Indoor '
                       + ('Large' if 'Large' in str(measurement.get('model', '')) else 'Small'))
                      if measured and not measurement.get('error') and not ambiguous else 'distance unavailable',
            'uncertain': True, 'distance_measurement': measurement,
            'notice': 'Approximate monocular indoor camera-depth estimate, not precision ranging. Outdoor, transparent, reflective and sparse objects are unreliable.'}

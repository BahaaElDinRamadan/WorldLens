"""On-demand protected image views. No stream state, model selection or public image endpoint."""
from dataclasses import dataclass
import io
import math
from pathlib import Path

from PIL import Image
from .privacy import PrivacyError, protect_bytes, get_privacy


@dataclass(frozen=True)
class ProtectedView:
    jpeg: bytes
    source_size: tuple
    region: tuple


def protect_frame(frame, settings):
    rgb = frame.get('_image_rgb')
    if rgb is not None:
        # Reuse the existing preview quality/preprocessing policy, on a separate
        # evidence filter. Never take the live worker's lock or change its state.
        from .preview import protect_preview
        result = protect_preview(get_privacy(settings.face_model), rgb)
        if result.protected is None:
            raise PrivacyError('Detailed image quality is insufficient')
        raw = result.protected.jpeg
    else:
        raw = frame.get('_image_bytes')
        if raw is None and frame.get('path'):
            raw = Path(frame['path']).read_bytes()
        if not raw:
            raise PrivacyError('No camera image available')
        raw = protect_bytes(raw, settings.face_model)
    with Image.open(io.BytesIO(raw)) as image:
        size = image.size
    return ProtectedView(raw, size, (0, 0, *size))


def crop_view(view, box):
    """Boxes are in the already oriented original frame, never a different frame."""
    if len(box) != 4 or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in box):
        raise ValueError('Invalid clock crop')
    width, height = view.source_size
    x1, y1, x2, y2 = box
    if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height) or min(x2-x1, y2-y1) < 12:
        raise ValueError('Clock region is too small or outside the frame')
    dx, dy = (x2-x1)*.12, (y2-y1)*.12
    bounds = (max(0, int(x1-dx)), max(0, int(y1-dy)),
              min(width, math.ceil(x2+dx)), min(height, math.ceil(y2+dy)))
    # Only a full-frame protected view may be the crop source.
    if view.region != (0, 0, width, height):
        raise ValueError('Expected a protected full frame')
    with Image.open(io.BytesIO(view.jpeg)) as source:
        image = source.crop(bounds)
        out = io.BytesIO()
        image.save(out, 'JPEG', quality=92)
    return ProtectedView(out.getvalue(), view.source_size, bounds)


def view_frame(frame, view, *, ocr=''):
    return {'_protected_view': view, 'ts': frame.get('ts'), 'id': frame.get('id'),
            'device': frame.get('device'), 'generation': frame.get('generation'),
            'objects': [], 'ocr': ocr}

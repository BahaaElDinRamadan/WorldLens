"""Reject poor frames before enhancement; enhancement never invents missing detail."""
import numpy as np
from PIL import Image, ImageEnhance, ImageOps

def inspect(image):
    thumb = image.convert('RGB').copy()
    thumb.thumbnail((640,480))
    a = np.asarray(thumb.convert('L'), dtype=np.float32)
    lap = -4*a[1:-1,1:-1]+a[:-2,1:-1]+a[2:,1:-1]+a[1:-1,:-2]+a[1:-1,2:]
    quality = float(lap.var()) if lap.size else 0.0
    brightness = float(a.mean())
    signature = np.asarray(thumb.convert('L').resize((24,24)),dtype=np.float32) / 255
    reason = 'accepted'
    if brightness < 15 or brightness > 245:
        reason = 'exposure'
    elif quality < 45:
        reason = 'blur'
    return quality, brightness, signature, reason

def changed(current, previous):
    return previous is None or float(np.abs(current-previous).mean()) > 0.045

def enhance(image, brightness):
    if brightness < 70:
        return ImageOps.autocontrast(ImageEnhance.Brightness(image).enhance(1.35), cutoff=1), True
    return image, False

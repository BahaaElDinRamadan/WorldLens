"""Transport accounting and frame-bound Android H.264 metadata (no model work)."""
from collections import deque
import json
import math
import time

# H.264 user_data_unregistered UUID; shared with FrameMetadataEncoder.java.
METADATA_UUID = b'WorldLensFrame01'


def frame_metadata(frame, session):
    """Read only metadata embedded in THIS decoded access unit, never a latest pose.

    FFmpeg exposes H.264 SEI user data on its corresponding decoded VideoFrame.
    Missing/invalid metadata remains missing, including after packet loss.
    """
    for side in getattr(frame, 'side_data', ()):
        if getattr(side.type, 'name', '') != 'SEI_UNREGISTERED':
            continue
        raw = bytes(side)
        if not raw.startswith(METADATA_UUID) or len(raw) > 4096:
            continue
        try:
            value = json.loads(raw[len(METADATA_UUID):].rstrip(b'\x00'))
            return validate_metadata(value, session)
        except (ValueError, TypeError, KeyError, OverflowError):
            continue
    return None


def validate_metadata(value, session):
    if not isinstance(value, dict) or value.get('session') != session:
        raise ValueError('Wrong camera session')
    result = {'session': session}
    for key in ('frame_id', 'capture_ms', 'capture_mono_ns'):
        number = value[key]
        if isinstance(number, bool) or not isinstance(number, int) or not 0 <= number < 2**63:
            raise ValueError('Invalid frame identity')
        result[key] = number
    rotation = value.get('rotation', 0)
    if rotation not in (0, 90, 180, 270):
        raise ValueError('Invalid rotation')
    result['rotation'] = rotation
    # Android rotates pixels upright before encoding. Preserve the original pose.
    result['pixels_upright'] = value.get('pixels_upright') is True
    limits = {'heading': (-180, 180), 'lat': (-90, 90), 'lon': (-180, 180),
              'acc': (0, 100000), 'fix_age': (0, 600)}
    for key, (low, high) in limits.items():
        if key in value:
            number = value[key]
            if isinstance(number, bool) or not isinstance(number, (int, float)) or not math.isfinite(number) or not low <= number <= high:
                raise ValueError('Invalid pose')
            result[key] = number
    return result


class IncomingRate:
    """A bounded three-second receipt window; never counts cached/replayed images."""
    def __init__(self):
        self.samples = deque(maxlen=360)
        self.started = time.monotonic()

    def add(self, size=0):
        self.samples.append((time.monotonic(), size))

    def diagnostics(self):
        now = time.monotonic()
        while self.samples and now - self.samples[0][0] > 3:
            self.samples.popleft()
        duration = min(3, now-self.started)
        return {'received_fps': round(len(self.samples)/duration, 2) if duration >= .25 else 0,
                'http_bitrate_bps': round(sum(s for _, s in self.samples)*8/duration) if duration >= .25 else 0}

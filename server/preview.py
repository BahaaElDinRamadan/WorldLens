"""Latest-frame live preview. No model analysis, persistence, or HTTP work runs here."""
import asyncio
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import io
import time

from PIL import ImageOps

from . import imaging
from .privacy import ProtectedImage, PrivacyError


@dataclass(frozen=True)
class PreviewResult:
    protected: ProtectedImage | None
    quality: str
    brightness: float
    sharpness: float
    enhanced: bool = False
    inspection_ms: float = 0
    enhancement_ms: float = 0


def protect_preview(privacy, image):
    """Check/detect/redact one frame entirely in its private preview executor.

    Only detector pixels are enhanced. Geometry and the RGB redaction base
    remain tied to this same frame; nothing is read from another queue/session.
    """
    if image.mode != 'RGB':
        raise PrivacyError('Live preview requires an RGB image')
    if min(image.size) < 1 or image.width * image.height > 16_000_000:
        raise PrivacyError('Invalid image dimensions')
    if image.getexif().get(274, 1) != 1:
        image = ImageOps.exif_transpose(image)
    started = time.perf_counter()
    sharpness, brightness, _, reason = imaging.inspect(image)
    inspection_ms = (time.perf_counter() - started) * 1000
    if reason != 'accepted':
        return PreviewResult(None, reason, brightness, sharpness,
                             inspection_ms=inspection_ms)
    started = time.perf_counter()
    detector_image, enhanced = imaging.enhance(image, brightness)
    enhancement_ms = (time.perf_counter() - started) * 1000
    protected = (privacy.protect(image, detector_image=detector_image)
                 if enhanced else privacy.protect(image))
    return PreviewResult(protected, reason, brightness, sharpness, enhanced,
                         inspection_ms, enhancement_ms)


class RawImage:
    """Read-only RGB image shared with analysis; encode raw evidence only on demand."""
    def __init__(self, image):
        self.image = image
        self._jpeg = None

    def jpeg(self):
        if self._jpeg is None:
            output = io.BytesIO()
            self.image.save(output, 'JPEG', quality=75)
            self._jpeg = output.getvalue()
        return self._jpeg


class LatestSlot:
    """One waiting item, in addition to any item already being processed."""
    def __init__(self):
        self.value = None
        self.ready = asyncio.Event()
        self.replaced = 0

    def put(self, value):
        if self.value is not None:
            self.replaced += 1
        self.value = value
        self.ready.set()

    async def take(self):
        await self.ready.wait()
        value, self.value = self.value, None
        self.ready.clear()
        return value

    def clear(self):
        self.value = None
        self.ready.clear()


class LivePreview:
    """One conversion lane and one private face-filter lane per camera session.

    Each lane has one worker and one overwrite slot. Blocking native work uses
    dedicated executors, never the AI/database executor or privacy-engine lock.
    Slow viewers read a shared protected cache and cannot enqueue work here.
    """
    def __init__(self, device, generation, privacy, max_fps, on_image, on_protected, on_error):
        self.loop = asyncio.get_running_loop()
        self.generation = generation
        self.privacy = privacy
        self.max_fps = max_fps
        self.on_image = on_image
        self.on_protected = on_protected
        self.on_error = on_error
        self.frames = LatestSlot()
        self.images = LatestSlot()
        self.closed = False
        self.sampled_at = 0
        self.converted = 0
        self.published = 0
        self.publish_times = deque(maxlen=360)
        self.started_at = time.monotonic()
        self.convert_ms = 0
        self.filter_ms = 0
        self.age_ms = 0
        self.quality = 'waiting'
        self.quality_rejected = 0
        self.brightness = self.sharpness = None
        self.enhanced = False
        self.inspection_ms = self.enhancement_ms = 0
        self.convert_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix=f'preview-rgb-{device}')
        self.filter_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix=f'preview-face-{device}')
        self.tasks = [
            asyncio.create_task(self._convert()),
            asyncio.create_task(self._filter()),
        ]

    @staticmethod
    def to_image(frame):
        image = frame.to_image()
        # Preserve the existing analysis input dimensions, independently of FPS.
        image.thumbnail((960, 720))
        return image

    def submit_frame(self, frame, received_at, metadata=None):
        if not self.closed:
            self.frames.put((frame, received_at, time.monotonic(), metadata))

    def submit_image(self, image, received_at):
        # Native JPEG uploads are already decoded; do not copy or decode again.
        if not self.closed:
            self.images.put((image, received_at, time.monotonic()))

    async def _convert(self):
        loop = asyncio.get_running_loop()
        while True:
            frame, received_at, arrived, metadata = await self.frames.take()
            try:
                started = time.perf_counter()
                image = await loop.run_in_executor(self.convert_executor, self.to_image, frame)
                if self.closed:
                    return
                if metadata:
                    if not metadata.get('pixels_upright') and metadata.get('rotation'):
                        image = image.rotate(-metadata['rotation'], expand=True)
                    image.info['worldlens_frame'] = metadata
                self.convert_ms = (time.perf_counter() - started) * 1000
                self.converted += 1
                self.images.put((image, received_at, arrived))
                self.on_image(image, received_at)
            except Exception:
                await self.on_error()

    async def _filter(self):
        loop = asyncio.get_running_loop()
        next_at = 0
        while True:
            await self.images.ready.wait()
            if self.max_fps > 0:
                # Wait BEFORE taking the image so a rate limit always uses the newest.
                await asyncio.sleep(max(0, next_at - loop.time()))
            image, received_at, arrived = await self.images.take()
            started = loop.time()
            if self.max_fps > 0:
                next_at = started + 1 / self.max_fps
            try:
                result = await loop.run_in_executor(self.filter_executor, protect_preview, self.privacy, image)
                if self.closed:
                    return
                self.filter_ms = (loop.time() - started) * 1000
                self.quality = result.quality
                self.brightness, self.sharpness = result.brightness, result.sharpness
                self.enhanced = result.enhanced
                self.inspection_ms, self.enhancement_ms = result.inspection_ms, result.enhancement_ms
                if result.protected is None:
                    # Keep the last protected cache entry and its ORIGINAL time.
                    # Reception and overwrite slots continue while quality is poor.
                    self.quality_rejected += 1
                    continue
                protected = result.protected
                if not isinstance(protected, ProtectedImage):
                    raise PrivacyError('Unverified preview image')
                self.age_ms = (time.monotonic() - arrived) * 1000
                self.published += 1
                self.publish_times.append(time.monotonic())
                await self.on_protected(protected, received_at)
            except Exception:
                self.quality = 'error'
                await self.on_error()

    def diagnostics(self):
        now = time.monotonic()
        while self.publish_times and now-self.publish_times[0] > 3:
            self.publish_times.popleft()
        duration = min(3, now-self.started_at)
        return {
            'published_fps': round(len(self.publish_times)/duration, 2) if duration >= .25 else 0,
            'converted': self.converted,
            'published': self.published,
            'conversion_pending': int(self.frames.value is not None),
            'filter_pending': int(self.images.value is not None),
            'conversion_dropped': self.frames.replaced,
            'filter_dropped': self.images.replaced,
            'convert_ms': round(self.convert_ms, 2),
            'filter_ms': round(self.filter_ms, 2),
            # From application reception, not a claim of sensor-to-screen latency.
            'receive_to_publish_ms': round(self.age_ms, 2),
            'max_fps': self.max_fps,
            'quality': self.quality,
            'quality_rejected': self.quality_rejected,
            'brightness': self.brightness,
            'sharpness': self.sharpness,
            'detector_enhanced': self.enhanced,
            'inspection_ms': round(self.inspection_ms, 2),
            'enhancement_ms': round(self.enhancement_ms, 2),
        }

    async def close(self):
        if asyncio.get_running_loop() is not self.loop and self.loop.is_running():
            # Test clients or an embedding host may shut down from another loop.
            # Task cancellation and joining belong to the workers' owning loop.
            await asyncio.wrap_future(asyncio.run_coroutine_threadsafe(self.close(), self.loop))
            return
        self.closed = True
        self.frames.clear()
        self.images.clear()
        for task in self.tasks:
            task.cancel()
        if asyncio.get_running_loop() is self.loop:
            await asyncio.gather(*self.tasks, return_exceptions=True)
        # Native work already executing cannot be cancelled, but its result is
        # discarded; it cannot publish into a stopped/replaced camera session.
        self.convert_executor.shutdown(wait=False, cancel_futures=True)
        self.filter_executor.shutdown(wait=False, cancel_futures=True)

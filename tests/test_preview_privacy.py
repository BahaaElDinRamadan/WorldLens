"""Preview-only quality/enhancement regressions; no AI performance benchmarks."""
import asyncio
import io
import threading
import time

import cv2
import numpy as np
import pytest
from PIL import Image, ImageEnhance, ImageFilter, ImageOps

from server import imaging, main
from server.config import DEFAULT_FACE_MODEL, ROOT
from server.preview import protect_preview
from server.privacy import FacePrivacy, PrivacyError
from test_preview import Frame, Filter, close_previews, make_service, until


def image(size=(160, 120)):
    return Image.fromarray(np.random.default_rng(7).integers(
        70, 190, (size[1], size[0], 3), dtype=np.uint8))


def jpeg(image):
    output = io.BytesIO()
    image.save(output, 'JPEG', quality=85)
    return output.getvalue()


def engine():
    result = FacePrivacy('test-only')
    class Detector:
        def __init__(self):
            self.inputs = []
        def setInputSize(self, size):
            self.size = size
        def detect(self, pixels):
            self.inputs.append(pixels.copy())
            return 1, np.asarray([[40, 20, 40, 50] + [0]*10 + [.95]], dtype=np.float32)
    result.model = Detector()
    return result


def legacy_redacted(base, boxes):
    # Frozen original pixelation/blur/encoding recipe, independent of the new
    # detector-input option. Background stays in the original photometric space.
    result = base.copy()
    result.info.clear()
    for box in boxes:
        region = result.crop(box)
        cells = min(4, *region.size)
        region = region.resize((cells, cells), Image.Resampling.BOX).resize(
            region.size, Image.Resampling.NEAREST)
        result.paste(region.filter(ImageFilter.GaussianBlur(
            radius=max(8, min(region.size)/6))), box)
    return jpeg(result)


@pytest.mark.parametrize('size', [(160, 120), (960, 720), (240, 400)])
def test_low_light_matches_original_detector_pixels_and_boxes(size):
    original = ImageEnhance.Brightness(image(size)).enhance(.5)
    quality, brightness, _, reason = imaging.inspect(original)
    assert reason == 'accepted' and quality >= 45 and 15 <= brightness < 70
    expected_input = ImageOps.autocontrast(
        ImageEnhance.Brightness(original).enhance(1.35), cutoff=1)
    legacy = engine()
    expected = legacy.protect(expected_input)
    preview = engine()
    protected = protect_preview(preview, original)
    assert protected.quality == 'accepted' and protected.enhanced
    assert protected.protected.boxes == expected.boxes
    assert len(preview.model.inputs) == 1
    assert np.array_equal(preview.model.inputs[0], legacy.model.inputs[0])
    assert protected.protected.jpeg == legacy_redacted(original, expected.boxes)


def test_natural_background_and_metadata_preserved_for_display():
    original = ImageEnhance.Brightness(image()).enhance(.5)
    exif = original.getexif()
    exif[270] = 'Private metadata'
    original.info['exif'] = exif.tobytes()
    before = original.tobytes()
    result = protect_preview(engine(), original).protected
    assert original.tobytes() == before
    displayed = Image.open(io.BytesIO(result.jpeg))
    baseline = Image.open(io.BytesIO(jpeg(Image.fromarray(np.asarray(original)))))
    assert not displayed.getexif()
    # Rows below the padded face box have no global brightness/contrast change.
    assert np.abs(np.asarray(displayed, dtype=float)[100:] -
                  np.asarray(baseline, dtype=float)[100:]).mean() < 2
    for left, top, right, bottom in result.boxes:
        raw = np.asarray(original, dtype=float)[top:bottom, left:right]
        blurred = np.asarray(displayed, dtype=float)[top:bottom, left:right]
        assert blurred.std() < raw.std() * .25


@pytest.mark.parametrize('brightness,enhanced', [(69, True), (70, False)])
def test_exact_enhancement_boundary(brightness, enhanced):
    shade = ((np.indices((60, 80)).sum(axis=0) % 2)*40 + brightness-20).astype(np.uint8)
    original = Image.fromarray(np.repeat(shade[:, :, None], 3, axis=2))
    privacy = engine()
    result = protect_preview(privacy, original)
    assert result.brightness == brightness
    assert result.enhanced is enhanced
    detector = (ImageOps.autocontrast(ImageEnhance.Brightness(original).enhance(1.35), cutoff=1)
                if enhanced else original)
    assert np.array_equal(privacy.model.inputs[0], np.asarray(detector)[:, :, ::-1])


@pytest.mark.parametrize('brightness,reason', [
    (14, 'exposure'), (15, 'blur'), (245, 'blur'), (246, 'exposure'),
])
def test_exposure_boundaries_preserve_original_gate(brightness, reason):
    privacy = engine()
    result = protect_preview(privacy, Image.new('RGB', (80, 60), (brightness,)*3))
    assert result.quality == reason
    assert result.protected is None
    assert not privacy.model.inputs


def bad_image(kind):
    if kind == 'dark':
        return Image.new('RGB', (80, 60), 'black')
    if kind == 'overexposed':
        return Image.new('RGB', (80, 60), 'white')
    if kind == 'flat':
        return Image.new('RGB', (80, 60), (120,)*3)
    pixels = np.asarray(Frame(10).image)
    kernel = np.ones((1, 101), dtype=np.float32)/101
    return Image.fromarray(cv2.filter2D(pixels, -1, kernel))


@pytest.mark.parametrize('kind', ['dark', 'overexposed', 'flat', 'motion_blur'])
def test_rejected_quality_performs_no_inference_or_jpeg_encoding(kind, monkeypatch):
    privacy = engine()
    def no_save(*args, **kwargs):
        pytest.fail('Rejected frame was JPEG encoded')
    monkeypatch.setattr(Image.Image, 'save', no_save)
    original = bad_image(kind)
    expected = imaging.inspect(original)[3]
    assert expected in ('exposure', 'blur')
    result = protect_preview(privacy, original)
    assert result.quality == expected and result.protected is None
    assert not privacy.model.inputs


def test_one_inference_and_encode_then_exact_input_cache_reuse(monkeypatch):
    original = ImageEnhance.Brightness(image()).enhance(.5)
    privacy = engine()
    saves = []
    save = Image.Image.save
    def counted_save(self, *args, **kwargs):
        saves.append(kwargs.get('quality'))
        return save(self, *args, **kwargs)
    monkeypatch.setattr(Image.Image, 'save', counted_save)
    first = protect_preview(privacy, original)
    assert len(privacy.model.inputs) == 1 and saves == [85]
    second = protect_preview(privacy, original)
    assert second.protected.cached
    assert second.protected.jpeg == first.protected.jpeg
    assert len(privacy.model.inputs) == 1 and saves == [85]


def test_preview_cache_cannot_reuse_stored_or_different_detector_input():
    original = ImageEnhance.Brightness(image()).enhance(.5)
    privacy = engine()
    stored = privacy.protect(original)
    result = protect_preview(privacy, original)
    assert not result.protected.cached
    assert len(privacy.model.inputs) == 2
    # The original stored-image key/result still works unchanged.
    repeated = privacy.protect(original)
    assert repeated.cached and repeated.jpeg == stored.jpeg
    assert len(privacy.model.inputs) == 2


@pytest.mark.parametrize('brightness', [1, .5])
def test_stored_protection_default_matches_original_pixels_boxes_and_encoding(brightness):
    original = ImageEnhance.Brightness(image()).enhance(brightness)
    exif = original.getexif()
    exif[270] = 'Private original'
    original.info['exif'] = exif.tobytes()
    privacy = engine()
    protected = privacy.protect(original)
    boxes = ((24, 0, 96, 92),)
    assert protected.boxes == boxes
    assert np.array_equal(privacy.model.inputs[0], np.asarray(original)[:, :, ::-1])
    assert protected.jpeg == legacy_redacted(original, boxes)
    assert not Image.open(io.BytesIO(protected.jpeg)).getexif()


@pytest.mark.parametrize('invalid', [
    Image.new('RGB', (20, 30)), Image.new('L', (160, 120)),
])
def test_mismatched_detector_input_is_rejected(invalid):
    privacy = engine()
    with pytest.raises(PrivacyError):
        privacy.protect(image(), detector_image=invalid)
    assert not privacy.model.inputs


def test_exif_orientation_keeps_original_and_detector_coordinates_aligned():
    original = ImageEnhance.Brightness(image()).enhance(.5)
    exif = original.getexif()
    exif[274] = 6
    original.info['exif'] = exif.tobytes()
    oriented = ImageOps.exif_transpose(original)
    preview = engine()
    actual = protect_preview(preview, original)
    expected_input = imaging.enhance(oriented, imaging.inspect(oriented)[1])[0]
    baseline = engine()
    expected = baseline.protect(expected_input)
    assert np.array_equal(preview.model.inputs[0], baseline.model.inputs[0])
    assert actual.protected.boxes == expected.boxes
    assert actual.protected.jpeg == legacy_redacted(oriented, expected.boxes)
    assert Image.open(io.BytesIO(actual.protected.jpeg)).size == oriented.size


def test_quality_rejection_never_refreshes_cached_frame_or_timestamp(make_service, monkeypatch):
    import httpx
    async def run():
        app = make_service()
        service = app.state.service
        preview = service.live_preview('phone')
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://test') as client:
            await client.post('/api/login', json={'code': 'preview-test'})
            try:
                received_at = time.time()
                preview.submit_image(Frame(9).image, received_at)
                await until(lambda: preview.published == 1)
                cached = service.shared_latest['phone']
                initial = await client.get('/api/devices/phone/snapshot')
                for number, kind in enumerate(['dark', 'overexposed', 'motion_blur'], 1):
                    preview.submit_image(bad_image(kind), time.time())
                    await until(lambda: preview.quality_rejected == number)
                    current = await client.get('/api/devices/phone/snapshot')
                    assert current.content == initial.content
                    assert current.headers['x-frame-received-at'] == initial.headers['x-frame-received-at']
                    assert service.shared_latest['phone'] is cached
                    assert service.status('phone')['preview_at'] == received_at
                    assert preview.published == 1
                assert len(preview.privacy.calls) == 1
                real_now = time.time()
                with monkeypatch.context() as m:
                    m.setattr(main.time, 'time', lambda: real_now+6)
                    assert (await client.get('/api/devices/phone/snapshot')).status_code == 503
                preview.submit_image(Frame(20).image, time.time())
                await until(lambda: preview.published == 2)
                assert service.shared_latest['phone'][1] > received_at
            finally:
                await close_previews(service)
    asyncio.run(run())


@pytest.mark.parametrize('kind', ['dark', 'overexposed', 'motion_blur'])
def test_initial_rejected_frame_has_no_public_snapshot(make_service, kind):
    import httpx
    async def run():
        app = make_service()
        service = app.state.service
        preview = service.live_preview('phone')
        try:
            preview.submit_image(bad_image(kind), time.time())
            await until(lambda: preview.quality_rejected == 1)
            assert not service.shared_latest
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://test') as client:
                await client.post('/api/login', json={'code': 'preview-test'})
                assert (await client.get('/api/devices/phone/snapshot')).status_code == 503
            assert not preview.privacy.calls
        finally:
            await close_previews(service)
    asyncio.run(run())


def test_reconnect_discards_inflight_old_frame_while_new_session_publishes(make_service, monkeypatch):
    async def run():
        entered, release, finished = threading.Event(), threading.Event(), threading.Event()
        class SlowFilter(Filter):
            def protect(self, image, **kwargs):
                if image.getpixel((0, 0))[0] == 80:
                    entered.set()
                    try:
                        assert release.wait(3)
                        return super().protect(image, **kwargs)
                    finally:
                        finished.set()
                return super().protect(image, **kwargs)
        monkeypatch.setattr(main, 'FacePrivacy', SlowFilter)
        service = make_service().state.service
        old = service.live_preview('phone')
        try:
            old.submit_image(Frame(80).image, time.time())
            await until(entered.is_set)
            await service.stop_peer('phone')
            new = service.live_preview('phone')
            assert new is not old and new.generation > old.generation
            new.submit_image(Frame(120).image, time.time())
            await until(lambda: 'phone' in service.shared_latest)
            current = service.shared_latest['phone']
            assert current[0] == b'protected-120'
            release.set()
            await until(finished.is_set)
            await asyncio.sleep(.01)
            assert service.shared_latest['phone'] is current
            assert old.closed and all(t.done() for t in old.tasks)
        finally:
            release.set()
            await close_previews(service)
    asyncio.run(run())


def test_obsolete_receiver_cannot_close_current_session_preview(make_service):
    async def run():
        service = make_service().state.service
        service.peers['phone'] = object()
        preview = service.live_preview('phone')
        async def wrong_receiver():
            pytest.fail('Obsolete peer attempted to receive into the current preview')
        try:
            preview.submit_image(Frame(20).image, time.time())
            await until(lambda: preview.published == 1)
            cached = service.shared_latest['phone']
            from types import SimpleNamespace
            await service.receive('phone', SimpleNamespace(recv=wrong_receiver), object())
            assert service.previews['phone'] is preview and not preview.closed
            assert service.shared_latest['phone'] is cached
        finally:
            await close_previews(service)
    asyncio.run(run())


def test_real_webrtc_reconnect_uses_new_owned_protected_pipeline(make_service, monkeypatch):
    import aioice.ice
    import httpx
    from aiortc import RTCPeerConnection, RTCConfiguration, RTCSessionDescription, VideoStreamTrack
    from av import VideoFrame
    monkeypatch.setattr(aioice.ice, 'get_host_addresses', lambda **kwargs: ['127.0.0.1'])
    class Camera(VideoStreamTrack):
        async def recv(self):
            pts, base = await self.next_timestamp()
            frame = VideoFrame.from_image(Frame(20).image)
            frame.pts, frame.time_base = pts, base
            return frame
    async def run():
        app = make_service(ice_servers=[])
        service = app.state.service
        peers = []
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://test') as client:
                try:
                    await until(lambda: service.ready)
                    service.ready = False
                    await client.post('/api/login', json={'code': 'preview-test'})
                    old = None
                    for _ in range(2):
                        peer = RTCPeerConnection(RTCConfiguration(iceServers=[]))
                        peers.append(peer)
                        peer.addTransceiver(Camera(), direction='sendonly')
                        await peer.setLocalDescription(await peer.createOffer())
                        answer = await client.post('/api/rtc/offer', json={
                            'device':'phone', 'type':'offer', 'sdp':peer.localDescription.sdp,
                        })
                        answer.raise_for_status()
                        await peer.setRemoteDescription(RTCSessionDescription(**answer.json()))
                        await until(lambda: service.preview_diagnostics('phone').get('published', 0) >= 2)
                        current = service.previews['phone']
                        if old is not None:
                            assert old.closed and current is not old
                            assert current.generation > old.generation
                        snapshot = await client.get('/api/devices/phone/snapshot')
                        assert snapshot.status_code == 200 and snapshot.content.startswith(b'protected-')
                        assert len(service.peers) == 1
                        old = current
                    assert not service.db.frames_by_id
                finally:
                    for peer in peers:
                        await peer.close()
    asyncio.run(run())


@pytest.mark.parametrize('brightness', [1, .5])
def test_real_yunet_preview_boxes_match_original_enhanced_path(brightness):
    source = ROOT/'.venv/Lib/site-packages/ultralytics/assets/zidane.jpg'
    if not DEFAULT_FACE_MODEL.is_file() or not source.is_file():
        pytest.skip('Local YuNet model and face fixture required')
    with Image.open(source) as src:
        original = src.convert('RGB')
    original.thumbnail((960, 720))
    original = ImageEnhance.Brightness(original).enhance(brightness)
    assert imaging.inspect(original)[3] == 'accepted'
    detector = imaging.enhance(original, imaging.inspect(original)[1])[0]
    stored = FacePrivacy(DEFAULT_FACE_MODEL).protect(detector)
    actual = protect_preview(FacePrivacy(DEFAULT_FACE_MODEL), original)
    assert len(stored.boxes) == 2
    assert actual.protected.boxes == stored.boxes
    assert actual.protected.jpeg == legacy_redacted(original, stored.boxes)

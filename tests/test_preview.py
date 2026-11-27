"""Preview scheduling/privacy regressions with fake AI; no model performance benchmark."""
import asyncio
import contextlib
import io
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from server import main
from server.accounts import Principal
from server.config import Settings
from server.preview import LivePreview, RawImage
from server.privacy import PrivacyError, ProtectedImage
from test_live_webrtc import MemoryDatabase


class Filter:
    def __init__(self, *args):
        self.model_path = 'test-only'
        self.calls = []
        self.fail = False

    def warmup(self):
        pass

    def protect(self, image, **kwargs):
        self.calls.append(image.getpixel((0, 0))[0])
        if self.fail:
            raise PrivacyError('test failure')
        return ProtectedImage(b'protected-' + str(self.calls[-1]).encode(), (), 0.1)


class Frame:
    def __init__(self, number):
        # Textured fixture passes the restored sharpness gate. The first pixel's
        # red channel still identifies the frame for scheduling assertions.
        pixels = np.empty((60, 80, 3), dtype=np.uint8)
        pixels[:, :, 0] = number
        shade = (np.indices((60, 80)).sum(axis=0) % 2) * 80 + 60
        pixels[:, :, 1] = pixels[:, :, 2] = shade
        self.image = Image.fromarray(pixels)

    def to_image(self):
        return self.image


async def until(predicate, timeout=3):
    async with asyncio.timeout(timeout):
        while not predicate():
            await asyncio.sleep(.005)


@pytest.fixture
def make_service(tmp_path, monkeypatch):
    monkeypatch.setattr(main, 'Database', MemoryDatabase)
    monkeypatch.setattr(main, 'get_privacy', lambda *args: Filter())
    monkeypatch.setattr(main, 'FacePrivacy', Filter)
    monkeypatch.setattr(main.Analyzer, 'warmup', lambda self: self.status.update(objects='test', ocr='disabled'))
    monkeypatch.setattr(main.Analyzer, 'analyze', lambda *args, **kwargs: ('', [], '', None))

    def make(**kwargs):
        return main.create_app(Settings(
            data_dir=tmp_path, token='preview-test', vision=False, semantic=False,
            vlm_base='', vlm_model='', depth_enabled=False, **kwargs,
        ))
    return make


async def close_previews(service):
    await asyncio.gather(*(p.close() for p in list(service.previews.values())))
    service.previews.clear()


def test_reception_drains_while_conversion_is_blocked_and_keeps_newest(make_service, monkeypatch):
    async def run():
        service = make_service().state.service
        entered, release = threading.Event(), threading.Event()
        converted = LivePreview.to_image

        def slow_first(frame):
            if frame.image.getpixel((0, 0))[0] == 0:
                entered.set()
                assert release.wait(3)
            return converted(frame)

        monkeypatch.setattr(LivePreview, 'to_image', staticmethod(slow_first))
        frames = asyncio.Queue()
        track = SimpleNamespace(recv=frames.get)
        pc = object()
        service.peers['phone'] = pc
        receiver = asyncio.create_task(service.receive('phone', track, pc))
        try:
            frames.put_nowait(Frame(0))
            await until(entered.is_set)
            for number in range(1, 41):
                frames.put_nowait(Frame(number))
            await until(lambda: service.status('phone')['received'] == 41)
            pipeline = service.previews['phone']
            assert frames.qsize() == 0
            assert pipeline.diagnostics()['conversion_pending'] == 1
            assert pipeline.frames.value[0].image.getpixel((0, 0))[0] == 40
            assert pipeline.frames.replaced == 39
            release.set()
            await until(lambda: service.shared_latest.get('phone', (None,))[0] == b'protected-40')
            assert pipeline.converted == 2
        finally:
            release.set()
            receiver.cancel()
            await receiver
            service.peers.clear()
            await close_previews(service)
    asyncio.run(run())


def test_preview_does_not_wait_for_model_readiness(make_service):
    async def run():
        service = make_service().state.service
        assert not service.ready
        preview = service.live_preview('phone')
        try:
            preview.submit_frame(Frame(7), time.time())
            await until(lambda: 'phone' in service.shared_latest)
            assert service.shared_latest['phone'][0] == b'protected-7'
            assert service.queue.empty()
            assert isinstance(service.latest['phone'][0], RawImage)
            assert service.latest['phone'][0]._jpeg is None
        finally:
            await close_previews(service)
    asyncio.run(run())


def test_slow_ai_work_lock_and_saturated_default_executor_do_not_block_preview(make_service):
    async def run():
        loop = asyncio.get_running_loop()
        loop.set_default_executor(ThreadPoolExecutor(max_workers=1))
        service = make_service().state.service
        entered, release = threading.Event(), threading.Event()

        def slow_process(*args):
            entered.set()
            assert release.wait(3)

        service.process = slow_process
        worker = asyncio.create_task(service.worker())
        try:
            await until(lambda: service.ready)
            preview = service.live_preview('phone')
            preview.submit_frame(Frame(1), time.time())
            await until(entered.is_set)
            assert service.work_lock.locked()
            for number in range(2, 8):
                preview.submit_frame(Frame(number), time.time())
                await asyncio.sleep(.02)
            await until(lambda: service.shared_latest.get('phone', (None,))[0] == b'protected-7')
            assert not release.is_set()
            assert preview.published >= 2
        finally:
            release.set()
            worker.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await worker
            await close_previews(service)
    asyncio.run(run())


@pytest.mark.parametrize('source', ['camera', 'dataset'])
def test_database_write_cannot_delay_or_overwrite_live_preview(make_service, source):
    async def run():
        service = make_service().state.service
        entered, release = threading.Event(), threading.Event()

        def slow_insert(frame):
            entered.set()
            assert release.wait(3)

        service.db.insert_frame = slow_insert
        frame = dict(device='phone', source=source, ts=time.time(),
                     path=str(service.settings.data_dir/'frames'/'stored.jpg'))
        protected = ProtectedImage(b'stored-image', (), .1)
        async def persist():
            async with service.work_lock:
                return await asyncio.to_thread(service.store_protected, frame, protected, 0)
        storage = asyncio.create_task(persist())
        try:
            await until(entered.is_set)
            preview = service.live_preview('phone')
            preview.submit_image(Frame(9).image, time.time())
            await until(lambda: 'phone' in service.shared_latest)
            assert service.shared_latest['phone'][0] == b'protected-9'
            release.set()
            await storage
            assert service.shared_latest['phone'][0] == b'protected-9'
        finally:
            release.set()
            await storage
            await close_previews(service)
    asyncio.run(run())


def test_failed_persistence_does_not_clear_healthy_live_preview(make_service):
    async def run():
        service = make_service().state.service
        preview = service.live_preview('phone')
        worker = asyncio.create_task(service.privacy_worker())
        try:
            preview.submit_image(Frame(9).image, time.time())
            await until(lambda: 'phone' in service.shared_latest)
            def failed_insert(frame):
                raise RuntimeError('test database unavailable')
            service.db.insert_frame = failed_insert
            service.queue_privacy(dict(
                device='phone', source='camera', ts=time.time(),
                path=str(service.settings.data_dir/'frames'/'failed.jpg'),
                _image=Frame(8).image,
            ), 0)
            await until(lambda: service.status('phone').get('storage_privacy') == 'blocked')
            assert service.shared_latest['phone'][0] == b'protected-9'
            assert service.status('phone')['privacy'] == 'ready'
        finally:
            worker.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await worker
            await close_previews(service)
    asyncio.run(run())


def test_filter_backlog_is_one_and_a_slow_camera_does_not_block_another(make_service, monkeypatch):
    async def run():
        entered, release = threading.Event(), threading.Event()

        class SlowFilter(Filter):
            def protect(self, image):
                if image.getpixel((0, 0))[0] == 1:
                    entered.set()
                    assert release.wait(3)
                return super().protect(image)

        monkeypatch.setattr(main, 'FacePrivacy', SlowFilter)
        service = make_service().state.service
        slow, fast = service.live_preview('slow'), service.live_preview('fast')
        try:
            assert slow.privacy is not fast.privacy
            assert slow.privacy is not service.privacy
            slow.submit_image(Frame(1).image, time.time())
            await until(entered.is_set)
            for number in range(2, 20):
                slow.submit_image(Frame(number).image, time.time())
            assert slow.images.value[0].getpixel((0, 0))[0] == 19
            assert slow.diagnostics()['filter_pending'] == 1
            assert slow.images.replaced == 17
            fast.submit_image(Frame(30).image, time.time())
            await until(lambda: 'fast' in service.shared_latest)
            assert not release.is_set()
            release.set()
            await until(lambda: service.shared_latest.get('slow', (None,))[0] == b'protected-19')
            assert slow.privacy.calls == [1, 19]
        finally:
            release.set()
            await close_previews(service)
    asyncio.run(run())


def test_filter_failure_withholds_cached_preview_and_recovers(make_service):
    async def run():
        service = make_service().state.service
        preview = service.live_preview('phone')
        try:
            preview.submit_image(Frame(1).image, time.time())
            await until(lambda: 'phone' in service.shared_latest)
            preview.privacy.fail = True
            preview.submit_image(Frame(2).image, time.time())
            await until(lambda: service.status('phone').get('privacy') == 'blocked')
            assert 'phone' not in service.shared_latest
            preview.privacy.fail = False
            preview.submit_image(Frame(3).image, time.time())
            await until(lambda: service.shared_latest.get('phone', (None,))[0] == b'protected-3')
            assert service.status('phone')['privacy'] == 'ready'
        finally:
            await close_previews(service)
    asyncio.run(run())


def test_stopped_session_cannot_publish_inflight_filter_result(make_service, monkeypatch):
    async def run():
        entered, release = threading.Event(), threading.Event()

        class SlowFilter(Filter):
            def protect(self, image):
                entered.set()
                assert release.wait(3)
                return super().protect(image)

        monkeypatch.setattr(main, 'FacePrivacy', SlowFilter)
        service = make_service().state.service
        preview = service.live_preview('phone')
        try:
            preview.submit_image(Frame(1).image, time.time())
            await until(entered.is_set)
            await service.stop_peer('phone')
            assert preview.closed
            assert not service.previews
            release.set()
            await asyncio.sleep(.03)
            assert not service.shared_latest
            assert service.status('phone')['state'] == 'stopped'
        finally:
            release.set()
            await close_previews(service)
    asyncio.run(run())


def test_optional_cap_takes_latest_image_after_wait(make_service):
    async def run():
        service = make_service(preview_max_fps=5).state.service
        preview = service.live_preview('phone')
        try:
            preview.submit_image(Frame(1).image, time.time())
            await until(lambda: preview.published == 1)
            preview.submit_image(Frame(2).image, time.time())
            await asyncio.sleep(.03)
            preview.submit_image(Frame(3).image, time.time())
            await until(lambda: preview.published == 2)
            assert preview.privacy.calls == [1, 3]
        finally:
            await close_previews(service)
    asyncio.run(run())


def test_snapshot_is_finite_cached_protected_and_authorized(make_service):
    from fastapi.testclient import TestClient
    app = make_service()
    service = app.state.service
    with TestClient(app) as client:
        assert client.get('/api/devices/phone/snapshot').status_code == 401
        client.post('/api/login', json={'code': 'preview-test'}).raise_for_status()
        assert client.get('/api/devices/phone/snapshot').status_code == 503
        service.latest['phone'] = (b'unfiltered', time.time())
        service.shared_latest['phone'] = (b'protected-cache', time.time())
        # Cached snapshots must not touch either image filtering or storage.
        service.privacy.protect = lambda *a: pytest.fail('snapshot refiltered')
        service.db.frames = lambda *a: pytest.fail('snapshot queried history')
        for _ in range(6):
            response = client.get('/api/devices/phone/snapshot')
            assert response.status_code == 200
            assert response.content == b'protected-cache'
            assert response.headers['content-type'] == 'image/jpeg'
            assert response.headers['cache-control'] == 'no-store'
        service.accounts.device_for = lambda token: 'other-phone'
        other = TestClient(app)
        assert other.get('/api/devices/phone/snapshot', headers={'Authorization': 'Bearer test'}).status_code == 403
        service.shared_latest['phone'] = (b'protected-but-stale', time.time()-6)
        assert client.get('/api/devices/phone/snapshot').status_code == 503


def test_mjpeg_wakes_on_new_frame_and_slow_viewer_skips_old_frames(make_service):
    async def run():
        app = make_service()
        service = app.state.service
        service.sessions['test'] = time.time()+60

        class Request:
            cookies = {'worldlens': 'test'}
            async def is_disconnected(self):
                return False

        service.shared_latest['phone'] = (b'protected-0', time.time())
        routes = list(app.routes)
        for route in routes:
            included = getattr(route, 'original_router', None)
            if included is not None:
                routes.extend(included.routes)
        endpoint = next(r.endpoint for r in routes if getattr(r, 'name', None) == 'preview')
        response = await endpoint('phone', Request(), Principal('admin'))
        iterator = response.body_iterator
        try:
            assert b'protected-0' in await anext(iterator)
            for number in range(1, 9):
                waiting = asyncio.create_task(anext(iterator))
                await asyncio.sleep(.005)
                async with service.preview_condition('phone'):
                    service.shared_latest['phone'] = (f'protected-{number}'.encode(), time.time())
                    service.preview_condition('phone').notify_all()
                # The former hardcoded .2-second MJPEG delay fails this deadline.
                chunk = await asyncio.wait_for(waiting, .15)
                assert f'protected-{number}'.encode() in chunk
            service.shared_latest['phone'] = (b'obsolete', time.time())
            service.shared_latest['phone'] = (b'newest', time.time())
            chunk = await anext(iterator)
            assert b'newest' in chunk and b'obsolete' not in chunk
        finally:
            await iterator.aclose()
    asyncio.run(run())


def test_raw_evidence_jpeg_is_lazy_and_reused():
    raw = RawImage(Image.new('RGB', (80, 60), 'red'))
    assert raw._jpeg is None
    first = raw.jpeg()
    assert raw.jpeg() is first
    assert Image.open(io.BytesIO(first)).size == (80, 60)


def test_real_webrtc_frames_reach_preview_without_ai_or_persistence(make_service, monkeypatch):
    import aioice.ice
    import httpx
    from aiortc import RTCPeerConnection, RTCConfiguration, RTCSessionDescription, VideoStreamTrack
    from av import VideoFrame

    class Camera(VideoStreamTrack):
        async def recv(self):
            pts, time_base = await self.next_timestamp()
            frame = VideoFrame.from_image(Frame(10).image)
            frame.pts, frame.time_base = pts, time_base
            return frame

    monkeypatch.setattr(aioice.ice, 'get_host_addresses', lambda **kwargs: ['127.0.0.1'])

    async def run():
        app = make_service(ice_servers=[])
        service = app.state.service
        peer = RTCPeerConnection(RTCConfiguration(iceServers=[]))
        peer.addTransceiver(Camera(), direction='sendonly')
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://test') as client:
                try:
                    await until(lambda: service.ready)
                    service.ready = False
                    await client.post('/api/login', json={'code': 'preview-test'})
                    await peer.setLocalDescription(await peer.createOffer())
                    answer = await client.post('/api/rtc/offer', json={
                        'device': 'phone', 'type': 'offer', 'sdp': peer.localDescription.sdp,
                    })
                    answer.raise_for_status()
                    await peer.setRemoteDescription(RTCSessionDescription(**answer.json()))
                    await until(lambda: service.preview_diagnostics('phone').get('published', 0) >= 5)
                    response = await client.get('/api/devices/phone/snapshot')
                    assert response.status_code == 200
                    assert response.content.startswith(b'protected-')
                    assert service.status('phone')['received'] >= 5
                    assert not service.db.frames_by_id
                    assert not service.ready
                finally:
                    await peer.close()
    asyncio.run(run())

"""Privacy boundaries and scheduling. No identity recognition or biometric comparisons."""
import asyncio
import base64
import io
from pathlib import Path
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image, ImageDraw

from server import privacy
from server.config import Settings
from server.privacy import FacePrivacy, PrivacyError, ProtectedImage


def jpeg(image):
    out = io.BytesIO()
    image.save(out, 'JPEG', quality=85)
    return out.getvalue()


def image():
    pixels = np.random.default_rng(4).integers(0, 255, (120, 160, 3), dtype=np.uint8)
    return Image.fromarray(pixels)


def fake_engine(rows):
    engine = FacePrivacy('unused.onnx')
    class Detector:
        calls = 0
        def setInputSize(self, size):
            self.size = size
        def detect(self, pixels):
            self.calls += 1
            return 1, np.array(rows, dtype=np.float32).reshape((-1, 15)) if rows else None
    engine.model = Detector()
    return engine


def face(x=40, y=20, width=40, height=50):
    return [x, y, width, height] + [0]*10 + [.95]


def test_multiple_faces_blurred_and_background_preserved():
    original = image()
    engine = fake_engine([face(10, 20, 25, 35), face(105, 40, 25, 35)])
    result = engine.protect(original)
    assert len(result.boxes) == 2
    protected = np.asarray(Image.open(io.BytesIO(result.jpeg)), dtype=np.float32)
    before = np.asarray(original, dtype=np.float32)
    for x1, y1, x2, y2 in result.boxes:
        assert np.mean(np.abs(protected[y1:y2, x1:x2]-before[y1:y2, x1:x2])) > 20
        assert protected[y1:y2, x1:x2].std() < before[y1:y2, x1:x2].std() * .2
    # Compare with the same JPEG compression outside the padded face regions.
    baseline = np.asarray(Image.open(io.BytesIO(jpeg(original))), dtype=np.float32)
    assert np.mean(np.abs(protected[100:]-baseline[100:])) < 2


def test_no_faces_preserves_image_encoding():
    original = image()
    engine = fake_engine([])
    result = engine.protect(original)
    assert not result.boxes
    assert result.jpeg == jpeg(original)


@pytest.mark.parametrize('rows', [[face(-1000)], [face(width=-1)], [[float('nan')]*15]])
def test_invalid_detector_output_never_releases_an_image(rows):
    with pytest.raises(PrivacyError):
        fake_engine(rows).protect(image())


def test_detector_error_and_missing_model_fail_closed(tmp_path):
    engine = FacePrivacy(tmp_path/'missing.onnx')
    with pytest.raises(PrivacyError):
        engine.protect(image())
    engine = fake_engine([])
    engine.model.detect = lambda _: (_ for _ in ()).throw(RuntimeError('failure'))
    with pytest.raises(PrivacyError):
        engine.protect(image())


def test_model_and_detection_are_reused_for_identical_frames():
    engine = fake_engine([face()])
    raw = jpeg(image())
    first = engine.protect_bytes(raw)
    assert engine.protect_bytes(raw).cached
    assert engine.protect(Image.open(io.BytesIO(raw))).cached
    assert engine.protect_bytes(first.jpeg).jpeg == first.jpeg
    assert engine.protect_bytes(raw).jpeg == first.jpeg
    assert engine.model.calls == 1


def test_default_and_explicit_model_path_share_single_instance():
    from server.config import DEFAULT_FACE_MODEL
    assert privacy.get_privacy() is privacy.get_privacy(str(DEFAULT_FACE_MODEL))


def test_output_drops_exif_metadata():
    original = image()
    exif = original.getexif()
    exif[270] = 'Private original metadata'
    original.info['exif'] = exif.tobytes()
    result = fake_engine([]).protect(original)
    assert not Image.open(io.BytesIO(result.jpeg)).getexif()


def setup_app(tmp_path, monkeypatch, engine):
    from server import main
    from test_live_webrtc import MemoryDatabase
    def warmup(self):
        self.languages = ''
        self.status = {'objects': 'YOLO-World ready', 'ocr': 'disabled'}
    def analyze(self, image, fast=False):
        return '', [dict(label='chair', confidence=.9, box=[40, 10, 120, 110])], 'chair', None
    monkeypatch.setattr(main, 'Database', MemoryDatabase)
    monkeypatch.setattr(main.Analyzer, 'warmup', warmup)
    monkeypatch.setattr(main.Analyzer, 'analyze', analyze)
    monkeypatch.setattr(main, 'get_privacy', lambda *args: engine)
    # Test double for both independent privacy engines; production does not share locks.
    monkeypatch.setattr(main, 'FacePrivacy', lambda *args: engine)
    engine.warmup = lambda: None
    return main.create_app(Settings(
        data_dir=tmp_path, token='privacy-test', vision=False, semantic=False,
        vlm_base='', vlm_model='',
    ))


def test_import_saves_and_serves_only_protected_bytes(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    engine = fake_engine([face()])
    app = setup_app(tmp_path, monkeypatch, engine)
    original = image()
    raw = jpeg(original)
    with TestClient(app) as client:
        client.post('/api/login', json={'code': 'privacy-test'}).raise_for_status()
        response = client.post('/api/import', files={'file': ('x.jpg', raw, 'image/jpeg')})
        assert response.status_code == 200, response.text
        row = app.state.service.db.frame(response.json()['id'])
        saved = Path(row['path']).read_bytes()
        assert saved != raw
        assert client.get(response.json()['image_url']).content == saved
        assert app.state.service.shared_latest['dataset'][0] == saved
        assert engine.model.calls == 1


def test_failure_saves_no_file_or_database_row_and_refuses_legacy_image(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    engine = fake_engine([])
    engine.protect = lambda _: (_ for _ in ()).throw(PrivacyError('unavailable'))
    app = setup_app(tmp_path, monkeypatch, engine)
    with TestClient(app) as client:
        client.post('/api/login', json={'code': 'privacy-test'}).raise_for_status()
        response = client.post('/api/import', files={'file': ('x.jpg', jpeg(image()), 'image/jpeg')})
        assert response.status_code == 503
        assert not app.state.service.db.frames_by_id
        assert not list((tmp_path/'frames').glob('*.jpg'))
        legacy = tmp_path/'legacy.jpg'
        legacy.write_bytes(jpeg(image()))
        app.state.service.db.frames_by_id['legacy'] = dict(
            id='legacy', device='old', ts=time.time(), path=str(legacy),
        )
        assert client.get('/api/frames/legacy/image').status_code == 503


def test_legacy_image_is_filtered_on_read_without_overwriting_original(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    engine = fake_engine([face()])
    app = setup_app(tmp_path, monkeypatch, engine)
    legacy = tmp_path/'legacy.jpg'
    raw = jpeg(image())
    legacy.write_bytes(raw)
    with TestClient(app) as client:
        client.post('/api/login', json={'code': 'privacy-test'}).raise_for_status()
        app.state.service.db.frames_by_id['legacy'] = dict(id='legacy', ts=time.time(), path=str(legacy))
        result = client.get('/api/frames/legacy/image')
        assert result.status_code == 200 and result.content != raw
        assert legacy.read_bytes() == raw


def test_large_import_stays_in_memory_before_filtering(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    import tempfile
    engine = fake_engine([])
    app = setup_app(tmp_path, monkeypatch, engine)
    pixels = np.random.default_rng(9).integers(0, 255, (900, 900, 3), dtype=np.uint8)
    out = io.BytesIO()
    Image.fromarray(pixels).save(out, 'PNG')
    assert len(out.getvalue()) > 1024*1024
    def no_rollover(self):
        pytest.fail('Raw image upload must never roll to a disk file')
    monkeypatch.setattr(tempfile.SpooledTemporaryFile, 'rollover', no_rollover)
    with TestClient(app) as client:
        client.post('/api/login', json={'code': 'privacy-test'}).raise_for_status()
        assert client.post('/api/import', files={'file': ('large.png', out.getvalue(), 'image/png')}).status_code == 200


def test_face_worker_cannot_block_obstacle_updates(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    engine = fake_engine([])
    entered, release = threading.Event(), threading.Event()
    original_protect = engine.protect
    def slow_filter(frame, **kwargs):
        entered.set()
        assert release.wait(5)
        return original_protect(frame, **kwargs)
    engine.protect = slow_filter
    app = setup_app(tmp_path, monkeypatch, engine)
    raw = jpeg(image())
    with TestClient(app) as client:
        client.post('/api/login', json={'code': 'privacy-test'}).raise_for_status()
        session = client.post('/api/usb/start', params={'device': 'phone'}).json()['session']
        params = {'device': 'phone', 'session': session}
        try:
            client.post('/api/usb/frame', params=params, content=raw).raise_for_status()
            assert entered.wait(2)
            for _ in range(100):
                if app.state.service.current_detection_snapshot('phone') is not None:
                    break
                time.sleep(.01)
            assert app.state.service.current_detection_snapshot('phone') is not None
            assert not app.state.service.shared_latest
            app.state.service.status('phone')['sampled_at'] = 0
            started = time.perf_counter()
            changed = image()
            ImageDraw.Draw(changed).rectangle((0, 0, 60, 119), fill='black')
            client.post('/api/usb/frame', params=params, content=jpeg(changed)).raise_for_status()
            for _ in range(100):
                event = app.state.service.obstacles.get('phone')
                if event and event.event:
                    break
                time.sleep(.01)
            assert event and event.event['text'] == 'Chair ahead.'
            assert time.perf_counter()-started < 1
            assert app.state.service.status('phone')['saved'] == 0
            assert app.state.service.current_detection_snapshot('phone') is not None
        finally:
            release.set()


def test_external_vision_receives_redacted_pixels_and_failure_sends_nothing(monkeypatch):
    from server import assistant
    raw = jpeg(image())
    engine = fake_engine([face()])
    monkeypatch.setattr(assistant, 'protect_bytes', lambda data, model: engine.protect_bytes(data).jpeg)
    captured = []
    class Response:
        def raise_for_status(self): pass
        def json(self): return {'choices': [{'message': {'content': '{"answer":"A room.","uncertain":true}'}}]}
    class Client:
        def __init__(self, **kwargs): pass
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def post(self, url, **kwargs):
            captured.append(kwargs['json'])
            return Response()
    monkeypatch.setattr(assistant.httpx, 'Client', Client)
    settings = Settings(vlm_base='https://example.test/v1', vlm_model='test')
    assistant._request_vision(settings, 'Describe the room', [{'_image_bytes': raw}], 'Describe.')
    payload = captured[0]['messages'][1]['content'][1]['image_url']['url']
    transmitted = base64.b64decode(payload.split(',', 1)[1])
    expected = Image.open(io.BytesIO(engine.protect_bytes(raw).jpeg))
    expected.thumbnail((512, 512))
    assert Image.open(io.BytesIO(transmitted)).size == expected.size
    region = np.asarray(Image.open(io.BytesIO(transmitted)), dtype=np.float32)[20:50, 40:70]
    assert region.std() < 20
    monkeypatch.setattr(assistant, 'protect_bytes', lambda *a: (_ for _ in ()).throw(PrivacyError('unavailable')))
    with pytest.raises(PrivacyError):
        assistant._request_vision(settings, 'Describe', [{'_image_bytes': raw}], 'Describe.')
    assert len(captured) == 1


def test_local_vision_worker_only_gets_filtered_images(monkeypatch):
    from server import scene
    engine = fake_engine([face()])
    monkeypatch.setattr(scene, 'protect_bytes', lambda raw, model: engine.protect_bytes(raw).jpeg)
    captured = []
    def request(payload, timeout):
        captured.append(payload)
        return {'text': 'A room.'}
    monkeypatch.setattr(scene._worker, 'request', request)
    raw = jpeg(image())
    scene.local_model(raw, 'Describe', 'unused-model')
    assert base64.b64decode(captured[0]['image']) != raw
    monkeypatch.setattr(scene, 'protect_bytes', lambda *a: (_ for _ in ()).throw(PrivacyError('unavailable')))
    with pytest.raises(PrivacyError):
        scene.local_model(raw, 'Describe', 'unused-model')
    assert len(captured) == 1

def test_unsuccessful_detector_return_is_not_treated_as_no_faces():
    engine = fake_engine([])
    engine.model.detect = lambda _: (0, None)
    with pytest.raises(PrivacyError):
        engine.protect(image())


def test_real_model_import_obscures_multiple_faces(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from server.config import ROOT, DEFAULT_FACE_MODEL
    source = ROOT/'.venv/Lib/site-packages/ultralytics/assets/zidane.jpg'
    if not DEFAULT_FACE_MODEL.is_file() or not source.is_file():
        pytest.skip('Install the small privacy model and vision dependencies first.')
    engine = FacePrivacy(DEFAULT_FACE_MODEL)
    app = setup_app(tmp_path, monkeypatch, engine)
    raw = source.read_bytes()
    with TestClient(app) as client:
        client.post('/api/login', json={'code': 'privacy-test'}).raise_for_status()
        response = client.post('/api/import', files={'file': ('sample.jpg', raw, 'image/jpeg')})
        assert response.status_code == 200, response.text
        row = app.state.service.db.frame(response.json()['id'])
        saved = Path(row['path']).read_bytes()
        original = Image.open(io.BytesIO(raw)).convert('RGB')
        original.thumbnail((960, 720))
        from server import imaging
        original, _ = imaging.enhance(original, imaging.inspect(original)[1])
        filtered = engine.protect(original)
        assert len(filtered.boxes) == app.state.service.status('dataset')['faces_blurred'] == 2
        assert saved == filtered.jpeg == client.get(response.json()['image_url']).content
        before = np.asarray(original.convert('L'), dtype=np.float32)
        after = np.asarray(Image.open(io.BytesIO(saved)).convert('L'), dtype=np.float32)
        for left, top, right, bottom in filtered.boxes:
            high_before = np.diff(before[top:bottom, left:right], axis=1).var()
            high_after = np.diff(after[top:bottom, left:right], axis=1).var()
            assert high_after < high_before * .2


def test_camera_filter_failure_blocks_persistence_and_preview(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    engine = fake_engine([])
    engine.protect = lambda _: (_ for _ in ()).throw(PrivacyError('unavailable'))
    app = setup_app(tmp_path, monkeypatch, engine)
    with TestClient(app) as client:
        client.post('/api/login', json={'code': 'privacy-test'}).raise_for_status()
        session = client.post('/api/usb/start', params={'device': 'phone'}).json()['session']
        client.post('/api/usb/frame', params={'device': 'phone', 'session': session},
                    content=jpeg(image())).raise_for_status()
        for _ in range(100):
            if (app.state.service.status('phone').get('privacy') == 'blocked'
                    and app.state.service.current_detection_snapshot('phone') is not None
                    and app.state.service.status('phone').get('storage_privacy') == 'blocked'):
                break
            time.sleep(.01)
        assert app.state.service.status('phone')['privacy'] == 'blocked'
        assert app.state.service.current_detection_snapshot('phone') is not None
        assert not app.state.service.db.frames_by_id
        assert not list((tmp_path/'frames').glob('*.jpg'))
        assert client.get('/api/devices/phone/preview').status_code == 503

def test_server_preview_sends_only_filtered_bytes(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from starlette.requests import Request
    engine = fake_engine([face()])
    app = setup_app(tmp_path, monkeypatch, engine)
    raw = jpeg(image())
    protected = engine.protect_bytes(raw)
    calls = []
    async def disconnected(self):
        calls.append(1)
        return len(calls) > 1
    monkeypatch.setattr(Request, 'is_disconnected', disconnected)
    with TestClient(app) as client:
        client.post('/api/login', json={'code': 'privacy-test'}).raise_for_status()
        app.state.service.latest['phone'] = (raw, time.time())
        app.state.service.shared_latest['phone'] = (protected.jpeg, time.time())
        response = client.get('/api/devices/phone/preview')
        assert response.status_code == 200
        assert protected.jpeg in response.content and raw not in response.content
        assert response.headers['cache-control'] == 'no-store'

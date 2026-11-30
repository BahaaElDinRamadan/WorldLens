"""Metric sampling, freshness, routing and concurrency. Neural inference is stubbed."""
import asyncio
import threading
import time
import numpy as np
import pytest
from PIL import Image
from fastapi.testclient import TestClient
from server.config import Settings
from server.depth import sample_object, wants_distance, select_objects, distance_reply, DepthEstimator, validate_config
from server.main import create_app
from server.analysis import Analyzer

@pytest.mark.parametrize('question', ['How far is the chair?', 'How far is the door?', 'What is the closest obstacle?', 'How far is the object in front of me?', 'À quelle distance est la chaise ?', 'Quel est l’obstacle le plus proche ?', 'كم يبعد الكرسي؟', 'ما هي المسافة إلى الباب؟', 'ما هو أقرب عائق؟'])
def test_distance_intents(question):
    assert wants_distance(question)


def test_metric_sampling_insets_box_avoids_background_and_rejects_mixed_depth():
    plane = np.full((80, 120), 15.0, dtype=np.float32)
    plane[20:60, 40:80] = 2.4
    assert sample_object(plane, [30, 10, 90, 70])['distance_m'] == 2.4
    plane[20:60, 60:80] = 10
    assert sample_object(plane, [30, 10, 90, 70]) is None
    assert sample_object(plane, [1, 2, 2, 3]) is None
    assert sample_object(plane, [-20, -20, -10, -10]) is None
    assert sample_object(plane, [float('nan'), 0, 80, 80]) is None


def test_depth_config_accepts_only_official_metric_small_and_large():
    # Small/Large metric/20 m are validated independently of presence of weights.
    config = {'model_type': 'depth_anything', 'depth_estimation_type': 'metric', 'max_depth': 20,
              'backbone_config': {'hidden_size': 384}, 'neck_hidden_sizes': [48, 96, 192, 384]}
    assert validate_config(config) == 'small'
    large = {**config, 'backbone_config': {'hidden_size': 1024}, 'neck_hidden_sizes': [256, 512, 1024, 1024]}
    assert validate_config(large) == 'large'
    for update in ({'depth_estimation_type':'relative'}, {'max_depth':80},
                   # Base: measured less accurate than both Small and Large, so not accepted.
                   {'backbone_config':{'hidden_size':768}, 'neck_hidden_sizes':[96, 192, 384, 768]},
                   # Large backbone with a mismatched neck is not an official checkpoint.
                   {'backbone_config':{'hidden_size':1024}}):
        with pytest.raises(ValueError):
            validate_config({**config, **update})


def test_measured_correction_follows_the_loaded_model_unless_calibrated(tmp_path):
    from server.config import Settings
    estimator = DepthEstimator(Settings(data_dir=tmp_path, depth_scale=None))
    estimator.size = 'large'
    assert estimator.scale() == 0.865
    estimator.size = 'small'  # e.g. a computer without a GPU fell back to Small
    assert estimator.scale() == 0.892
    calibrated = DepthEstimator(Settings(data_dir=tmp_path, depth_scale=1.1))
    calibrated.size = 'large'
    assert calibrated.scale() == 1.1  # a tape-measure calibration replaces the default correction


def test_depth_scale_setting_is_optional(monkeypatch, tmp_path):
    from server.config import Settings
    monkeypatch.delenv('DEPTH_SCALE', raising=False)
    assert Settings(data_dir=tmp_path).depth_scale is None
    monkeypatch.setenv('DEPTH_SCALE', '')
    assert Settings(data_dir=tmp_path).depth_scale is None
    monkeypatch.setenv('DEPTH_SCALE', '5')
    assert Settings(data_dir=tmp_path).depth_scale == 2.0  # still clamped to [0.5, 2.0]


def test_selection_uses_requested_object_or_position_and_preserves_doorway():
    objects = [dict(label='chair', position='left', distance_m=1, confidence=.9), dict(label='doorway', position='center', distance_m=3, confidence=.9)]
    assert select_objects('How far is the door?', objects) == objects[1:]
    assert select_objects('How far is the object in front of me?', objects) == objects[1:]
    assert select_objects('How far is it?', objects) == []
    result = distance_reply('How far is the door?', {'objects':objects}, 'en')
    assert result['text'].startswith('Doorway: approximately 3.0')
    assert result['uncertain']


def test_stale_and_busy_depth_never_calls_or_queues_model(tmp_path):
    estimator = DepthEstimator(Settings(depth_enabled=True, data_dir=tmp_path))
    image = Image.new('RGB', (80, 80))
    assert estimator.estimate('x',0,image,[{}],time.time()-10)['error'] == 'stale frame'
    with estimator.lock:
        assert 'busy' in estimator.estimate('x',0,image,[{}],time.time())['error']


class Database:
    def __init__(self, settings): pass
    def purge(self, *args): pass
    def log_question(self, *args): pass

@pytest.fixture
def connected(tmp_path, monkeypatch):
    monkeypatch.setattr('server.main.Database', Database)
    monkeypatch.setattr(Analyzer, 'warmup', lambda self: self.status.update(objects='YOLO-World ready'))
    monkeypatch.setattr(DepthEstimator, 'warmup', lambda self: None)
    monkeypatch.setattr('server.assistant._request_vision', lambda *a, **k: pytest.fail('Distance must bypass Gemma'))
    app = create_app(Settings(token='test-only', data_dir=tmp_path, vision=False, semantic=False, depth_enabled=True))
    with TestClient(app) as client:
        client.post('/api/login',json={'code':'test-only'}).raise_for_status()
        service = app.state.service
        now = time.time()
        objects = [dict(label='chair',position='center',box=[10,10,70,70],confidence=.9)]
        service.status('phone').update(state='live',last_seen=now,quality='accepted',
            detector_snapshot=dict(ts=now,objects=objects,quality='accepted',generation=0))
        service.depth_frames['phone'] = dict(ts=now,objects=objects,image=Image.new('RGB',(80,80)),generation=0)
        def estimate(*args):
            return dict(objects=[{**o,'distance_m':2.4} for o in objects],captured_at=now)
        monkeypatch.setattr(service.depth,'estimate',estimate)
        yield client, service


@pytest.mark.parametrize('lang,question,word', [('en','How far is the chair?','Chair'),('fr','À quelle distance est la chaise ?','Chaise'),('ar','كم يبعد الكرسي؟','كرسي')])
def test_distance_http_path_bypasses_busy_gemma_and_localizes(connected, lang, question, word):
    client, service = connected
    class BusyLock:
        def locked(self): return True
        async def __aenter__(self): pytest.fail('Distance entered Gemma queue')
        async def __aexit__(self, *a): pass
    service.ask_lock = BusyLock()
    result = client.post('/api/ask',json={'device':'phone','question':question,'lang':lang}).json()
    assert result['engine'].startswith('YOLO-World + Depth')
    assert word in result['text'] and '2.4' in result['spoken_text']
    assert result['speech_lang'] == lang


@pytest.mark.parametrize('change', ['stale','disconnected','generation','history','blur'])
def test_distance_rejects_invalid_live_evidence(connected, change):
    client, service = connected
    mode = 'live'
    if change == 'stale': service.devices['phone']['detector_snapshot']['ts'] -= 10
    if change == 'disconnected': service.devices['phone']['state'] = 'stopped'
    if change == 'generation': service.generation['phone'] = 1
    if change == 'blur': service.devices['phone']['quality'] = 'blur'
    if change == 'history': mode = 'recent'
    result = client.post('/api/ask',json={'device':'phone','question':'How far is the chair?','mode':mode}).json()
    assert result['engine'] == 'distance unavailable'
    assert '2.4' not in result['spoken_text']


def test_measurement_expires_or_disconnects_during_inference(connected, monkeypatch):
    client, service = connected
    def estimate(*a):
        service.devices['phone']['state'] = 'stopped'
        return {'objects':[dict(label='chair',distance_m=2.4,confidence=.9)]}
    monkeypatch.setattr(service.depth,'estimate',estimate)
    result = client.post('/api/ask',json={'device':'phone','question':'How far is the chair?'}).json()
    assert result['engine'] == 'distance unavailable'


def test_safety_http_request_responds_while_depth_is_busy(connected, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    client, service = connected
    started, release = threading.Event(), threading.Event()
    def estimate(*a):
        started.set()
        assert release.wait(3)
        return {'error':'test busy'}
    monkeypatch.setattr(service.depth,'estimate',estimate)
    with ThreadPoolExecutor() as pool:
        pending = pool.submit(client.post,'/api/ask',json={'device':'phone','question':'How far is the chair?'})
        try:
            assert started.wait(2)
            result = client.post('/api/ask',json={'device':'phone','question':'Can I walk forward?'}).json()
            assert result['engine'] == 'YOLO-World live detection'
            assert not pending.done()
        finally:
            release.set()
        assert pending.result().status_code == 200


def test_metric_context_requires_same_frame_session_and_fresh_time(tmp_path):
    estimator=DepthEstimator(Settings(depth_enabled=True, data_dir=tmp_path))
    now=time.time()
    estimator.cache[('phone',2,now)]={'objects':[dict(label='chair',distance_m=2.4,confidence=.9)]}
    assert estimator.context_for('phone',2,now)['objects'][0]['distance_m']==2.4
    assert estimator.context_for('phone',3,now) is None
    assert estimator.context_for('phone',2,now+.001) is None
    assert estimator.context_for('phone',2,now-10) is None


def test_unavailable_depth_returns_without_cold_loading_or_queuing(tmp_path, monkeypatch):
    estimator=DepthEstimator(Settings(depth_enabled=True, data_dir=tmp_path))
    monkeypatch.setattr(estimator,'_start',lambda:pytest.fail('Urgent request must not cold-load a model'))
    result=estimator.estimate('phone',0,Image.new('RGB',(80,80)),[dict(label='chair')],time.time())
    assert 'not ready' in result['error']

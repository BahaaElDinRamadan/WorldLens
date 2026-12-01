"""Live assistance: speech priorities on the server side, distance freshness, 'Can I walk?' and door state.

Neural inference is stubbed here; scripts/verify_live_distance.py runs the same questions through
the real YOLO-World and Depth Anything models.
"""
import runpy
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image
from fastapi.testclient import TestClient

from server import main as backend
from server.analysis import Analyzer
from server.config import Settings
from server.depth import (DepthEstimator, classify_door, door_metrics, door_reply, wants_door_state)
from server.obstacles import ObstacleTracker, spatialize

ROOT = Path(__file__).resolve().parents[1]


def obj(label='chair', x=40, w=20, h=70):
    return spatialize([dict(label=label, confidence=.9, box=[x, 20, x + w, 20 + h])], (100, 100))[0]


# ---- 1/2: what is announced, and how often --------------------------------------------------
def test_stationary_chair_and_door_are_announced_once_not_every_few_seconds():
    tracker = ObstacleTracker()
    spoken = []
    for second in range(120):
        for o in (obj('chair', 40, 30, 50), obj('door', 5, 12, 60), obj('dining table', 70, 25, 40)):
            tracker.update([dict(o)], second)
        # same objects again so every track reaches 2 hits within the second
        for o in (obj('chair', 40, 30, 50), obj('door', 5, 12, 60), obj('dining table', 70, 25, 40)):
            event = tracker.update([dict(o)], second + .5)
        if tracker.event and (not spoken or spoken[-1]['id'] != tracker.event['id']):
            spoken.append(dict(tracker.event))
    assert all(not e['urgent'] and e['kind'] == 'info' for e in spoken)
    by_label = {}
    for e in spoken:
        by_label.setdefault(e['text'], []).append(e['ts'])
    for text, times in by_label.items():
        gaps = [b - a for a, b in zip(times, times[1:])]
        assert all(g >= 29 for g in gaps), f'{text} repeated after {min(gaps)} s'
    assert len(spoken) <= 12, f'{len(spoken)} announcements in 2 minutes for three stationary objects'


def test_only_large_central_hazards_or_fast_approach_are_urgent():
    tracker = ObstacleTracker()
    tracker.update([obj('person', 30, 40, 70)], 0)
    event = tracker.update([obj('person', 30, 40, 70)], .5)
    assert event and event['urgent'] and event['kind'] == 'urgent'
    quiet = ObstacleTracker()
    quiet.update([obj('chair', 30, 40, 70)], 0)
    event = quiet.update([obj('chair', 30, 40, 70)], .5)
    assert event and not event['urgent'] and event['kind'] == 'info'


# ---- 3: distance freshness -----------------------------------------------------------------
class FakeConnection:
    def __init__(self, seconds, payload):
        self.seconds, self.payload = seconds, payload
    def send(self, message): self.mode = message[2] if len(message) > 2 else 'objects'
    def poll(self, timeout): return True
    def recv(self):
        time.sleep(self.seconds)
        return self.payload


def estimator(tmp_path, seconds, payload):
    estimator = DepthEstimator(Settings(depth_enabled=True, data_dir=tmp_path))
    estimator.process = SimpleNamespace(is_alive=lambda: True)
    estimator.connection = FakeConnection(seconds, payload)
    return estimator


def test_measurement_is_kept_when_inference_outlasts_the_frame_age_limit(tmp_path):
    """Frame was 2.6 s old when asked (limit 3 s); inference then took 0.6 s. Used to be rejected as expired."""
    estimator_ = estimator(tmp_path, .6, {'objects': [dict(label='chair', distance_m=2.1)], 'inference_ms': 600})
    result = estimator_.estimate('phone', 0, Image.new('RGB', (80, 80)), [dict(label='chair')], time.time() - 2.6)
    # distance_m is the raw 2.1 times the default correction for the (unreported, so Small) model
    assert 'error' not in result and result['objects'][0]['distance_m'] == round(2.1 * estimator_.scale(), 1)
    assert result['frame_age_at_answer_s'] > estimator_.settings.depth_max_age  # really older than the limit by then


def test_frame_already_too_old_when_asked_is_still_rejected(tmp_path):
    estimator_ = estimator(tmp_path, 0, {'objects': [dict(label='chair', distance_m=2.1)]})
    result = estimator_.estimate('phone', 0, Image.new('RGB', (80, 80)), [dict(label='chair')], time.time() - 10)
    assert result['error'] == 'stale frame'


# ---- HTTP fixtures --------------------------------------------------------------------------
@pytest.fixture
def live(tmp_path, monkeypatch):
    memory = runpy.run_path(str(ROOT / 'tests/test_live_webrtc.py'))['MemoryDatabase']
    monkeypatch.setattr(backend, 'Database', memory)
    monkeypatch.setattr(Analyzer, 'warmup', lambda self: self.status.update(objects='YOLO-World ready'))
    monkeypatch.setattr(DepthEstimator, 'warmup', lambda self: None)
    monkeypatch.setattr('server.assistant._request_vision', lambda *a, **k: pytest.fail('must not wait for Gemma'))
    app = backend.create_app(Settings(token='live-test', data_dir=tmp_path, vision=False, semantic=False,
                                      depth_enabled=True, vlm_base='http://127.0.0.1:11434/v1', vlm_model='gemma3:4b'))
    with TestClient(app) as client:
        client.post('/api/login', json={'code': 'live-test'}).raise_for_status()
        service = app.state.service
        service.depth.status = 'ready (CPU, on demand, indoor only)'
        now = time.time()
        chair = dict(label='chair', position='center', box=[10, 10, 70, 70], confidence=.9, area_ratio=.4)
        empty_newest = []
        frames = [dict(ts=now - 1.2, generation=0, image=Image.new('RGB', (80, 80)), objects=[chair]),
                  dict(ts=now - .2, generation=0, image=Image.new('RGB', (80, 80)), objects=empty_newest)]
        service.depth_history['phone'] = __import__('collections').deque(frames, maxlen=6)
        service.depth_frames['phone'] = frames[-1]
        service.status('phone').update(state='live', last_seen=now, quality='accepted',
                                       detector_snapshot=dict(ts=now - .2, objects=empty_newest, quality='accepted', generation=0))
        yield client, service, frames, chair


def test_distance_uses_the_freshest_frame_that_contains_the_chair(live, monkeypatch):
    client, service, frames, chair = live
    asked = {}

    def estimate(device, generation, image, objects, captured_at, mode='objects'):
        asked['ts'], asked['labels'] = captured_at, [o['label'] for o in objects]
        return dict(objects=[{**o, 'distance_m': 2.0} for o in objects], captured_at=captured_at)
    monkeypatch.setattr(service.depth, 'estimate', estimate)
    reply = client.post('/api/ask', json={'device': 'phone', 'question': 'How far away is the chair?', 'mode': 'live'}).json()
    assert reply['engine'].startswith('YOLO-World + Depth')
    assert 'approximately 2.0 meters' in reply['text']
    assert asked['ts'] == frames[0]['ts'] and asked['labels'] == ['chair']  # the older frame that had the chair


def test_distance_not_invented_when_no_fresh_frame_has_the_object(live, monkeypatch):
    client, service, frames, chair = live
    service.depth_history['phone'][0]['ts'] -= 10   # now too old for live use
    monkeypatch.setattr(service.depth, 'estimate', lambda *a, **k: pytest.fail('no measurement without evidence'))
    reply = client.post('/api/ask', json={'device': 'phone', 'question': 'How far away is the chair?', 'mode': 'live'}).json()
    assert reply['engine'] == 'distance unavailable' and 'meters' not in reply['text']


# ---- 4: can I walk? --------------------------------------------------------------------------
@pytest.mark.parametrize('lang,question,distance_word', [
    ('en', 'Can I walk?', 'approximately 2.0 meters'),
    ('fr', 'Puis-je avancer ?', '2.0'),
    ('ar', 'هل أستطيع المشي؟', '2.0'),
])
def test_can_i_walk_gives_a_complete_answer_and_never_promises_safety(live, monkeypatch, lang, question, distance_word):
    client, service, frames, chair = live
    snapshot = service.devices['phone']['detector_snapshot']
    snapshot['objects'] = [chair]
    snapshot['ts'] = frames[0]['ts'] = time.time() - .3
    service.depth_history['phone'][-1]['objects'] = [chair]
    service.depth_history['phone'][-1]['ts'] = snapshot['ts']
    monkeypatch.setattr(service.depth, 'estimate',
                        lambda d, g, i, objects, ts, mode='objects': dict(objects=[{**o, 'distance_m': 2.0} for o in objects], captured_at=ts))
    reply = client.post('/api/ask', json={'device': 'phone', 'question': question, 'lang': lang, 'mode': 'live'}).json()
    text = reply['spoken_text']
    assert reply['text'] == text and (distance_word in text or distance_word.replace('approximately', 'about') in text)
    forbidden = ['you can walk safely', 'it is safe', 'path is clear', "c'est sûr", 'le passage est sûr', 'الطريق آمن']
    assert not any(bad in text.lower() for bad in forbidden), text
    from server.assistant import SAFETY_REPLY
    assert SAFETY_REPLY[lang] in text, 'the "cannot judge safety / use your mobility aid" statement must be spoken too'


def test_can_i_walk_without_depth_still_answers_completely(live, monkeypatch):
    client, service, frames, chair = live
    snapshot = service.devices['phone']['detector_snapshot']
    snapshot['objects'] = [chair]
    monkeypatch.setattr(service.depth, 'estimate', lambda *a, **k: {'error': 'depth busy or loading'})
    reply = client.post('/api/ask', json={'device': 'phone', 'question': 'Can I walk?', 'mode': 'live'}).json()
    assert 'chair' in reply['text'].lower() and 'cannot judge' in reply['text'] and 'meters' not in reply['text']


# ---- 5: door state ---------------------------------------------------------------------------
def plane(value, shape=(100, 100)):
    return np.full(shape, value, dtype=np.float32)


def test_door_geometry_open_closed_uncertain():
    flat = plane(3.8)
    closed = door_metrics(flat, [[2, 2, 98, 98]])
    assert classify_door(closed)[0] == 'closed'
    opened = plane(3.8)
    opened[:, 25:75] = 12.0                      # a deep room visible through the middle of the door area
    assert classify_door(door_metrics(opened, [[2, 2, 98, 98]]))[0] == 'open'
    small = door_metrics(flat, [[40, 40, 52, 52]])  # 1% of the view
    assert classify_door(small)[0] == 'uncertain'
    partly = door_metrics(flat, [[2, 2, 40, 98]])   # a flat leaf with room beside it for an opening
    assert classify_door(partly)[0] == 'uncertain'
    assert classify_door(None)[0] == 'uncertain'


@pytest.mark.parametrize('question', ['Is the door open?', 'Is the door closed?', 'La porte est-elle ouverte ?', 'هل الباب مفتوح؟', 'Is that door shut'])
def test_door_state_questions_are_recognised(question):
    assert wants_door_state(question)


def test_other_door_questions_keep_their_own_routes():
    from server.assistant import wants_text
    from server.depth import wants_distance
    assert wants_text('What does the door say?')
    assert wants_distance('How far is the door?') and not wants_door_state('How far is the door?')
    assert not wants_door_state('What is in front of me?')


@pytest.mark.parametrize('lang', ['en', 'fr', 'ar'])
def test_door_reply_is_complete_hedged_and_never_says_safe(lang):
    for state_metrics in (dict(area_ratio=.8, near_m=3.7, median_m=3.8, spread_m=.2, deep_fraction=0, samples=500),
                          dict(area_ratio=.8, near_m=3.7, median_m=4.0, spread_m=10, deep_fraction=.4, samples=500),
                          dict(area_ratio=.3, near_m=1.9, median_m=2.0, spread_m=.2, deep_fraction=0, samples=500)):
        reply = door_reply('Is the door open?', {'door': state_metrics}, lang)
        assert reply['spoken_text'] == reply['text'] and reply['speech_lang'] == lang and reply['uncertain']
        assert len(reply['text']) < 140, 'door answers must be short enough to speak at once'
    assert door_reply('q', None, lang, found=False)['door_state'] == 'unknown'
    none = door_reply('q', {'error': 'x'}, lang)
    assert none['door_state'] == 'unknown'


def test_door_question_uses_depth_geometry_and_never_waits_for_gemma(live, monkeypatch):
    client, service, frames, chair = live
    door = dict(label='door', position='center', box=[2, 2, 78, 78], confidence=.2, area_ratio=.9)
    frames[-1]['objects'] = [door]
    frames[-1]['ts'] = service.devices['phone']['detector_snapshot']['ts']
    service.devices['phone']['detector_snapshot']['objects'] = [door]
    seen = {}

    def estimate(device, generation, image, objects, ts, mode='objects'):
        seen['mode'] = mode
        return dict(objects=[], door=dict(area_ratio=.9, near_m=3.7, median_m=4.0, spread_m=10.0, deep_fraction=.4, samples=900), captured_at=ts)
    monkeypatch.setattr(service.depth, 'estimate', estimate)
    # A slow Gemma request would hold ask_lock; the door question must not touch it.
    service.ask_lock = SimpleNamespace(locked=lambda: True)
    started = time.perf_counter()
    reply = client.post('/api/ask', json={'device': 'phone', 'question': 'Is the door open?', 'mode': 'live'}).json()
    assert time.perf_counter() - started < 3
    assert seen['mode'] == 'door' and reply['door_state'] == 'open'
    assert reply['text'] == 'The door appears open, but I cannot confirm the passage is unobstructed.'


def test_detected_door_label_alone_is_not_evidence_of_open_or_closed(live, monkeypatch):
    client, service, frames, chair = live
    door = dict(label='door', position='center', box=[2, 2, 78, 78], confidence=.9, area_ratio=.9)
    frames[-1]['objects'] = [door]
    frames[-1]['ts'] = service.devices['phone']['detector_snapshot']['ts']
    service.devices['phone']['detector_snapshot']['objects'] = [door]
    monkeypatch.setattr(service.depth, 'estimate', lambda *a, **k: {'error': 'depth busy or loading'})
    # The image check is consulted when depth is not decisive; here it cannot tell either.
    asked = []
    monkeypatch.setattr(backend, 'request_vision', lambda settings, q, frames, system, tokens: asked.append(frames) or {'door_state': 'unknown'})
    reply = client.post('/api/ask', json={'device': 'phone', 'question': 'Is the door open?', 'mode': 'live'}).json()
    assert asked and asked[0][0]['_image_bytes'][:2] == bytes([0xFF, 0xD8])  # a real JPEG of the frame was sent
    assert reply['door_state'] == 'unknown'
    assert 'cannot' in reply['text'].lower()


def test_depth_probe_returns_every_number_needed_for_calibration(live, monkeypatch):
    client, service, frames, chair = live
    monkeypatch.setattr(service.depth, 'estimate', lambda d, g, i, objects, ts, mode='objects': dict(
        objects=[{**o, 'distance_m': 2.0, 'p10_m': 1.8, 'p25_m': 1.9, 'median_all_m': 2.1, 'depth_spread_m': .2, 'depth_samples': 900, 'image_size': [80, 80]} for o in objects]))
    reply = client.get('/api/devices/phone/depth-probe', params={'label': 'chair'}).json()
    assert reply['ok'] and reply['build'] and reply['frame_age_at_question_s'] >= 0
    assert {'distance_m', 'p10_m', 'p25_m', 'box', 'image_size'} <= set(reply['objects'][0])
    missing = client.get('/api/devices/phone/depth-probe', params={'label': 'wardrobe'}).json()
    assert missing['ok'] is False and 'wardrobe' in missing['reason']


def test_every_answer_names_its_route_and_build(live, monkeypatch):
    client, service, frames, chair = live
    monkeypatch.setattr(service.depth, 'estimate', lambda *a, **k: {'error': 'x'})
    reply = client.post('/api/ask', json={'device': 'phone', 'question': 'How far away is the chair?', 'mode': 'live'}).json()
    assert reply['route'] == 'distance' and reply['server_build']


def test_distance_answer_uses_the_confident_detection_not_the_nearest_weak_one():
    from server.depth import distance_reply
    objects = [dict(label='chair', confidence=.68, distance_m=12.1), dict(label='chair', confidence=.34, distance_m=8.7),
               dict(label='chair', confidence=.25, distance_m=13.6)]
    assert '12.1' in distance_reply('How far is the chair?', {'objects': objects}, 'en')['text']
    both = [dict(label='chair', confidence=.68, distance_m=3.0, position='left'),
            dict(label='chair', confidence=.55, distance_m=2.0, position='right')]
    assert 'Which object' in distance_reply('How far is the chair?', {'objects': both}, 'en')['text']
    assert '2.0' in distance_reply('How far is the closest chair?', {'objects': both}, 'en')['text']


def test_one_object_split_into_several_boxes_answers_the_nearest_part_briefly():
    """Live: "How far is the wall?" got "Which object do you mean?" because the wall was two boxes."""
    from server.depth import distance_reply, needs_clarification
    wall = [dict(label='wall', confidence=.6, distance_m=3.4, position='center'),
            dict(label='wall', confidence=.5, distance_m=3.0, position='center')]
    reply = distance_reply('How far is the wall?', {'objects': wall, 'model': 'Large'}, 'en')
    assert '3.0' in reply['text'] and 'Which object' not in reply['text']
    # The screen keeps the caveat; the voice says only the number (it took ~4 s to speak every time).
    assert 'safe path' in reply['text'] and reply['spoken_text'] == 'Wall, about 3.0 meters.'
    assert distance_reply('A quelle distance est le mur ?', {'objects': wall}, 'fr')['spoken_text'].endswith('environ 3.0 mètres.')
    assert not needs_clarification('How far is the wall?', wall)
    assert needs_clarification('How far is the chair?', [dict(label='chair', position='left'), dict(label='chair', position='right')])


def test_slow_image_model_still_answers_overview_questions_with_gemma(tmp_path, monkeypatch):
    from server.assistant import Assistant, VisionRequestError
    assistant = Assistant(Settings(data_dir=tmp_path, vlm_base='http://127.0.0.1:11434/v1', vlm_model='gemma3:4b'))

    def too_slow(*args, **kwargs):
        raise VisionRequestError('Vision request timed out after 60 seconds.')
    monkeypatch.setattr('server.assistant._request_vision', too_slow)
    assert assistant.probe_vision() is None and assistant._vision_slow()
    calls = []
    def gemma(*a, **k):
        calls.append(1)
        return {'answer': 'A chair.', 'uncertain': False}
    monkeypatch.setattr('server.assistant._request_vision', gemma)
    frames = [dict(objects=[obj('chair', 40, 30, 50)], ocr='', ts=time.time())]
    for lang, question in (('en', 'What is in front of me?'), ('fr', "Qu'est-ce qu'il y a devant moi ?"), ('ar', 'ما الذي أمامي؟')):
        reply = assistant.answer(question, frames, lang)
        assert reply['engine'] == 'vision model' and reply['speech_lang'] == lang
    assert len(calls) == 3
    # The detector answer is still available when the user explicitly picks fast analysis.
    assert assistant.answer('What is in front of me?', frames, 'en', 'fast')['engine'] == 'object detector'


def test_transient_gemma_error_is_retried_once(tmp_path, monkeypatch):
    from server.assistant import Assistant, VisionRequestError
    assistant = Assistant(Settings(data_dir=tmp_path, vlm_base='http://127.0.0.1:11434/v1', vlm_model='gemma3:4b'))
    calls = []
    def flaky(*a, **k):
        calls.append(1)
        if len(calls) == 1:
            raise VisionRequestError('Vision endpoint returned HTTP 500.', None)
        return {'answer': 'A chair on the left.', 'uncertain': False}
    monkeypatch.setattr('server.assistant._request_vision', flaky)
    frames = [dict(objects=[obj('chair', 20, 30, 50)], ocr='', ts=time.time())]
    reply = assistant.answer('What is on the table?', frames, 'en')
    assert reply['engine'] == 'vision model' and len(calls) == 2

    calls.clear()
    def slow(*a, **k):
        calls.append(1)
        raise VisionRequestError('Vision request timed out after 60 seconds.', None)
    monkeypatch.setattr('server.assistant._request_vision', slow)
    assert assistant.answer('What is on the table?', frames, 'en')['engine'] == 'local evidence' and len(calls) == 1


@pytest.mark.skipif(not (ROOT / 'models/depth-anything-v2-metric-indoor-small/model.safetensors').is_file(),
                    reason='run scripts/setup_depth.py first')
def test_depth_worker_stops_quietly_on_console_interrupt(tmp_path):
    """Ctrl+C reaches the worker's blocking recv(); it must exit without a traceback (Windows console)."""
    import subprocess, sys
    code = ("import sys; sys.path.insert(0, '.')\nfrom server import depth\n"
            "class C:\n  def send(self, m): pass\n  def recv(self): raise KeyboardInterrupt\n  def close(self): print('closed')\n"
            "depth._serve(C(), 'models/depth-anything-v2-metric-indoor-small', 1)\n")
    done = subprocess.run([sys.executable, '-I', '-c', code], cwd=ROOT, capture_output=True, text=True, timeout=120,
                          env={**__import__('os').environ, 'HF_HUB_OFFLINE': '1'})
    assert done.returncode == 0 and 'Traceback' not in done.stderr and 'closed' in done.stdout


def test_only_the_windows_client_reset_error_is_hidden():
    import logging, run
    flt = run.QuietClientReset()
    def record(error):
        return logging.LogRecord('asyncio', logging.ERROR, __file__, 1, 'x', (), (type(error), error, None))
    reset = ConnectionResetError(10054, 'reset'); reset.winerror = 10054
    other = ConnectionResetError(10053, 'aborted'); other.winerror = 10053
    assert flt.filter(record(reset)) is False
    assert flt.filter(record(other)) is True and flt.filter(record(RuntimeError('real failure'))) is True


def test_door_state_combines_depth_and_image_observations():
    from server.depth import combine_door, door_state_reply
    assert combine_door('open', {'door_state': 'closed'})[0] == 'open'            # real opening wins
    assert combine_door('partially open', None)[0] == 'partially open'
    # Gemma often reports "inside visible" but still says closed: the observation decides.
    assert combine_door('uncertain', {'inside_visible': True, 'door_state': 'closed'})[0] == 'partially open'
    assert combine_door('uncertain', {'leaf_at_angle': False, 'gap_visible': False, 'inside_visible': False,
                                      'door_state': 'closed'})[0] == 'closed'
    assert combine_door('uncertain', None)[0] == 'uncertain'
    for lang in ('en', 'fr', 'ar'):
        for state in ('open', 'partially open', 'closed', 'uncertain'):
            reply = door_state_reply(state, 'why', None, lang, 'engine', 'notice')
            assert reply['text'] and 'safe' not in reply['text'].lower() and reply['uncertain'] is True

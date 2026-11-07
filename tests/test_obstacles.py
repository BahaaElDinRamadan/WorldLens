from test_project import app, client
import time
from server.obstacles import spatialize, describe, ObstacleTracker
from server.assistant import Assistant
from server.config import Settings


def obj(x=40, label='chair'):
    return spatialize([dict(label=label, confidence=.9, box=[x,20,x+20,90])], (100,100))[0]


def test_positions_and_no_distance_claim():
    assert [obj(x)['position'] for x in (0,40,80)] == ['left','center','right']
    assert 'meters' not in describe([obj()])
    assert describe([]) == 'No obstacle detected in the camera view; path safety is unconfirmed.'


def test_confirmation_cooldown_priority_and_expiry():
    t=ObstacleTracker()
    assert t.update([obj(0),obj(40)],100) is None
    event=t.update([obj(0),obj(40)],101)
    assert event['text']=='Chair ahead.' and event['id']==1
    assert t.update([obj(0),obj(40)],102)['id']==1
    assert t.update([obj(0),obj(40)],105)['id']==1
    assert t.update([obj(0),obj(40)],106)['id']==1
    t.update([],111)
    assert not t.tracks
    assert t.update([obj()],112)['id']==1


def test_grounded_safety_observation(tmp_path):
    a=Assistant(Settings(data_dir=tmp_path,vlm_base='',vlm_model=''))
    frames=[dict(objects=[obj()],ocr='')]
    for q in ('What is in front of me?', 'Is it safe to walk?'):
        text=a.answer(q,frames,'en')['text']
        assert 'chair' in text and 'center' in text
        if q.startswith('Is it safe'):
            assert 'unconfirmed' in text
        assert 'cannot fully answer' not in text


def test_assistance_auth_and_staleness(client,app):
    service=app.state.service
    assert client.get('/api/devices/test/assistance').json()['state']=='disconnected'
    service.status('test').update(state='live',last_seen=time.time(),quality='blur')
    assert client.get('/api/devices/test/assistance').json()['state']=='unusable'
    service.status('test').update(quality='accepted',analyzed_at=0)
    assert client.get('/api/devices/test/assistance').json()['state']=='waiting'
    service.status('test')['analyzed_at']=time.time()
    assert client.get('/api/devices/test/assistance').json()['state']=='active'


def test_detector_failure_is_not_empty_safe_view(client,app):
    service=app.state.service
    service.status('test').update(state='live', last_seen=time.time(), analyzed_at=time.time(),quality='accepted')
    service.analyzer.status['objects']='detection error: RuntimeError'
    assert client.get('/api/devices/test/assistance').json()['state']=='unavailable'


def test_identity_and_safety_combination_keeps_identity_boundary(tmp_path):
    a=Assistant(Settings(data_dir=tmp_path,vlm_base='',vlm_model=''))
    result=a.answer('Who is this person and is it safe to walk?', [dict(objects=[obj()],ocr='')], 'en')
    assert 'cannot identify' in result['text']


def test_assistance_authentication(app):
    from fastapi.testclient import TestClient
    with TestClient(app) as client:
        assert client.get('/api/devices/test/assistance').status_code==401

def test_side_chair_is_quiet_until_requested_and_stationary_cue_does_not_repeat():
    t = ObstacleTracker()
    assert t.update([obj(0)],100) is None
    assert t.update([obj(0)],101) is None
    t.find_chair_until=180
    assert t.update([obj(0)],102)['text']=='Chair left.'
    for now in range(103,140):
        assert t.update([obj(0)],now)['id']==1

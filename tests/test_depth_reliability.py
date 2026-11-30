"""Software-only depth tests; no neural weights, production database or model downloads."""
import copy
import time
from types import SimpleNamespace
import numpy as np
import pytest
from PIL import Image
from server.config import Settings
from server.depth import (DepthEstimator, sample_object, select_objects, reliable_objects,
                          distance_reply, wants_distance)
from test_depth import connected


def obj(label='chair',position='center',distance_m=2.,confidence=.9,box=None):
    return dict(label=label,position=position,distance_m=distance_m,confidence=confidence,box=box or [10,10,70,70])


@pytest.mark.parametrize('q',[
    'How many meters away is the chair?', 'How many feet away is the door?',
    'How distant is the person?', 'What is the nearest object?', 'How close is the clock?'])
def test_expanded_intents(q):
    assert wants_distance(q)


@pytest.mark.parametrize('side', ['left','right','center'])
def test_named_object_respects_position(side):
    objects=[obj('person',p) for p in ('left','right','center')]
    question='How far is the person '+('in front of me' if side=='center' else 'on the '+side)+'?'
    assert [o['position'] for o in select_objects(question,objects)]==[side]


def test_closest_object_differs_from_obstacle():
    objects=[obj('bottle',distance_m=.3),obj('chair',distance_m=2)]
    assert '0.3' in distance_reply('What is the closest object?',{'objects':objects},'en')['text']
    assert '2.0' in distance_reply('What is the closest obstacle?',{'objects':objects},'en')['text']


def test_multiple_objects_require_clarification_and_confidence_never_restored():
    assert reliable_objects([obj(confidence=.12)])==[]
    result=distance_reply('How far is the chair?',{'objects':[obj(),obj(position='left')]},'en')
    assert 'Which object' in result['text'] and result['uncertain']
    assert select_objects('How far is it?',[obj()])==[]


def test_background_dominated_depth_is_rejected():
    depth=np.full((100,100),6.,dtype=np.float32)
    depth[45:55,20:80]=2.
    assert sample_object(depth,[0,0,100,100]) is None


def test_supported_foreground_and_bad_depth():
    depth=np.full((100,100),2.4,dtype=np.float32)
    assert sample_object(depth,[0,0,100,100])['distance_m_raw']==pytest.approx(2.4)
    depth[:,50:]=10
    assert sample_object(depth,[0,0,100,100]) is None
    depth[:]=np.nan
    assert sample_object(depth,[0,0,100,100]) is None


class Pipe:
    def __init__(self):self.sent=None;self.calls=0
    def send(self,message):self.sent=message;self.calls+=1
    def poll(self,*args):return True
    def recv(self):return {'objects':[{**o,'distance_m':2.4,'distance_m_raw':2.44,'p10_m':2.3} for o in self.sent[1]]}


def fake_estimator(**kwargs):
    value=DepthEstimator(Settings(depth_enabled=True,depth_min_interval=0,**kwargs))
    value.process=SimpleNamespace(is_alive=lambda:True)
    value.connection=Pipe()
    return value


def test_cache_covers_object_set_and_is_immutable(monkeypatch):
    value=fake_estimator(depth_scale=1.0)  # unscaled, so the cached value is the worker's value
    image=Image.new('RGB',(80,80));now=time.time()
    a=value.estimate('phone',1,image,[obj('chair')],now)
    b=value.estimate('phone',1,image,[obj('door')],now)
    assert b['objects'][0]['label']=='door' and value.connection.calls==2
    a['objects'][0]['distance_m']=99
    cached=value.estimate('phone',1,image,[obj('chair')],now)
    assert cached['cached'] and cached['objects'][0]['distance_m']==2.4
    with monkeypatch.context() as m:
        m.setattr('server.depth.time.time',lambda:now+2)
        cached=value.estimate('phone',1,image,[obj('chair')],now)
    assert cached['frame_age_at_answer_s']==2
    assert value.context_for('phone',2,now) is None


def test_calibration_uses_unrounded_raw_and_scales_diagnostics():
    value=fake_estimator(depth_scale=1.5)
    result=value.estimate('phone',0,Image.new('RGB',(80,80)),[obj()],time.time())
    assert result['objects'][0]['distance_m']==3.7
    assert result['objects'][0]['distance_m_raw']==2.44
    assert result['objects'][0]['p10_m']==3.45


def test_recovery_is_demand_driven_bounded_and_cooled_down(monkeypatch):
    value=DepthEstimator(Settings(depth_enabled=True,depth_init_max_attempts=2))
    def fail():
        value.diagnostics['stage']='loading weights'
        raise TimeoutError('test initialization timeout')
    monkeypatch.setattr(value,'_start',fail)
    value.warmup()
    assert 'loading weights'==value.diagnostics['stage'] and 'TimeoutError' in value.status
    assert not value.request_recovery()
    value.diagnostics['retry_after_monotonic']=0
    assert value.request_recovery()
    value.recovery_thread.join(2)
    assert value.diagnostics['attempts']==2 and not value.request_recovery()


def test_session_and_heartbeat_rechecked_after_measurement(connected,monkeypatch):
    client,service=connected
    def measure(*args):
        service.devices['phone']['last_seen']=time.time()-8
        return {'objects':[obj()]}
    monkeypatch.setattr(service.depth,'estimate',measure)
    answer=client.post('/api/ask',json={'device':'phone','question':'How far is the chair?'}).json()
    assert answer['engine']=='distance unavailable'


def test_probe_rejects_reconnection_during_inference(connected,monkeypatch):
    client,service=connected
    def measure(*args):
        service.generation['phone']=1
        return {'objects':[obj()]}
    monkeypatch.setattr(service.depth,'estimate',measure)
    result=client.get('/api/devices/phone/depth-probe',params={'label':'chair'}).json()
    assert result['ok'] is False


def test_probe_rejects_ambiguous_or_offcenter_object(connected):
    client,service=connected
    service.depth_frames['phone']['objects']=[obj(position='left')]
    result=client.get('/api/devices/phone/depth-probe',params={'label':'chair'}).json()
    assert result['ok'] is False


def test_gemma_confirmation_cannot_change_distance(connected,monkeypatch):
    client,service=connected
    monkeypatch.setattr(service.assistant,'confirm_distance',lambda *args:True)
    result=client.post('/api/ask',json={'device':'phone','question':'How far is the chair?','understanding':'detailed'}).json()
    assert '2.4' in result['spoken_text'] and result['distance_measurement']['gemma_confirmed'] is True


def test_slow_persistence_cannot_send_expired_distance(connected,monkeypatch):
    client,service=connected
    def log(*args):
        service.devices['phone']['last_seen']=time.time()-8
    monkeypatch.setattr(service.db,'log_question',log)
    response=client.post('/api/ask',json={'device':'phone','question':'How far is the chair?'})
    assert response.status_code==409


def test_gemma_receives_measured_values_but_its_numbers_are_ignored(connected,monkeypatch):
    client,service=connected
    observed=[]
    def vision(settings,question,frames,prompt,*args):
        observed.append(frames[0]['_metric_depth'])
        return {'matches_requested_object':True,'uncertain':False,'distance_m':99,'answer':'99 meters'}
    monkeypatch.setattr('server.assistant._request_vision',vision)
    service.assistant.settings.vlm_base='http://127.0.0.1:11434/v1'
    service.assistant.settings.vlm_model='gemma3:4b'
    response=client.post('/api/ask',json={'device':'phone','question':'How far is the chair?','understanding':'detailed'})
    result=response.json()
    assert observed[0]['objects'][0]['distance_m']==2.4
    assert '2.4' in result['spoken_text'] and '99' not in result['spoken_text']


def test_isolated_depth_pixel_outlier_does_not_discard_good_foreground():
    depth=np.full((100,100),2.4,dtype=np.float32)
    depth[40,40]=.2
    assert sample_object(depth,[0,0,100,100])['distance_m']==2.4


def test_unspecified_distance_reference_requests_clarification():
    assert 'Which object' in distance_reply('How far is it?',{'objects':[]},'en')['text']


@pytest.mark.parametrize('succeeds',[True,False])
def test_initialization_timeout_and_progress_are_reported_without_loading(monkeypatch,succeeds):
    value=DepthEstimator(Settings(depth_enabled=True,depth_init_timeout=75))
    messages=[{'stage':'loading weights'},{'ready':True,'device':'cuda','stage':'ready'}]
    polls=[]
    class Connection:
        def poll(self,timeout):
            polls.append(timeout)
            return succeeds or len(messages)==2
        def recv(self):return messages.pop(0)
        def close(self):pass
    class Process:
        alive=False
        def start(self):self.alive=True
        def is_alive(self):return self.alive
        def terminate(self):self.alive=False
        def join(self,**kwargs):pass
    connection=Connection();process=Process()
    context=SimpleNamespace(Pipe=lambda:(connection,SimpleNamespace(close=lambda:None)),
                            Process=lambda **kwargs:process)
    monkeypatch.setattr('server.depth.mp.get_context',lambda kind:context)
    value.warmup()
    assert polls and all(0<p<=75 for p in polls)
    assert value.diagnostics['initialization_timeout_s']==75
    if succeeds:
        assert value.status.startswith('ready (CUDA') and value.diagnostics['stage']=='ready'
    else:
        assert '75s at loading weights' in value.diagnostics['last_error']
        assert value.diagnostics['stage']=='loading weights'
    value.close()

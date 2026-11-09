from test_project import app, client
import time
from server.obstacles import spatialize, describe, ObstacleTracker
from server.assistant import Assistant
from server.config import Settings
from server.guidance import assistance_text
from server.guidance import locate
from server.scene import SceneUnderstanding
from server.analysis import Analyzer, WORLD_CLASSES
from server.main import MAX_ACTIVE_DEVICES, Service
from PIL import Image
import io
from types import SimpleNamespace


def obj(x=40, label='chair'):
    return spatialize([dict(label=label, confidence=.9, box=[x,20,x+20,90])], (100,100))[0]


def test_positions_and_no_distance_claim():
    assert [obj(x)['position'] for x in (0,40,80)] == ['left','center','right']
    assert 'meters' not in describe([obj()])
    assert describe([]) == 'No obstacle is currently detected in the camera view; the view may still be incomplete and path safety is unconfirmed.'


def test_world_model_includes_non_coco_navigation_objects():
    assert {'door', 'wall', 'stairs', 'steps', 'curb', 'railing'} <= set(WORLD_CLASSES)
    assert {
        'hinged door', 'partially open door', 'door panel', 'door frame',
        'door handle', 'window', 'mirror', 'cabinet',
    } <= set(WORLD_CLASSES)


def test_door_prompt_aliases_survive_low_threshold_without_lowering_other_classes(tmp_path):
    import numpy as np

    class Detector:
        names = {0:'hinged door',1:'closed door',2:'plain wall',3:'chair'}

        def __call__(self, *args, **kwargs):
            assert kwargs['conf'] == .10

            def box(cls, confidence, coords):
                return SimpleNamespace(
                    cls=np.array(cls),
                    conf=np.array(confidence),
                    xyxy=np.array([coords]),
                )

            return [SimpleNamespace(boxes=[
                box(0,.12,[10,0,35,40]),
                box(1,.38,[10,0,35,40]),
                box(2,.70,[0,0,40,40]),
                box(3,.20,[50,0,70,30]),
            ])]

    analyzer=Analyzer(Settings(data_dir=tmp_path))
    analyzer.model=Detector()
    _,objects,_,_=analyzer.analyze(Image.new('RGB',(80,80)),fast=True)
    assert [(item['label'],item['confidence']) for item in objects] == [('wall',.7),('door',.38)]
    assert objects[1]['box']==[10,0,35,40]


def test_live_sample_queue_coalesces_to_freshest_frame_per_device():
    import asyncio

    service=object.__new__(Service)
    service.ready=True
    service.queue=asyncio.Queue(maxsize=MAX_ACTIVE_DEVICES)
    service.pending=set()
    service.queued=set()
    service.pending_samples={}
    service.devices={}
    service.generation={}
    first=Image.new('RGB',(16,16),'white')
    newest=Image.new('RGB',(16,16),'black')
    service.sample('phone-a',first,1)
    service.sample('phone-a',newest,2)
    assert service.queue.qsize()==1
    assert service.pending_samples['phone-a'][0] is newest
    assert service.pending_samples['phone-a'][1]==2
    assert service.status('phone-a')['coalesced_frames']==1
    assert service.status('phone-a')['dropped']==1
    assert service.queue.maxsize==MAX_ACTIVE_DEVICES==6


def test_two_device_samples_keep_their_own_frames():
    import asyncio

    service=object.__new__(Service)
    service.ready=True
    service.queue=asyncio.Queue(maxsize=MAX_ACTIVE_DEVICES)
    service.pending=set()
    service.queued=set()
    service.pending_samples={}
    service.devices={}
    service.generation={}
    images={
        'phone-a':Image.new('RGB',(16,16),'red'),
        'phone-b':Image.new('RGB',(16,16),'blue'),
    }
    service.sample('phone-a',images['phone-a'],1)
    service.sample('phone-b',images['phone-b'],2)
    service.sample('phone-a',Image.new('RGB',(16,16),'green'),3)
    assert service.queue.qsize()==2
    assert service.pending_samples['phone-a'][0].getpixel((0,0))==(0,128,0)
    assert service.pending_samples['phone-b'][0] is images['phone-b']


def test_slow_vision_call_does_not_block_live_frame_analysis():
    import asyncio
    import threading
    from types import SimpleNamespace

    async def exercise():
        service=object.__new__(Service)
        service.settings=SimpleNamespace()
        service.analyzer=SimpleNamespace(
            warmup=lambda:None,
            languages='',
            encoder=None,
            status={},
        )
        service.queue=asyncio.Queue(maxsize=MAX_ACTIVE_DEVICES)
        service.pending=set()
        service.queued=set()
        service.pending_samples={}
        service.memory_queue=asyncio.Queue(maxsize=2)
        service.ocr_sampled={}
        service.devices={}
        service.generation={}
        service.work_lock=asyncio.Lock()
        service.ready=False
        analyzed=threading.Event()
        model_waiting=threading.Event()
        service.process=lambda *args: analyzed.set()
        worker=asyncio.create_task(service.worker())
        try:
            while not service.ready:
                await asyncio.sleep(.005)
            slow_question=asyncio.create_task(asyncio.to_thread(model_waiting.wait,1))
            service.sample('phone-a',Image.new('RGB',(16,16)),time.time())
            await asyncio.wait_for(asyncio.to_thread(analyzed.wait,1),timeout=1)
            assert not slow_question.done()
            model_waiting.set()
            await slow_question
        finally:
            model_waiting.set()
            worker.cancel()
            try:
                await worker
            except asyncio.CancelledError:
                pass

    asyncio.run(exercise())


def test_confirmation_cooldown_priority_and_expiry():
    t=ObstacleTracker()
    assert t.update([obj(0),obj(40)],100) is None
    event=t.update([obj(0),obj(40)],101)
    assert event['text']=='Chair ahead.' and event['id']==1
    assert t.update([obj(0),obj(40)],102)['id']==1
    assert t.update([obj(0),obj(40)],105)['id']==2
    assert t.event['text']=='Chair left.'
    assert t.update([obj(0),obj(40)],106)['id']==2
    t.update([],111)
    assert not t.tracks
    assert t.update([obj()],112)['id']==2


def test_grounded_safety_observation(tmp_path):
    a=Assistant(Settings(data_dir=tmp_path,vlm_base='',vlm_model=''))
    frames=[dict(objects=[obj()],ocr='')]
    for q in ('What is in front of me?', 'Is it safe to walk?'):
        text=a.answer(q,frames,'en')['text']
        assert 'chair' in text and 'center' in text
        if q.startswith('Is it safe'):
            assert 'unconfirmed' in text
        assert 'cannot fully answer' not in text


def test_safety_question_uses_image_for_visible_obstruction(tmp_path,monkeypatch):
    import json
    import io
    from PIL import Image

    image=io.BytesIO()
    Image.new('RGB',(20,20),'white').save(image,format='JPEG')
    captured={}
    class Response:
        def raise_for_status(self): pass
        def json(self):
            return {
                'message': {'content': json.dumps({
                    'answer':'A wall fills much of the center of the camera view.',
                    'uncertain':True,
                })},
                'load_duration': 1_000_000,
                'prompt_eval_duration': 2_000_000,
                'eval_duration': 3_000_000,
                'total_duration': 7_000_000,
                'prompt_eval_count': 42,
                'eval_count': 18,
                'done_reason': 'stop',
            }
    class Client:
        def __init__(self,timeout): pass
        def __enter__(self): return self
        def __exit__(self,*args): pass
        def post(self,url,headers,json):
            captured.update(url=url,payload=json)
            return Response()
    monkeypatch.setattr('server.assistant.httpx.Client',Client)
    assistant=Assistant(Settings(
        data_dir=tmp_path,
        vlm_base='http://127.0.0.1:11434/v1',
        vlm_model='qwen3-vl',
    ))
    result=assistant.answer('Can I walk forward?',[
        dict(
            _image_bytes=image.getvalue(),
            ts=123,
            ocr='',
            objects=[dict(label='wall',confidence=.7,box=[0,0,20,20],position='center')],
        ),
    ],'en')
    assert captured['url']=='http://127.0.0.1:11434/api/chat'
    assert captured['payload']['think'] is False
    assert captured['payload']['keep_alive']=='10m'
    assert len(captured['payload']['messages'][1]['images'])==1
    assert 'A wall fills much of the center' in result['text']
    assert 'cannot judge whether a route is safe' in result['text']
    assert result['uncertain'] and result['engine']=='vision model + local safety policy'
    assert result['model_timing']['model_load_ms']==1
    assert result['model_timing']['prompt_eval_ms']==2
    assert result['model_timing']['inference_ms']==3
    assert result['model_timing']['app_queue_wait_ms']==0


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


def test_location_answers_filter_to_requested_camera_side(tmp_path):
    a=Assistant(Settings(data_dir=tmp_path,vlm_base='',vlm_model=''))
    frames=[dict(objects=[obj(0,'door'),obj(40,'chair')],ocr='')]
    assert a.fallback('What is on my left?',frames,'en')=='Detected in the camera view: door left. Distances and path safety are unconfirmed.'
    assert a.fallback('Qu’est-ce qu’il y a à gauche ?',frames,'fr')=='porte à gauche'
    navigation=a.answer('Should I move left or right?',frames,'en')['text']
    assert 'door left' in navigation and 'chair center' in navigation
    assert 'cannot judge whether a route is safe' in navigation


def test_door_state_is_cautious_and_localized(tmp_path,monkeypatch):
    from server import scene
    image=io.BytesIO()
    Image.new('RGB',(16,16),'white').save(image,format='JPEG')
    monkeypatch.setattr(scene,'read_label',lambda _: {'text':'','status':'test OCR'})
    monkeypatch.setattr(scene,'local_model',lambda *args,**kwargs: {
        'text':'partially open. A narrow gap is visible.',
        'total_ms':5,
    })
    settings=Settings(data_dir=tmp_path,detail_model='local-model')
    answer=SceneUnderstanding(settings).answer(
        'La porte est-elle ouverte ou fermée ?',
        [dict(_image_bytes=image.getvalue(),objects=[],ts=time.time())],
        'fr',
    )
    assert answer['door_state']=='partially open'
    assert answer['speech_lang']=='fr'
    assert answer['spoken_text']=='La porte semble partiellement ouverte.'
    assert 'ne prouve pas que le passage est sûr' in answer['text']


def test_assistance_statuses_are_localized():
    assert 'Caméra déconnectée' in assistance_text('disconnected','fr')
    assert 'غير متاحة' in assistance_text('unavailable','ar')


def test_missing_detection_does_not_claim_object_absent(tmp_path):
    class EmptyDB:
        def last_detection(self, *args):
            return None

    service=SimpleNamespace(
        settings=Settings(data_dir=tmp_path),
        db=EmptyDB(),
        devices={},
        analyzer=SimpleNamespace(status={'objects':'YOLO-World ready'}),
    )
    data=SimpleNamespace(device='test',since=None,until=None,mode='live',lang='en')
    result,_=locate(service,data,'chair')
    assert 'cannot confirm' in result['text']
    service.analyzer.status['objects']='detection error: RuntimeError'
    result,_=locate(service,data,'chair')
    assert 'detector is unavailable' in result['text']


def test_assistance_authentication(app):
    from fastapi.testclient import TestClient
    with TestClient(app) as client:
        assert client.get('/api/devices/test/assistance').status_code==401

def test_side_chair_alerts_continuously_without_repeating():
    t = ObstacleTracker()
    assert t.update([obj(0)],100) is None
    assert t.update([obj(0)],101)['text']=='Chair left.'
    for now in range(102,140):
        assert t.update([obj(0)],now)['id']==1


def test_higher_risk_side_obstacle_takes_alert_priority():
    t=ObstacleTracker()
    assert t.update([obj(40,'chair'),obj(0,'stairs')],100) is None
    event=t.update([obj(40,'chair'),obj(0,'stairs')],101)
    assert event['text']=='Stairs left.'

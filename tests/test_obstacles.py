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
import pytest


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
        assert 'chair' in text and ('center' in text or 'Ahead of you' in text)
        if q.startswith('Is it safe'):
            assert 'cannot judge whether a route is safe' in text
        assert 'cannot fully answer' not in text


def test_safety_question_uses_image_for_visible_obstruction(tmp_path,monkeypatch,caplog):
    caplog.set_level('INFO')
    monkeypatch.setattr(
        'server.assistant._request_vision',
        lambda *args,**kwargs: pytest.fail('Safety answers must not wait for Gemma'),
    )
    assistant=Assistant(Settings(
        data_dir=tmp_path,
        vlm_base='http://127.0.0.1:11434/v1',
        vlm_model='gemma3:4b',
    ))
    result=assistant.answer('Can I walk forward?',[
        dict(
            ts=time.time(),
            _current_live_detection=True,
            objects=[obj(0,'wall'),obj(40,'stairs')],
            ocr='',
        ),
    ],'en')
    assert 'On your left: a wall' in result['text']
    assert 'Ahead of you: stairs' in result['text']
    assert 'cannot judge whether a route is safe' in result['text']
    assert result['uncertain'] and result['engine']=='YOLO-World live detection'
    assert result['model_timing'] is None
    assert 'route=safety' in caplog.text


def test_ordinary_overview_question_uses_gemma_when_configured(tmp_path,monkeypatch,caplog):
    caplog.set_level('INFO')
    calls=[]

    def vision(settings,question,frames,system):
        calls.append((question,system))
        return {'answer':'A couch is directly ahead.', 'uncertain':False}

    monkeypatch.setattr('server.assistant._request_vision',vision)
    assistant=Assistant(Settings(
        data_dir=tmp_path,
        vlm_base='http://127.0.0.1:11434/v1',
        vlm_model='gemma3:4b',
    ))
    question='What is in front of me?'
    answer=assistant.answer(question,[
        dict(objects=[obj(40,'couch'),obj(0,'lamp')],ocr=''),
    ],'en')

    assert calls and calls[0][0]==question
    assert 'actual question directly' in calls[0][1]
    assert answer['engine']=='vision model'
    assert answer['text']=='A couch is directly ahead.'
    assert 'route=Gemma' in caplog.text


def test_gemma_timeout_routes_to_logged_local_fallback(tmp_path,monkeypatch,caplog):
    import httpx
    caplog.set_level('INFO')
    monkeypatch.setattr(
        'server.assistant._request_vision',
        lambda *args,**kwargs: (_ for _ in ()).throw(httpx.ReadTimeout('test timeout')),
    )
    assistant=Assistant(Settings(
        data_dir=tmp_path,
        vlm_base='http://127.0.0.1:11434/v1',
        vlm_model='gemma3:4b',
    ))
    answer=assistant.answer('Describe the room.',[
        dict(objects=[obj(40,'couch'),obj(0,'lamp')],ocr=''),
    ],'en')

    assert answer['engine']=='local evidence'
    assert 'couch' in answer['text'] and 'lamp' in answer['text']
    assert 'route=Gemma' in caplog.text
    assert 'route=fallback' in caplog.text
    assert 'ReadTimeout' in caplog.text


def test_safety_detection_description_remains_multilingual_without_gemma(tmp_path,monkeypatch):
    monkeypatch.setattr(
        'server.assistant._request_vision',
        lambda *args,**kwargs: pytest.fail('Safety answers must not wait for Gemma'),
    )
    assistant=Assistant(Settings(
        data_dir=tmp_path,
        vlm_base='http://127.0.0.1:11434/v1',
        vlm_model='gemma3:4b',
    ))
    cases=(
        ('fr','Puis-je marcher ?','mur','à gauche'),
        ('ar','أتحرك؟','جدار','يسار'),
    )
    for lang,question,label,position in cases:
        result=assistant.answer(question,[
            dict(
                ts=time.time(),
                _current_live_detection=True,
                objects=[obj(0,'wall')],
                ocr='',
            ),
        ],lang)
        assert label in result['text'] and position.replace('à ', '') in result['text']
        assert result['uncertain'] and result['model_timing'] is None


def test_safety_question_with_stale_or_missing_detection_is_explicit(tmp_path,monkeypatch):
    monkeypatch.setattr(
        'server.assistant._request_vision',
        lambda *args,**kwargs: pytest.fail('A stale safety answer must not start Gemma'),
    )
    assistant=Assistant(Settings(
        data_dir=tmp_path,
        vlm_base='http://127.0.0.1:11434/v1',
        vlm_model='gemma3:4b',
    ))

    result=assistant.answer('Can I walk?',[],'en')

    assert "can't assess the current surroundings" in result['text']
    assert 'cannot judge whether a route is safe' in result['text']
    assert result['uncertain'] and result['model_timing'] is None


def test_live_safety_question_uses_only_fresh_detector_snapshot(tmp_path,monkeypatch):
    from fastapi.testclient import TestClient
    from server.config import Settings
    from server.main import create_app

    class TestDatabase:
        def __init__(self, settings): pass
        def purge(self, *args): pass
        def log_question(self, *args): pass

    class BusyAskLock:
        def locked(self): return True
        async def __aenter__(self): pytest.fail('Live safety questions must bypass the Gemma lock')
        async def __aexit__(self, *args): pass

    monkeypatch.setattr('server.main.Database',TestDatabase)
    monkeypatch.setattr(Analyzer,'warmup',lambda self:setattr(self,'status',{'objects':'YOLO-World ready'}))
    monkeypatch.setattr('server.assistant._request_vision',lambda *args,**kwargs:pytest.fail('Live safety should bypass Gemma'))
    settings=Settings(
        data_dir=tmp_path,token='test-secret',vision=False,semantic=False,
        vlm_base='http://127.0.0.1:11434/v1',vlm_model='gemma3:4b',
    )
    app=create_app(settings)
    with TestClient(app) as client:
        assert client.post('/api/login',json={'code':'test-secret'}).status_code==200
        for _ in range(100):
            if app.state.service.ready: break
            time.sleep(.01)
        service=app.state.service
        now=time.time()
        service.status('test').update(
            state='live',last_seen=now,quality='accepted',analyzed_at=now,
            detector_snapshot={
                'ts':now-.5,
                'quality':'accepted',
                'generation':service.generation.get('test',0),
                'objects':[obj(0,'wall'),obj(40,'stairs')],
            },
        )
        service.ask_lock=BusyAskLock()
        response=client.post('/api/ask',json={
            'device':'test','question':'Can I walk?','lang':'en','mode':'live',
        })
        assert response.status_code==200,response.text
        answer=response.json()
        assert 'On your left: a wall' in answer['text'] and 'Ahead of you: stairs' in answer['text']
        assert 'cannot judge whether a route is safe' in answer['text']
        assert answer['processing_timing']['live_detection_available'] is True
        assert answer['processing_timing']['live_detection_age_ms'] < 3000

        service.status('test')['detector_snapshot']['ts']=now-4
        stale=client.post('/api/ask',json={
            'device':'test','question':'Can I walk?','lang':'en','mode':'live',
        })
        assert stale.status_code==200,stale.text
        assert "can't assess the current surroundings" in stale.json()['text']
        assert 'wall' not in stale.json()['text']


def test_assistance_auth_and_staleness(client,app):
    service=app.state.service
    assert client.get('/api/devices/test/assistance').json()['state']=='disconnected'
    service.status('test').update(state='live',last_seen=time.time(),quality='blur')
    assert client.get('/api/devices/test/assistance').json()['state']=='unusable'
    service.status('test').update(quality='accepted',analyzed_at=0)
    waiting=client.get('/api/devices/test/assistance').json()
    assert waiting['state']=='waiting'
    assert 'analysis is delayed' in waiting['text']
    now=time.time()
    service.status('test').update(analyzed_at=now, detector_snapshot=dict(ts=now,quality='accepted',generation=0,objects=[]))
    assert client.get('/api/devices/test/assistance').json()['state']=='active'


def test_live_assistance_remains_available_during_gemma_request(tmp_path,monkeypatch):
    from fastapi.testclient import TestClient
    from server.analysis import Analyzer
    from server.config import Settings
    from server.main import create_app
    from server.obstacles import ObstacleTracker

    class TestDatabase:
        def __init__(self, settings): pass
        def purge(self, *args): pass
        def log_question(self, *args): pass

    monkeypatch.setattr('server.main.Database',TestDatabase)
    monkeypatch.setattr(Analyzer,'warmup',lambda self:setattr(self,'status',{'objects':'YOLO-World ready'}))
    monkeypatch.setattr('server.main.retrieval.retrieve',lambda *args,**kwargs: [])
    settings=Settings(data_dir=tmp_path,token='test-secret',vision=False,semantic=False,vlm_base='',vlm_model='')
    app=create_app(settings)
    with TestClient(app) as client:
        assert client.post('/api/login',json={'code':'test-secret'}).status_code==200
        for _ in range(100):
            if app.state.service.ready: break
            time.sleep(.01)
        _assert_gemma_does_not_block_assistance(client,app,monkeypatch)


def _assert_gemma_does_not_block_assistance(client,app,monkeypatch):
    import threading
    from concurrent.futures import ThreadPoolExecutor
    service=app.state.service
    now=time.time()
    service.status('test').update(
        state='live',last_seen=now,quality='accepted',analyzed_at=now,
    )
    service.status('test')['detector_snapshot']=dict(ts=now,quality='accepted',generation=0,objects=[obj(0,'stairs')])
    tracker=ObstacleTracker()
    tracker.update([obj(0,'stairs')],now-1)
    event=tracker.update([obj(0,'stairs')],now)
    assert event and event['text']=='Stairs left.'
    service.obstacles['test']=tracker
    service.latest['test']=(b'current camera frame',now)
    entered=threading.Event()
    release=threading.Event()

    def blocked_gemma(*args):
        entered.set()
        assert release.wait(5)
        return {'text':'A room is visible.','engine':'vision model','uncertain':False,'notice':''}

    monkeypatch.setattr(service.assistant,'answer',blocked_gemma)
    with ThreadPoolExecutor(max_workers=1) as pool:
        question=pool.submit(client.post,'/api/ask',json={
            'device':'test','question':'Describe the room.','lang':'en','mode':'live',
        })
        try:
            assert entered.wait(2), 'Gemma request should be processing'
            assistance_started=time.perf_counter()
            assistance=client.get('/api/devices/test/assistance').json()
            assistance_ms=(time.perf_counter()-assistance_started)*1000
            assert assistance['state']=='active'
            assert assistance['event']['text']=='Stairs left.'
            assert assistance_ms<1000
        finally:
            release.set()
        assert question.result(timeout=5).status_code==200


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
    assert 'On your left: a door' in navigation and 'Ahead of you: a chair' in navigation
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
    assert 'analysis is delayed' in assistance_text('waiting','en')
    assert 'تحليل الكاميرا متأخر' in assistance_text('waiting','ar')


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


def big(label, area, x=50):
    """A centred object covering roughly `area` of a 100x100 view."""
    side = (area ** .5) * 100
    return spatialize([dict(label=label, confidence=.9, box=[x-side/2, 50-side/2, x+side/2, 50+side/2])], (100, 100))[0]


def test_fast_sampling_confirms_a_person_in_under_a_second():
    t = ObstacleTracker()
    assert t.update([big('person', .3)], 100.0) is None
    event = t.update([big('person', .3)], 100.33)
    assert event and event['text'] == 'Person ahead.' and event['urgent']


def test_approach_is_judged_over_about_a_second_at_any_sampling_rate():
    # A door growing 0.10 -> 0.20 of the view over ~1 s is approaching, even though each
    # 1/3 s step grows by less than the 25% that used to be measured frame-to-frame.
    for step in (1/3, 1.0):
        t = ObstacleTracker()
        areas = [.10, .12, .14, .16, .18, .20] if step < 1 else [.10, .20]
        urgent = False
        for i, area in enumerate(areas):
            event = t.update([big('door', area)], 100 + i*step)
            urgent = urgent or bool(event and event['urgent'])
        assert urgent, step


def test_only_real_obstacles_become_urgent_by_approaching():
    t = ObstacleTracker()
    t.update([big('banana', .16)], 100.0)
    event = t.update([big('banana', .30)], 100.5)
    assert event is None or not event['urgent']


def test_analysis_interval_is_faster_on_gpu_and_configurable(tmp_path, monkeypatch):
    service = object.__new__(Service)
    service.settings = Settings(data_dir=tmp_path, analysis_interval=None)
    service.analyzer = SimpleNamespace(device='cuda')
    assert service.analysis_interval() == pytest.approx(1/3)
    service.analyzer = SimpleNamespace(device='cpu')
    assert service.analysis_interval() == 1.0
    service.settings = Settings(data_dir=tmp_path, analysis_interval=.5)
    assert service.analysis_interval() == .5


def test_writing_cue_is_localized():
    from server.languages import cue_text
    assert cue_text('Writing ahead. Ask me to read it.', 'en') == 'Writing ahead. Ask me to read it.'
    assert cue_text('Writing left. Ask me to read it.', 'fr') == 'Texte à gauche. Demandez-moi de le lire.'
    assert cue_text('Writing right. Ask me to read it.', 'ar') == 'كتابة على اليمين. اطلب مني قراءتها.'


def test_has_writing_needs_confident_letters():
    from server.writing import has_writing
    assert has_writing({'tokens': [{'text': 'EXIT', 'confidence': 91}]})
    assert has_writing({'tokens': [{'text': '24', 'confidence': 80}, {'text': 'B7', 'confidence': 75}]})
    assert not has_writing({'tokens': [{'text': 'EXIT', 'confidence': 30}]})       # unsure
    assert not has_writing({'tokens': [{'text': '|', 'confidence': 95}, {'text': '~', 'confidence': 95}]})
    assert not has_writing({'tokens': []})


def test_text_detector_finds_a_sign_and_its_side():
    from PIL import ImageDraw, ImageFont
    from server.writing import TextSpotter, MODEL, side_of
    if not MODEL.is_file():
        pytest.skip('run scripts/setup_textdet.py')
    spotter = TextSpotter()
    blank = Image.new('RGB', (480, 640), (200, 190, 180))
    assert spotter.find(blank) is None
    sign = blank.copy()
    ImageDraw.Draw(sign).rectangle([300, 100, 470, 160], fill='white')
    ImageDraw.Draw(sign).text((310, 110), 'EXIT 24', fill='black', font=ImageFont.truetype('arial.ttf', 36))
    box = spotter.find(sign)
    assert box is not None and side_of(box, sign.width) == 'right'


class InlinePool:
    def submit(self, fn):
        fn()


def writing_service(monkeypatch, confirmed=True):
    from server import writing
    service = object.__new__(Service)
    service.analyzer = SimpleNamespace(languages='eng')
    service.settings = SimpleNamespace(vlm_base='', vlm_model='')
    service.generation = {'phone': 0}
    service.obstacles = {'phone': ObstacleTracker()}
    service.writing = {}
    service.writing_pool = InlinePool()
    service.ask_lock = SimpleNamespace(locked=lambda: False)
    service.text_spotter = SimpleNamespace(find=lambda image: (10, 10, 40, 30))  # text on the left
    calls = []
    monkeypatch.setattr(writing, 'confirm', lambda crop, settings, languages='': calls.append(crop.size) or confirmed)
    return service, calls


def test_confirmed_writing_produces_one_localized_alert(monkeypatch):
    service, calls = writing_service(monkeypatch)
    image = Image.new('RGB', (100, 100))
    service.check_writing('phone', image, 100.0, 0)
    event = service.obstacles['phone'].event
    assert calls and event['text'] == 'Writing left. Ask me to read it.' and event['kind'] == 'writing'
    service.check_writing('phone', image, 101.5, 0)        # same side within the cooldown
    assert len(calls) == 1 and service.obstacles['phone'].event['id'] == event['id']


def test_unconfirmed_text_and_busy_questions_stay_silent(monkeypatch):
    service, calls = writing_service(monkeypatch, confirmed=False)
    service.check_writing('phone', Image.new('RGB', (100, 100)), 100.0, 0)
    assert calls and service.obstacles['phone'].event is None
    service, calls = writing_service(monkeypatch)
    service.ask_lock = SimpleNamespace(locked=lambda: True)   # a question is being answered
    service.check_writing('phone', Image.new('RGB', (100, 100)), 100.0, 0)
    assert not calls and service.obstacles['phone'].event is None

def test_reading_uses_gemma_first_and_ocr_only_as_fallback(tmp_path, monkeypatch):
    from server import assistant as A
    a = Assistant(Settings(data_dir=tmp_path, vlm_base='http://127.0.0.1:11434/v1', vlm_model='gemma3:4b'))
    monkeypatch.setattr(A, '_request_vision', lambda *x, **k: {'readable': True, 'text': 'EXIT\nSortie', 'uncertain': False})
    monkeypatch.setattr(A, 'read_evidence', lambda *x, **k: pytest.fail('OCR must not run when Gemma read the text'))
    r = a.answer('Read the sign', [dict(objects=[], ocr='', ts=time.time())], 'en')
    assert r['engine'] == 'vision model text reading' and r['visible_text'] == 'EXIT\nSortie'
    def broken(*x, **k):
        raise A.VisionRequestError('Vision endpoint returned HTTP 500.', None)
    monkeypatch.setattr(A, '_request_vision', broken)
    monkeypatch.setattr(A, 'read_evidence', lambda frames, lang, q='': {'text': 'It reads:\nEXIT', 'engine': 'local OCR'})
    assert a.answer('Read the sign', [dict(objects=[], ocr='', ts=time.time())], 'en')['engine'] == 'local OCR'


def test_everyday_objects_need_strong_repeated_evidence_before_an_alert():
    """Live: "Scissors ahead." with no scissors in view (a weak YOLO-World guess, large in the centre)."""
    def weak(label, confidence):
        o = big(label, .3)
        o['confidence'] = confidence
        return o
    t = ObstacleTracker()
    for now in (100.0, 100.5, 101.0, 101.5, 102.0):
        assert t.update([weak('scissors', .3)], now) is None
    t = ObstacleTracker()
    assert t.update([weak('scissors', .7)], 100.0) is None
    assert t.update([weak('scissors', .7)], 100.5) is None      # two frames are not enough
    assert t.update([weak('scissors', .7)], 101.0)['text'] == 'Scissors ahead.'
    # Real obstacles keep the fast two-frame confirmation at ordinary confidence.
    t = ObstacleTracker()
    assert t.update([weak('chair', .3)], 100.0) is None
    assert t.update([weak('chair', .3)], 100.5)['text'] == 'Chair ahead.'
    # Doors stay announced at YOLO-World's typical low door confidence.
    t = ObstacleTracker()
    assert t.update([weak('door', .15)], 100.0) is None
    assert t.update([weak('door', .15)], 100.5)['text'] == 'Door ahead.'

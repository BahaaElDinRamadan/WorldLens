import io
from pathlib import Path
import pytest
from PIL import Image
from server.scene import SceneUnderstanding, product_type, door_state
from server.config import Settings
from server.analysis import Analyzer


def frames():
    buffer=io.BytesIO();Image.new('RGB',(80,80),'white').save(buffer,'JPEG')
    return [{'objects':[{'label':'bottle'}], '_image_bytes':buffer.getvalue()}]


def scene(tmp_path, monkeypatch, label='', generated=''):
    monkeypatch.setattr('server.scene.read_label',lambda image:dict(text=label,status='ready',tokens=[]))
    monkeypatch.setattr('server.scene.local_model',lambda *args,**kw:dict(text=generated,total_ms=42))
    return SceneUnderstanding(Settings(data_dir=tmp_path,detail_model='test',vlm_base='',vlm_model=''))


@pytest.mark.parametrize('text,expected', [('MINERAL WATER','water'),('Eau de parfum','perfume'),('Deodorant','deodorant'),('Blue bottle','unknown'),('perfume deodorant','unknown')])
def test_label_product_types(text,expected):
    assert product_type(text)==expected


@pytest.mark.parametrize('state', ['open','closed','partially open','unknown'])
def test_door_states(tmp_path,monkeypatch,state):
    s=scene(tmp_path,monkeypatch,generated=state+'. A panel is visible.')
    result=s.answer('Does this door appear open or closed?',frames())
    assert result['door_state']==state
    assert 'path safety is unconfirmed' in result['text']


def test_door_reflection_is_unknown(tmp_path,monkeypatch):
    s=scene(tmp_path,monkeypatch,generated='open. A reflection is visible.')
    assert s.answer('Door state?',frames())['door_state']=='unknown'

def test_door_without_image_model_uses_detector_hints_but_not_ocr(tmp_path,monkeypatch):
    from server.assistant import Assistant
    import server.assistant as assistant_module
    monkeypatch.setattr(assistant_module,'read_label',lambda *args,**kwargs:pytest.fail('Door fallback must not treat OCR as visual assessment'))
    assistant=Assistant(Settings(data_dir=tmp_path,vlm_base='',vlm_model='',detail_model=''))
    evidence=frames()
    evidence[0]['ocr']='unrelated noisy text'
    evidence[0]['objects']=[{'label':'door','confidence':.3,'position':'center'}]
    result=assistant.answer('Does the door appear open or closed?',evidence,'en')
    assert result['door_state']=='unknown'
    assert result['uncertain'] and result['engine']=='detector fallback'
    assert 'unrelated noisy text' not in result['text']
    assert 'cannot reliably determine whether it is open' in result['text']


def test_invalid_local_qwen_response_keeps_timing_and_returns_unknown(tmp_path,monkeypatch):
    import server.assistant as assistant_module
    from server.assistant import Assistant

    class Response:
        def raise_for_status(self): pass
        def json(self):
            return {
                'message': {'content': ''},
                'load_duration': 1_000_000,
                'prompt_eval_duration': 2_000_000,
                'eval_duration': 3_000_000,
                'total_duration': 7_000_000,
                'prompt_eval_count': 10,
                'eval_count': 20,
                'done_reason': 'length',
            }

    class Client:
        def __init__(self,timeout): pass
        def __enter__(self): return self
        def __exit__(self,*args): pass
        def post(self,*args,**kwargs): return Response()

    monkeypatch.setattr(assistant_module.httpx,'Client',Client)
    assistant=Assistant(Settings(
        data_dir=tmp_path,
        vlm_base='http://127.0.0.1:11434/v1',
        vlm_model='qwen3-vl:2b',
    ))
    result=assistant.answer('Does the door appear open or closed?',frames(),'en')
    assert result['door_state']=='unknown' and result['uncertain']
    assert result['model_timing']['model_load_ms']==1
    assert result['model_timing']['prompt_eval_ms']==2
    assert 'output-token budget' in result['notice']


def test_product_type_does_not_come_from_appearance(tmp_path,monkeypatch):
    s=scene(tmp_path,monkeypatch,generated='A bottle of perfume.')
    result=s.answer('What is this item?',frames())
    assert result['product_type']=='unknown'
    assert 'Appearance alone cannot distinguish' in result['text']


def test_label_grounding(tmp_path,monkeypatch):
    s=scene(tmp_path,monkeypatch,label='MINERAL WATER',generated='Perfume bottle')
    result=s.answer('What is this item?',frames())
    assert result['product_type']=='water'
    assert 'Label text suggests water' in result['text']


def test_medication_never_uses_generative_identity(tmp_path,monkeypatch):
    s=scene(tmp_path,monkeypatch,label='PARACETAMOL 500 mg',generated='Take two pills')
    monkeypatch.setattr('server.scene.local_model',lambda *a,**kw:pytest.fail('Medicine must use OCR only'))
    result=s.answer('What is this item?',frames())
    assert result['visible_text']=='PARACETAMOL 500 mg'
    assert 'dosage are unconfirmed' in result['text']
    assert 'Take two' not in result['text']


def test_fast_detection_never_calls_ocr(tmp_path,monkeypatch):
    a=Analyzer(Settings(data_dir=tmp_path,semantic=False));a.languages='eng'
    monkeypatch.setattr('pytesseract.image_to_string',lambda *a,**kw:pytest.fail('Fast path must not OCR'))
    assert a.analyze(Image.new('RGB',(40,40)),fast=True)==('',[], '',None)


def test_unknown_door_output():
    assert door_state('There may be an open door')=='unknown'


def test_local_door_fallback_does_not_override_stronger_wall_conflict(tmp_path,monkeypatch):
    engine=scene(tmp_path,monkeypatch,generated='closed. A panel seems to cover an opening.')
    evidence=frames()
    evidence[0]['objects']=[
        {'label':'wall','confidence':.8,'box':[0,0,80,80]},
        {'label':'door','confidence':.12,'box':[40,0,79,80]},
    ]
    result=engine.answer('Does the door appear open or closed?',evidence)
    assert result['door_state']=='unknown'
    assert result['detector_disagreement'] and result['uncertain']
    assert 'wall (0.80)' in result['text'] and 'door (0.12)' in result['text']


def test_door_question_sends_recent_image_to_configured_vision_model(tmp_path,monkeypatch):
    import base64
    import json
    import os
    from server.assistant import Assistant
    image_buffer=io.BytesIO()
    Image.new('RGB',(800,400),'white').save(image_buffer,format='JPEG')
    image_bytes=image_buffer.getvalue()
    response_data={
        'answer':'A door leaf and handle are visible, with a narrow gap beside the frame.',
        'visual_evidence':'The panel is angled and light is visible through the gap.',
        'object':'door',
        'door_state':'partially open',
        'uncertain':False,
    }
    captured={}
    class Response:
        def raise_for_status(self): pass
        def json(self):
            return {
                'message': {'content': json.dumps(response_data)},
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
    monkeypatch.setattr('server.scene.local_model',lambda *args,**kwargs:pytest.fail('Use the configured visual model'))
    assistant=Assistant(Settings(
        data_dir=tmp_path,
        detail_model='local-detail-model',
        vlm_base='http://127.0.0.1:11434/v1',
        vlm_model='qwen3-vl',
    ))
    frame={
        '_image_bytes':image_bytes,
        'ts':123,
        'ocr':'',
        'objects':[
            {'label':'wall','confidence':.8,'box':[0,0,800,400]},
            {'label':'door','confidence':.12,'box':[400,0,790,400]},
        ],
    }
    result=assistant.answer('Does this door appear open or closed?',[frame],'en')
    messages=captured['payload']['messages']
    content=messages[1]
    evidence=json.loads(content['content'])['captured_frame_evidence'][0]['detections']
    assert captured['payload']['model']=='qwen3-vl'
    assert captured['url']=='http://127.0.0.1:11434/api/chat'
    assert captured['payload']['options']['num_predict']==256
    assert captured['payload']['options']['num_thread']==min(2,os.cpu_count() or 2)
    encoded_image=base64.b64decode(content['images'][0])
    assert Image.open(io.BytesIO(encoded_image)).size==(256,128)
    assert evidence[0]['label']=='wall' and evidence[0]['confidence']==.8
    assert 'detector labels are fallible' in messages[0]['content']
    assert evidence[0]['box']==[0,0,256,128]
    assert 'image_preprocess_ms' in result['model_timing']
    assert result['model_timing']['server_total_ms']==7
    assert result['door_state']=='partially open'
    assert result['visible_object']=='door' and result['detector_disagreement']
    assert result['uncertain'] and 'detector also labeled a wall' in result['text']
    assert 'does not confirm a clear or safe passage' in result['text']

    response_data.update(object='wall',door_state='closed')
    result=assistant.answer('Does this door appear open or closed?',[frame],'en')
    assert result['door_state']=='unknown'
    assert result['uncertain']

    for state in ('open','closed'):
        response_data.update(
            object='door',
            door_state=state,
            visual_evidence='The visible door leaf and opening support this state.',
        )
        result=assistant.answer('Does this door appear open or closed?',[frame],'en')
        assert result['door_state']==state


def test_fast_frames_leave_embeddings_to_background_lane(tmp_path):
    from types import SimpleNamespace
    import numpy as np
    class Detector:
        names = ['chair']
        def __call__(self, *args, **kwargs):
            box = SimpleNamespace(cls=np.array(0), conf=np.array(.8), xyxy=np.array([[0,0,12,20]]))
            return [SimpleNamespace(boxes=[box])]
    class Encoder:
        calls = 0
        def encode(self, text, **kwargs):
            assert text == 'chair'
            self.calls += 1
            return np.array([1., 0.])

    analyzer = Analyzer(Settings(data_dir=tmp_path))
    analyzer.model, analyzer.encoder = Detector(), Encoder()
    _, objects, _, embedding = analyzer.analyze(Image.new('RGB', (40, 40)), fast=True)
    assert objects[0]['label'] == 'chair'
    assert embedding is None
    assert analyzer.encoder.calls == 0

def test_overview_uses_current_detections_without_ocr_or_generation(tmp_path):
    from server.assistant import Assistant
    assistant = Assistant(Settings(data_dir=tmp_path, detail_model='configured', vlm_base='', vlm_model=''))
    evidence = [{'objects': [{'label':'chair','position':'left'}, {'label':'laptop','position':'center'}]}]
    answer = assistant.answer('What is in front of me?', evidence, 'en')
    assert answer['engine'] == 'object detector'
    assert 'chair on the left' in answer['text'] and 'laptop in the center' in answer['text']
    assert 'packaging' not in answer['text']


def test_detail_failure_preserves_object_evidence(tmp_path, monkeypatch):
    engine = scene(tmp_path, monkeypatch)
    evidence = frames()
    evidence[0]['objects'] = [{'label':'laptop','position':'center'}]
    answer = engine.answer('What is this item?', evidence)
    assert 'laptop in the center' in answer['text']
    assert 'packaging' not in answer['text']

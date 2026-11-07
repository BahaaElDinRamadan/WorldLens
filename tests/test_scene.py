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
    return SceneUnderstanding(Settings(data_dir=tmp_path,detail_model='test'))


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


def test_fast_frames_reuse_label_embeddings(tmp_path):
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
    for _ in range(2):
        assert analyzer.analyze(Image.new('RGB', (40, 40)), fast=True)[3] == [1., 0.]
    assert analyzer.encoder.calls == 1

def test_overview_uses_current_detections_without_ocr_or_generation(tmp_path):
    from server.assistant import Assistant
    assistant = Assistant(Settings(data_dir=tmp_path, detail_model='configured'))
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

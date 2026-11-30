"""Focused OCR behavior and integration checks; neural models are not loaded."""
from concurrent.futures import ThreadPoolExecutor
import csv
import io
from pathlib import Path
import subprocess
import time
from types import SimpleNamespace

import pytest
from PIL import Image, ImageDraw

from server import ocr
from server.assistant import Assistant
from server.config import Settings


def tsv(words):
    output = io.StringIO()
    writer = csv.writer(output, delimiter='\t', quoting=csv.QUOTE_NONE, quotechar=None, escapechar='\\')
    writer.writerow(['level', 'page_num', 'block_num', 'par_num', 'line_num',
                     'word_num', 'left', 'top', 'width', 'height', 'conf', 'text'])
    for index, (text, confidence, line) in enumerate(words):
        writer.writerow([5, 1, 1, 1, line, index + 1, 0, 0, 10, 10, confidence, text])
    return output.getvalue()


@pytest.fixture(autouse=True)
def empty_cache():
    ocr.clear_cache()
    yield
    ocr.clear_cache()


def engine(tmp_path, monkeypatch):
    value = ocr.Runtime('tesseract', tmp_path, None, 'eng+fra+ara', 'ready: eng+fra+ara')
    monkeypatch.setattr(ocr, 'runtime', lambda: value)
    return value


def sample():
    image = Image.new('RGB', (160, 100), 'white')
    ImageDraw.Draw(image).text((15, 15), 'Actual text', fill='black')
    return image


def test_discovery_uses_local_languages_and_installed_orientation_data(tmp_path, monkeypatch):
    executable = tmp_path / 'Tesseract-OCR/tesseract.exe'
    executable.parent.mkdir()
    executable.touch()
    system_data = executable.parent / 'tessdata'
    system_data.mkdir()
    (system_data / 'osd.traineddata').touch()
    local = tmp_path / 'models/ocr/tessdata'
    local.mkdir(parents=True)
    for language in ('eng', 'fra', 'ara'):
        (local / (language + '.traineddata')).touch()
    monkeypatch.setattr(ocr, 'ROOT', tmp_path)
    monkeypatch.setenv('TESSERACT_CMD', str(executable))
    monkeypatch.setenv('OCR_LANGS', 'eng+fra+ara')
    monkeypatch.delenv('TESSDATA_DIR', raising=False)
    value = ocr.runtime.__wrapped__()
    assert value.data_dir == local and value.osd_dir == system_data
    assert value.languages == 'eng+fra+ara'


def test_tsv_quotes_and_arabic_order_do_not_swallow_other_lines():
    words = [('"أعزائي', 93, 1), ('الطلاب"', 94, 1),
             ('يرجى', 95, 2), ('قراءة', 95, 2), ('النص', 93, 2),
             ('2026', 94, 2)]
    result = ocr._parse(tsv(words))
    assert result['text'] == '"أعزائي الطلاب"\nيرجى قراءة النص 2026'
    assert '\t' not in result['text'] and '95' not in result['text']


def test_low_confidence_and_isolated_noise_are_not_spoken():
    result = ocr._parse(tsv([('invented', 20, 1), ('FF', 95, 2), ('Hello', 94, 3)]))
    assert result['text'] == 'Hello'
    assert result['partial']


def test_single_child_process_has_own_thread_limit(tmp_path, monkeypatch):
    value = engine(tmp_path, monkeypatch)
    monkeypatch.setenv('OMP_THREAD_LIMIT', '7')
    calls = []
    def run(command, **kwargs):
        calls.append((command, kwargs))
        return SimpleNamespace(returncode=0, stdout=tsv([('Hello', 95, 1)]).encode('utf-8'))
    monkeypatch.setattr(ocr.subprocess, 'run', run)
    raw = ocr._run(sample(), value, 'eng', 11, 2)
    assert ocr._parse(raw)['text'] == 'Hello'
    import os
    assert os.environ['OMP_THREAD_LIMIT'] == '7'
    assert calls[0][1]['env']['OMP_THREAD_LIMIT'] == '1'
    assert 'tessedit_create_tsv=1' in calls[0][0]


def test_identical_concurrent_frames_share_one_recognition(tmp_path, monkeypatch):
    engine(tmp_path, monkeypatch)
    calls = []
    def recognize(*args):
        calls.append(1)
        time.sleep(.03)
        return dict(text='Hello students', tokens=[dict(text='Hello', confidence=95)],
                    confidence=95, partial=False, rotation=0)
    monkeypatch.setattr(ocr, '_recognize', recognize)
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda _: ocr.read_label(sample()), range(4)))
    assert len(calls) == 1
    assert sum(result['cached'] for result in results) == 3
    results[0]['tokens'].clear()
    assert ocr.read_label(sample())['tokens']


def test_blank_frame_is_cached_without_running_tesseract(tmp_path, monkeypatch):
    engine(tmp_path, monkeypatch)
    monkeypatch.setattr(ocr, '_run', lambda *a, **k: pytest.fail('Blank image should not spawn OCR'))
    image = Image.new('RGB', (100, 100), 'white')
    assert ocr.read_label(image)['text'] == ''
    assert ocr.read_label(image)['cached']


def test_failure_does_not_cache_a_false_success(tmp_path, monkeypatch):
    engine(tmp_path, monkeypatch)
    calls = []
    def recognize(*args):
        calls.append(1)
        raise RuntimeError('unavailable')
    monkeypatch.setattr(ocr, '_recognize', recognize)
    for _ in range(2):
        result = ocr.read_label(sample())
        assert not result['text'] and result['status'].startswith('OCR failed')
    assert len(calls) == 2


def test_exif_and_image_size_are_respected():
    image = Image.new('RGB', (400, 800), 'white')
    image.getexif()[274] = 6
    prepared = ocr._prepare(image)
    assert prepared.width > prepared.height and max(prepared.size) <= 1600


@pytest.mark.parametrize('question,lang,text,expected', [
    ('Read this text.', 'en', 'Hello students', 'en'),
    ('What does this sign say?', 'en', 'Please read the text', 'en'),
    ('Read this in French.', 'en', 'Bonjour les étudiants', 'fr'),
    ('اقرأ هذا النص.', 'ar', 'يرجى قراءة هذا النص', 'ar'),
    ('Lis ce texte.', 'fr', 'Merci pour votre coopération', 'fr'),
    ('Read this text.', 'en', 'يرجى قراءة هذا النص', 'ar'),
    ('Read this safe route sign.', 'en', 'Safe route', 'en'),
])
def test_text_questions_return_unicode_transcription_and_speech_language(
    tmp_path, monkeypatch, question, lang, text, expected,
):
    monkeypatch.setattr('server.assistant._request_vision', lambda *a, **k: pytest.fail('OCR must not invoke Gemma'))
    result = Assistant(Settings(data_dir=tmp_path, vlm_base="", vlm_model="")).answer(  # OCR path under test
        question, [{'ocr': text, 'objects': [{'label': 'chair'}]}], lang,
    )
    assert result['engine'] == 'local OCR'
    assert result['visible_text'] == result['spoken_text'] == text
    assert result['speech_lang'] == expected
    assert result['text_direction'] == ('rtl' if expected == 'ar' else 'auto')


def test_unreadable_current_frame_never_uses_older_text(tmp_path, monkeypatch):
    monkeypatch.setattr('server.assistant.read_label', lambda *a, **k: dict(text='', status='ready'))
    out = io.BytesIO()
    sample().save(out, 'JPEG')
    result = Assistant(Settings(data_dir=tmp_path, vlm_base="", vlm_model="")).answer(  # OCR path under test
        'Read this text.', [
            {'ocr': '', '_image_bytes': out.getvalue(), 'objects': []},
            {'ocr': 'Old sign', 'objects': []},
        ], 'en',
    )
    assert result['visible_text'] == ''
    assert 'Old sign' not in result['text']
    assert 'can’t read' in result['text']


def test_camera_jpeg_questions_and_memory_persistence(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from server import main
    from test_live_webrtc import MemoryDatabase
    def warmup(self):
        self.languages = 'eng+fra+ara'
        self.status = {'objects': 'YOLO-World ready', 'ocr': 'ready'}
    def analyze(self, image, fast=False):
        assert fast, 'Camera detector must use the OCR-free fast path'
        return '', [], '', None
    monkeypatch.setattr(main, 'Database', MemoryDatabase)
    monkeypatch.setattr(main.Analyzer, 'warmup', warmup)
    monkeypatch.setattr(main.Analyzer, 'analyze', analyze)
    text = 'يرجى قراءة هذا النص'
    monkeypatch.setattr(ocr, 'read_label', lambda *a, **k: dict(text=text, status='ready'))
    monkeypatch.setattr('server.assistant.read_label', lambda *a, **k: dict(text=text, status='ready'))
    app = main.create_app(Settings(data_dir=tmp_path, token='ocr-test', vision=False,
                                   semantic=False, vlm_base='', vlm_model=''))
    out = io.BytesIO()
    sample().save(out, 'JPEG')
    with TestClient(app) as client:
        assert client.post('/api/login', json={'code': 'ocr-test'}).status_code == 200
        session = client.post('/api/usb/start', params={'device': 'ocr-camera'}).json()['session']
        assert client.post('/api/usb/frame', params={'device': 'ocr-camera', 'session': session},
                           content=out.getvalue(), headers={'Content-Type': 'image/jpeg'}).status_code == 200
        response = client.post('/api/ask', json={
            'device': 'ocr-camera', 'question': 'اقرأ هذا النص.', 'lang': 'ar', 'mode': 'live',
        })
        assert response.status_code == 200, response.text
        result = response.json()
        assert result['visible_text'] == result['spoken_text'] == text
        assert result['speech_lang'] == 'ar'
        history = client.get('/api/questions', params={'device': 'ocr-camera'}).json()
        assert text in history[0]['answer']


def test_blocked_ocr_does_not_hold_detector_lock(tmp_path, monkeypatch):
    import threading
    from server.analysis import Analyzer
    entered, release = threading.Event(), threading.Event()
    def read(*args):
        entered.set()
        assert release.wait(3)
        return dict(text='Text', status='ready')
    monkeypatch.setattr('server.analysis.read_label', read)
    analyzer = Analyzer(Settings(vision=False, semantic=False))
    analyzer.languages = 'eng'
    class Detector:
        names = {}
        def __call__(self, *a, **k):
            return [SimpleNamespace(boxes=[])]
    analyzer.model = Detector()
    with ThreadPoolExecutor(max_workers=1) as pool:
        slow = pool.submit(analyzer.analyze, sample())
        try:
            assert entered.wait(1)
            started = time.perf_counter()
            assert analyzer.analyze(sample(), fast=True)[1] == []
            assert time.perf_counter() - started < .5
        finally:
            release.set()
        slow.result()

def test_safety_question_mentioning_a_sign_keeps_obstacle_route(tmp_path, monkeypatch):
    monkeypatch.setattr('server.assistant.read_label', lambda *a, **k: pytest.fail('Safety question must not OCR'))
    result = Assistant(Settings(data_dir=tmp_path, vlm_base="", vlm_model="")).answer(  # OCR path under test
        'Is it safe to walk past that sign?', [{'objects': [], 'ocr': 'Old sign'}], 'en',
    )
    assert result['engine'] != 'local OCR'
    assert 'cannot judge whether a route is safe' in result['text']

def test_scene_noise_with_scattered_digits_is_unreadable():
    result = ocr._parse(tsv([
        ('3', 90, 1), ('0', 94, 1), ('on', 94, 2),
        ('3', 92, 2), ('١', 93, 2), ('1', 95, 3), ('7', 92, 3),
    ]))
    assert result['text'] == ''


def test_arabic_fragments_from_separate_blocks_join_in_reading_order():
    raw = tsv([('إلى', 95, 1), ('المطعم', 95, 1), ('يرجى', 95, 2), ('عدم', 95, 2)])
    rows = list(csv.DictReader(io.StringIO(raw), delimiter='\t', quoting=csv.QUOTE_NONE))
    for row, left in zip(rows, (65, 10, 190, 140)):
        row.update(left=str(left), top='20', width='35', height='25')
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=rows[0].keys(), delimiter='\t', quoting=csv.QUOTE_NONE, quotechar=None)
    writer.writeheader()
    writer.writerows(rows)
    assert ocr._parse(output.getvalue())['text'] == 'يرجى عدم إلى المطعم'

def test_short_fragment_requires_repeat_agreement(tmp_path, monkeypatch):
    value = engine(tmp_path, monkeypatch)
    outputs = iter([tsv([('في', 96, 1)])] + [tsv([])] * 5)
    monkeypatch.setattr(ocr, '_run', lambda *a, **k: next(outputs))
    result = ocr._recognize(ocr._prepare(sample()), value, value.languages, time.monotonic() + 5)
    assert result['text'] == ''


def test_consistent_short_sign_is_still_read(tmp_path, monkeypatch):
    value = engine(tmp_path, monkeypatch)
    monkeypatch.setattr(ocr, '_run', lambda *a, **k: tsv([('STOP', 96, 1)]))
    result = ocr._recognize(ocr._prepare(sample()), value, value.languages, time.monotonic() + 5)
    assert result['text'] == 'STOP'

"""Voice-question pipeline: upload -> transcription -> /api/ask, plus urgent-question isolation.

Whisper itself is replaced by a stub here so the suite is fast and needs no model;
scripts/verify_voice_pipeline.py exercises the real model with real recorded audio.
"""
import runpy
import threading
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from server import main as backend
from server import speech
from server.config import Settings

ROOT = Path(__file__).resolve().parents[1]


def wav_bytes(seconds=1.0):
    pcm = b'\x10\x00' * int(16000 * seconds)
    return b'RIFF' + (36 + len(pcm)).to_bytes(4, 'little') + b'WAVEfmt ' + (16).to_bytes(4, 'little') + \
        (1).to_bytes(2, 'little') + (1).to_bytes(2, 'little') + (16000).to_bytes(4, 'little') + \
        (32000).to_bytes(4, 'little') + (2).to_bytes(2, 'little') + (16).to_bytes(2, 'little') + \
        b'data' + len(pcm).to_bytes(4, 'little') + pcm


@pytest.fixture
def client(tmp_path, monkeypatch):
    memory = runpy.run_path(str(ROOT / 'tests/test_live_webrtc.py'))['MemoryDatabase']
    monkeypatch.setattr(backend, 'Database', memory)
    app = backend.create_app(Settings(token='voice-test', data_dir=tmp_path, vision=False, semantic=False,
                                      depth_enabled=False, vlm_base='', vlm_model=''))
    with TestClient(app) as c:
        assert c.post('/api/login', json={'code': 'voice-test'}).status_code == 200
        for _ in range(200):
            if c.get('/api/status').json()['ready']:
                break
            time.sleep(.02)
        c.app = app
        yield c


def test_choose_language_restricts_to_supported_and_honours_hint():
    # Whisper thought this was Welsh/English; only en/fr/ar are allowed answers.
    assert speech.choose_language([('cy', .6), ('en', .3), ('fr', .05)])[0] == 'en'
    assert speech.choose_language([('de', .9), ('ar', .02), ('fr', .01)])[0] == 'ar'
    # An unsure detector defers to the language selected in the app...
    assert speech.choose_language([('en', .37), ('fr', .005)], 'fr')[0] == 'fr'
    # ...but a confident detection of another supported language is respected.
    assert speech.choose_language([('en', .93), ('fr', .01)], 'fr')[0] == 'en'


def test_transcribe_requires_login(tmp_path, monkeypatch):
    memory = runpy.run_path(str(ROOT / 'tests/test_live_webrtc.py'))['MemoryDatabase']
    monkeypatch.setattr(backend, 'Database', memory)
    app = backend.create_app(Settings(token='x', data_dir=tmp_path, vision=False, semantic=False,
                                      depth_enabled=False, vlm_base='', vlm_model=''))
    with TestClient(app) as c:
        assert c.post('/api/transcribe', files={'file': ('q.wav', wav_bytes(), 'audio/wav')}).status_code == 401


def test_transcribe_validation_errors(client):
    assert client.post('/api/transcribe', files={'file': ('q.txt', b'hi', 'text/plain')}).status_code == 415
    assert client.post('/api/transcribe', files={'file': ('q.wav', b'', 'audio/wav')}).status_code == 400
    assert client.post('/api/transcribe?lang=de', files={'file': ('q.wav', wav_bytes(), 'audio/wav')}).status_code == 422


def test_transcribe_failure_is_503_so_the_app_can_fall_back(client, monkeypatch):
    def broken(*args, **kwargs):
        raise RuntimeError('model missing')
    monkeypatch.setattr(speech, 'transcribe_audio', broken)
    assert client.post('/api/transcribe', files={'file': ('q.wav', wav_bytes(), 'audio/wav')}).status_code == 503


@pytest.mark.parametrize('lang,spoken', [
    ('en', 'What is in front of me?'),
    ('fr', "Qu'est-ce qu'il y a devant moi ?"),
    ('ar', 'ما الذي أمامي؟'),
])
def test_recognized_question_is_submitted_and_answered_in_same_language(client, monkeypatch, lang, spoken):
    seen = {}

    def fake(audio, suffix, hint=None):
        seen['hint'], seen['suffix'] = hint, suffix
        return {'text': spoken, 'language': lang, 'supported': True}
    monkeypatch.setattr(speech, 'transcribe_audio', fake)
    heard = client.post(f'/api/transcribe?lang={lang}', files={'file': ('question.wav', wav_bytes(), 'audio/wav')}).json()
    assert seen == {'hint': lang, 'suffix': '.wav'}
    assert heard['text'] == spoken and heard['language'] == lang
    # The app submits exactly what was recognized.
    answer = client.post('/api/ask', json={'device': 'phone-1', 'question': heard['text'], 'lang': heard['language'], 'mode': 'live'})
    assert answer.status_code == 200, answer.text
    body = answer.json()
    assert body['text'] and body.get('speech_lang', lang) == lang
    assert body.get('spoken_text', body['text'])


def test_urgent_distance_question_is_not_blocked_by_slow_visual_answer(client, monkeypatch):
    """A slow Gemma-style answer holds ask_lock; distance/safety questions must still return at once."""
    release = threading.Event()
    original = client.app.state.service.assistant.answer

    def slow(question, *args, **kwargs):
        if 'describe' in question.lower():
            release.wait(10)
        return original(question, *args, **kwargs)
    monkeypatch.setattr(client.app.state.service.assistant, 'answer', slow)

    outcome = {}

    def visual():
        outcome['visual'] = client.post('/api/ask', json={'device': 'phone-1', 'question': 'Describe the room in detail', 'lang': 'en', 'mode': 'live'})
    thread = threading.Thread(target=visual)
    thread.start()
    try:
        time.sleep(.5)
        started = time.perf_counter()
        urgent = client.post('/api/ask', json={'device': 'phone-1', 'question': 'How far is the chair?', 'lang': 'en', 'mode': 'live'})
        elapsed = time.perf_counter() - started
        assert urgent.status_code == 200, urgent.text
        assert elapsed < 3, f'urgent question waited {elapsed:.1f}s behind the slow answer'
        assert thread.is_alive(), 'the slow answer should still be running'
    finally:
        release.set()
        thread.join(15)
    assert outcome['visual'].status_code == 200


@pytest.mark.parametrize('text', [
    # Transcripts actually received from the phone in noisy live use.
    'Thank you, Adam. Thank you, Adam. Thank you.',
    'The road ahead, the road ahead. The road ahead. The road ahead.',
    "I'm going to have a drink. I'm going to have a drink. I'm going to have a drink.",
    "I'm not going to be able to do it. I'm not going to be able to do it.",
    'Thank you.', 'Thanks for watching!', 'Merci.', 'شكرا', '؟؟؟؟؟؟؟؟؟؟؟؟',
])
def test_noise_hallucinations_are_discarded(text):
    assert speech.looks_hallucinated(text)


@pytest.mark.parametrize('text', [
    'What is in front of me?', 'How far is the chair?', 'Read the clock.',
    'Is the door open or closed?', "Qu'est-ce qu'il y a devant moi ?", 'ما الذي أمامي؟',
    'Thank you, what is on the table?', 'Read the text on the left sign please',
])
def test_real_questions_are_kept(text):
    assert not speech.looks_hallucinated(text)


@pytest.mark.parametrize('text,label,expected', [
    ('what is the distance to the wall', 'ar', 'en'),       # seen live: English labelled Arabic
    ('quelle est la distance du mur', 'ar', 'fr'),
    ('كم يبعد الباب', 'en', 'ar'),
    ('How far is the door?', 'en', 'en'),
    ('', 'ar', 'ar'),
])
def test_language_label_follows_the_alphabet_heard(text, label, expected):
    scores = {'en': .3, 'fr': .5 if label == 'ar' and 'mur' in text else .1, 'ar': .6}
    assert speech.match_script(text, label, scores) == expected

"""End-to-end voice-question check with real recorded audio and the real Whisper model.

recording (Windows SAPI voices) -> the Android app's real UtteranceDetector (run on a desktop JVM,
padded with room noise) -> multipart upload to /api/transcribe -> recognized text -> /api/ask
with a camera frame -> routed answer.

Offline: set HF_HUB_OFFLINE=1 so a missing model fails instead of downloading.
Windows-only for recording; Arabic needs an Arabic SAPI voice and is reported as skipped without one.
The physical phone's microphone, AudioRecord and TextToSpeech are NOT covered by this script.
"""
import io
import json
import runpy
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fastapi.testclient import TestClient
from PIL import Image
from server import main as backend
from server.config import Settings
from scripts.verify_ocr import SAMPLES, normalized

OUT = ROOT / '.test-runtime/voice'
CASES = [  # file, hint, spoken text, voice, expected route
    ('en1', 'en', 'What is in front of me?', 'Microsoft Zira Desktop', 'assistant'),
    ('en2', 'en', 'How far is the chair?', 'Microsoft David Desktop', 'distance'),
    ('en3', 'en', 'Read this text.', 'Microsoft Zira Desktop', 'ocr'),
    ('fr1', 'fr', "Qu'est-ce qu'il y a devant moi ?", 'Microsoft Hortense Desktop', 'assistant'),
    ('fr2', 'fr', 'Quelle est la distance de la chaise ?', 'Microsoft Hortense Desktop', 'distance'),
    ('fr3', 'fr', 'Lis ce texte.', 'Microsoft Hortense Desktop', 'ocr'),
    ('ar1', 'ar', 'ما الذي أمامي؟', 'Arabic', 'assistant'),
]


def record():
    voices = subprocess.run(['powershell', '-NoProfile', '-Command',
                             'Add-Type -AssemblyName System.Speech;(New-Object System.Speech.Synthesis.SpeechSynthesizer).GetInstalledVoices()|%{$_.VoiceInfo.Name}'],
                            capture_output=True, text=True).stdout.split('\n')
    voices = [v.strip() for v in voices if v.strip()]
    OUT.mkdir(parents=True, exist_ok=True)
    made = {}
    for name, hint, text, voice, _ in CASES:
        wanted = [v for v in voices if voice in v]
        if not wanted:
            continue
        target = OUT / f'{name}.wav'
        script = ('Add-Type -AssemblyName System.Speech;$s=New-Object System.Speech.Synthesis.SpeechSynthesizer;'
                  f'$s.SelectVoice("{wanted[0]}");$f=New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(16000,[System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen,[System.Speech.AudioFormat.AudioChannel]::Mono);'
                  f'$s.SetOutputToWaveFile("{target}",$f);$s.Speak([Console]::In.ReadToEnd());$s.Dispose()')
        subprocess.run(['powershell', '-NoProfile', '-Command', script], input=text, text=True, encoding='utf-8', check=True)
        made[name] = target
    return made


def through_android_vad(source, name):
    classes = ROOT / '.test-runtime/vad/classes'
    classes.mkdir(parents=True, exist_ok=True)
    javac = shutil.which('javac')
    java = shutil.which('java')
    if not (javac and java):
        return source.read_bytes(), 'VAD skipped: no JDK on PATH'
    subprocess.run([javac, '-d', str(classes), str(ROOT / 'android/app/src/main/java/edu/mdip/worldlens/UtteranceDetector.java'),
                    str(ROOT / 'tests/android/VadHarness.java')], check=True)
    extracted = OUT / f'{name}.utterance.wav'
    line = subprocess.run([java, '-cp', str(classes), 'edu.mdip.worldlens.VadHarness', 'speech', str(source), str(extracted)],
                          capture_output=True, text=True, check=True).stdout.strip().splitlines()[-1]
    assert line.startswith('EVENT UTTERANCE'), line
    return extracted.read_bytes(), line


def main():
    made = record()
    original = backend.Database
    backend.Database = runpy.run_path(str(ROOT / 'tests/test_live_webrtc.py'))['MemoryDatabase']
    app = backend.create_app(Settings(token='voice-e2e', data_dir=ROOT / '.test-runtime/voice/runtime', vision=False, semantic=False,
                                      depth_enabled=False, vlm_base='', vlm_model=''))
    backend.Database = original
    report = []
    with TestClient(app) as client:
        client.post('/api/login', json={'code': 'voice-e2e'}).raise_for_status()
        deadline = time.monotonic() + 5
        while not app.state.service.ready and time.monotonic() < deadline:
            time.sleep(.02)
        session = client.post('/api/usb/start', params={'device': 'voice-cam'}).json()['session']
        for name, hint, expected, _, route in CASES:
            if name not in made:
                report.append({'case': name, 'status': 'SKIPPED: no SAPI voice for this language'})
                continue
            wav, vad = through_android_vad(made[name], name)
            started = time.perf_counter()
            heard = client.post(f'/api/transcribe?lang={hint}', files={'file': ('question.wav', wav, 'audio/wav')})
            heard.raise_for_status()
            heard = heard.json()
            transcribe_ms = round((time.perf_counter() - started) * 1000)
            sample = ROOT / '.test-runtime/ocr' / f'{hint}-clear.png'
            if sample.is_file():
                with Image.open(sample) as source:
                    image = source.convert('RGB')
                    image.thumbnail((960, 720))
                    data = io.BytesIO()
                    image.save(data, 'JPEG', quality=95)
                client.post('/api/usb/frame', params={'device': 'voice-cam', 'session': session}, content=data.getvalue()).raise_for_status()
            result = client.post('/api/ask', json={'device': 'voice-cam', 'question': heard['text'], 'lang': heard['language'], 'mode': 'live'})
            result.raise_for_status()
            answer = result.json()
            report.append({
                'case': name, 'expected_question': expected, 'heard': heard['text'], 'language': heard['language'],
                'language_ok': heard['language'] == hint, 'vad': vad, 'transcribe_ms': transcribe_ms,
                'expected_route': route, 'engine': answer.get('engine'), 'speech_lang': answer.get('speech_lang'),
                'answer': answer.get('text', '')[:120],
                'ocr_exact': (normalized(answer.get('visible_text', '')) == normalized(SAMPLES[hint])) if route == 'ocr' else None,
            })
        client.post('/api/usb/stop', params={'device': 'voice-cam', 'session': session})
    (OUT / 'voice-pipeline.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()

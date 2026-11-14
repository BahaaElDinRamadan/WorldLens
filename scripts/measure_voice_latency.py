"""Per-stage latency of a spoken question with the real models (everything except the phone's mic and TTS).

recorded question -> Android UtteranceDetector (JVM; end-of-speech wait) -> /api/transcribe (real Whisper)
-> /api/ask with the camera streaming (real YOLO-World + Depth Anything; Gemma if --vlm) -> text ready.

Android TTS start-up and the phone's upload time are NOT measured here: read them from the phone with
    adb logcat -s WorldLensVoice        (one 'latency:' line per spoken question)

  HF_HUB_OFFLINE=1 python scripts/measure_voice_latency.py [--vlm] [--cold]
--cold keeps the Whisper start-up warm-up off, to show what the first question used to cost.
"""
import argparse
import io
import json
import os
import runpy
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fastapi.testclient import TestClient
from PIL import Image
from server import main as backend
from server.config import Settings

VOICE = ROOT / '.test-runtime/voice'
CASES = [('en1', 'en', 'What is in front of me?'), ('en2', 'en', 'How far is the chair?'), ('en3', 'en', 'Read this text.'),
         ('fr2', 'fr', 'Quelle est la distance de la chaise ?'), ('en1', 'en', 'What is in front of me? (again)')]


def end_of_speech_ms(name):
    java, javac = shutil.which('java'), shutil.which('javac')
    classes = ROOT / '.test-runtime/vad/classes'
    classes.mkdir(parents=True, exist_ok=True)
    subprocess.run([javac, '-d', str(classes), str(ROOT / 'android/app/src/main/java/edu/mdip/worldlens/UtteranceDetector.java'), str(ROOT / 'tests/android/VadHarness.java')], check=True)
    out = VOICE / f'{name}.utterance.wav'
    line = subprocess.run([java, '-cp', str(classes), 'edu.mdip.worldlens.VadHarness', 'speech', str(VOICE / f'{name}.wav'), str(out)], capture_output=True, text=True, check=True).stdout.strip().splitlines()[-1]
    return out.read_bytes(), int(line.split()[-1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--vlm', action='store_true')
    ap.add_argument('--cold', action='store_true')
    args = ap.parse_args()
    os.environ['WARM_SPEECH'] = 'false' if args.cold else 'true'
    original = backend.Database
    backend.Database = runpy.run_path(str(ROOT / 'tests/test_live_webrtc.py'))['MemoryDatabase']
    extra = {} if args.vlm else {'vlm_base': '', 'vlm_model': ''}
    app = backend.create_app(Settings(token='lat', data_dir=ROOT / '.test-runtime/latency', vision=True, semantic=False, depth_enabled=True, **extra))
    backend.Database = original
    with Image.open(ROOT / 'datasets/scene-samples/door-open.jpg') as source:
        image = source.convert('RGB')
        image.thumbnail((640, 480))
        data = io.BytesIO()
        image.save(data, 'JPEG', quality=85)
    jpeg = data.getvalue()
    rows = []
    with TestClient(app) as client:
        client.post('/api/login', json={'code': 'lat'}).raise_for_status()
        deadline = time.monotonic() + 180
        while time.monotonic() < deadline and not (app.state.service.ready and app.state.service.depth.status.startswith('ready')):
            time.sleep(.5)
        if not args.cold:
            time.sleep(8)  # let the start-up Whisper warm-up finish, as it does while the phone connects
        session = client.post('/api/usb/start', params={'device': 'phone'}).json()['session']
        stop = threading.Event()

        def stream():
            while not stop.is_set():
                client.post('/api/usb/frame', params={'device': 'phone', 'session': session, 'rotation': 0}, content=jpeg)
                time.sleep(.25)
        threading.Thread(target=stream, daemon=True).start()
        time.sleep(5)
        for name, lang, label in CASES:
            wav, utterance_ms = end_of_speech_ms(name)
            t0 = time.perf_counter()
            heard = client.post(f'/api/transcribe?lang={lang}', files={'file': ('q.wav', wav, 'audio/wav')}).json()
            t1 = time.perf_counter()
            reply = client.post('/api/ask', json={'device': 'phone', 'question': heard['text'], 'lang': heard['language'], 'mode': 'live'}).json()
            t2 = time.perf_counter()
            rows.append({'question': label, 'heard': heard['text'], 'end_of_speech_wait_ms': 700, 'utterance_ms': utterance_ms,
                         'transcribe_roundtrip_ms': round((t1 - t0) * 1000), 'whisper_stages': heard.get('timing'),
                         'ask_ms': round((t2 - t1) * 1000), 'route': reply.get('route'), 'engine': reply.get('engine'),
                         'server_stages': reply.get('processing_timing'), 'answer': reply['text'][:90]})
            time.sleep(1.5)
        stop.set()
    out = ROOT / '.test-runtime/latency/report.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding='utf-8')
    for r in rows:
        total = r['end_of_speech_wait_ms'] + r['transcribe_roundtrip_ms'] + r['ask_ms']
        print(f"{r['question'][:34]:<36} wait {r['end_of_speech_wait_ms']:>4} + whisper {r['transcribe_roundtrip_ms']:>5} + ask {r['ask_ms']:>6} = {total:>6} ms  [{r['route']}/{r['engine'][:28]}]")


if __name__ == '__main__':
    main()

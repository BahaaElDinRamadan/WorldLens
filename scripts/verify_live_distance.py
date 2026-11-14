"""Phone-like live run: real JPEG frames -> /api/usb/frame at 1 fps -> real YOLO-World -> real Depth Anything V2
-> /api/ask "How far away is the chair?" (also: "Can I walk?" and "Is the door open?").

No mocks for vision: the only stand-in is that frames come from a real photograph instead of a phone camera.
A background thread keeps the camera streaming while questions are asked, as the phone does.
Offline: set HF_HUB_OFFLINE=1.

  python scripts/verify_live_distance.py [image] [--questions "How far away is the chair?" ...] [--ask-after SECONDS]
"""
import argparse
import io
import json
import logging
import runpy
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

DEFAULT_IMAGE = ROOT / 'datasets/scene-samples/door-open.jpg'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('image', nargs='?', default=str(DEFAULT_IMAGE))
    parser.add_argument('--ask-after', type=float, default=6.0)
    parser.add_argument('--questions', nargs='*', default=['How far away is the chair?', 'Can I walk?', 'Is the door open?'])
    parser.add_argument('--with-speech', action='store_true', help='transcribe a recorded question in a loop meanwhile (Whisper CPU load)')
    parser.add_argument('--probe', help='also print /depth-probe for this label (all estimators)')
    parser.add_argument('--vlm', action='store_true', help='keep the configured Gemma endpoint (default: off, door falls back)')
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(name)s %(message)s')
    original = backend.Database
    backend.Database = runpy.run_path(str(ROOT / 'tests/test_live_webrtc.py'))['MemoryDatabase']
    settings = Settings(token='live-test', data_dir=ROOT / '.test-runtime/live-distance', vision=True, semantic=False,
                        depth_enabled=True, **({} if args.vlm else {'vlm_base': '', 'vlm_model': ''}))
    app = backend.create_app(settings)
    backend.Database = original
    with Image.open(args.image) as source:
        image = source.convert('RGB')
        image.thumbnail((640, 480))
        data = io.BytesIO()
        image.save(data, 'JPEG', quality=85)
    jpeg = data.getvalue()
    report = {'image': Path(args.image).name, 'answers': []}
    with TestClient(app) as client:
        client.post('/api/login', json={'code': 'live-test'}).raise_for_status()
        deadline = time.monotonic() + 120
        while time.monotonic() < deadline and not (app.state.service.ready and app.state.service.depth.status.startswith('ready')):
            time.sleep(.5)
        report['depth_status'] = app.state.service.depth.status
        session = client.post('/api/usb/start', params={'device': 'phone'}).json()['session']
        stop = threading.Event()

        def stream():  # the phone posts a frame about every 250 ms; the server samples one per second
            while not stop.is_set():
                client.post('/api/usb/frame', params={'device': 'phone', 'session': session, 'rotation': 0}, content=jpeg)
                time.sleep(.25)
        thread = threading.Thread(target=stream, daemon=True)
        thread.start()
        speech_runs = []
        voice = ROOT / '.test-runtime/voice/en2.wav'
        if args.with_speech and voice.is_file():
            from server.speech import transcribe_audio
            wav = voice.read_bytes()

            def talk():  # same Whisper CPU load the phone's question produces, without sharing the HTTP portal
                while not stop.is_set():
                    t0 = time.perf_counter()
                    transcribe_audio(wav, '.wav', 'en')
                    speech_runs.append(round((time.perf_counter() - t0) * 1000))
            speaker = threading.Thread(target=talk, daemon=True)
            speaker.start()
        time.sleep(args.ask_after)
        for question in args.questions:
            started = time.perf_counter()
            reply = client.post('/api/ask', json={'device': 'phone', 'question': question, 'lang': 'en', 'mode': 'live'})
            elapsed = round((time.perf_counter() - started) * 1000)
            body = reply.json() if reply.status_code == 200 else {'error': reply.text}
            measurement = body.get('distance_measurement') or {}
            report['answers'].append({'question': question, 'seconds_after_start': round(time.monotonic() - deadline + 120, 1), 'ms': elapsed,
                                      'engine': body.get('engine'), 'text': body.get('text') or body.get('error'),
                                      'measurement_error': measurement.get('error'),
                                      'distances': [(o['label'], o['distance_m']) for o in measurement.get('objects', [])],
                                      'inference_ms': measurement.get('inference_ms')})
            time.sleep(2.5)
        if args.probe:
            report['probe'] = client.get('/api/devices/phone/depth-probe', params={'label': args.probe}).json()
        stop.set()
        thread.join(5)
        if args.with_speech:
            speaker.join(30)
        report['whisper_ms_during_run'] = speech_runs
        report['yolo_analysis_ms'] = app.state.service.devices.get('phone', {}).get('analysis_ms')
        client.post('/api/usb/stop', params={'device': 'phone', 'session': session})
    out = ROOT / '.test-runtime/live-distance/report.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()

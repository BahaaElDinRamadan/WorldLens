"""Focused real inference; --gemma makes exactly one bounded application image call."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import io
import json
from pathlib import Path
import runpy
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from PIL import Image
from server.config import Settings
from server.ocr import runtime, read_label
from scripts.verify_ocr import SAMPLES, normalized, distance

OUTPUT = ROOT/'.test-runtime/ai-integration'


def ocr_report():
    engine = runtime()
    report = {'executable_found':bool(engine.executable),'languages':engine.languages,'status':engine.status,'fixtures':[], 'photos':[]}
    for lang in ('en','fr','ar'):
        for variant in ('clear','small'):
            path = ROOT/'.test-runtime/ocr'/f'{lang}-{variant}.png'
            if not path.is_file():
                continue
            start = time.perf_counter()
            with Image.open(path) as image:
                result = read_label(image)
            truth = normalized(SAMPLES[lang])
            report['fixtures'].append({'language':lang,'variant':variant,'text':result['text'],
                'cer':round(distance(truth, normalized(result['text']))/len(truth),3),
                'milliseconds':round((time.perf_counter()-start)*1000),'direction':result['direction'],'status':result['status']})
    for name in ('stop-sign-clear','deodorant'):
        with Image.open(ROOT/'datasets/scene-samples'/f'{name}.jpg') as image:
            result = read_label(image)
        report['photos'].append({'image':name,'text':result['text'],'status':result['status']})
    (OUTPUT/'ocr.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print('OCR:',json.dumps(report,ensure_ascii=True),flush=True)


def integration_report():
    from fastapi.testclient import TestClient
    from server import main as backend
    # Real camera/AI/privacy paths; persistence is an explicitly labelled test double.
    MemoryDatabase = runpy.run_path(str(ROOT/'tests/test_live_webrtc.py'))['MemoryDatabase']
    original_db = backend.Database
    backend.Database = MemoryDatabase
    settings = Settings(data_dir=OUTPUT/'frames-runtime', token='local-verification-only',vision=True,semantic=True,
                        depth_enabled=True,vlm_base='http://127.0.0.1:11434/v1',vlm_model='gemma3:4b')
    app = backend.create_app(settings)
    backend.Database = original_db
    report = {'persistence':'in-memory test double; full pytest uses a separate real MySQL instance',
              'physical_phone_tested':False,'gemma_image_requests':1}
    with Image.open(ROOT/'datasets/scene-samples/door-closed.jpg') as source:
        image = source.convert('RGB')
        image.thumbnail((640,480))
        buffer = io.BytesIO()
        image.save(buffer,'JPEG',quality=85)
    stop = threading.Event()
    with TestClient(app) as client:
        client.post('/api/login',json={'code':settings.token}).raise_for_status()
        service = app.state.service
        deadline = time.monotonic()+60
        while not (service.ready and service.depth.status.startswith(('ready','unavailable'))) and time.monotonic()<deadline:
            time.sleep(.1)
        assert service.ready, 'Model startup exceeded deadline'
        report['model_status'] = dict(service.analyzer.status,depth=service.depth.status)
        report['semantic_embedding_dimensions'] = len(service.analyzer.encode('Find a chair. Où est la chaise ? أين الكرسي؟') or [])
        session = client.post('/api/usb/start',params={'device':'real-image-test'}).json()['session']
        def feed():
            while not stop.is_set():
                response = client.post('/api/usb/frame',params={'device':'real-image-test','session':session},content=buffer.getvalue())
                response.raise_for_status()
                stop.wait(.3)
        with ThreadPoolExecutor(max_workers=3) as pool:
            feeder = pool.submit(feed)
            try:
                deadline=time.monotonic()+8
                assistance={}
                while time.monotonic()<deadline:
                    assistance=client.get('/api/devices/real-image-test/assistance').json()
                    if assistance.get('event'):
                        break
                    time.sleep(.1)
                report['initial_obstacle_event']=assistance
                before=dict(service.status('real-image-test'))
                started=time.perf_counter()
                gemma=pool.submit(client.post,'/api/ask',json={'device':'real-image-test','question':'What color is the main visible surface?','lang':'en'})
                time.sleep(.1)
                depth_start=time.perf_counter()
                ranged=client.post('/api/ask',json={'device':'real-image-test','question':'How far is the door?','lang':'en'})
                ranged.raise_for_status()
                report['distance']=ranged.json()
                report['distance_wall_ms']=round((time.perf_counter()-depth_start)*1000)
                urgent_start=time.perf_counter()
                safety=client.post('/api/ask',json={'device':'real-image-test','question':'Can I walk forward?','lang':'en'})
                safety.raise_for_status()
                report['safety']=safety.json()
                report['safety_wall_ms']=round((time.perf_counter()-urgent_start)*1000)
                report['gemma_pending_during_urgent_requests']=not gemma.done()
                response=gemma.result(timeout=68)
                response.raise_for_status()
                report['gemma_wall_ms']=round((time.perf_counter()-started)*1000)
                report['gemma']=response.json()
                after=service.status('real-image-test')
                report['frames_received_during_gemma']=after['received']-before['received']
                report['detections_advanced_during_gemma']=after.get('analyzed_at',0)>before.get('analyzed_at',0)
                report['privacy_status']=service.privacy.status
                report['detector_instance_preserved']=service.analyzer.model is not None
            finally:
                stop.set()
                feeder.result(timeout=5)
                client.post('/api/usb/stop',params={'device':'real-image-test','session':session})
    (OUTPUT/'integration.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print('INTEGRATION:',json.dumps(report,ensure_ascii=True),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gemma',action='store_true')
    parser.add_argument('--ocr',action='store_true')
    args=parser.parse_args()
    OUTPUT.mkdir(parents=True,exist_ok=True)
    if args.ocr:
        ocr_report()
    if args.gemma:
        integration_report()

if __name__ == '__main__':
    main()

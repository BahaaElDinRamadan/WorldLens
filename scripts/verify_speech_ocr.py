"""Exercise real OCR and cached Whisper through the API using generated input."""
import io
import json
from pathlib import Path
import runpy
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from fastapi.testclient import TestClient
from PIL import Image
from server import main as backend
from server.config import Settings
from scripts.verify_ocr import SAMPLES, normalized


def main():
    output=ROOT/'.test-runtime/ai-integration'
    original=backend.Database
    backend.Database=runpy.run_path(str(ROOT/'tests/test_live_webrtc.py'))['MemoryDatabase']
    app=backend.create_app(Settings(token='test-input-only', data_dir=output/'speech-ocr-runtime',
                                  vision=False,semantic=False,depth_enabled=False,vlm_base='',vlm_model=''))
    backend.Database=original
    report={'physical_phone_tested':False,'input':'Existing generated typography; optional Windows TTS English WAV',
            'persistence':'in-memory test double','camera_ocr':[]}
    with TestClient(app) as client:
        client.post('/api/login',json={'code':'test-input-only'}).raise_for_status()
        deadline=time.monotonic()+5
        while not app.state.service.ready and time.monotonic()<deadline:
            time.sleep(.02)
        session=client.post('/api/usb/start',params={'device':'ocr-camera'}).json()['session']
        for lang,q in [('en','Read this text'),('fr','Lis ce texte'),('ar','اقرأ هذا النص')]:
            with Image.open(ROOT/'.test-runtime/ocr'/f'{lang}-clear.png') as source:
                image=source.convert('RGB')
                image.thumbnail((960,720))
                data=io.BytesIO()
                image.save(data,'JPEG',quality=95)
            client.post('/api/usb/frame',params={'device':'ocr-camera','session':session},content=data.getvalue()).raise_for_status()
            result=client.post('/api/ask',json={'device':'ocr-camera','question':q,'lang':lang}).json()
            assert result['engine']=='local OCR',result
            assert normalized(result['visible_text'])==normalized(SAMPLES[lang]),result
            assert result['speech_lang']==lang,result
            report['camera_ocr'].append({'language':lang,'exact_transcription':True,'engine':result['engine'],
                'speech_lang':result['speech_lang'],'text_direction':result['text_direction'], 'latency_ms':result['latency_ms']})
        wav=output/'english-question.wav'
        if wav.is_file():
            start=time.perf_counter()
            response=client.post('/api/transcribe',files={'file':('question.wav',wav.read_bytes(),'audio/wav')})
            response.raise_for_status()
            report['whisper']={**response.json(),'milliseconds':round((time.perf_counter()-start)*1000),'generated_audio':True}
        client.post('/api/usb/stop',params={'device':'ocr-camera','session':session})
    (output/'speech-ocr.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(report,ensure_ascii=True,indent=2))

if __name__=='__main__':
    main()

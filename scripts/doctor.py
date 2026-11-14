"""Print readiness information without revealing credentials or recording camera data."""
from pathlib import Path
import importlib.util
import os
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from server.config import ROOT,Settings,YOLO_WORLD_WEIGHTS
from server.assistant import Assistant

def main():
    print('Python:',sys.version.split()[0])
    for name in ('fastapi','aiortc','ultralytics','sentence_transformers','pytesseract','transformers','onnxruntime','faster_whisper'):
        print(name,':','installed' if importlib.util.find_spec(name) else 'MISSING')
    print('YOLO-World v2 weights:',YOLO_WORLD_WEIGHTS,'exists:',YOLO_WORLD_WEIGHTS.is_file())
    print('Semantic model:',(ROOT/'models/semantic').is_dir())
    from server.ocr import configure, runtime
    languages,status=configure();print('OCR:',status)
    engine=runtime()
    print('Tesseract executable:',engine.executable or 'MISSING')
    print('OCR language directory:',engine.data_dir)
    print('OCR orientation directory:',engine.osd_dir or 'unavailable; rotation retries remain enabled')
    print('OpenCV preprocessing:','installed' if importlib.util.find_spec('cv2') else 'Pillow fallback')
    settings=Settings();print('Answer configuration:',Assistant(settings).configuration())
    print('Face privacy model:',settings.face_model,'exists:',settings.face_model.is_file())
    print('Missing/failed face filtering blocks image storage and sharing; YOLO observations can continue.')
    print('Depth enabled:',settings.depth_enabled,'model directory:',settings.depth_model_dir)
    print('Depth safetensors exist:',(ROOT/settings.depth_model_dir/'model.safetensors').is_file())
    print('Depth CPU threads:',settings.depth_threads,'max age:',settings.depth_max_age,'seconds; on demand only')
    print('Retention minutes:',settings.keep_minutes)
    print('Certificate/key exist:',(ROOT/'certs/cert.pem').is_file(),(ROOT/'certs/key.pem').is_file())
    print('No network/model API request was made. Run the application to verify live behavior.')

if __name__=='__main__':main()

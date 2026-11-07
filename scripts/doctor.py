"""Print readiness information without revealing credentials or recording camera data."""
from pathlib import Path
import importlib.util
import os
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from server.config import ROOT,Settings
from server.assistant import Assistant

def main():
    print('Python:',sys.version.split()[0])
    for name in ('fastapi','aiortc','ultralytics','sentence_transformers','pytesseract'):
        print(name,':','installed' if importlib.util.find_spec(name) else 'MISSING')
    print('YOLO weights:',(ROOT/'models/yolov8n.pt').is_file())
    print('Semantic model:',(ROOT/'models/semantic').is_dir())
    from server.ocr import configure
    languages,status=configure();print('OCR:',status)
    settings=Settings();print('Answer configuration:',Assistant(settings).configuration())
    print('Retention minutes:',settings.keep_minutes)
    print('Certificate/key exist:',(ROOT/'certs/cert.pem').is_file(),(ROOT/'certs/key.pem').is_file())
    print('No network/model API request was made. Run the application to verify live behavior.')

if __name__=='__main__':main()

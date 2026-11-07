"""Explicit model download. Run after installing requirements-vision.txt."""
from pathlib import Path
import shutil
ROOT=Path(__file__).resolve().parents[1]

def main():
    from ultralytics import YOLO
    from sentence_transformers import SentenceTransformer
    models=ROOT/'models';models.mkdir(exist_ok=True)
    weights=models/'yolov8n.pt'
    if not weights.exists():
        model=YOLO('yolov8n.pt')
        shutil.copy2(model.ckpt_path,weights)
    print('Object detector:',weights)
    target=models/'semantic'
    if not target.exists():
        print('Downloading multilingual semantic search model. This can take several minutes.')
        model=SentenceTransformer('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2',device='cpu')
        model.save(str(target))
    print('Semantic model:',target)
    print('Restart the server to load models.')

if __name__=='__main__':main()

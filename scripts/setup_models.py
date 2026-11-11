"""Explicit model download. Run after installing requirements-vision.txt."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from server.config import YOLO_WORLD_WEIGHTS

def main():
    from scripts.setup_privacy import ensure_model
    ensure_model()
    from ultralytics import YOLOWorld
    from sentence_transformers import SentenceTransformer
    models=ROOT/'models';models.mkdir(exist_ok=True)
    weights=YOLO_WORLD_WEIGHTS
    if not weights.is_file():
        model=YOLOWorld(str(weights))
        del model
    print('Object detector:',weights)
    target=models/'semantic'
    if not target.exists():
        print('Downloading multilingual semantic search model. This can take several minutes.')
        model=SentenceTransformer('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2',device='cpu')
        model.save(str(target))
    print('Semantic model:',target)
    print('Restart the server to load models.')

if __name__=='__main__':main()

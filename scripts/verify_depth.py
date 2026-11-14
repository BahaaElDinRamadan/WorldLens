"""One bounded CPU depth benchmark, with the application's real YOLO boxes."""
import json
from pathlib import Path
import sys
import time
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from PIL import Image
from server.config import Settings
from server.analysis import Analyzer, WORLD_CLASSES
from server.obstacles import spatialize, ObstacleTracker
from server.depth import DepthEstimator, distance_reply


def main():
    settings = Settings(vision=True, semantic=False, depth_enabled=True)
    analyzer = Analyzer(settings)
    start = time.perf_counter()
    analyzer.warmup()
    assert analyzer.model is not None, analyzer.status
    with Image.open(ROOT/'datasets/scene-samples/door-closed.jpg') as source:
        image = source.convert('RGB')
        image.thumbnail((640, 480))
    yolo_times = []
    tracker = ObstacleTracker()
    for i in range(2):
        tick = time.perf_counter()
        _, objects, _, _ = analyzer.analyze(image, fast=True)
        yolo_times.append(round((time.perf_counter()-tick)*1000))
        spatialize(objects, image.size)
        tracker.update(objects, 100+i)
    assert len(WORLD_CLASSES) == 119
    depth = DepthEstimator(settings)
    try:
        tick = time.perf_counter()
        depth.warmup()
        load_ms = round((time.perf_counter()-tick)*1000)
        assert depth.status.startswith('ready'), depth.status
        measured = depth.estimate('benchmark', 0, image, objects, time.time())
        report = {'model_status': depth.status, 'model_load_ms': load_ms,
                  'checkpoint': 'models/yolov8s-worldv2.pt', 'yolo_architecture': analyzer.model.model.yaml.get('yaml_file'),
                  'prompts': len(WORLD_CLASSES), 'device': analyzer.device, 'yolo_ms': yolo_times,
                  'objects': objects, 'obstacle_event': tracker.event, 'depth': measured,
                  'distance_answer': distance_reply('How far is the door?', measured, 'en'),
                  'note': 'Real public indoor photograph; no measured ground-truth distance. Not physical-phone testing.'}
        output = ROOT/'.test-runtime/ai-integration'
        output.mkdir(parents=True, exist_ok=True)
        (output/'depth.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
        print(json.dumps(report, ensure_ascii=True, indent=2))
    finally:
        depth.close()

if __name__ == '__main__':
    main()

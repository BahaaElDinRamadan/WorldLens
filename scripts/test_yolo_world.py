"""Smoke-test the application's single YOLO-World detector on a real local image."""
import argparse
import io
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from PIL import Image, ImageDraw
from server.analysis import Analyzer, WORLD_CLASSES
from server.config import Settings, YOLO_WORLD_WEIGHTS
from server.obstacles import ObstacleTracker, spatialize


def main():
    import ultralytics

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        'image', nargs='?', type=Path,
        default=Path(ultralytics.__file__).parent / 'assets' / 'bus.jpg',
    )
    parser.add_argument('--output', type=Path, help='Optionally save annotated image.')
    args = parser.parse_args()
    with Image.open(args.image) as source:
        image = source.convert('RGB')

    analyzer = Analyzer(Settings(vision=True, semantic=False))
    started = time.perf_counter()
    analyzer.warmup()
    warmup_ms = round((time.perf_counter() - started) * 1000, 1)
    if not analyzer.status['objects'].startswith('YOLO-World ready'):
        raise RuntimeError(analyzer.status['objects'])

    model = analyzer.model
    tracker = ObstacleTracker()
    timings = []
    event = None
    for index in range(3):
        started = time.perf_counter()
        _, objects, _, _ = analyzer.analyze(image, fast=True)
        timings.append(round((time.perf_counter() - started) * 1000, 1))
        if not analyzer.status['objects'].startswith('YOLO-World ready'):
            raise RuntimeError(analyzer.status['objects'])
        spatialize(objects, image.size)
        event = tracker.update(objects, 100 + index) or event
        assert analyzer.model is model, 'Detector instance was replaced during inference'

    if not objects:
        raise RuntimeError('The test image returned no detections.')
    print(json.dumps({
        'checkpoint': str(YOLO_WORLD_WEIGHTS),
        'checkpoint_ultralytics_version': model.ckpt.get('version'),
        'architecture': model.model.yaml.get('yaml_file'),
        'device': analyzer.device,
        'prompts': len(WORLD_CLASSES),
        'image': str(args.image.resolve()),
        'warmup_ms': warmup_ms,
        'inference_ms': timings,
        'detections': objects,
        'obstacle_event': event,
        'note': 'Repeated still image tests tracking; live camera and speech need separate checks.',
    }, indent=2))

    if args.output:
        draw = ImageDraw.Draw(image)
        for obj in objects:
            draw.rectangle(obj['box'], outline='red', width=2)
            draw.text(tuple(obj['box'][:2]), f"{obj['label']} {obj['confidence']:.2f}", fill='red')
        from server.privacy import get_privacy
        protected = get_privacy().protect(image)
        with Image.open(io.BytesIO(protected.jpeg)) as filtered:
            filtered.save(args.output)
        print(f'Annotated image: {args.output.resolve()}')


if __name__ == '__main__':
    main()

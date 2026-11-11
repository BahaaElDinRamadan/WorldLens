"""Measure face redaction on existing public photos; saves protected outputs only."""
import argparse
import io
import json
from pathlib import Path
import statistics
import sys
import time

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from server.privacy import FacePrivacy
from server.config import DEFAULT_FACE_MODEL


def cases():
    path = ROOT / '.venv/Lib/site-packages/ultralytics/assets/zidane.jpg'
    if not path.is_file():
        import ultralytics
        path = Path(ultralytics.__file__).parent / 'assets/zidane.jpg'
    with Image.open(path) as source:
        multiple = source.convert('RGB')
    single = multiple.crop((820, 50, 1120, 330))
    small = Image.new('RGB', (640, 360), (180, 180, 180))
    small.paste(single.resize((72, 67), Image.Resampling.LANCZOS), (280, 140))
    empty = Image.new('RGB', (640, 360), 'white')
    ImageDraw.Draw(empty).text((30, 80), 'WorldLens OCR text 123', fill='black')
    return {
        'one-face': (single, 1),
        'two-faces': (multiple, 2),
        'small-face': (small, 1),
        'angled-face': (single.rotate(20, expand=True, fillcolor='white'), 1),
        'no-face': (empty, 0),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / '.test-runtime/privacy')
    parser.add_argument('--repeats', type=int, default=10)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    engine = FacePrivacy(DEFAULT_FACE_MODEL)
    started = time.perf_counter()
    engine.warmup()
    load_ms = round((time.perf_counter()-started)*1000, 2)
    rows = []
    for name, (image, expected) in cases().items():
        result = engine.protect(image)
        assert len(result.boxes) >= expected, (name, len(result.boxes), expected)
        if expected == 0:
            assert not result.boxes
        (args.output / (name + '.jpg')).write_bytes(result.jpeg)
        times, cpu, baseline = [], [], []
        for _ in range(max(1, args.repeats)):
            # Bypass only the result cache to measure new-frame work; reuse the loaded model.
            engine.cache.clear()
            start, cpu_start = time.perf_counter(), time.process_time()
            engine.protect(image)
            times.append((time.perf_counter()-start)*1000)
            cpu.append((time.process_time()-cpu_start)*1000)
            start = time.perf_counter()
            output = io.BytesIO()
            image.save(output, 'JPEG', quality=85)
            baseline.append((time.perf_counter()-start)*1000)
        cached = engine.protect(image)
        rows.append({
            'case': name, 'expected_faces': expected, 'detected_faces': len(result.boxes),
            'image_size': image.size, 'face_boxes': result.boxes,
            'median_filter_and_encode_ms': round(statistics.median(times), 2),
            'p95_filter_and_encode_ms': round(float(np.percentile(times, 95)), 2),
            'median_process_cpu_ms': round(statistics.median(cpu), 2),
            'median_jpeg_only_ms': round(statistics.median(baseline), 2),
            'cached_ms': cached.elapsed_ms,
        })
        print(name, rows[-1], flush=True)
    report = {
        'model': str(DEFAULT_FACE_MODEL), 'runtime': 'ONNX Runtime CPUExecutionProvider; one intra/inter-op thread, spinning disabled', 'load_ms': load_ms, 'samples': rows,
        'provenance': 'Existing Ultralytics public zidane.jpg; deterministic crops, resize and rotation; generated no-face text. No physical-phone capture or identity matching.',
        'note': 'Timing covers face detection, pixelation/blur and JPEG encoding. Cached calls do not run face inference. Only filtered images are written.',
    }
    (args.output / 'results.json').write_text(json.dumps(report, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()

"""Detector lifecycle checks; do not load/download neural models."""
from concurrent.futures import ThreadPoolExecutor

from server import analysis, ocr
from server.config import Settings


def stub_detector(tmp_path, monkeypatch, *, fail_prompts=False):
    import ultralytics

    weights = tmp_path / 'yolov8s-worldv2.pt'
    weights.touch()
    monkeypatch.setattr(analysis, 'YOLO_WORLD_WEIGHTS', weights)
    monkeypatch.setattr(analysis, 'inference_device', lambda: 'cpu')
    monkeypatch.setattr(ocr, 'configure', lambda: ('', 'disabled for test'))
    calls = []

    class Detector:
        def __init__(self, path):
            calls.append(('load', path))

        def to(self, device):
            calls.append(('device', device))
            return self

        def set_classes(self, classes):
            calls.append(('prompts', classes))
            if fail_prompts:
                raise RuntimeError('Text encoder unavailable')

    monkeypatch.setattr(ultralytics, 'YOLOWorld', Detector)
    analyzer = analysis.Analyzer(Settings(vision=True, semantic=False))
    return analyzer, weights, calls


def test_concurrent_warmup_keeps_one_detector_and_prompt_encoding(tmp_path, monkeypatch):
    analyzer, weights, calls = stub_detector(tmp_path, monkeypatch)
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(lambda _: analyzer.warmup(), range(2)))
    model = analyzer.model
    analyzer.warmup()
    assert analyzer.model is model
    assert calls == [
        ('load', str(weights)),
        ('device', 'cpu'),
        ('prompts', list(analysis.WORLD_CLASSES)),
    ]
    assert analyzer.status['objects'].startswith('YOLO-World ready')


def test_failed_prompt_setup_never_exposes_partial_detector(tmp_path, monkeypatch):
    analyzer, _, calls = stub_detector(tmp_path, monkeypatch, fail_prompts=True)
    analyzer.warmup()
    assert analyzer.model is None
    assert 'Text encoder unavailable' in analyzer.status['objects']
    assert len([call for call in calls if call[0] == 'load']) == 1


def test_missing_checkpoint_does_not_load_or_download_another_model(tmp_path, monkeypatch):
    analyzer, weights, calls = stub_detector(tmp_path, monkeypatch)
    weights.unlink()
    analyzer.warmup()
    assert analyzer.model is None
    assert 'FileNotFoundError' in analyzer.status['objects']
    assert str(weights) in analyzer.status['objects']
    assert calls == []

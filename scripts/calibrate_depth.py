"""Evaluate metric-depth accuracy against tape-measured distances. Repeatable; changes nothing in the app.

Two ways to get measurements, one report:

  1. Live phone (exercises the real pipeline: phone camera -> server -> YOLO-World -> Depth Anything):
         python scripts/probe_distance.py --url https://192.168.1.8:8000 --code ACCESS_CODE --label chair --true 2.0
     (appends a row to calibration/phone-results.csv each time; repeat at 1, 2, 3 and 5 m, 3 shots each)

  2. Saved photos: put photos in calibration/images/ and list them in calibration/manifest.csv
         file,label,true_m[,x1,y1,x2,y2]
         chair-1m-a.jpg,chair,1.0
         chair-2m-a.jpg,chair,2.0,120,80,360,470      (optional manual box when YOLO misses)
         python scripts/calibrate_depth.py images

  Report (either source):
         python scripts/calibrate_depth.py report calibration/phone-results.csv

true_m = tape-measured distance from the phone LENS to the nearest visible face of the object, along the
direction the camera points, object centred in the frame. The model returns depth along the optical axis
(z), which equals that distance only for a centred object; the report also shows the radial correction.

Calibration is only SUGGESTED, never applied: set DEPTH_SCALE in .env yourself if (and only if) the report
shows a consistent bias over enough measurements (>= 12 spread across 1/2/3/5 m).
"""
import argparse
import csv
import json
import math
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
CAL = ROOT / 'calibration'
BUCKETS = (1.0, 2.0, 3.0, 5.0)
FIELDS = ['source', 'label', 'true_m', 'z_server_m', 'p10_m', 'p25_m', 'median_box_m', 'spread_m', 'box_cx_frac', 'confidence', 'frame_age_s', 'note']


def radial(z, cx_frac, hfov_deg):
    """z-depth -> straight-line distance for an object off-centre by cx_frac (0 = centre, +-0.5 = edge)."""
    angle = math.atan(2 * cx_frac * math.tan(math.radians(hfov_deg) / 2))
    return z / math.cos(angle)


def summarize(rows, hfov):
    out = {'n': len(rows), 'per_distance': {}, 'estimators': {}}
    estimators = {'server (trimmed median of inset box)': 'z_server_m', 'p25 of box': 'p25_m', 'p10 of box': 'p10_m', 'median of whole box': 'median_box_m'}
    for name, key in estimators.items():
        errors = [(float(r[key]) - float(r['true_m']), float(r['true_m'])) for r in rows if r.get(key) not in (None, '')]
        if not errors:
            continue
        absolute = [abs(e) for e, _ in errors]
        percent = [100 * abs(e) / t for e, t in errors]
        signed = [100 * e / t for e, t in errors]
        out['estimators'][name] = {'n': len(errors), 'mean_abs_error_m': round(statistics.mean(absolute), 2),
                                   'mean_abs_pct_error': round(statistics.mean(percent), 1),
                                   'mean_signed_pct_error(+ = reads too far)': round(statistics.mean(signed), 1),
                                   'worst_abs_error_m': round(max(absolute), 2)}
    for bucket in sorted({float(r['true_m']) for r in rows}):
        sel = [r for r in rows if float(r['true_m']) == bucket and r.get('z_server_m') not in (None, '')]
        if sel:
            est = [float(r['z_server_m']) for r in sel]
            out['per_distance'][bucket] = {'n': len(sel), 'mean_estimate_m': round(statistics.mean(est), 2),
                                           'abs_error_m': round(abs(statistics.mean(est) - bucket), 2),
                                           'pct_error': round(100 * abs(statistics.mean(est) - bucket) / bucket, 1),
                                           'spread_between_shots_m': round(max(est) - min(est), 2)}
    ratios = [float(r['true_m']) / float(r['z_server_m']) for r in rows if r.get('z_server_m') not in (None, '') and float(r['z_server_m']) > 0]
    if ratios:
        out['suggested_scale_median_true_over_estimate'] = round(statistics.median(ratios), 3)
        out['scale_note'] = ('NOT ENOUGH DATA: do not apply a scale from fewer than 12 measurements spread over 1/2/3/5 m.'
                             if len(ratios) < 12 else 'Apply only if per-distance bias is consistent (same sign, similar % at all distances); set DEPTH_SCALE in .env.')
    off = [r for r in rows if r.get('box_cx_frac') not in (None, '') and abs(float(r['box_cx_frac'])) > .15]
    if off:
        gains = [radial(float(r['z_server_m']), float(r['box_cx_frac']), hfov) / float(r['z_server_m']) for r in off]
        out['off_centre_note'] = f'{len(off)} objects are off-centre; straight-line distance would be {100 * (statistics.mean(gains) - 1):.0f}% larger than the z-depth reported (assuming {hfov:.0f} deg horizontal field of view).'
    return out


def print_report(rows, hfov):
    print(f"{'source':<14}{'label':<10}{'true m':>7}{'est m':>7}{'abs err':>9}{'% err':>7}{'p25':>7}{'p10':>7}{'spread':>8}")
    for r in rows:
        if r.get('z_server_m') in (None, ''):
            print(f"{r['source']:<14}{r['label']:<10}{float(r['true_m']):>7.1f}  not measured ({r.get('note', '')})")
            continue
        t, e = float(r['true_m']), float(r['z_server_m'])
        print(f"{r['source']:<14}{r['label']:<10}{t:>7.1f}{e:>7.1f}{abs(e - t):>9.2f}{100 * abs(e - t) / t:>6.0f}%{r.get('p25_m', ''):>7}{r.get('p10_m', ''):>7}{r.get('spread_m', ''):>8}")
    print()
    print(json.dumps(summarize([r for r in rows if r.get('z_server_m') not in (None, '')], hfov), indent=2))


def read_rows(path):
    with open(path, newline='', encoding='utf-8') as handle:
        return list(csv.DictReader(handle))


def run_images(hfov):
    from PIL import Image, ImageOps
    import numpy as np
    from server.config import Settings
    from server.analysis import Analyzer
    from server.obstacles import spatialize
    from server.depth import sample_object, ROOT as _r  # noqa: F401
    import torch
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation
    settings = Settings(vision=True, semantic=False, depth_enabled=False)
    analyzer = Analyzer(settings)
    analyzer.warmup()
    folder = str(settings.depth_model_dir)
    processor = AutoImageProcessor.from_pretrained(folder, local_files_only=True)
    model = AutoModelForDepthEstimation.from_pretrained(folder, local_files_only=True).eval()
    rows = []
    for item in read_rows(CAL / 'manifest.csv'):
        path = CAL / 'images' / item['file']
        with Image.open(path) as source:
            image = ImageOps.exif_transpose(source).convert('RGB')
        image.thumbnail((640, 480))  # what the phone sends
        box = [float(item[k]) for k in ('x1', 'y1', 'x2', 'y2')] if item.get('x1') else None
        confidence = ''
        if box is None:
            _, objects, _, _ = analyzer.analyze(image, fast=True)
            spatialize(objects, image.size)
            hits = [o for o in objects if o['label'] == item['label']]
            if not hits:
                rows.append({'source': 'photo', 'label': item['label'], 'true_m': item['true_m'], 'note': 'YOLO did not detect it'})
                continue
            best = max(hits, key=lambda o: o['confidence'])
            box, confidence = best['box'], best['confidence']
        with torch.inference_mode():
            out = model(**processor(images=image, return_tensors='pt'))
            depth = torch.nn.functional.interpolate(out.predicted_depth.unsqueeze(1), size=(image.height, image.width), mode='bicubic')[0, 0].numpy()
        stats = sample_object(depth, box)
        if not stats:
            rows.append({'source': 'photo', 'label': item['label'], 'true_m': item['true_m'], 'note': 'sampler rejected mixed or sparse depth'})
            continue
        rows.append({'source': 'photo', 'label': item['label'], 'true_m': item['true_m'], 'z_server_m': stats['distance_m'], 'p10_m': stats['p10_m'],
                     'p25_m': stats['p25_m'], 'median_box_m': stats['median_all_m'], 'spread_m': stats['depth_spread_m'],
                     'box_cx_frac': round(((box[0] + box[2]) / 2) / image.width - .5, 3), 'confidence': confidence, 'frame_age_s': '', 'note': ''})
    out = CAL / 'photo-results.csv'
    with open(out, 'w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows([{k: r.get(k, '') for k in FIELDS} for r in rows])
    print(f'wrote {out}')
    print_report(rows, hfov)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('mode', choices=['images', 'report'])
    parser.add_argument('csv', nargs='?')
    parser.add_argument('--hfov', type=float, default=65.0, help='phone horizontal field of view in degrees (only for the off-centre note)')
    args = parser.parse_args()
    if args.mode == 'report':
        if not args.csv:
            parser.error('report needs a results CSV')
        print_report(read_rows(args.csv), args.hfov)
    else:
        run_images(args.hfov)


if __name__ == '__main__':
    main()

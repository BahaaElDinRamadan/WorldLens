"""Report tape-measured live probes, or evaluate saved photos. Never changes app configuration."""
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
BUCKETS = (1., 2., 3., 5.)
FIELDS = ['source', 'label', 'true_m', 'z_server_m', 'z_raw_m', 'depth_scale', 'p10_m', 'p25_m',
          'median_box_m', 'spread_m', 'box_cx_frac', 'confidence', 'frame_age_s', 'frame_age_answer_s',
          'device', 'generation', 'captured_at', 'image_width', 'image_height', 'note']


def positive(value):
    try:
        value = float(value)
        return value if math.isfinite(value) and value > 0 else None
    except (TypeError, ValueError):
        return None


def radial(z, cx_frac, hfov_deg):
    angle = math.atan(2*cx_frac*math.tan(math.radians(hfov_deg)/2))
    return z/math.cos(angle)


def summarize(rows, hfov=65):
    accepted, seen = [], set()
    for row in rows:
        if not positive(row.get('true_m')) or not positive(row.get('z_server_m')):
            continue
        stamp = row.get('captured_at')
        identity = (row.get('device'), row.get('generation'), stamp)
        if stamp not in (None, '') and identity in seen:
            continue
        if stamp not in (None, ''):
            seen.add(identity)
        accepted.append(row)
    out = {'n': len(accepted), 'rejected_or_duplicate_rows': len(rows)-len(accepted),
           'per_distance': {}, 'estimators': {}, 'calibration_ready': False}
    for name, key in {'server (foreground inset)': 'z_server_m', 'p25 of inset': 'p25_m',
                      'p10 of inset': 'p10_m', 'median of inset': 'median_box_m'}.items():
        errors = [(positive(r[key])-float(r['true_m']), float(r['true_m']))
                  for r in accepted if positive(r.get(key))]
        if errors:
            out['estimators'][name] = {
                'n': len(errors), 'mean_abs_error_m': round(statistics.mean(abs(e) for e,t in errors),3),
                'mean_abs_pct_error': round(statistics.mean(100*abs(e)/t for e,t in errors),1),
                'mean_signed_pct_error(+ = reads too far)': round(statistics.mean(100*e/t for e,t in errors),1),
                'worst_abs_error_m': round(max(abs(e) for e,t in errors),3)}
    raw_rows = []
    for row in accepted:
        raw = positive(row.get('z_raw_m'))
        scale = positive(row.get('depth_scale'))
        if raw is None and scale:
            raw = float(row['z_server_m'])/scale
        if raw:
            raw_rows.append((row,raw))
    counts, bucket_scales = {}, []
    for bucket in BUCKETS:
        group = [(r,raw) for r,raw in raw_rows if abs(float(r['true_m'])-bucket) <= .05]
        counts[str(bucket)] = len(group)
        if group:
            estimates = [float(r['z_server_m']) for r,raw in group]
            bucket_scales.append(statistics.median(float(r['true_m'])/raw for r,raw in group))
            out['per_distance'][str(bucket)] = {
                'n': len(group), 'mean_estimate_m': round(statistics.mean(estimates),3),
                'spread_between_shots_m': round(max(estimates)-min(estimates),3),
                'suggested_total_scale': round(bucket_scales[-1],4)}
    out['coverage'] = counts
    devices = {r.get('device') for r in accepted if r.get('device')}
    centered = all(abs(float(r.get('box_cx_frac') or 0)) <= .15 for r in accepted)
    covered = all(n >= 3 for n in counts.values())
    shot_scales = [float(r['true_m'])/raw for r,raw in raw_rows]
    consistent = (bool(bucket_scales) and max(bucket_scales)/min(bucket_scales) <= 1.2
                  and max(shot_scales)/min(shot_scales) <= 1.25)
    if raw_rows:
        total = statistics.median(float(r['true_m'])/raw for r,raw in raw_rows)
        out['candidate_total_depth_scale'] = round(total,4)
        out['calibration_ready'] = (covered and consistent and centered and len(devices) <= 1
                                    and len(raw_rows) == len(accepted) and .5 <= total <= 2.)
        if out['calibration_ready']:
            out['suggested_scale_median_true_over_estimate'] = round(total,4)
    out['scale_note'] = (
        'Suggested TOTAL DEPTH_SCALE, using unscaled depth. Validate on separate measurements before applying.'
        if out['calibration_ready'] else
        'Do not apply a scale: require 3 independent centered measurements at each of 1/2/3/5 m, '
        'known applied scale or raw depth, one camera/lens, consistent per-range bias (within 20%) and individual scales (within 25%), '
        'and a total scale within 0.5..2.0. Legacy rows with unknown scale cannot calibrate.')
    off = [r for r in accepted if abs(float(r.get('box_cx_frac') or 0)) > .15]
    if off:
        out['off_centre_note'] = (
            f'{len(off)} off-center readings excluded from scale eligibility. The optional horizontal-only '
            f'radial diagnostic assumes HFOV={hfov:g} degrees; it is not camera-intrinsic calibration.')
    return out


def read_rows(path):
    with open(path, newline='', encoding='utf-8') as handle:
        return list(csv.DictReader(handle))


def print_report(rows, hfov):
    print(json.dumps(summarize(rows,hfov),indent=2))


def prepare_photo(source, box=None):
    """Manual coordinates refer to EXIF-oriented original pixels, before resizing."""
    from PIL import ImageOps
    from server import imaging
    image = ImageOps.exif_transpose(source).convert('RGB')
    width,height = image.size
    image.thumbnail((960,720))
    if box is not None:
        if len(box)!=4 or not all(math.isfinite(float(v)) for v in box):
            raise ValueError('Invalid manual box')
        x1,y1,x2,y2 = map(float,box)
        if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
            raise ValueError('Manual box outside the oriented original image')
        box = [x1*image.width/width,y1*image.height/height,x2*image.width/width,y2*image.height/height]
    quality,brightness,signature,reason = imaging.inspect(image)
    if reason!='accepted':
        raise ValueError('Photo rejected: '+reason)
    return imaging.enhance(image,brightness)[0],box


def run_images(hfov):
    import time
    from PIL import Image
    from server.config import Settings
    from server.analysis import Analyzer
    from server.depth import DepthEstimator, reliable_objects, select_objects
    from server.obstacles import spatialize
    settings = Settings(vision=True,semantic=False,depth_enabled=True,depth_min_interval=0)
    analyzer = Analyzer(settings)
    analyzer.warmup()
    depth = DepthEstimator(settings)
    depth.warmup()
    if not depth.status.startswith('ready'):
        depth.close()
        raise RuntimeError(depth.status)
    rows = []
    try:
        for item in read_rows(CAL/'manifest.csv'):
            row = dict(source='photo',label=item['label'],true_m=item['true_m'],
                       depth_scale=settings.depth_scale,device='photo-camera')
            try:
                manual = [float(item[k]) for k in ('x1','y1','x2','y2')] if item.get('x1') else None
                with Image.open(CAL/'images'/item['file']) as source:
                    image,box = prepare_photo(source,manual)
                if box is None:
                    _,objects,_,_ = analyzer.analyze(image,fast=True)
                    spatialize(objects,image.size)
                    hits = reliable_objects(select_objects('how far is the '+item['label'],objects))
                    if len(hits)!=1:
                        raise ValueError('Require one unambiguous detection or a manual box')
                    obj = hits[0]
                else:
                    obj = dict(label=item['label'],box=box,confidence=1.)
                    spatialize([obj],image.size)
                stamp = time.time()
                measured = depth.estimate('photo',0,image,[obj],stamp)
                if measured.get('error') or len(measured.get('objects',[]))!=1:
                    raise ValueError(measured.get('error','Ambiguous or sparse object depth'))
                o = measured['objects'][0]
                row.update(z_server_m=o['distance_m'],z_raw_m=o['distance_m_raw'],
                           p10_m=o['p10_m'],p25_m=o['p25_m'],median_box_m=o['median_all_m'],
                           spread_m=o['depth_spread_m'],confidence=o['confidence'],
                           box_cx_frac=((o['box'][0]+o['box'][2])/2)/image.width-.5,
                           image_width=image.width,image_height=image.height,
                           generation=0,captured_at=stamp,note='manual box' if box is not None else '')
            except (ValueError,OSError) as exc:
                row['note'] = str(exc)
            rows.append(row)
    finally:
        depth.close()
    with open(CAL/'photo-results.csv','w',newline='',encoding='utf-8') as handle:
        writer=csv.DictWriter(handle,fieldnames=FIELDS)
        writer.writeheader();writer.writerows(rows)
    print_report(rows,hfov)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['images','report'])
    p.add_argument('csv',nargs='?')
    p.add_argument('--hfov',type=float,default=65.)
    args=p.parse_args()
    if args.mode=='report':
        if not args.csv:p.error('report needs a results CSV')
        print_report(read_rows(args.csv),args.hfov)
    else:run_images(args.hfov)


if __name__=='__main__':
    main()

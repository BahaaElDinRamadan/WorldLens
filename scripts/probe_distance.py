"""Take one tape-measured distance reading from the LIVE phone camera and append it to calibration/phone-results.csv.

Prerequisite: the phone is connected and streaming (Start recording in the app), the object is centred in the
view, the server is running, and you have measured the distance from the phone lens to the object's nearest face.

  python scripts/probe_distance.py --url https://192.168.1.8:8000 --code ACCESS_CODE --label chair --true 2.0 --device android-...

--device defaults to the only connected device. Use --insecure for the local self-signed certificate.
Then:  python scripts/calibrate_depth.py report calibration/phone-results.csv
"""
import argparse
import csv
import sys
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'calibration/phone-results.csv'
FIELDS = ['source', 'label', 'true_m', 'z_server_m', 'p10_m', 'p25_m', 'median_box_m', 'spread_m', 'box_cx_frac', 'confidence', 'frame_age_s', 'note']


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--url', required=True)
    p.add_argument('--code', required=True)
    p.add_argument('--label', default='chair')
    p.add_argument('--true', type=float, required=True, dest='true_m', help='tape-measured metres, lens to nearest face')
    p.add_argument('--device')
    p.add_argument('--insecure', action='store_true')
    a = p.parse_args()
    with httpx.Client(base_url=a.url, verify=not a.insecure, timeout=30) as c:
        c.post('/api/login', json={'code': a.code}).raise_for_status()
        device = a.device
        if not device:
            live = [d['device'] for d in c.get('/api/devices').json() if d.get('state') in ('live', 'connected')]
            if len(live) != 1:
                sys.exit(f'pass --device; live devices: {live}')
            device = live[0]
        r = c.get(f'/api/devices/{device}/depth-probe', params={'label': a.label}).json()
    print(r)
    if not r.get('ok') or not r.get('objects'):
        sys.exit('no measurement; nothing saved')
    o = max(r['objects'], key=lambda o: o.get('confidence') or 0)
    width = (o.get('image_size') or [0])[0] or 1
    box = o['box']
    row = {'source': 'phone', 'label': a.label, 'true_m': a.true_m, 'z_server_m': o['distance_m'], 'p10_m': o['p10_m'], 'p25_m': o['p25_m'],
           'median_box_m': o['median_all_m'], 'spread_m': o['depth_spread_m'], 'box_cx_frac': round(((box[0] + box[2]) / 2) / width - .5, 3),
           'confidence': o['confidence'], 'frame_age_s': r['frame_age_at_question_s'], 'note': f"build {r['build']}"}
    OUT.parent.mkdir(exist_ok=True)
    new = not OUT.exists()
    with open(OUT, 'a', newline='', encoding='utf-8') as h:
        w = csv.DictWriter(h, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)
    err = o['distance_m'] - a.true_m
    print(f"true {a.true_m:.2f} m, server says {o['distance_m']:.1f} m -> error {err:+.2f} m ({100 * abs(err) / a.true_m:.0f}%); p25 {o['p25_m']}, p10 {o['p10_m']}")


if __name__ == '__main__':
    main()

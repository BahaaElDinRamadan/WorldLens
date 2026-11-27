"""Record one independent, centered LIVE phone measurement; never changes app settings."""
import argparse
import csv
import getpass
import math
import ssl
import sys
from pathlib import Path
import httpx

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.calibrate_depth import FIELDS
OUT=ROOT/'calibration/phone-results.csv'


def make_row(result,true_m):
    objects=result.get('objects',[])
    if not result.get('ok') or len(objects)!=1 or not math.isfinite(true_m) or true_m<=0:
        raise ValueError('No single valid measurement; nothing saved')
    o=objects[0]
    width,height=o.get('image_size') or (0,0)
    box=o['box']
    if width<=0 or height<=0 or o.get('position')!='center':
        raise ValueError('Require a centered object and valid image dimensions')
    row=dict(source='phone',label=result['label'],true_m=true_m,z_server_m=o['distance_m'],
             z_raw_m=o.get('distance_m_raw'),depth_scale=result['depth_scale'],
             p10_m=o['p10_m'],p25_m=o['p25_m'],median_box_m=o['median_all_m'],
             spread_m=o['depth_spread_m'],box_cx_frac=((box[0]+box[2])/2)/width-.5,
             confidence=o['confidence'],frame_age_s=result['frame_age_at_question_s'],
             frame_age_answer_s=result['frame_age_at_answer_s'],device=result['device'],
             generation=result['generation'],captured_at=result['captured_at'],
             image_width=width,image_height=height,note='build '+result['build'])
    if abs(row['box_cx_frac'])>.15:
        raise ValueError('Center the object more precisely before calibrating')
    return row


def append_row(path,row):
    if path.exists():
        with path.open(newline='',encoding='utf-8') as handle:
            reader=csv.DictReader(handle)
            if reader.fieldnames!=FIELDS:
                raise ValueError('Legacy CSV schema: archive it before collecting new measurements')
            for old in reader:
                if all(str(old.get(k))==str(row[k]) for k in ('device','generation','captured_at')):
                    raise ValueError('Duplicate camera frame; wait for a new frame')
    path.parent.mkdir(exist_ok=True)
    new=not path.exists()
    with path.open('a',newline='',encoding='utf-8') as handle:
        writer=csv.DictWriter(handle,fieldnames=FIELDS)
        if new:writer.writeheader()
        writer.writerow(row)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--url',required=True)
    codes=p.add_mutually_exclusive_group()
    codes.add_argument('--code')
    codes.add_argument('--code-file',type=Path)
    p.add_argument('--label',default='chair')
    p.add_argument('--true',type=float,required=True,dest='true_m')
    p.add_argument('--device')
    p.add_argument('--ca',type=Path)
    p.add_argument('--insecure',action='store_true')
    a=p.parse_args()
    if not math.isfinite(a.true_m) or a.true_m<=0:p.error('--true must be positive finite meters')
    code=a.code or (a.code_file.read_text().strip() if a.code_file else getpass.getpass('WorldLens access code: '))
    verify=False if a.insecure else ssl.create_default_context(cafile=str(a.ca)) if a.ca else True
    try:
        with httpx.Client(base_url=a.url,verify=verify,timeout=30) as c:
            c.post('/api/login',json={'code':code}).raise_for_status()
            device=a.device
            if not device:
                response=c.get('/api/devices');response.raise_for_status()
                live=[d['device'] for d in response.json() if d.get('state') in ('live','connected')]
                if len(live)!=1:raise ValueError('Pass --device when there is not exactly one live camera')
                device=live[0]
            response=c.get(f'/api/devices/{device}/depth-probe',params={'label':a.label})
            response.raise_for_status()
            result=response.json()
        row=make_row(result,a.true_m)
        append_row(OUT,row)
        error=row['z_server_m']-a.true_m
        print(f"true {a.true_m:.2f} m, estimated {row['z_server_m']:.1f} m; error {error:+.2f} m; saved {OUT}")
    except (ValueError,OSError,httpx.HTTPError) as exc:
        sys.exit(str(exc))


if __name__=='__main__':
    main()

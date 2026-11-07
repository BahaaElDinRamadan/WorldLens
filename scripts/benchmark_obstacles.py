"""Offline COCO8 detector checks; writes metrics only, never copies images."""
import json, sys, time, statistics
from pathlib import Path
from PIL import Image
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from ultralytics import YOLO
from server.obstacles import spatialize, iou, ObstacleTracker
from server.imaging import inspect
model=YOLO(str(ROOT/'models/yolov8n.pt'))
rows=[]
for path in sorted((ROOT/'datasets/coco8/images').rglob('*.jpg')):
    image=Image.open(path).convert('RGB')
    w,h=image.size
    truth=[]
    for line in (path.parents[2]/'labels'/path.parent.name/(path.stem+'.txt')).read_text().splitlines():
        cls,x,y,bw,bh=map(float,line.split())
        truth.append((int(cls),[(x-bw/2)*w,(y-bh/2)*h,(x+bw/2)*w,(y+bh/2)*h]))
    start=time.perf_counter()
    result=model(image,verbose=False,conf=.45,device='cpu')[0]
    elapsed=(time.perf_counter()-start)*1000
    matched=set();false=[];objects=[]
    for b in result.boxes:
        cls=int(b.cls.item()); box=b.xyxy[0].tolist()
        candidates=[(iou(box,tbox),i) for i,(tc,tbox) in enumerate(truth) if i not in matched and tc==cls]
        score,index=max(candidates,default=(0,-1))
        if score>=.5: matched.add(index)
        else: false.append(model.names[cls])
        objects.append(dict(label=model.names[cls],confidence=float(b.conf.item()),box=box))
    tracker=ObstacleTracker();spatialize(objects,image.size)
    tracker.update(objects,100);event=tracker.update(objects,101)
    rows.append(dict(image=path.name,detector_ms=round(elapsed,1),quality=inspect(image)[3],true_positive=len(matched),unmatched_predictions=false,missed_labels=[model.names[c] for i,(c,_) in enumerate(truth) if i not in matched],synthetic_repeated_frame_alert=event['text'] if event else None))
report=dict(dataset='COCO8 smoke test, not held-out accuracy',confidence=.45,iou=.5,median_detector_ms=round(statistics.median(r['detector_ms'] for r in rows),1),images=rows,note='Unmatched predictions are possible false positives or annotation omissions. Repeated image sequence exercises tracking, not real camera motion. Detector timing excludes OCR, embeddings, network and speech. Cold first inference included.')
out=ROOT/'docs/obstacle-benchmark.json';out.write_text(json.dumps(report,indent=2),encoding='utf-8')
print(json.dumps(report,indent=2))

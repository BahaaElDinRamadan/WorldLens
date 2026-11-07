"""Nonpersonal evaluation: same bounded local worker used by the application."""
import argparse
import io
import json
import statistics
import sys
import time
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from ultralytics import YOLO
from server.scene import SceneUnderstanding
from server.config import Settings
from server.compute import inference_device
from server.ocr import configure,read_label


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--vision',action='store_true');parser.add_argument('--model',default='smolvlm-500m');parser.add_argument('--limit',type=int,default=100);args=parser.parse_args()
    device = inference_device()
    model=YOLO(str(ROOT/'models/yolov8n.pt'))
    engine=SceneUnderstanding(Settings(detail_model=str(ROOT/'models'/args.model) if args.vision else ''))
    report={'model':args.model if args.vision else 'OCR only','model_revision':json.loads((ROOT/'models'/args.model/'source.json').read_text())['revision'] if args.model=='tinyclip' else 'a7da5b986cb59b408707209984f360a5f4ad7e47','settings':{'cpu_threads':4,'dtype':'float32','image_edge':512,'image_splitting':False,'max_new_tokens':48,'timeout_seconds':45,'device':device},'ocr':configure()[1],'samples':[],'note':'Convenience public samples plus synthetic labels; not guaranteed unseen in pretraining, not held-out accuracy. Term matching is only a smoke check. Images remain ignored.'}
    manifest=json.loads((ROOT/'docs/scene-samples.json').read_text(encoding='utf-8'))
    for case in manifest[:args.limit]:
        if 'path' not in case or case.get('exclude'):continue
        path=ROOT/case['path'];image=Image.open(path).convert('RGB');out=io.BytesIO();image.save(out,'JPEG',quality=95)
        start=time.perf_counter();pred=model(image,verbose=False,conf=.45,device=device)[0]
        objects=[dict(label=model.names[int(b.cls.item())]) for b in pred.boxes]
        detector_ms=round((time.perf_counter()-start)*1000)
        start=time.perf_counter();answer=engine.answer(case['question'],[dict(objects=objects,_image_bytes=out.getvalue())])
        row={'id':case['id'],'expected':case.get('expected'),'detector_labels':[o['label'] for o in objects],'detector_ms':detector_ms,'detailed_total_ms':round((time.perf_counter()-start)*1000),'answer':answer}
        report['samples'].append(row)
        (ROOT/'docs/scene-benchmark.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
        print(case['id'],row['detector_labels'],row['detailed_total_ms'],answer['text'],flush=True)
    # Synthetic packaging labels isolate OCR/type rules from real-image generalization.
    report['synthetic_labels']=[]
    for text in ['MINERAL WATER','EAU DE PARFUM','DEODORANT','PARACETAMOL 500 mg','BLUE BOTTLE']:
        image=Image.new('RGB',(1000,300),'white');draw=ImageDraw.Draw(image)
        font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',56)
        draw.text((30,100),text,font=font,fill='black');out=io.BytesIO();image.save(out,'JPEG')
        start=time.perf_counter();answer=SceneUnderstanding(Settings(detail_model='')).answer('What is this item?',[dict(objects=[{'label':'bottle'}],_image_bytes=out.getvalue())])
        report['synthetic_labels'].append({'printed_text':text,'elapsed_ms':round((time.perf_counter()-start)*1000),'answer':answer})
    report['median_detailed_ms']=statistics.median(row['detailed_total_ms'] for row in report['samples']) if report['samples'] else None
    (ROOT/'docs/scene-benchmark.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print('Median detailed ms',report['median_detailed_ms'],flush=True)

if __name__=='__main__':main()

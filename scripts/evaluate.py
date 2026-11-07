"""Run labelled evaluation cases against the live API; records measured values only."""
import argparse
import csv
import getpass
import json
from pathlib import Path
import statistics
import time
import httpx

def percentile(values,p):
    values=sorted(values)
    return values[min(len(values)-1,round((len(values)-1)*p))] if values else None

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('cases',type=Path,help='JSON list: image, question, expected_contains, lang, optional relevant_image_names')
    p.add_argument('--url',default='http://127.0.0.1:8000')
    p.add_argument('--output',type=Path,default=Path('evaluation-results.json'))
    p.add_argument('--mode',choices=['recent','search'],default='search')
    args=p.parse_args();cases=json.loads(args.cases.read_text(encoding='utf-8'))
    code=getpass.getpass('Server access code: ');device='eval-'+str(int(time.time()))
    timings=[];rows=[];frame_ids={}
    with httpx.Client(base_url=args.url,timeout=120) as client:
        client.post('/api/login',json={'code':code}).raise_for_status()
        for case in cases:
            name=case['image']
            if name in frame_ids:continue
            path=(args.cases.parent/name).resolve()
            with path.open('rb') as f:
                r=client.post('/api/import',params={'device':device},files={'file':(path.name,f,'image/jpeg')})
            r.raise_for_status();frame_ids[name]=r.json()['id']
        for case in cases:
            start=time.perf_counter()
            r=client.post('/api/ask',json={'device':device,'question':case['question'],'lang':case.get('lang','en'),'mode':args.mode})
            r.raise_for_status();result=r.json();elapsed=(time.perf_counter()-start)*1000;timings.append(elapsed)
            relevant={frame_ids[n] for n in case.get('relevant_image_names',[case['image']])}
            returned=set(result['frame_ids'])
            expected=case.get('expected_contains',[])
            rows.append({'question':case['question'],'answer':result['text'],'engine':result['engine'],
                'latency_ms':round(elapsed,1),'retrieval_hit_at_3':bool(relevant&returned),
                'recall_at_3':len(relevant&returned)/len(relevant),
                'keyword_check':all(w.casefold() in result['text'].casefold() for w in expected) if expected else None,
                'human_accuracy':None,'human_comment':'','frame_ids':result['frame_ids']})
    output={'device':device,'cases':len(rows),'mode':args.mode,'p50_ms':statistics.median(timings) if timings else None,
      'p95_ms':percentile(timings,.95),'hit_at_3':statistics.mean(r['retrieval_hit_at_3'] for r in rows) if rows else None,
      'note':'Keyword checks do not establish answer accuracy. Fill human_accuracy (0/1) after inspecting each source image. Imported images expire with retention.', 'results':rows}
    args.output.write_text(json.dumps(output,indent=2,ensure_ascii=False),encoding='utf-8')
    print('Wrote',args.output)

if __name__=='__main__':main()

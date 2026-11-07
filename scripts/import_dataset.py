"""Import local dataset images through the real authenticated analysis endpoint."""
import argparse
import getpass
from pathlib import Path
import time
import httpx

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('--url',default='http://127.0.0.1:8000')
    p.add_argument('--device',default='dataset')
    p.add_argument('--limit',type=int,default=8)
    args=p.parse_args()
    images=sorted(f for f in args.folder.rglob('*') if f.suffix.lower() in ('.jpg','.jpeg','.png','.webp'))[:args.limit]
    if not images:raise SystemExit('No supported images found.')
    code=getpass.getpass('Server access code: ')
    with httpx.Client(base_url=args.url,timeout=120) as client:
        response=client.post('/api/login',json={'code':code});response.raise_for_status()
        for image in images:
            start=time.perf_counter()
            with image.open('rb') as f:
                r=client.post('/api/import',params={'device':args.device},files={'file':(image.name,f,'application/octet-stream')})
            r.raise_for_status();data=r.json()
            print(image.name,'->',data['id'],f'{time.perf_counter()-start:.2f}s', [o['label'] for o in data['objects']])
    print('Open /dashboard and choose',args.device,'then Recent frames or Search memory.')

if __name__=='__main__':main()

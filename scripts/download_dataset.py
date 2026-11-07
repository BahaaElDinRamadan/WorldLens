"""Download the official COCO8 smoke-test archive; never fetch the full COCO dataset silently."""
import argparse
import io
from pathlib import Path
import zipfile
import httpx
ROOT=Path(__file__).resolve().parents[1]
URL='https://github.com/ultralytics/assets/releases/download/v0.0.0/coco8.zip'

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=ROOT/'datasets')
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    with httpx.Client(follow_redirects=True,timeout=120) as client:
        response=client.get(URL);response.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        root=args.output.resolve()
        for member in archive.infolist():
            if not (root/member.filename).resolve().is_relative_to(root):
                raise ValueError('Archive contains unsafe paths')
        archive.extractall(root)
    print('Downloaded COCO8 to',root/'coco8')
    print('8 images for plumbing tests only. Use a held-out COCO validation subset and TextVQA for evaluation.')
    print('Source:',URL)
    print('Terms: https://cocodataset.org/#termsofuse')

if __name__=='__main__':main()

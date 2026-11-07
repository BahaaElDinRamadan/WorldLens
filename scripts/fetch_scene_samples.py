"""Re-fetch reviewed convenience samples using recorded source/license metadata."""
import json
from pathlib import Path
import requests
ROOT=Path(__file__).resolve().parents[1]
if __name__=='__main__':
    rows=json.loads((ROOT/'docs/scene-samples.json').read_text(encoding='utf-8'))
    session=requests.Session();session.headers['User-Agent']='WorldLensClassroomEvaluation/1.0 (local noncommercial test)'
    for row in rows:
        if row.get('exclude'):continue
        url=row.get('download_url')
        if not url:
            response=session.get('https://commons.wikimedia.org/w/api.php',params={'action':'query','format':'json','titles':row['title'],'prop':'imageinfo','iiprop':'url','iiurlwidth':768},timeout=45)
            response.raise_for_status()
            page=next(iter(response.json()['query']['pages'].values()));url=page['imageinfo'][0]['thumburl']
        response=session.get(url,timeout=45);response.raise_for_status()
        out=ROOT/row['path'];out.parent.mkdir(parents=True,exist_ok=True);out.write_bytes(response.content)
        print(row['id'],row['license'],flush=True)

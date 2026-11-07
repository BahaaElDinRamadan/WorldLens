import sys,json,time
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from server.analysis import Analyzer
from server.config import Settings
from server import imaging
analyzer=Analyzer(Settings(data_dir=ROOT/'data',vision=True,semantic=True))
t=time.perf_counter();analyzer.warmup();print('Warmup',round(time.perf_counter()-t,2),analyzer.status,flush=True)
rows=[]
for path in sorted((ROOT/'datasets/coco8/images').rglob('*.jpg')):
 im=Image.open(path).convert('RGB');im.thumbnail((960,720));t=time.perf_counter();text,objects,combined,embedding=analyzer.analyze(im)
 rows.append({'image':path.name,'seconds':round(time.perf_counter()-t,3),'objects':[o['label'] for o in objects],'ocr':text[:120],'embedding_dimensions':len(embedding) if embedding else None})
 print(rows[-1],flush=True)
image=Image.new('RGB',(720,300),'white');d=ImageDraw.Draw(image);font=ImageFont.load_default(size=54);d.text((45,90),'EXIT ROOM 204',fill='black',font=font)
text,*_=analyzer.analyze(image);assert 'EXIT' in text and '204' in text,text
import numpy as np
chair=analyzer.encode('chair near a door')
french=analyzer.encode('une chaise près de la porte')
unrelated=analyzer.encode('a whale swimming in the ocean')
a=float(np.dot(chair,french));b=float(np.dot(chair,unrelated));assert a>b
report={'status':analyzer.status,'dataset':'COCO8 (smoke tests only)','images':rows,'synthetic_ocr':text,'semantic_cosine':{'english_french_related':a,'unrelated':b},'note':'Detection labels are observed outputs, not scored accuracy. No external VLM call performed.'}
(ROOT/'model-verification.json').write_text(json.dumps(report,indent=2))

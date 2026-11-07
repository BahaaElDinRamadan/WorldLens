"""On-demand scene descriptions with separate OCR and explicit unverified state."""
import atexit
import base64
import io
import multiprocessing
import re
import threading
import time
from pathlib import Path
from PIL import Image
from .config import ROOT
from .ocr import read_label
from .obstacles import object_summary

DETAIL_Q = re.compile(r'\b(door|mirror|window|glass|cushion|clothes|clothing|perfume|deodorant|medicine|medication|packaging|label|item)\b|what is this|what.s this|read.*text',re.I)
MEDICINE = re.compile(r'\b(medicine|medication|tablets?|capsules?|pills?|drugs?|dosage|dose|pharmacy|paracetamol|ibuprofen|aspirin|prescription)\b|\b\d+\s*(mg|mcg)\b', re.I)
PRODUCT = re.compile(r'\b(bottle|water|perfume|parfum|deodorant|antiperspirant|container)\b', re.I)
DOOR_STATES = ('open', 'closed', 'partially open', 'unknown')


def product_type(text):
    kinds=[]
    for kind, pattern in [('water',r'\b(drinking water|mineral water|spring water|purified water)\b'), ('perfume',r'\b(perfume|parfum|eau de toilette)\b'), ('deodorant',r'\b(deodorant|antiperspirant|anti-perspirant)\b')]:
        if re.search(pattern,text,re.I): kinds.append(kind)
    return kinds[0] if len(kinds)==1 else 'unknown'


def door_state(text):
    # Only accept the requested enum at the start, not an incidental word in prose.
    match=re.match(r'^\s*(?:door state\s*:\s*)?(partially open|unknown|closed|open)\b',text,re.I)
    return match.group(1).lower() if match else 'unknown'


class VisionWorker:
    """Serialize questions and replace stalled workers without blocking camera capture."""

    def __init__(self):
        self.process = None
        self.connection = None
        self.lock = threading.Lock()

    def close(self):
        if self.connection is not None:
            self.connection.close()
            self.connection = None
        if self.process is not None:
            if self.process.is_alive():
                self.process.terminate()
            self.process.join()
            self.process.close()
            self.process = None

    def request(self, payload, timeout):
        from .local_vlm import serve
        with self.lock:
            if self.process is None or not self.process.is_alive():
                self.close()
                context = multiprocessing.get_context('spawn')
                self.connection, child = context.Pipe()
                self.process = context.Process(target=serve, args=(child,), daemon=True)
                self.process.start()
                child.close()
            try:
                self.connection.send(payload)
                if not self.connection.poll(timeout):
                    raise TimeoutError('Local model exceeded its time budget')
                ok, result = self.connection.recv()
            except (EOFError, OSError) as exc:
                self.close()
                raise RuntimeError('Local vision worker unavailable') from exc
            if not ok:
                raise RuntimeError(result)
            return result


_worker = VisionWorker()
atexit.register(_worker.close)


def local_model(image_bytes, prompt, model_dir=None, timeout=45):
    request = {'model': str(model_dir or ROOT/'models/smolvlm-500m'),
               'image': base64.b64encode(image_bytes).decode('ascii'), 'prompt': prompt}
    start = time.perf_counter()
    result = _worker.request(request, timeout)
    result['total_ms'] = round((time.perf_counter()-start)*1000)
    return result


class SceneUnderstanding:
    def __init__(self, settings):
        self.settings=settings

    def answer(self, question, frames, lang='en'):
        frame=frames[0]
        image_bytes=frame.get('_image_bytes')
        if image_bytes is None:
            image_bytes=Path(frame['path']).read_bytes()
        with Image.open(io.BytesIO(image_bytes)) as original:
            ocr=read_label(original.convert('RGB'))
        text=ocr['text']
        result={'text':'','speech_lang':'en','engine':'detailed local OCR','uncertain':True,'notice':'Experimental observations; verify details. '+ocr['status'], 'door_state':'unknown','product_type':'unknown','visible_text':text,'ocr_status':ocr['status'],'detail_latency_ms':None}
        if frame.get('ts'):
            result['notice']+=' Evidence is a captured frame, not a current passage assessment.'
        label=('Visible packaging/text (OCR may be wrong): '+text+'. ') if text else 'No readable label text was found. '
        # Do not send medication questions through generative appearance inference.
        if MEDICINE.search(question+' '+text):
            result['spoken_text']='Medicine unconfirmed. Ask a pharmacist.'
            result['text']=label+'Medicine identity, strength and dosage are unconfirmed. I cannot identify medicine or recommend a dose from appearance; verify the packaging with a pharmacist or trusted person.'
            return result
        kind=product_type(text)
        result['product_type']=kind
        is_door=bool(re.search(r'\bdoor\b',question,re.I))
        prompt=("Inspect the visible door leaf, frame and gap. Start with exactly one state: open, closed, partially open, unknown. Then one short sentence describing the visible evidence. Use unknown if no door or if reflection, glass, darkness or occlusion makes the state unclear. Never declare a passage safe." if is_door else "Describe only the main visible item or scene in one short sentence. Do not identify medicine, contents of containers or people. Do not estimate distances or provide directions. Distinguish mirrors from windows only when visible evidence supports it; otherwise say unknown. Question: "+question[:500])
        raw=''
        if self.settings.detail_model:
            try:
                generated=local_model(image_bytes,prompt,Path(self.settings.detail_model))
                raw=generated['text'].strip()
                result['detail_latency_ms']=generated['total_ms']
                result['engine']='detailed local vision + OCR'
                if generated.get('assessment'):
                    result['notice']+=' '+generated['assessment']
                    result['candidate_scores']=generated.get('candidate_scores',[])
                    result['engine']='TinyCLIP candidates + OCR'
            except (RuntimeError, ValueError, OSError):
                result['notice']+=' Local vision unavailable or timed out; OCR observations retained.'
        else:
            result['notice']+=' Local vision is not enabled; benchmark before enabling.'
        if is_door:
            state=door_state(raw)
            if re.search(r'\b(mirror|reflection|transparent|unclear|cannot|no door)\b',question+' '+raw,re.I): state='unknown'
            result['spoken_text'] = 'Door state unclear.' if state == 'unknown' else f'Door appears {state}.'
            result['door_state']=state
            result['text']='Door state: '+state+'. '+('This is an unverified visual assessment. ' if state!='unknown' else 'The visible door state could not be established. ')+label+'An open door does not establish a safe passage; path safety is unconfirmed.'
        else:
            # Container content/type requires readable label evidence, never shape/color.
            if PRODUCT.search(raw+' '+question) or any(o['label']=='bottle' for o in frame['objects']):
                result['spoken_text'] = 'Contents unknown.' if kind == 'unknown' else f'Label suggests {kind}. Contents unconfirmed.'
                result['text']=label+('Label text suggests '+kind+' packaging; actual contents are unconfirmed.' if kind!='unknown' else 'Container/product type is unknown; show its readable front label. Appearance alone cannot distinguish water, perfume or deodorant.')
            else:
                # Generated text remains unverified. Do not voice route-safety claims.
                blocked=MEDICINE.search(raw) or re.search(r'\b(safe|safely|walk|cross|dosage|meters?|metres?|feet)\b',raw,re.I)
                observed = object_summary(frame['objects'])
                if raw and not blocked:
                    result['text'] = (observed + ' ' if observed else '') + 'Possible detail: ' + raw.rstrip('.') + '.'
                else:
                    result['text'] = (observed + ' I cannot confirm finer details.' if observed
                                      else 'I cannot identify the scene from this frame.')
                result['spoken_text'] = ('Possible detail: ' + raw.rstrip('.') + '.') if raw and not blocked else (observed or 'I cannot tell.')
                if not raw or blocked:
                    result['engine'] = 'object detector' if observed else 'no detailed evidence'
            if re.search(r'\b(mirror|glass|window|reflection)\b',question+' '+raw,re.I):
                result['text']+=' Reflections and transparency can mislead this model; surface type and passage safety are unconfirmed.'
        if lang!='en': result['notice']+=' Experimental detailed descriptions currently use English.'
        return result

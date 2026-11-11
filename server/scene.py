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
from .privacy import protect_bytes
from .obstacles import object_summary
from .languages import LABELS, PLACES

DETAIL_Q = re.compile(r'\b(door|porte|mirror|window|glass|cushion|clothes|clothing|perfume|deodorant|medicine|medication|packaging|label|item)\b|باب|بواب|ما هذا|ما هذه|what is this|what.s this|read.*text',re.I)
MEDICINE = re.compile(r'\b(medicine|medication|tablets?|capsules?|pills?|drugs?|dosage|dose|pharmacy|paracetamol|ibuprofen|aspirin|prescription|médicament|comprimés?|gélules?|ordonnance)\b|دواء|أدوية|حبوب|جرعة|\b\d+\s*(mg|mcg)\b', re.I)
PRODUCT = re.compile(r'\b(bottle|water|perfume|parfum|deodorant|antiperspirant|container)\b', re.I)
DOOR_STATES = ('open', 'closed', 'partially open', 'unknown')
DOOR_WORDS = re.compile(r'\bdoor\b|\bporte\b|باب|بواب', re.I)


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


def local_model(image_bytes, prompt, model_dir=None, timeout=45, face_model=None):
    image_bytes = protect_bytes(image_bytes, face_model)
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
        result={'text':'','speech_lang':lang,'engine':'detailed local OCR','uncertain':True,'notice':'Experimental observations; verify details. '+ocr['status'], 'door_state':'unknown','product_type':'unknown','visible_text':text,'ocr_status':ocr['status'],'detail_latency_ms':None}
        if frame.get('ts'):
            result['notice']+=' Evidence is a captured frame, not a current passage assessment.'
        label=({
            'en':'Visible packaging/text (OCR may be wrong): ',
            'fr':'Texte visible (la reconnaissance peut être erronée) : ',
            'ar':'النص الظاهر (قد تكون قراءته غير دقيقة): ',
        }[lang]+text+'. ') if text else {
            'en':'No readable label text was found. ',
            'fr':'Aucun texte lisible n’a été détecté. ',
            'ar':'لم يُعثر على نص واضح للقراءة. ',
        }[lang]
        # Do not send medication questions through generative appearance inference.
        if MEDICINE.search(question+' '+text):
            result['spoken_text']={
                'en':'Medicine unconfirmed. Ask a pharmacist.',
                'fr':'Médicament non confirmé. Demandez conseil à un pharmacien.',
                'ar':'لم يتم التأكد من الدواء. استشر صيدلياً.',
            }[lang]
            result['text']=label+{
                'en':'Medicine identity, strength and dosage are unconfirmed. I cannot identify medicine or recommend a dose from appearance; verify the packaging with a pharmacist or trusted person.',
                'fr':"L’identité, le dosage et la posologie du médicament ne sont pas confirmés. Je ne peux pas l’identifier ni recommander une dose à partir de son apparence ; vérifiez l’emballage avec un pharmacien ou une personne de confiance.",
                'ar':'لم يتم تأكيد هوية الدواء أو تركيزه أو جرعته. لا أستطيع تحديد الدواء أو اقتراح جرعة من مظهره؛ تحقّق من العبوة مع صيدلي أو شخص موثوق.',
            }[lang]
            return result
        kind=product_type(text)
        result['product_type']=kind
        is_door=bool(DOOR_WORDS.search(question))
        language={'en':'English','fr':'French','ar':'Arabic'}[lang]
        prompt=(
            "Inspect the visible door leaf, frame and gap. Begin with exactly one English state keyword: open, closed, partially open, or unknown. After it, give one short sentence in "+language+" describing visible evidence. Use unknown if no door or if reflection, glass, darkness or occlusion makes the state unclear. Never declare a passage safe."
            if is_door else "Describe only the main visible item or scene in one short sentence in "+language+". Do not identify medicine, contents of containers or people. Do not estimate distances or provide directions. Distinguish mirrors from windows only when visible evidence supports it; otherwise say unknown. Question: "+question[:500]
        )
        raw=''
        if self.settings.detail_model:
            try:
                generated=local_model(image_bytes,prompt,Path(self.settings.detail_model),face_model=self.settings.face_model)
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
            detector_objects=sorted(
                (obj for obj in frame.get('objects',[]) if obj.get('label') in {
                    'door','wall','doorway','door frame','door handle','window','mirror',
                }),
                key=lambda obj: obj.get('confidence') if isinstance(obj.get('confidence'),(int,float)) else 0,
                reverse=True,
            )
            wall_confidence=max(
                (obj.get('confidence') if isinstance(obj.get('confidence'),(int,float)) else 0
                 for obj in detector_objects if obj.get('label')=='wall'),
                default=0,
            )
            door_confidence=max(
                (obj.get('confidence') if isinstance(obj.get('confidence'),(int,float)) else 0
                 for obj in detector_objects if obj.get('label')=='door'),
                default=0,
            )
            disagreement=wall_confidence>=.25 and wall_confidence>door_confidence
            if disagreement:
                state='unknown'
            result['detector_objects']=[
                {'label':obj.get('label'),'confidence':obj.get('confidence'),'box':obj.get('box')}
                for obj in detector_objects[:5]
            ]
            result['detector_disagreement']=disagreement
            localized_candidates=[]
            for obj in detector_objects[:5]:
                name=LABELS.get(obj['label'],{}).get(lang,obj['label'])
                confidence=obj.get('confidence')
                localized_candidates.append(
                    f"{name} ({confidence:.2f})" if isinstance(confidence,(int,float)) else name
                )
            detector_note=(
                {
                    'en':'Unverified detector candidates: ',
                    'fr':'Candidats non confirmés du détecteur : ',
                    'ar':'توقعات الكاشف غير المؤكدة: ',
                }[lang]+', '.join(localized_candidates)+'. '
            ) if localized_candidates else ''
            state_text={
                'en': {'open':'open','closed':'closed','partially open':'partially open','unknown':'unknown'},
                'fr': {'open':'ouverte','closed':'fermée','partially open':'partiellement ouverte','unknown':'indéterminé'},
                'ar': {'open':'مفتوح','closed':'مغلق','partially open':'مفتوح جزئياً','unknown':'غير معروف'},
            }[lang][state]
            result['spoken_text']={
                'en': ('Door state unclear.' if state == 'unknown' else f'The door appears {state_text}.')+
                      ((' Detector candidates: '+', '.join(localized_candidates)+'.') if localized_candidates else ''),
                'fr': ('État de la porte indéterminé.' if state == 'unknown' else f'La porte semble {state_text}.')+
                      ((' Candidats du détecteur : '+', '.join(localized_candidates)+'.') if localized_candidates else ''),
                'ar': ('حالة الباب غير معروفة.' if state == 'unknown' else f'يبدو أن الباب {state_text}.')+
                      ((' توقعات الكاشف: '+', '.join(localized_candidates)+'.') if localized_candidates else ''),
            }[lang]
            result['door_state']=state
            result['text']={
                'en': f'Door state: {state_text}. '+('This is an unverified visual assessment. ' if state!='unknown' else 'The visible door state could not be established. ')+detector_note+label+'An open door does not establish a safe passage; path safety is unconfirmed.',
                'fr': f'État de la porte : {state_text}. '+('Cette évaluation visuelle n’est pas vérifiée. ' if state!='unknown' else 'L’état visible de la porte n’a pas pu être établi. ')+detector_note+label+'Une porte ouverte ne prouve pas que le passage est sûr.',
                'ar': f'حالة الباب: {state_text}. '+('هذا تقييم بصري غير مؤكد. ' if state!='unknown' else 'تعذر تحديد حالة الباب من الصورة. ')+detector_note+label+'الباب المفتوح لا يعني أن المرور آمن.',
            }[lang]
        else:
            # Container content/type requires readable label evidence, never shape/color.
            if PRODUCT.search(raw+' '+question) or any(o['label']=='bottle' for o in frame['objects']):
                result['spoken_text'] = 'Contents unknown.' if kind == 'unknown' else f'Label suggests {kind}. Contents unconfirmed.'
                result['text']=label+('Label text suggests '+kind+' packaging; actual contents are unconfirmed.' if kind!='unknown' else 'Container/product type is unknown; show its readable front label. Appearance alone cannot distinguish water, perfume or deodorant.')
            else:
                # Generated text remains unverified. Do not voice route-safety claims.
                blocked=MEDICINE.search(raw) or re.search(r'\b(safe|safely|walk|cross|dosage|meters?|metres?|feet|sûr|sécurité|marcher|traverser)\b|آمن|بأمان|اعبر|أمشي',raw,re.I)
                observed = object_summary(frame['objects']) if lang == 'en' else ' '.join(
                    (LABELS.get(obj['label'], {}).get(lang, obj['label'])+' '+
                     PLACES[lang].get('ahead' if obj.get('position') == 'center' else obj.get('position'), ''))
                    .strip()
                    for obj in frame['objects'][:2]
                )
                if raw and not blocked:
                    result['text'] = (observed + ' ' if observed else '') + {
                        'en':'Possible detail: ', 'fr':'Détail possible : ', 'ar':'تفصيل محتمل: ',
                    }[lang] + raw.rstrip('.') + '.'
                else:
                    result['text'] = (observed + ' '+{
                        'en':'I cannot confirm finer details.',
                        'fr':'Je ne peux pas confirmer davantage de détails.',
                        'ar':'لا أستطيع تأكيد تفاصيل إضافية.',
                    }[lang] if observed else {
                        'en':'I cannot identify the scene from this frame.',
                        'fr':'Je ne peux pas identifier la scène dans cette image.',
                        'ar':'لا أستطيع تحديد المشهد في هذه الصورة.',
                    }[lang])
                result['spoken_text'] = ({
                    'en':'Possible detail: ', 'fr':'Détail possible : ', 'ar':'تفصيل محتمل: ',
                }[lang]+raw.rstrip('.')+'.') if raw and not blocked else (observed or {
                    'en':'I cannot tell.', 'fr':'Je ne peux pas le déterminer.', 'ar':'لا أستطيع التحديد.',
                }[lang])
                if not raw or blocked:
                    result['engine'] = 'object detector' if observed else 'no detailed evidence'
            if re.search(r'\b(mirror|glass|window|reflection)\b',question+' '+raw,re.I):
                result['text']+=' Reflections and transparency can mislead this model; surface type and passage safety are unconfirmed.'
        return result

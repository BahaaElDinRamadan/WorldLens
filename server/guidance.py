import re
import time
from .languages import LABELS, PLACES, normalize, cue_text

CLASSES = LABELS.keys()
NAMES = {normalize(name):label for label,names in LABELS.items() for name in names.values()}
for label,names in LABELS.items():
    for lang in ('en','fr'):
        name = normalize(names[lang])
        NAMES.setdefault(name + ('es' if lang=='en' and name.endswith(('s','ch','sh','x')) else 's'),label)
ALIASES = {'tv':'television|television set|t v|télé|تلفاز|تليفزيون','remote':'tv remote|remote control',
    'couch':'sofa|كنبة|كنباية','dining table':'table','cell phone':'phone|mobile phone|تلفون',
    'refrigerator':'fridge|frigo','potted plant':'plant','person':'people|man|woman|someone|ناس',
    'door':'porte|باب|بواب','stairs':'staircase|step|steps|escalier|درج|درجات',
    'wall':'mur|حيط|جدار','curb':'bordure|رصيف','railing':'handrail|rampe|درابزين',
    'chair':'seat','mouse':'mice','knife':'knives','bed':'تخت','laptop':'لابتوب|كمبيوتر محمول'}
for label,aliases in ALIASES.items():
    for name in aliases.split('|'): NAMES[normalize(name)] = label
# Exact detector class names take precedence over broad aliases such as stairs/steps.
for label in CLASSES:
    NAMES[normalize(label)] = label
OBJECT_NAME = re.compile(r'\b(?:'+'|'.join(map(re.escape,sorted(NAMES,key=len,reverse=True)))+r')\b')
LOCATION = re.compile(r'\b(where|find|locate|looking for|guide|sit|seat|which direction|ou|trouv\w*|cherch\w*|localis\w*|asseoir|اين|وين|فين|ابحث|اجد|لاقي|بلاقي|اقعد|اجلس)\b')
ASSISTANCE_MESSAGES = {
    'en': {
        'disconnected': 'Camera disconnected. Obstacle assistance is unavailable.',
        'unavailable': 'Object detector unavailable. Obstacle assistance is unavailable.',
        'waiting': 'Camera analysis is delayed. No current obstacle warning can be confirmed.',
        'blur': 'The camera view is blurred or unusable. Hold the camera steady.',
        'exposure': 'The camera view is too dark or bright to analyze.',
        'error': 'Frame analysis failed. Obstacle assistance is temporarily unavailable.',
    },
    'fr': {
        'disconnected': 'Caméra déconnectée. L’aide à la détection des obstacles est indisponible.',
        'unavailable': 'Détecteur d’objets indisponible. L’aide aux obstacles est indisponible.',
        'waiting': 'L’analyse de la caméra est retardée. Aucun avertissement actuel ne peut être confirmé.',
        'blur': 'L’image est floue ou inexploitable. Stabilisez la caméra.',
        'exposure': 'L’image est trop sombre ou trop claire pour être analysée.',
        'error': 'Échec de l’analyse de l’image. L’aide aux obstacles est temporairement indisponible.',
    },
    'ar': {
        'disconnected': 'الكاميرا غير متصلة. مساعدة اكتشاف العوائق غير متاحة.',
        'unavailable': 'كاشف الأجسام غير متاح. مساعدة اكتشاف العوائق غير متاحة.',
        'waiting': 'تحليل الكاميرا متأخر. لا يمكن تأكيد تحذير حالي من العوائق.',
        'blur': 'الصورة ضبابية أو غير صالحة للتحليل. ثبّت الكاميرا.',
        'exposure': 'الصورة شديدة الظلام أو السطوع ولا يمكن تحليلها.',
        'error': 'فشل تحليل الصورة. مساعدة اكتشاف العوائق غير متاحة مؤقتاً.',
    },
}


def assistance_text(state, lang, detail=None):
    messages = ASSISTANCE_MESSAGES[lang]
    if state == 'unusable' and detail in ('blur', 'exposure'):
        return messages[detail]
    return messages.get(state, messages['error'])

def target_for(question):
    text = normalize(question)
    intent = LOCATION.search(text)
    if not intent: return None
    match = OBJECT_NAME.search(text,intent.start()) or OBJECT_NAME.search(text)
    if match: return NAMES[match.group()]
    return 'chair' if re.search(r'\b(sit|asseoir|اقعد|اجلس)\b',text) else None

def direction(obj):
    return {'left':'left','right':'right','center':'ahead'}.get(obj.get('position'),'in view')

def camera_turn(recorded_heading,side,current_heading):
    delta = (recorded_heading-current_heading+180)%360-180
    if abs(delta)>12: return 'Turn the camera right.' if delta>0 else 'Turn the camera left.'
    return f'Scan slightly {side}.' if side in ('left','right') else 'Hold the camera there.'

def locate(service,data,target):
    now=time.time()
    lower=max(now-service.settings.keep_minutes*60,data.since or 0)
    frame=service.db.last_detection(data.device,target,lower,min(now,data.until or now))
    st=service.devices.get(data.device,{})
    live=bool(frame and data.mode=='live' and st.get('state') in ('connected','live')
              and now-st.get('last_seen',0)<3 and now-frame['ts']<3 and frame['ts']==st.get('analyzed_at')
              and st.get('quality') not in ('blur','exposure','analysis error'))
    lang=data.lang
    name=LABELS[target][lang]
    if frame:
        obj=max((o for o in frame['objects'] if o['label']==target),key=lambda o:o.get('area_ratio',0))
        if live and obj.get('view_heading') is not None and st.get('heading') is not None and abs((obj['view_heading']-st['heading']+180)%360-180)>12:
            live=False
        place=direction(obj)
        age=max(1,round(now-frame['ts']))
        side=PLACES.get(lang,{}).get(place,place)
        if live: words=f'{name.capitalize()} {side}.'
        elif lang=='fr': words=f'Dernière observation : {name} {side}, il y a {age} secondes.'
        elif lang=='ar': words=f'آخر ظهور: {name} {side} قبل {age} ثانية.'
        else:
            when=f'{age} seconds ago' if age<60 else f'{max(1,round(age/60))} minutes ago'
            words=f'{name.capitalize()} last seen {place}, {when}.'
    else:
        detector_failed=service.analyzer.status.get('objects','').startswith(
            ('unavailable','disabled','detection error')
        )
        if detector_failed:
            words={
                'en':f'The object detector is unavailable, so I cannot confirm whether a {name} is present.',
                'fr':f'Le détecteur d’objets est indisponible ; je ne peux pas confirmer la présence de {name}.',
                'ar':f'كاشف الأجسام غير متاح، لذلك لا أستطيع تأكيد وجود {name}.',
            }[lang]
        elif data.mode == 'live':
            words={
                'en':f'I cannot confirm a recent location for {name}; the view may be stale and detection can miss objects.',
                'fr':f'Je ne peux pas confirmer la position récente de {name} ; l’image peut être ancienne et la détection peut manquer des objets.',
                'ar':f'لا أستطيع تأكيد موقع حديث لـ{name}؛ فقد تكون الصورة قديمة وقد لا يكتشف النظام بعض الأشياء.',
            }[lang]
        else:
            words={
                'en':f'No recent detection of {name} in the selected frames; this does not confirm that it is absent.',
                'fr':f'Aucune détection récente de {name} dans les images choisies ; cela ne confirme pas son absence.',
                'ar':f'لم يُكتشف {name} مؤخراً في الصور المحددة؛ وهذا لا يؤكد عدم وجوده.',
            }[lang]
    if data.mode=='live':
        st.pop('object_guide',None)
        if live and place in ('left','right') and target!='person':
            words+=' '+cue_text(f'Turn the camera {place}.',lang)
        if (frame and age<=60 and st.get('state')=='live' and now-st.get('last_seen',0)<2
            # The current camera session, USB/HTTP or WebRTC: unplugged on Wi-Fi the phone streams
            # over WebRTC, and checking only USB sessions silently dropped every turn cue.
            and obj.get('pose_session') and obj['pose_session']==service.camera_session(data.device)
            and st.get('heading') is not None and not (live and place=='ahead')):
            cue=camera_turn(obj['view_heading'],obj.get('position'),st['heading'])
            if not live:
                translated=cue_text(cue,lang)
                words={'en':'From the same spot, ','fr':'Depuis le même endroit, ','ar':'من نفس المكان، '}[lang]+translated[0].lower()+translated[1:]
            st['object_guide']=dict(target=target,heading=obj['view_heading'],side=obj.get('position'),last=cue,changed=now,expires=min(now+60,frame['ts']+60))
        elif not live: words+=' '+cue_text('Scan slowly.',lang)
    return dict(text=words,speech_lang=lang,engine='live detection' if live else 'visual memory',uncertain=not live,notice='Directions are relative to the camera at capture time.'), [frame] if frame else []

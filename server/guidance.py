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
    'chair':'seat','mouse':'mice','knife':'knives','bed':'تخت','laptop':'لابتوب|كمبيوتر محمول'}
for label,aliases in ALIASES.items():
    for name in aliases.split('|'): NAMES[normalize(name)] = label
OBJECT_NAME = re.compile(r'\b(?:'+'|'.join(map(re.escape,sorted(NAMES,key=len,reverse=True)))+r')\b')
LOCATION = re.compile(r'\b(where|find|locate|looking for|guide|sit|seat|which direction|ou|trouv\w*|cherch\w*|localis\w*|asseoir|اين|وين|فين|ابحث|اجد|لاقي|بلاقي|اقعد|اجلس)\b')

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
        words={'en':f'No recent {name} sighting.', 'fr':f'Aucune observation récente : {name}.','ar':f'لم أرَ {name} مؤخراً.'}[lang]
    if data.mode=='live':
        st.pop('object_guide',None)
        if live and place in ('left','right') and target!='person':
            words+=' '+cue_text(f'Turn the camera {place}.',lang)
        if (frame and age<=60 and st.get('state')=='live' and now-st.get('last_seen',0)<2
            and obj.get('pose_session') and obj['pose_session']==service.usb_sessions.get(data.device)
            and st.get('heading') is not None and not (live and place=='ahead')):
            cue=camera_turn(obj['view_heading'],obj.get('position'),st['heading'])
            if not live:
                translated=cue_text(cue,lang)
                words={'en':'From the same spot, ','fr':'Depuis le même endroit, ','ar':'من نفس المكان، '}[lang]+translated[0].lower()+translated[1:]
            st['object_guide']=dict(target=target,heading=obj['view_heading'],side=obj.get('position'),last=cue,changed=now,expires=min(now+60,frame['ts']+60))
        elif not live: words+=' '+cue_text('Scan slowly.',lang)
    return dict(text=words,speech_lang=lang,engine='live detection' if live else 'visual memory',uncertain=not live,notice='Directions are relative to the camera at capture time.'), [frame] if frame else []

"""French and Arabic names for the detector's canonical COCO labels."""
import re
import unicodedata

ROWS = """person|personne|شخص
bicycle|vélo|دراجة
car|voiture|سيارة
motorcycle|moto|دراجة نارية
airplane|avion|طائرة
bus|bus|حافلة
train|train|قطار
truck|camion|شاحنة
boat|bateau|قارب
traffic light|feu de circulation|إشارة مرور
fire hydrant|borne incendie|صنبور إطفاء
stop sign|panneau stop|إشارة توقف
parking meter|parcmètre|عداد موقف
bench|banc|مقعد حديقة
bird|oiseau|طائر
cat|chat|قط
dog|chien|كلب
horse|cheval|حصان
sheep|mouton|خروف
cow|vache|بقرة
elephant|éléphant|فيل
bear|ours|دب
zebra|zèbre|حمار وحشي
giraffe|girafe|زرافة
backpack|sac à dos|حقيبة ظهر
umbrella|parapluie|مظلة
handbag|sac à main|حقيبة يد
tie|cravate|ربطة عنق
suitcase|valise|حقيبة سفر
frisbee|frisbee|قرص طائر
skis|skis|زلاجات
snowboard|planche de snowboard|لوح تزلج ثلجي
sports ball|ballon|كرة
kite|cerf-volant|طائرة ورقية
baseball bat|batte de baseball|مضرب بيسبول
baseball glove|gant de baseball|قفاز بيسبول
skateboard|skateboard|لوح تزلج
surfboard|planche de surf|لوح ركوب الأمواج
tennis racket|raquette de tennis|مضرب تنس
bottle|bouteille|زجاجة
wine glass|verre à vin|كأس نبيذ
cup|tasse|كوب
fork|fourchette|شوكة
knife|couteau|سكين
spoon|cuillère|ملعقة
bowl|bol|وعاء
banana|banane|موزة
apple|pomme|تفاحة
sandwich|sandwich|شطيرة
orange|orange|برتقالة
broccoli|brocoli|بروكلي
carrot|carotte|جزرة
hot dog|hot-dog|هوت دوغ
pizza|pizza|بيتزا
donut|beignet|دونات
cake|gâteau|كعكة
chair|chaise|كرسي
couch|canapé|أريكة
potted plant|plante en pot|نبتة
bed|lit|سرير
dining table|table|طاولة
toilet|toilettes|مرحاض
tv|télévision|تلفزيون
laptop|ordinateur portable|حاسوب محمول
mouse|souris|فأرة
remote|télécommande|جهاز تحكم
keyboard|clavier|لوحة مفاتيح
cell phone|téléphone|هاتف
microwave|micro-ondes|ميكروويف
oven|four|فرن
toaster|grille-pain|محمصة
sink|évier|مغسلة
refrigerator|réfrigérateur|ثلاجة
book|livre|كتاب
clock|horloge|ساعة
vase|vase|مزهرية
scissors|ciseaux|مقص
teddy bear|ours en peluche|دبدوب
hair drier|sèche-cheveux|مجفف شعر
toothbrush|brosse à dents|فرشاة أسنان"""

LABELS = {en: {'en': en, 'fr': fr, 'ar': ar} for en,fr,ar in (row.split('|') for row in ROWS.splitlines())}
PLACES = {'fr': {'left':'à gauche','right':'à droite','ahead':'devant','in view':'en vue'},
          'ar': {'left':'على اليسار','right':'على اليمين','ahead':'أمامك','in view':'في الصورة'}}
TURNS = {'Turn the camera right.': ('Tournez la caméra à droite.', 'وجّه الكاميرا إلى اليمين.'),
         'Turn the camera left.': ('Tournez la caméra à gauche.', 'وجّه الكاميرا إلى اليسار.'),
         'Scan slightly left.': ('Balayez légèrement à gauche.', 'وجّه الكاميرا قليلاً إلى اليسار.'),
         'Scan slightly right.': ('Balayez légèrement à droite.', 'وجّه الكاميرا قليلاً إلى اليمين.'),
         'Hold the camera there.': ('Gardez la caméra ici.', 'ثبّت الكاميرا هنا.'),
         'Scan slowly.': ('Balayez lentement.', 'حرّك الكاميرا ببطء.')}

def normalize(text):
    text = ''.join(c for c in unicodedata.normalize('NFD',text.casefold()) if not unicodedata.combining(c))
    text = re.sub(r'[^\w]+',' ',text.replace('ـ','')).strip()
    return re.sub(r'\bال(?=[ء-ي])','',text)

def cue_text(text, lang):
    if lang == 'en': return text
    if text in TURNS: return TURNS[text][lang == 'ar']
    name, _, side = text.rstrip('.').lower().rpartition(' ')
    if name in LABELS and side in PLACES[lang]:
        return LABELS[name][lang]+' '+PLACES[lang][side]+'.'
    return text

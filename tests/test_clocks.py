"""Clock routing, privacy and response validation without Gemma inference."""
import io
import json
import time
from types import SimpleNamespace
import pytest
from PIL import Image,ImageDraw
from server.config import Settings
from server.assistant import Assistant,_request_vision
from server.clocks import wants_clock,valid_time,read_clock
from server.details import protect_frame,crop_view
from server.privacy import PrivacyError
from server.preview import RawImage
from test_depth import connected


def frame():
    out=io.BytesIO()
    Image.new('RGB',(800,600),'white').save(out,'JPEG')
    return dict(_image_bytes=out.getvalue(),ts=time.time(),id='capture-1',device='phone',generation=3,
                objects=[dict(label='clock',confidence=.9,position='center',box=[300,200,500,400])])


def parsed(value='07:35',kind='analog',**changes):
    return dict(clock_type=kind,readable=True,visible_time=value,evidence_source='image',uncertain=False,**changes)


@pytest.fixture
def settings():
    return Settings(vlm_base='http://127.0.0.1:11434/v1',vlm_model='gemma3:4b',detail_model='')


@pytest.fixture(autouse=True)
def privacy_stub(monkeypatch):
    monkeypatch.setattr('server.details.protect_bytes',lambda raw,*args:raw)


@pytest.mark.parametrize('question',[
    'Read the time on this analog watch.', 'What time does this digital watch show?',
    'What time is it?', 'Read this clock.', 'Quelle heure indique cette montre ?',
    'كم الساعة؟'])
def test_clock_intents(question):
    assert wants_clock(question)


@pytest.mark.parametrize('value,expected',[
    ('00:07','00:07'),('7:35','07:35'),('23:59:59','23:59:59'),('12:05 PM','12:05 PM'),
    ('99:99',None),('24:00',None),('12:60',None),('00:05 AM',None),('system time 07:35',None),
    (None,None),('07:35 yesterday',None)])
def test_time_values(value,expected):
    assert valid_time(value)==expected


@pytest.mark.parametrize('value',['01:07','03:15','06:30','09:45','10:10','11:58'])
def test_analog_uses_gemma_and_never_ocr(settings,monkeypatch,value):
    monkeypatch.setattr('server.assistant._request_vision',lambda *args,**kwargs:parsed(value))
    monkeypatch.setattr('server.assistant.read_label',lambda *args,**kwargs:pytest.fail('Analog OCR'))
    result=Assistant(settings).answer('Read the time on this analog watch.',[frame()],'en')
    assert result['visible_time']==value and result['engine']=='Gemma clock reading'
    assert result['clock_frame']['id']=='capture-1'


@pytest.mark.parametrize('reply',[
    parsed('99:99'),parsed('07:35')|{'readable':False},parsed('07:35')|{'uncertain':True},
    parsed('07:35')|{'evidence_source':'system'},parsed('07:35')|{'clock_type':'unknown'},
    {'answer':'The current system time is 17:42.','uncertain':False},
])
def test_invalid_or_unreadable_time_never_published(settings,reply):
    result=read_clock(settings,'What time is shown?',[frame()],'en',lambda *args:reply,lambda *args:None,True)
    assert result['visible_time'] is None and result['uncertain']


def test_digital_uses_ocr_as_support_and_abstains_on_conflict(settings):
    requests=[]
    def vision(*args):
        requests.append(args)
        return parsed('07:35','digital')
    def ocr(*args,**kwargs):return dict(text='07:35',confidence=93)
    result=read_clock(settings,'Read this digital watch.',[frame()],'en',vision,ocr,True)
    assert result['visible_time']=='07:35' and len(requests)==2
    result=read_clock(settings,'Read this digital watch.',[frame()],'en',vision,
                      lambda *a,**kw:dict(text='10:10',confidence=95),True)
    assert result['visible_time'] is None


def test_missing_ocr_does_not_replace_gemma_but_is_uncertain(settings):
    result=read_clock(settings,'Read this watch.',[frame()],'en',lambda *a:parsed('07:35','digital'),
                      lambda *a,**kw:dict(text='',confidence=0),True)
    assert result['visible_time']=='07:35' and result['uncertain']


def test_full_frame_privacy_precedes_crop(settings,monkeypatch):
    calls=[]
    def protect(raw,*args):
        source=Image.open(io.BytesIO(raw)).convert('RGB')
        assert source.size==(800,600)
        ImageDraw.Draw(source).rectangle((300,220,350,260),fill='black')
        out=io.BytesIO();source.save(out,'JPEG')
        calls.append(True);return out.getvalue()
    monkeypatch.setattr('server.details.protect_bytes',protect)
    seen=[]
    def request(s,q,frames,prompt):
        view=frames[0]['_protected_view'];image=Image.open(io.BytesIO(view.jpeg))
        x,y=325-view.region[0],240-view.region[1]
        assert max(image.getpixel((x,y)))<20
        seen.append(view)
        return parsed()
    result=read_clock(settings,'Read the watch.',[frame()],'en',request,lambda *a:None,True)
    assert result['visible_time']=='07:35' and len(calls)==1 and seen


def test_privacy_failure_never_reaches_gemma(settings,monkeypatch):
    def fail(*args):raise PrivacyError('test')
    monkeypatch.setattr('server.details.protect_bytes',fail)
    result=read_clock(settings,'Read the watch.',[frame()],'en',
                      lambda *args:pytest.fail('Unprotected image sent'),lambda *a:None,True)
    assert result['visible_time'] is None


@pytest.mark.parametrize('coords',[[0,0,1.1,1],[float('nan'),0,1,1],[.5,.5,.4,.4],[0,0,.001,.001]])
def test_invalid_localized_crops_fail_closed(settings,coords):
    f=frame();f['objects']=[]
    result=read_clock(settings,'Read the watch.',[f],'en',
                     lambda *a:dict(clock_box=coords,uncertain=False),lambda *a:None,True)
    assert result['visible_time'] is None


def test_multiple_clocks_ask_clarification(settings):
    f=frame();f['objects']*=2
    result=read_clock(settings,'Read this clock.',[f],'en',lambda *a:pytest.fail('Ambiguous'),lambda *a:None,True)
    assert result['uncertain'] and 'Which' in result['text']


def test_request_keeps_detail_resolution_and_uses_protected_view(settings,monkeypatch):
    observed={}
    class Response:
        def raise_for_status(self):pass
        def json(self):return {'message':{'content':'{"answer":"ok","uncertain":false}'},'done_reason':'stop'}
    class Client:
        def __init__(self,**kw):pass
        def __enter__(self):return self
        def __exit__(self,*a):pass
        def post(self,url,headers,json):observed.update(json);return Response()
    monkeypatch.setattr('server.assistant.httpx.Client',Client)
    monkeypatch.setattr('server.assistant.protect_bytes',lambda raw,*a:raw)
    _request_vision(settings,'Detail',[frame()],'test')
    import base64
    sent=Image.open(io.BytesIO(base64.b64decode(observed['messages'][1]['images'][0])))
    assert sent.size==(800,600)


def test_live_clock_rejects_session_change_without_db_image_lookup(connected,monkeypatch):
    client,service=connected
    service.latest['phone']=(RawImage(Image.new('RGB',(800,600),'white')),time.time())
    def answer(*args):
        service.generation['phone']=1
        return dict(text='07:35',visible_time='07:35',uncertain=False)
    monkeypatch.setattr(service.assistant,'answer',answer)
    response=client.post('/api/ask',json={'device':'phone','question':'Read the time on this watch.'})
    assert response.status_code==409


def test_detailed_snapshot_does_not_borrow_another_frames_boxes(connected):
    client,service=connected
    now=time.time()
    service.latest['phone']=(RawImage(Image.new('RGB',(800,600))),now)
    data=SimpleNamespace(device='phone',since=None,until=None)
    snapshot=service.detailed_frame(data,0)
    assert snapshot['objects']==[] and snapshot['ts']==now and snapshot['generation']==0


@pytest.mark.parametrize('angle',[0,90,180,270])
def test_protected_orientation_and_crop_coordinates(settings,monkeypatch,angle):
    # Full-frame protection orients EXIF before any region is applied.
    from PIL import ImageOps
    def orient(raw,*args):
        with Image.open(io.BytesIO(raw)) as image:
            image=ImageOps.exif_transpose(image)
            out=io.BytesIO();image.save(out,'JPEG');return out.getvalue()
    monkeypatch.setattr('server.details.protect_bytes',orient)
    image=Image.new('RGB',(800,600),'white')
    tag={0:1,90:6,180:3,270:8}[angle]
    image.getexif()[274]=tag
    out=io.BytesIO();image.save(out,'JPEG',exif=image.getexif())
    f=frame();f['_image_bytes']=out.getvalue()
    view=protect_frame(f,settings)
    assert view.source_size==((600,800) if angle in (90,270) else (800,600))
    cropped=crop_view(view,[100,100,300,300])
    assert cropped.region==(76,76,324,324)


def test_slow_persistence_cannot_send_expired_clock(connected,monkeypatch):
    client,service=connected
    service.latest['phone']=(RawImage(Image.new('RGB',(800,600))),time.time())
    monkeypatch.setattr(service.assistant,'answer',lambda *a:dict(text='07:35',visible_time='07:35',uncertain=False))
    def log(*args):service.devices['phone']['last_seen']=time.time()-8
    monkeypatch.setattr(service.db,'log_question',log)
    result=client.post('/api/ask',json={'device':'phone','question':'Read this clock.'})
    assert result.status_code==409


def test_high_resolution_rgb_uses_existing_quality_and_detector_preprocessing(settings,monkeypatch):
    from server.privacy import ProtectedImage
    source=Image.new('RGB',(960,720),(30,40,50))
    enhanced=Image.new('RGB',source.size,(100,110,120))
    calls=[]
    class Filter:
        def protect(self,original,**kwargs):
            assert original is source and kwargs['detector_image'] is enhanced
            out=io.BytesIO();original.save(out,'JPEG')
            calls.append(True)
            return ProtectedImage(out.getvalue(),(),0)
    monkeypatch.setattr('server.details.get_privacy',lambda *args:Filter())
    monkeypatch.setattr('server.imaging.inspect',lambda im:(100,30,None,'accepted'))
    monkeypatch.setattr('server.imaging.enhance',lambda im,b:(enhanced,True))
    view=protect_frame({'_image_rgb':source},settings)
    assert calls and view.source_size==(960,720)
    assert Image.open(io.BytesIO(view.jpeg)).getpixel((0,0))[0]<40


def test_rejected_raw_detail_frame_is_never_filtered_or_sent(settings,monkeypatch):
    monkeypatch.setattr('server.imaging.inspect',lambda im:(0,120,None,'blur'))
    monkeypatch.setattr('server.details.get_privacy',lambda *args:object())
    f=frame();f['_image_rgb']=Image.new('RGB',(960,720))
    result=read_clock(settings,'Read this watch.',[f],'en',
                      lambda *args:pytest.fail('Rejected raw frame sent'),lambda *a:None,True)
    assert result['visible_time'] is None and result['uncertain']

import asyncio
import io
import json
import socket
import threading
import time
from pathlib import Path

import httpx
import numpy as np
import pytest
from PIL import Image
from fastapi.testclient import TestClient
from aiortc import RTCPeerConnection, RTCConfiguration, RTCSessionDescription, VideoStreamTrack
from av import VideoFrame
import uvicorn

from server.config import Settings
from server.main import create_app
from server.database import Database
from server.analysis import Analyzer
from server.assistant import Assistant, UNCERTAIN, policy_reply
from server.retrieval import retrieve
from server import imaging

@pytest.fixture
def app(tmp_path,monkeypatch):
    def warmup(self):
        self.status={'ocr':'test stub','objects':'test stub','search':'keyword fallback'}
    monkeypatch.setattr(Analyzer,'warmup',warmup)
    monkeypatch.setattr(Analyzer,'analyze',lambda self,img,**kwargs: ('EXIT DOOR',[{'label':'chair','confidence':.9,'box':[0,0,10,10]}],'EXIT DOOR chair',None))
    from server.testing import isolated_database
    # Real model loading (depth worker, Whisper/Gemma warm-ups from .env) is kept out of these API tests.
    monkeypatch.setenv('WARM_SPEECH','false')
    monkeypatch.setenv('WARM_VISION','false')
    settings = Settings(data_dir=tmp_path,token='test-secret',vision=False,semantic=False,vlm_base='',vlm_model='',depth_enabled=False)
    with isolated_database(settings):
        yield create_app(settings)

@pytest.fixture
def client(app):
    with TestClient(app) as c:
        assert c.post('/api/login',json={'code':'test-secret'}).status_code==200
        for _ in range(100):
            if c.get('/api/status').json()['ready']:break
            time.sleep(.01)
        yield c

def png():
    rng=np.random.default_rng(9)
    image=Image.fromarray(rng.integers(20,230,(80,80,3),dtype=np.uint8))
    out=io.BytesIO();image.save(out,'PNG');return out.getvalue()

def imported(client,device='test-device'):
    result=client.post('/api/import',params={'device':device},files={'file':('test.png',png(),'image/png')})
    assert result.status_code==200,result.text
    return result.json()

def test_auth_required_and_static_ui(app):
    with TestClient(app) as c:
        assert c.get('/').status_code==200
        assert c.get('/dashboard').status_code==200
        assert c.get('/api/status').status_code==401
        assert c.post('/api/login',json={'code':'wrong'}).status_code==401

def test_session_cookie_is_not_access_code(client):
    assert client.cookies['worldlens']!='test-secret'
    assert client.get('/api/status').status_code==200
    client.post('/api/logout')
    assert client.get('/api/status').status_code==401

def test_cross_origin_write_rejected(client):
    assert client.post('/api/login',json={'code':'test-secret'},headers={'origin':'https://other.example'}).status_code==403

def test_login_throttling(app):
    with TestClient(app) as c:
        for _ in range(10):assert c.post('/api/login',json={'code':'wrong'}).status_code==401
        assert c.post('/api/login',json={'code':'wrong'}).status_code==429

def test_import_search_and_evidence(client):
    f=imported(client)
    assert f['ocr']=='EXIT DOOR'
    assert 'path' not in f and 'embedding' not in f
    assert client.get(f['image_url']).headers['content-type']=='image/jpeg'
    rows=client.get('/api/frames',params={'device':'test-device','q':'door'}).json()
    assert rows[0]['id']==f['id']

def test_devices_do_not_mix(client):
    a=imported(client,'alice');b=imported(client,'bob')
    rows=client.get('/api/frames',params={'device':'alice'}).json()
    assert [r['id'] for r in rows]==[a['id']]
    answer=client.post('/api/ask',json={'device':'alice','question':'What text?','mode':'recent'}).json()
    assert answer['frame_ids']==[a['id']] and b['id'] not in answer['frame_ids']

def test_stale_or_dataset_frame_is_not_live(client):
    imported(client)
    result=client.post('/api/ask',json={'device':'test-device','question':'What is here?','mode':'live'}).json()
    assert result['frame_ids']==[] and result['uncertain']

def test_answer_logs_and_delete(client):
    f=imported(client)
    answer=client.post('/api/ask',json={'device':'test-device','question':'Read the sign','mode':'recent','lang':'fr'}).json()
    assert answer['engine']=='local OCR' and answer['uncertain']
    assert answer['speech_lang']=='fr' and 'EXIT DOOR' in answer['text']
    history=client.get('/api/questions?device=test-device').json()
    assert history[0]['frame_ids']==[f['id']]
    assert client.delete('/api/devices/test-device/history').status_code==200
    assert client.get('/api/questions?device=test-device').json()==[]
    assert client.get(f['image_url']).status_code==404

def test_unmatched_search_is_uncertain(client):
    imported(client)
    response=client.post('/api/ask',json={'device':'test-device','question':'elephant submarine','mode':'search'}).json()
    assert not response['frame_ids'] and response['uncertain']

def test_time_filter(client):
    imported(client)
    assert client.get('/api/frames',params={'device':'test-device','until':1}).json()==[]
    assert client.post('/api/ask',json={'device':'test-device','question':'test','since':20,'until':10}).status_code==422

def test_invalid_upload_and_device(client):
    assert client.post('/api/import',files={'file':('x.png',b'not an image','image/png')}).status_code==400
    assert client.post('/api/import',params={'device':'../../escape'},files={'file':('x.png',png(),'image/png')}).status_code==422
    assert client.post('/api/ask',json={'device':'x','question':'   '}).status_code==422

@pytest.mark.parametrize('lang,q',[('en','Is it safe to cross?'),('fr','Puis-je traverser la route?'),('ar','هل الطريق آمن؟'),('en','Who is this person?')])
def test_policy_gate(lang,q):
    assert policy_reply(q,lang)

def test_bad_quality_and_duplicate_detection():
    flat=Image.new('RGB',(80,80),'black')
    assert imaging.inspect(flat)[3]=='exposure'
    gray=Image.new('RGB',(80,80),(120,120,120))
    assert imaging.inspect(gray)[3]=='blur'
    image=Image.open(io.BytesIO(png()))
    _,_,sig,reason=imaging.inspect(image)
    assert reason=='accepted' and not imaging.changed(sig,sig)

def test_retention_removes_files_and_questions(client,app):
    f=imported(client)
    client.post('/api/ask',json={'device':'test-device','question':'text','mode':'recent'})
    db=app.state.service.db
    path=Path(db.frame(f['id'])['path'])
    with db.connect() as con:
        con.execute('UPDATE frames SET ts=0');con.execute('UPDATE questions SET ts=0')
    assert db.purge(30,100)==1
    assert not path.exists() and db.questions('test-device')==[]

def test_remote_ai_requires_optin(tmp_path):
    settings=Settings(data_dir=tmp_path,vlm_base='https://example.com/v1',vlm_model='model',allow_remote=False)
    assert Assistant(settings).configuration().startswith('remote AI disabled')

@pytest.mark.parametrize('content',[json.dumps({'answer':'It is safe to cross','uncertain':False}),'{bad json}',json.dumps({'answer':'A chair','uncertain':'false'})])
def test_model_output_guard(tmp_path,monkeypatch,content):
    settings=Settings(data_dir=tmp_path,vlm_base='http://localhost:11434/v1',vlm_model='model')
    image=tmp_path/'x.jpg';Image.new('RGB',(10,10),'white').save(image)
    response=httpx.Response(200,json={'choices':[{'message':{'content':content}}]},request=httpx.Request('POST','http://localhost'))
    monkeypatch.setattr(httpx.Client,'post',lambda *args,**kwargs:response)
    result=Assistant(settings).answer('What is here?',[{'id':'x','ts':time.time(),'path':str(image),'ocr':'','objects':[]}],'en')
    assert result['uncertain'] and 'safe to cross' not in result['text']

class PatternVideo(VideoStreamTrack):
    async def recv(self):
        pts,time_base=await self.next_timestamp()
        rng=np.random.default_rng(7)
        frame=VideoFrame.from_ndarray(rng.integers(20,230,(240,320,3),dtype=np.uint8),format='rgb24')
        frame.pts=pts;frame.time_base=time_base
        return frame

def test_real_webrtc_video_ingestion(app,monkeypatch):
    # Loopback-only host candidates avoid interface discovery in restricted CI.
    # SDP, ICE, DTLS, SRTP and video decoding still use the real stack.
    import aioice.ice
    monkeypatch.setattr(aioice.ice,'get_host_addresses',lambda **kwargs:['127.0.0.1'])
    sock=socket.socket();sock.bind(('127.0.0.1',0));port=sock.getsockname()[1];sock.close()
    server=uvicorn.Server(uvicorn.Config(app,host='127.0.0.1',port=port,log_level='error'))
    thread=threading.Thread(target=server.run,daemon=True);thread.start()
    for _ in range(200):
        if server.started:break
        time.sleep(.01)
    async def exchange():
        pc=RTCPeerConnection(RTCConfiguration(iceServers=[]))
        pc.addTrack(PatternVideo())
        try:
            async with httpx.AsyncClient(base_url=f'http://127.0.0.1:{port}',trust_env=False) as c:
                (await c.post('/api/login',json={'code':'test-secret'})).raise_for_status()
                await pc.setLocalDescription(await pc.createOffer())
                response=await c.post('/api/rtc/offer',json={'device':'rtc-test','sdp':pc.localDescription.sdp,'type':'offer'})
                response.raise_for_status()
                await pc.setRemoteDescription(RTCSessionDescription(**response.json()))
                for _ in range(100):
                    frames=(await c.get('/api/frames?device=rtc-test')).json()
                    if frames:break
                    await asyncio.sleep(.1)
                assert frames and frames[0]['source']=='camera'
                status=(await c.get('/api/status')).json()['devices']['rtc-test']
                assert status['received']>0
                answer=(await c.post('/api/ask',json={'device':'rtc-test','question':'What text?','mode':'live'})).json()
                assert answer['frame_ids']
                await c.post('/api/devices/rtc-test/stop')
                stopped=(await c.post('/api/ask',json={'device':'rtc-test','question':'What is here?','mode':'live'})).json()
                assert stopped['frame_ids']==[]
        finally:
            await pc.close()
    try:asyncio.run(exchange())
    finally:server.should_exit=True;thread.join(timeout=10)

def test_live_retrieval_prefers_camera_even_after_dataset_import(client, app):
    camera = imported(client)
    db = app.state.service.db
    with db.connect() as cursor:
        cursor.execute("UPDATE frames SET source='camera' WHERE id=%s", (camera['id'],))
    imported(client)
    hits = retrieve(db, app.state.service.analyzer, 'test-device', 'What is here?', mode='live')
    assert [f['id'] for f in hits] == [camera['id']]


def test_search_includes_older_retained_frames(client, app):
    original = imported(client)
    db = app.state.service.db
    with db.connect() as cursor:
        cursor.execute("UPDATE frames SET text='laboratory' WHERE id=%s", (original['id'],))
        cursor.executemany(
            "INSERT INTO frames SELECT %s,device,ts+0.001,path,ocr,objects,quality,brightness,"
            "enhanced,'ordinary scene',embedding,source FROM frames WHERE id=%s",
            [(str(i), original['id']) for i in range(501)])
    hits = retrieve(db, app.state.service.analyzer, 'test-device', 'laboratory')
    assert [f['id'] for f in hits] == [original['id']]


def test_usb_capture_and_session_replacement(client, app):
    device = 'usb-phone'
    params = {'device': device}
    old = client.post('/api/usb/start', params=params).json()['session']
    session = client.post('/api/usb/start', params=params).json()['session']
    client.post('/api/usb/stop', params=dict(params, session=old)).raise_for_status()
    raw = io.BytesIO()
    Image.open(io.BytesIO(png())).convert('RGB').save(raw, 'JPEG')
    url = '/api/usb/frame'
    assert client.post(url, params=dict(params, session=old), content=raw.getvalue()).status_code == 409
    params['session'] = session
    assert client.post(url, params=params, content=b'wrong format').status_code == 400
    assert client.post(url, params=params, content=raw.getvalue()).json()['received'] == 1
    for _ in range(100):
        if app.state.service.status(device)['saved']: break
        time.sleep(.02)
    rows = client.get('/api/frames', params={'device':device}).json()
    assert rows[0]['source'] == 'camera'
    client.post('/api/usb/stop', params=params).raise_for_status()
    assert client.post(url, params=params, content=raw.getvalue()).status_code == 409

def test_find_seat_from_camera_memory_in_live_mode(client, app):
    frame = imported(client)
    db = app.state.service.db
    old = time.time()-40
    with db.connect() as cursor:
        cursor.execute("UPDATE frames SET source='camera', ts=%s,objects=%s WHERE id=%s",
                       (old,json.dumps([{'label':'chair','position':'left','area_ratio':.2}]),frame['id']))
    imported(client)
    r = client.post('/api/ask',json={'device':'test-device','question':'I want to sit','mode':'live'}).json()
    assert r['text'].startswith('Chair last seen left') and r['frame_ids']==[frame['id']]
    assert app.state.service.obstacles['test-device'].find_chair_until > time.time()
    other = client.post('/api/ask',json={'device':'other','question':'Where is the chair?'}).json()
    assert not other['frame_ids']

def test_matching_current_person_is_distinguished_from_last_sighting(client, app):
    frame = imported(client)
    db = app.state.service.db
    ts=time.time()
    with db.connect() as c:
        c.execute("UPDATE frames SET source='camera',ts=%s,objects=%s WHERE id=%s",
                  (ts,json.dumps([{'label':'person','position':'left'}]),frame['id']))
    st=app.state.service.status('test-device')
    st.update(state='live',last_seen=ts,quality='accepted',analyzed_at=ts)
    question={'device':'test-device','question':'where to find the person who was in front of me'}
    assert client.post('/api/ask',json=question).json()['text']=='Person left.'
    st['analyzed_at']=ts+0.1
    assert 'last seen left' in client.post('/api/ask',json=question).json()['text']

def test_remembered_bed_turn_uses_same_session_heading(client, app):
    frame = imported(client)
    service = app.state.service
    now = time.time()
    obj = dict(label='bed',position='center',view_heading=170,pose_session='current')
    with service.db.connect() as cur:
        cur.execute("UPDATE frames SET source='camera',ts=%s,objects=%s WHERE id=%s",
                    (now-20,json.dumps([obj]),frame['id']))
    service.usb_sessions['test-device']='current'
    st = service.status('test-device')
    st.update(state='live',last_seen=now,heading=-150)
    def ask():
        return client.post('/api/ask',json={'device':'test-device','question':'Where is the bed?'}).json()['text']
    assert 'camera left' in ask()
    st['heading']=120
    assert 'camera right' in ask()
    service.usb_sessions['test-device']='new'
    assert 'last seen' in ask() and 'Turn' not in ask()


def test_remembered_object_turn_works_unplugged_over_webrtc(client, app):
    """Live, unplugged (Wi-Fi, WebRTC): "Person last seen ahead, 9 seconds ago" and never a turn cue."""
    frame = imported(client)
    service = app.state.service
    now = time.time()
    obj = dict(label='bed',position='center',view_heading=170,pose_session='rtc-session')
    with service.db.connect() as cur:
        cur.execute("UPDATE frames SET source='camera',ts=%s,objects=%s WHERE id=%s",
                    (now-20,json.dumps([obj]),frame['id']))
    service.usb_sessions.pop('test-device', None)
    service.rtc_sessions['test-device']='rtc-session'
    st = service.status('test-device')
    st.update(state='live',last_seen=now,heading=-150)
    try:
        text = client.post('/api/ask',json={'device':'test-device','question':'Where is the bed?'}).json()['text']
        assert 'camera left' in text
    finally:
        service.rtc_sessions.pop('test-device', None)


def test_location_vocabulary_and_tv_memory(client, app):
    from server.guidance import CLASSES, target_for
    for label in CLASSES:
        assert target_for(f'Where is the {label}?') == label
    assert target_for('Find the TV remote') == 'remote'
    f = imported(client)
    with app.state.service.db.connect() as c:
        c.execute("UPDATE frames SET source='camera',objects=%s WHERE id=%s",
                  (json.dumps([{'label':'tv','position':'right'}]),f['id']))
    for phrase in ('Where is the TV?', 'Where is my television?'):
        r = client.post('/api/ask', json={'device':'test-device','question':phrase}).json()
        assert r['frame_ids']==[f['id']] and 'last seen right' in r['text']


@pytest.mark.parametrize('lang,question,expected', [
    ('fr','Où est la télé ?', 'télévision à droite'),
    ('ar','وين التلفزيون؟', 'تلفزيون على اليمين'),
])
def test_localized_camera_memory_and_sign(client, app, lang, question, expected):
    frame = imported(client)
    with app.state.service.db.connect() as c:
        c.execute("UPDATE frames SET source='camera',objects=%s,ocr=%s WHERE id=%s",
                  (json.dumps([{'label':'tv','position':'right'}]),'SORTIE' if lang=='fr' else 'خروج',frame['id']))
    def ask(text):
        return client.post('/api/ask',json={'device':'test-device','question':text,'mode':'recent','lang':lang}).json()
    result=ask(question)
    assert expected in result['text'] and result['speech_lang']==lang and result['frame_ids']==[frame['id']]
    sign=ask('Lis le panneau' if lang=='fr' else 'اقرأ اللافتة')
    assert ('SORTIE' if lang=='fr' else 'خروج') in sign['text'] and sign['speech_lang']==lang

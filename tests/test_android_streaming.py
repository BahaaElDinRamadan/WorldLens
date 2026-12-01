"""Lightweight JVM, real RTP/H.264 loopback, ownership and diagnostics tests."""
import asyncio
import base64
from fractions import Fraction
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
from types import SimpleNamespace

import av
import httpx
import pytest
from aiortc import RTCPeerConnection, RTCConfiguration, RTCSessionDescription, RTCRtpSender, VideoStreamTrack
from PIL import Image

from server import main
from server.config import ROOT
from server.streaming import frame_metadata, validate_metadata, IncomingRate
from test_preview import Frame, make_service, until, close_previews


@pytest.fixture(scope='module')
def java_transport(tmp_path_factory):
    javac, java = shutil.which('javac'), shutil.which('java')
    jars = list((Path.home()/'.gradle/caches').glob('*/transforms/*/transformed/android-144.7559.15/jars/classes.jar'))
    if not javac or not java or not jars:
        pytest.skip('Existing JDK and cached WebRTC Android JAR required for JVM harness')
    target = tmp_path_factory.mktemp('android-transport')
    sources = ROOT/'android/app/src/main/java/edu/mdip/worldlens'
    subprocess.run([javac, '-cp', str(jars[0]), '-d', str(target), str(sources/'TransportPolicy.java'),
                    str(sources/'FrameMetadataEncoder.java'), str(ROOT/'tests/android/TransportHarness.java')],
                   check=True, capture_output=True, text=True, timeout=30)
    def run(payload=None):
        command = [java, '-cp', str(target)+os.pathsep+str(jars[0]), 'edu.mdip.worldlens.TransportHarness']
        if payload is not None:
            command.append(base64.b64encode(payload).decode())
        return subprocess.run(command, check=True, capture_output=True, text=True, timeout=10).stdout.strip()
    return run


def metadata(session, number=1, rotation=0):
    return dict(session=session, frame_id=number, capture_ms=1760000000000+number,
                capture_mono_ns=123456789+number, heading=45, lat=33.89, lon=35.5,
                acc=9, fix_age=1, rotation=rotation, pixels_upright=True)


def encoder():
    result = av.CodecContext.create('libx264', 'w')
    result.width, result.height = 80, 60
    result.pix_fmt = 'yuv420p'
    result.time_base = Fraction(1, 15)
    result.framerate = Fraction(15)
    result.options = {'tune': 'zerolatency', 'profile': 'baseline'}
    return result


def test_android_transport_gate_and_capped_backoff(java_transport):
    assert 'passed' in java_transport()


@pytest.mark.parametrize('padding', [0, 500])
def test_android_sei_survives_real_h264_decode_on_its_own_frame(java_transport, padding):
    session = 'a'*32
    value = dict(metadata(session), padding='x'*padding)
    # Include emulation-prevention bytes inside a separate legal JSON string.
    header = base64.b64decode(java_transport(json.dumps(value).encode()))
    codec, decoder = encoder(), av.CodecContext.create('h264', 'r')
    for number in range(3):
        frame = av.VideoFrame.from_image(Frame(20+number).image)
        frame.pts, frame.time_base = number, Fraction(1, 15)
        packets = codec.encode(frame)
        assert len(packets) == 1
        packet = av.Packet((header if number == 1 else b'') + bytes(packets[0]))
        decoded = decoder.decode(packet)
        assert len(decoded) == 1
        captured = frame_metadata(decoded[0], session)
        if number == 1:
            assert captured == metadata(session)
        else:
            assert captured is None
        assert frame_metadata(decoded[0], 'b'*32) is None


@pytest.mark.parametrize('change', [dict(session='other'), dict(heading=float('nan')), dict(lat=100),
                                    dict(rotation=45), dict(frame_id=-1), dict(capture_ms=True)])
def test_metadata_rejects_other_sessions_and_invalid_values(change):
    with pytest.raises(ValueError):
        validate_metadata(dict(metadata('a'*32), **change), 'a'*32)


async def login(client):
    assert (await client.post('/api/login', json={'code':'preview-test'})).status_code == 200


def test_http_session_ownership_and_stale_stop_do_not_replace_new_camera(make_service):
    async def run():
        service = (app := make_service()).state.service
        service.privacy.status = 'test'
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://test') as client:
            await login(client)
            a, b, obsolete = 'a'*32, 'b'*32, 'c'*32
            assert (await client.post('/api/usb/start', params=dict(device='phone',session=a))).status_code == 200
            assert (await client.post('/api/usb/start', params=dict(device='phone',session=b,previous=a))).status_code == 200
            rejected = await client.post('/api/usb/start', params=dict(device='phone',session=obsolete,previous=a))
            assert rejected.status_code == 409
            assert service.usb_sessions['phone'] == b
            await client.post('/api/usb/stop', params=dict(device='phone',session=a))
            assert service.usb_sessions['phone'] == b
            out = io.BytesIO();Frame(20).image.save(out, 'JPEG')
            assert (await client.post('/api/usb/frame', params=dict(device='phone',session=a), content=out.getvalue())).status_code == 409
            value = metadata(b)
            value.pop('pixels_upright');value.pop('session')
            response = await client.post('/api/usb/frame', params=dict(device='phone',session=b,**value), content=out.getvalue())
            assert response.status_code == 200
            await until(lambda: service.preview_diagnostics('phone').get('published') == 1)
            status = (await client.get('/api/status')).json()['devices']['phone']
            assert status['stream']['transport'] == 'HTTP fallback'
            assert status['stream']['connection'] == 'live'
            assert status['capture']['frame_id'] == 1
            assert service.latest['phone'][1] == service.shared_latest['phone'][1]
            await service.stop_peer('phone')
    asyncio.run(run())


def test_actual_h264_metadata_and_http_fallback_recovery_two_devices(make_service, monkeypatch, java_transport):
    import aioice.ice
    monkeypatch.setattr(aioice.ice, 'get_host_addresses', lambda **kwargs: ['127.0.0.1'])
    sessions = {'phone':'a'*32, 'other':'d'*32}
    headers = {device:base64.b64decode(java_transport(json.dumps(metadata(session)).encode())) for device,session in sessions.items()}
    class Camera(VideoStreamTrack):
        def __init__(self, header):
            super().__init__();self.codec=encoder();self.header=header;self.number=0
        async def recv(self):
            pts, time_base = await self.next_timestamp()
            frame=av.VideoFrame.from_image(Frame(20).image)
            frame.pts,frame.time_base=self.number,Fraction(1,15)
            packet=self.codec.encode(frame)[0];self.number+=1
            result=av.Packet(self.header+bytes(packet))
            result.pts,result.time_base=pts,time_base
            return result
    async def run():
        app=make_service(ice_servers=[]);service=app.state.service;peers=[]
        service.privacy.status='test'
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url='http://test') as client:
                await login(client);await until(lambda:service.ready);service.ready=False
                async def connect(device,session,previous=None):
                    peer=RTCPeerConnection(RTCConfiguration(iceServers=[]));peers.append(peer)
                    transceiver=peer.addTransceiver(Camera(headers[device]),direction='sendonly')
                    transceiver.setCodecPreferences([c for c in RTCRtpSender.getCapabilities('video').codecs if c.mimeType=='video/H264'])
                    await peer.setLocalDescription(await peer.createOffer())
                    body=dict(device=device,session=session,type='offer',sdp=peer.localDescription.sdp)
                    if previous:body['previous']=previous
                    answer=await client.post('/api/rtc/offer',json=body);answer.raise_for_status()
                    data=answer.json();assert data.pop('session')==session
                    await peer.setRemoteDescription(RTCSessionDescription(**data))
                    await until(lambda:service.status(device).get('capture',{}).get('session')==session,timeout=8)
                    await until(lambda:service.preview_diagnostics(device).get('published',0)>0)
                    return peer
                try:
                    for device,session in sessions.items():await connect(device,session)
                    assert len(service.peers)==2 and not service.usb_sessions
                    before=service.previews['phone'];old_pc=service.peers['phone']
                    fallback='b'*32
                    response=await client.post('/api/usb/start',params=dict(device='phone',session=fallback,previous=sessions['phone']))
                    assert response.status_code==200 and old_pc.connectionState=='closed'
                    assert before.closed and 'other' in service.peers
                    assert (await client.get('/api/rtc/session',params=dict(device='phone',session=sessions['phone']))).status_code==409
                    out=io.BytesIO();Frame(40).image.save(out,'JPEG')
                    assert (await client.post('/api/usb/frame',params=dict(device='phone',session=fallback),content=out.getvalue())).status_code==200
                    await until(lambda:service.preview_diagnostics('phone').get('published',0)>0)
                    assert service.status('phone')['transport']=='HTTP fallback'
                    sessions['phone']='c'*32
                    headers['phone']=base64.b64decode(java_transport(json.dumps(metadata(sessions['phone'])).encode()))
                    await connect('phone',sessions['phone'],fallback)
                    assert 'phone' not in service.usb_sessions and len(service.peers)==2
                    assert (await client.post('/api/usb/frame',params=dict(device='phone',session=fallback),content=out.getvalue())).status_code==409
                    # An obsolete close callback must leave the replacement camera intact.
                    await service.stop_peer('phone',expected=old_pc)
                    assert service.camera_session('phone')==sessions['phone']
                    st=(await client.get('/api/status')).json()['devices']['phone']
                    assert st['stream']['transport']=='WebRTC' and st['stream']['packets_received']>0
                    assert st['stream']['jitter_ms']>=0 and st['stream']['end_to_end_latency_ms'] is None
                    assert not service.db.frames_by_id
                    # Analysis uses the very same frame metadata, not another session's latest pose.
                    service.ready=True
                    await until(lambda: bool(service.db.frames_by_id),timeout=5)
                    await until(lambda: bool(service.db.frames('phone')),timeout=5)
                    assert service.db.frames('phone')[0]['capture']['session']==sessions['phone']
                finally:
                    for peer in peers:await peer.close()
    asyncio.run(run())


def test_rate_and_staleness_never_count_old_cached_frames(make_service,monkeypatch):
    from server import streaming
    clock=[100.0]
    monkeypatch.setattr(streaming.time,'monotonic',lambda:clock[0])
    rate=IncomingRate();clock[0]+=1
    for _ in range(15):rate.add(100)
    assert rate.diagnostics()==dict(received_fps=15,http_bitrate_bps=12000)
    clock[0]+=4
    assert rate.diagnostics()==dict(received_fps=0,http_bitrate_bps=0)


def test_gemma_failure_preserves_yolo_fallback_evidence(tmp_path,monkeypatch):
    from server.assistant import Assistant
    from server.config import Settings
    from test_vision_failures import patch_client,vision_frames
    patch_client(monkeypatch,error=httpx.ReadTimeout('simulated Gemma failure'))
    assistant=Assistant(Settings(data_dir=tmp_path,vlm_base='http://127.0.0.1:11434/v1',vlm_model='gemma3:4b',detail_model=''))
    result=assistant.answer('What is ahead?',vision_frames(),'en')
    assert 'chair' in result['text'].lower()
    assert result['uncertain'] and result['engine'] in ('local evidence','detector fallback')


def test_lost_signaling_response_recovers_but_delayed_attempt_cannot_reclaim_camera(make_service):
    async def run():
        app=make_service();service=app.state.service
        owner,other='d'*32,'e'*32
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url='http://test') as client:
            await login(client)
            async def start(token,number,previous=None,camera_owner=owner):
                params=dict(device='phone',session=token,owner=camera_owner,sequence=number)
                if previous:params['previous']=previous
                return await client.post('/api/usb/start',params=params)
            assert (await start('a'*32,1)).status_code==200
            # Client proposed B, but that request was lost before reaching the server.
            assert (await start('c'*32,3,previous='b'*32)).status_code==200
            # A delayed B now arrives after C: it must not replace C.
            assert (await start('b'*32,2,previous='a'*32)).status_code==409
            assert service.usb_sessions['phone']=='c'*32
            # A duplicate completed request also cannot reopen/reset the camera.
            generation=service.generation['phone']
            assert (await start('c'*32,3)).status_code==409
            assert service.generation['phone']==generation
            # Initial startup of another owner is an intentional replacement.
            assert (await start('f'*32,1,camera_owner=other)).status_code==200
            assert (await start('b'*32,4,previous='c'*32)).status_code==409
            assert service.usb_sessions['phone']=='f'*32
            await service.stop_peer('phone')
            # Even after a stop, a delayed older owner cannot reclaim this device.
            assert (await start('b'*32,5,previous='c'*32)).status_code==409
    asyncio.run(run())


def test_new_session_has_no_invented_frame_timestamp(make_service):
    async def run():
        app=make_service();service=app.state.service
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url='http://test') as client:
            await login(client)
            assert (await client.post('/api/usb/start',params={'device':'phone'})).status_code==200
            st=service.status('phone')
            assert st['last_seen']==0 and st['session_started_at']>0
            diagnostics=await service.stream_diagnostics('phone')
            assert diagnostics['connection']=='reconnecting'
            assert diagnostics['incoming_frame_age_ms'] is None
            assert diagnostics['protected_frame_age_ms'] is None
            await service.stop_peer('phone')
    asyncio.run(run())


def test_blind_gestures_and_spoken_commands_on_jvm(tmp_path):
    """Gesture recognition and natural voice commands (TapGestures, VoiceCommands) on the JVM."""
    import shutil
    import subprocess
    javac, java = shutil.which('javac'), shutil.which('java')
    if not javac or not java:
        pytest.skip('JDK required for the JVM harness')
    sources = ROOT/'android/app/src/main/java/edu/mdip/worldlens'
    subprocess.run([javac, '-encoding', 'UTF-8', '-d', str(tmp_path), str(sources/'TapGestures.java'),
                    str(sources/'VoiceCommands.java'), str(ROOT/'tests/android/GestureHarness.java')], check=True)
    result = subprocess.run([java, '-cp', str(tmp_path), 'edu.mdip.worldlens.GestureHarness'],
                            capture_output=True, text=True, encoding='utf-8')
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == 'ok'


def _speech_like_wav(path, seconds=2.0, rate=16000):
    """Noise shaped like speech: ~4 syllables a second with short gaps between them."""
    import random, struct, math
    random.seed(3)
    samples = []
    for i in range(int(seconds*rate)):
        t = i/rate
        envelope = math.sin(2*math.pi*2*t)**2          # sin^2 at 2 Hz = 4 syllables per second
        samples.append(int(max(-32767, min(32767, random.gauss(0, 1)*0.15*envelope*32768))))
    data = struct.pack('<%dh' % len(samples), *samples)
    path.write_bytes(b'RIFF' + struct.pack('<I', 36+len(data)) + b'WAVEfmt ' + struct.pack('<IHHIIHH', 16, 1, 1, rate, rate*2, 2, 16)
                     + b'data' + struct.pack('<I', len(data)) + data)


def test_voice_detector_handles_noisy_rooms_on_jvm(tmp_path):
    """Live, hands-free noise counted as speech and held the microphone open until the 12 s limit."""
    javac, java = shutil.which('javac'), shutil.which('java')
    if not javac or not java:
        pytest.skip('JDK required for the JVM harness')
    sources = ROOT/'android/app/src/main/java/edu/mdip/worldlens'
    subprocess.run([javac, '-encoding', 'UTF-8', '-d', str(tmp_path), str(sources/'UtteranceDetector.java'),
                    str(ROOT/'tests/android/VadHarness.java')], check=True)
    question = tmp_path/'question.wav'
    _speech_like_wav(question)

    def run(mode):
        out = subprocess.run([java, '-cp', str(tmp_path), 'edu.mdip.worldlens.VadHarness', mode, str(question), str(tmp_path/'out.wav')],
                             capture_output=True, text=True, check=True).stdout.split()
        at = int(out[out.index('AT')+1]) if 'AT' in out else None
        heard = int(out[-1]) if out[-2:-1] == ['UTTERANCE'] else None
        return at, heard, out

    at, heard, out = run('speech')                 # quiet room: unchanged
    assert heard and 1800 <= heard <= 3000, out
    at, heard, out = run('fan')                    # question over a steady fan: heard, not lost
    assert heard and heard <= 3000, out
    at, heard, out = run('tail')                   # noise starts right after the question
    assert heard and heard <= 3000 and at <= 1500 + 2000 + 2000, out
    assert 'UTTERANCE' not in run('loud')[2]       # steady loud noise alone is never a question
    assert 'UTTERANCE' not in run('noise')[2]

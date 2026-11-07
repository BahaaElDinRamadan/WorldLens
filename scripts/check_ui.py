"""Optional browser test with SYNTHETIC cameras and mocked RTC.
Install playwright>=1.55 in a compatible test environment and run playwright install chromium.
Real WebRTC transport is tested separately by pytest; this test covers UI state only.
Temporary screenshots are for local inspection, not submission artifacts.
"""
import json
from pathlib import Path
from playwright.sync_api import sync_playwright, expect
import re
import sys, threading, time, tempfile
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import aioice.ice
import uvicorn
from server.main import create_app
from server.config import Settings
aioice.ice.get_host_addresses=lambda **kwargs:['127.0.0.1']
from contextlib import ExitStack
import atexit
from server.testing import isolated_database
settings = Settings(data_dir=Path(tempfile.mkdtemp(prefix='worldlens-ui-data-')),token='browser-test',vision=False,semantic=False,vlm_base='',vlm_model='')
resources = ExitStack()
atexit.register(resources.close)
resources.enter_context(isolated_database(settings))
app = create_app(settings)
server=uvicorn.Server(uvicorn.Config(app,host='127.0.0.1',port=8765,log_level='error'))
thread=threading.Thread(target=server.run,daemon=True);thread.start()
for _ in range(100):
 if server.started:break
 time.sleep(.05)
out=Path(tempfile.mkdtemp(prefix='worldlens-ui-render-'))
with sync_playwright() as p:
 browser=p.chromium.launch(headless=True,args=['--no-sandbox','--use-fake-ui-for-media-stream','--use-fake-device-for-media-stream'])
 context=browser.new_context(viewport={'width':1440,'height':1100},permissions=['camera','microphone'])
 context.add_init_script("""(() => {
    class TestPeer {
      constructor(){this.iceGatheringState='complete';this.connectionState='new';this.signalingState='stable';}
      addTransceiver(){}
      async createOffer(){return {type:'offer',sdp:'synthetic-ui-test'};}
      async setLocalDescription(d){this.localDescription=d;}
      async setRemoteDescription(){this.connectionState='connected';this.onconnectionstatechange?.();}
      close(){this.connectionState='closed';}
      addEventListener(){}
      removeEventListener(){}
    }
    window.RTCPeerConnection=TestPeer;
    let count=0;
    navigator.mediaDevices.getUserMedia = async ({video}) => {
      const front=video.facingMode?.exact==='user'||video.deviceId?.exact==='front';
      const c=document.createElement('canvas');c.width=640;c.height=480;
      const ctx=c.getContext('2d');
      function draw(){ctx.fillStyle='#cce0d0';ctx.fillRect(0,0,640,480);ctx.fillStyle='#102726';ctx.fillRect(60,100,520,200);ctx.fillStyle='white';ctx.font='bold 50px sans-serif';ctx.fillText(front?'FRONT CAMERA':'REAR CAMERA',80,190);ctx.font='32px sans-serif';ctx.fillText('SYNTHETIC TEST',90,250);}
      draw();const timer=setInterval(draw,70);const media=c.captureStream(15),track=media.getVideoTracks()[0];
      const originalStop=track.stop.bind(track);track.stop=()=>{clearInterval(timer);originalStop();};
      track.getSettings=()=>({deviceId:front?'front':'rear',facingMode:front?'user':'environment'});
      return media;
    };
    navigator.mediaDevices.enumerateDevices=async()=>[{kind:'videoinput',deviceId:'rear',label:'Test rear camera'},{kind:'videoinput',deviceId:'front',label:'Test front camera'}];
  })();""")
 page=context.new_page();errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
 page.route('**/api/rtc/offer',lambda route:route.fulfill(json={'sdp':'synthetic-ui-answer','type':'answer'}))
 page.goto('http://127.0.0.1:8765');page.fill('#accessCode','browser-test');page.click('#loginButton');page.wait_for_selector('#appSection',state='visible')
 page.screenshot(path=str(out/'assistant-desktop.png'),full_page=True)
 assert page.locator('#startCamera').is_enabled()
 page.click('#startCamera');page.wait_for_timeout(3000)
 print('Camera status:',page.locator('#cameraStatus').inner_text(),flush=True)
 expect(page.locator("#connectionChip")).to_contain_text("Live",timeout=25000)
 page.click('#switchCamera');expect(page.locator('#connectionChip')).to_contain_text('Live',timeout=25000)
 assert page.locator('#cameraSelect').input_value()=='front'
 page.click('#switchCamera');expect(page.locator('#connectionChip')).to_contain_text('Live',timeout=25000)
 assert page.locator('#cameraSelect').input_value()=='rear'
 # This browser test simulates media/RTC; separate pytest validates real WebRTC.
 page.wait_for_timeout(1000)
 if page.locator('#stopCamera').is_enabled():page.click('#stopCamera')
 page.set_viewport_size({'width':390,'height':844});page.screenshot(path=str(out/'assistant-mobile.png'),full_page=True)
 assert page.evaluate('document.documentElement.scrollWidth<=innerWidth')
 page.goto('http://127.0.0.1:8765/dashboard');page.wait_for_selector('#appSection',state='visible')
 images=sorted((ROOT/'datasets/coco8/images').rglob('*.jpg'))
 page.set_input_files('#importFile',str(images[0]));page.click('#importButton');expect(page.locator("#importStatus")).to_contain_text("Imported",timeout=30000)
 page.select_option('#dashMode','recent');page.fill('#dashQuestion','What is visible?');page.click('#dashAskButton');expect(page.locator("#dashAskButton")).to_be_enabled(timeout=10000)
 assert page.locator('.frame').count()>0
 assert page.evaluate('document.documentElement.scrollWidth<=innerWidth')
 page.screenshot(path=str(out/'dashboard-mobile.png'),full_page=True)
 page.set_viewport_size({'width':1440,'height':1100});page.screenshot(path=str(out/'dashboard-desktop.png'),full_page=True)
 print('Browser errors:',errors)
 assert not errors
 print('Responsive layouts, login, import, question, timeline passed.')
 browser.close()
 server.should_exit=True
 thread.join(timeout=10)

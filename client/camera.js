'use strict';
let device = sessionStorage.getItem('worldlens-device');
if (!device) { device = 'device-' + crypto.randomUUID().slice(0,8); sessionStorage.setItem('worldlens-device',device); }
let stream=null, peer=null, facing='environment', busy=false, active=false, timer=null;
let reconnectTimer=null, recoveryTimer=null, reconnectAttempts=0;
let actualDevice='', startupGeneration=0, speechText='', speechLanguage='en';
let alertId=0, alertState='', alertAt=0, alertPolling=false;
let cameraStartedAt=0;
const languageCodes={en:'en-US',fr:'fr-FR',ar:'ar-LB'};
function connectionAlert(lang) {
  return {
    en:'Camera disconnected. Obstacle assistance is unavailable.',
    fr:'Caméra déconnectée. L’aide à la détection des obstacles est indisponible.',
    ar:'الكاميرا غير متصلة. مساعدة اكتشاف العوائق غير متاحة.'
  }[lang]||'Camera disconnected. Obstacle assistance is unavailable.';
}
function status(text,error=false) { $('cameraStatus').textContent=text; $('cameraStatus').classList.toggle('error',error); }
function controls() {
  $('startCamera').disabled=busy || !!stream;
  $('stopCamera').disabled=busy || !stream;
  $('switchCamera').disabled=busy || !stream;
  $('cameraSelect').disabled=busy;
}
function stopLocal() {
  startupGeneration++;
  alertId=0; alertState='';
  clearTimeout(recoveryTimer); recoveryTimer=null;
  if (peer) { peer.onconnectionstatechange=null; peer.close(); peer=null; }
  if (stream) { stream.getTracks().forEach(t=>t.stop()); stream=null; }
  $('preview').srcObject=null; $('preview').hidden=true; $('cameraEmpty').hidden=false;
  $('connectionChip').textContent='Camera off'; controls();
}
function clearReconnect() {
  clearTimeout(reconnectTimer); reconnectTimer=null;
  clearTimeout(recoveryTimer); recoveryTimer=null;
}
function queueReconnect(selection, exactFacing) {
  if (!active || reconnectTimer) return;
  if (reconnectAttempts >= 3) {
    status('Automatic reconnection failed. Check Wi-Fi and camera permissions, then press Start.',true);
    return;
  }
  const delay=Math.min(1000*2**reconnectAttempts,8000);
  reconnectAttempts++;
  status(`Camera connection lost. Reconnecting in ${Math.ceil(delay/1000)}s…`,true);
  const retry=()=>{
    reconnectTimer=null;
    if(!active || stream) return;
    if(busy) { reconnectTimer=setTimeout(retry,500); return; }
    void startCamera(selection,exactFacing,true);
  };
  reconnectTimer=setTimeout(retry,delay);
}
function recoverConnection(pc, selection, exactFacing) {
  if(peer!==pc) return;
  stopLocal();
  post(`/devices/${device}/stop`).catch(()=>{});
  speak(connectionAlert($('language').value));
  queueReconnect(selection,exactFacing);
}
async function stopCamera(disconnected=false) {
  clearReconnect();
  reconnectAttempts=0;
  stopLocal();
  try { await post(`/devices/${device}/stop`); }
  catch(e) { status(`Camera stopped locally, but server cleanup failed: ${e.message}`,true); return; }
  if(!disconnected) status('Camera stopped. Stored history expires automatically.');
}
function waitForIce(pc) {
  if (pc.iceGatheringState==='complete') return Promise.resolve();
  return new Promise((resolve,reject)=>{
    const timeout=setTimeout(()=>{cleanup();reject(new Error('Connection setup timed out. Check the network and TURN settings.'));},15000);
    const handler=()=>{if(pc.iceGatheringState==='complete'){cleanup();resolve();}};
    function cleanup(){clearTimeout(timeout);pc.removeEventListener('icegatheringstatechange',handler);}
    pc.addEventListener('icegatheringstatechange',handler);
  });
}
async function cameras() {
  const current=$('cameraSelect').value;
  const devices=(await navigator.mediaDevices.enumerateDevices()).filter(d=>d.kind==='videoinput');
  $('cameraSelect').replaceChildren();
  const auto=node('option','Automatic camera'); auto.value=''; $('cameraSelect').append(auto);
  devices.forEach((d,i)=>{const option=node('option',d.label||`Camera ${i+1}`);option.value=d.deviceId;$('cameraSelect').append(option);});
  $('cameraSelect').value=actualDevice||current;
}
async function startCamera(selection='', exactFacing=null, automatic=false) {
  if (busy) return;
  if(!automatic) { clearReconnect(); reconnectAttempts=0; }
  busy=true; controls();
  const restore=actualDevice, previousFacing=facing;
  let restored=false;
  try {
    if (!isSecureContext || !navigator.mediaDevices?.getUserMedia) throw new Error('Camera access needs HTTPS on your phone, or localhost on your laptop. See the README phone setup.');
    stopLocal();
    await post(`/devices/${device}/stop`);
    const generation=startupGeneration;
    status('Requesting camera permission…');
    const video={width:{ideal:960},height:{ideal:720},frameRate:{ideal:15,max:20}};
    if(selection) video.deviceId={exact:selection};
    else video.facingMode=exactFacing?{exact:exactFacing}:{ideal:facing};
    try { stream=await navigator.mediaDevices.getUserMedia({video,audio:false}); }
    catch(e) {
      if(exactFacing && restore && (e.name==='OverconstrainedError'||e.name==='NotFoundError')) {
        stream=await navigator.mediaDevices.getUserMedia({video:{deviceId:{exact:restore}},audio:false});
        restored=true;
      } else throw e;
    }
    if (generation!==startupGeneration) { stream.getTracks().forEach(t=>t.stop());stream=null;return; }
    cameraStartedAt=Date.now();
    const track=stream.getVideoTracks()[0], settings=track.getSettings();
    actualDevice=settings.deviceId||'';
    facing=settings.facingMode||(restored?previousFacing:(exactFacing||facing));
    $('preview').classList.toggle('mirror',settings.facingMode==='user');
    $('preview').srcObject=stream; $('preview').hidden=false; $('cameraEmpty').hidden=true;
    // Preview playback must not block publishing an already acquired track.
    $('preview').play().catch(()=>status('Preview playback is paused. The camera can still stream.'));
    status('Camera opened. Preparing the connection…');
    await cameras();
    const config=await api('/config');
    peer=new RTCPeerConnection({iceServers:config.iceServers}); const pc=peer;
    stream.getTracks().forEach(t=>pc.addTransceiver(t,{direction:'sendonly'}));
    pc.onconnectionstatechange=()=>{
      if (peer!==pc) return;
      $('connectionChip').textContent=pc.connectionState==='connected'?'Live · WebRTC':pc.connectionState;
      if(pc.connectionState==='connected') {
        reconnectAttempts=0;
        clearTimeout(recoveryTimer);recoveryTimer=null;
        status(restored?'Requested facing camera unavailable; streaming the previous camera.':`Streaming ${track.label || 'camera'} to your server.`,restored);
      }
      if(['failed','closed'].includes(pc.connectionState)) recoverConnection(pc,selection,exactFacing);
      if(pc.connectionState==='disconnected') {
        status('Connection interrupted. Waiting for recovery…',true);
        clearTimeout(recoveryTimer);
        recoveryTimer=setTimeout(()=>{
          if(peer===pc && pc.connectionState==='disconnected') recoverConnection(pc,selection,exactFacing);
        },8000);
      }
    };
    track.onended=()=>{if(stream){recoverConnection(pc,selection,exactFacing);status('Camera track ended. Checking whether it can reconnect…',true);}};
    await pc.setLocalDescription(await pc.createOffer()); await waitForIce(pc);
    const answer=await post('/rtc/offer',{sdp:pc.localDescription.sdp,type:pc.localDescription.type,device});
    await pc.setRemoteDescription(answer);
    if(pc.connectionState!=='connected') status(`Connecting ${track.label || 'camera'}…`);
  } catch(e) {
    stopLocal();
    const messages={NotAllowedError:'Camera permission was denied. Allow camera access in browser settings, then try again.',NotReadableError:'Camera is busy. Close other camera apps and retry.',NotFoundError:'No camera was found on this device.',OverconstrainedError:'That camera is unavailable. Choose another camera.'};
    status(messages[e.name]||e.message,true);
    if(automatic && !['NotAllowedError','NotReadableError','NotFoundError','OverconstrainedError'].includes(e.name)) queueReconnect(selection,exactFacing);
  } finally { busy=false; controls(); }
}
function speak(text, lang=$('language').value, kind='alert') {
  if (window.queueWorldLensSpeech) {
    window.queueWorldLensSpeech(text,lang,kind);
    return;
  }
  if (!('speechSynthesis' in window)) { $('speechStatus').textContent='Speech output is unavailable in this browser.'; return; }
  const utterance=new SpeechSynthesisUtterance(text);
  utterance.lang=languageCodes[lang]||'en-US';utterance.rate=.95;
  speechSynthesis.speak(utterance);
}
async function poll() {
  if(!active) return;
  try {
    const data=await api('/status');
    $('health').replaceChildren();
    for(const [label,value] of Object.entries({OCR:data.analysis.ocr,Objects:data.analysis.objects,Privacy:data.analysis.privacy,Search:data.analysis.search,Answers:data.answer_mode})) {
      const row=node('div');row.append(node('strong',label),node('span',value));$('health').append(row);
    }
    $('retentionNote').textContent=`Frames and questions expire after ${data.retention_minutes} minutes. Device: ${device}.`;
    if(!data.ready) status('Models are loading. Your camera can start now; analysis starts when ready.');
    else if($('cameraStatus').textContent.startsWith('Models are loading.')) status('Camera analysis is ready.');
  } catch(e) { if(active) status(e.message,true); }
}
$('startCamera').onclick=()=>startCamera($('cameraSelect').value);
$('stopCamera').onclick=stopCamera;
$('switchCamera').onclick=()=>startCamera('',facing==='user'?'environment':'user');
$('cameraSelect').onchange=()=>{if(stream)startCamera($('cameraSelect').value);};
$('askForm').onsubmit=async event=>{
  event.preventDefault(); if(!$('question').value.trim())return;
  window.pauseWorldLensListening?.();
  $('askButton').disabled=true;$('answerText').textContent='Looking at the available evidence…';$('answerNotice').textContent='';
  try {
    const result=await post('/ask',{device,question:$('question').value.trim(),lang:$('language').value,mode:$('questionMode').value,understanding:$('understanding').value});
    speechText=result.spoken_text||result.text;speechLanguage=result.speech_lang||$('language').value;$('answerText').textContent=result.text;$('answerText').dir=result.text_direction||($('language').value==='ar'?'rtl':'auto');
    $('answerMeta').textContent=`${result.engine} · ${(result.latency_ms/1000).toFixed(1)}s · ${result.uncertain?'Uncertain / limited evidence':'Model assessment, not verified'}`;
    $('answerNotice').textContent=result.notice;evidenceLinks(result.frames,$('evidenceLinks'));
    if($('speakAnswers').checked)speak(speechText,speechLanguage,'response');
  } catch(e) {$('answerText').textContent=e.message;}
  finally {$('askButton').disabled=false;window.resumeWorldLensListening?.();}
};
$('repeatAnswer').onclick=()=>{if(speechText)speak(speechText,speechLanguage,'response');};
$('stopSpeech').onclick=()=>{
  if(window.stopWorldLensSpeech) window.stopWorldLensSpeech();
  else window.speechSynthesis?.cancel();
};
window.addEventListener('authlost',()=>{active=false;clearReconnect();clearInterval(timer);stopLocal();window.stopWorldLensHandsFree?.();window.speechSynthesis?.cancel();});
window.addEventListener('pagehide',()=>{active=false;clearReconnect();stopLocal();fetch(`/api/devices/${device}/stop`,{method:'POST',keepalive:true}).catch(()=>{});});
initialize(async()=>{active=true;$('deviceLabel').textContent=device;await poll();clearInterval(timer);timer=setInterval(poll,5000);if(!stream && !busy)void startCamera();void window.startWorldLensHandsFree?.();});

async function pollAssistance() {
  if (!active || !stream || alertPolling || !$('obstacleAlerts').checked) return;
  if (!('speechSynthesis' in window) || !('SpeechSynthesisUtterance' in window)) {
    $('speechStatus').textContent='Speech output is unavailable. Continuous observations remain visible.';
  }
  alertPolling=true;
  const generation=startupGeneration;
  try {
    const lang=$('language').value;
    const data=await api(`/devices/${device}/assistance?lang=${encodeURIComponent(lang)}`);
    if (!stream || generation!==startupGeneration) return;
    let text='', eventKind='alert';
    if(data.state!=='active') {
      if(data.state!==alertState || Date.now()-alertAt>20000) text=data.text;
    } else if(data.event && data.event.id!==alertId) { text=data.event.text; eventKind=data.event.urgent ? 'alert' : (data.event.kind==='guidance' ? 'guidance' : 'info'); }
    if(text) {
      $('obstacleStatus').textContent=text;
      if(data.state==='disconnected' && Date.now()-cameraStartedAt<10000 && peer?.connectionState!=='failed') {
        $('obstacleStatus').textContent='Connecting the camera to WorldLens…';
      } else {
        alertState=data.state; alertAt=Date.now();
        if(data.event) alertId=data.event.id;
        window.queueWorldLensSpeech?.(text,lang,eventKind);
      }
    } else alertState=data.state;
  } catch(e) {
    if(stream && Date.now()-alertAt>20000) {
      alertAt=Date.now();
      const text={
        en:'Connection to server lost. Obstacle assistance is unavailable.',
        fr:'Connexion au serveur perdue. L’aide aux obstacles est indisponible.',
        ar:'انقطع الاتصال بالخادم. مساعدة اكتشاف العوائق غير متاحة.'
      }[$('language').value]||'Connection to server lost. Obstacle assistance is unavailable.';
      $('obstacleStatus').textContent=text;
      window.queueWorldLensSpeech?.(text,$('language').value,'alert');
    }
  } finally { alertPolling=false; }
}
setInterval(pollAssistance,1000);
$('obstacleAlerts').onchange=()=>{if(!$('obstacleAlerts').checked)window.clearWorldLensAlerts?.();};

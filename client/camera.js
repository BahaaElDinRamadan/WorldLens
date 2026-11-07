'use strict';
let device = sessionStorage.getItem('worldlens-device');
if (!device) { device = 'device-' + crypto.randomUUID().slice(0,8); sessionStorage.setItem('worldlens-device',device); }
let stream=null, peer=null, facing='environment', busy=false, active=false, timer=null, recognition=null, listening=false;
let actualDevice='', startupGeneration=0, speechText='', speechLanguage='en';
let alertId=0, alertState='', alertAt=0, alertPolling=false;
const languageCodes={en:'en-US',fr:'fr-FR',ar:'ar-LB'};
function status(text,error=false) { $('cameraStatus').textContent=text; $('cameraStatus').classList.toggle('error',error); }
function controls() {
  $('startCamera').disabled=busy || !!stream;
  $('stopCamera').disabled=busy || !stream;
  $('switchCamera').disabled=busy || !stream;
  $('cameraSelect').disabled=busy;
}
function stopLocal() {
  startupGeneration++;
  alertId=0; alertState=''; window.speechSynthesis?.cancel();
  if (peer) { peer.onconnectionstatechange=null; peer.close(); peer=null; }
  if (stream) { stream.getTracks().forEach(t=>t.stop()); stream=null; }
  $('preview').srcObject=null; $('preview').hidden=true; $('cameraEmpty').hidden=false;
  $('connectionChip').textContent='Camera off'; controls();
}
async function stopCamera() {
  stopLocal();
  try { await post(`/devices/${device}/stop`); } catch {}
  status('Camera stopped. Stored history expires automatically.');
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
async function startCamera(selection='', exactFacing=null) {
  if (busy) return;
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
      if(pc.connectionState==='connected') status(restored?'Requested facing camera unavailable; streaming the previous camera.':`Streaming ${track.label || 'camera'} to your server.`,restored);
      if(['failed','closed'].includes(pc.connectionState)) { stopLocal(); speak('Camera disconnected. Obstacle assistance is unavailable.'); status('Connection lost. Press Start to reconnect. For phone access, check Wi-Fi and firewall settings.',true); }
      if(pc.connectionState==='disconnected') status('Connection interrupted. Waiting for recovery…',true);
    };
    track.onended=()=>{if(stream){stopCamera();speak('Camera disconnected. Obstacle assistance is unavailable.');status('Camera became unavailable. Check camera permissions and press Start.',true);}};
    await pc.setLocalDescription(await pc.createOffer()); await waitForIce(pc);
    const answer=await post('/rtc/offer',{sdp:pc.localDescription.sdp,type:pc.localDescription.type,device});
    await pc.setRemoteDescription(answer);
    if(pc.connectionState!=='connected') status(`Connecting ${track.label || 'camera'}…`);
  } catch(e) {
    stopLocal();
    const messages={NotAllowedError:'Camera permission was denied. Allow camera access in browser settings, then try again.',NotReadableError:'Camera is busy. Close other camera apps and retry.',NotFoundError:'No camera was found on this device.',OverconstrainedError:'That camera is unavailable. Choose another camera.'};
    status(messages[e.name]||e.message,true);
  } finally { busy=false; controls(); }
}
function speak(text, lang=$('language').value) {
  if (!('speechSynthesis' in window)) { $('speechStatus').textContent='Speech output is unavailable in this browser.'; return; }
  speechSynthesis.cancel();
  const utterance=new SpeechSynthesisUtterance(text);
  utterance.lang=languageCodes[lang];utterance.rate=.95;
  const voice=speechSynthesis.getVoices().find(v=>v.lang.startsWith(lang));
  if(voice) utterance.voice=voice;
  else $('speechStatus').textContent='Install a system voice for the selected language if playback is unavailable.';
  speechSynthesis.speak(utterance);
}
function setupSpeech() {
  const Recognition=window.SpeechRecognition||window.webkitSpeechRecognition;
  if(!Recognition) { $('micButton').disabled=true;$('speechStatus').textContent='Voice input is unavailable in this browser. Type your question instead.';return; }
  recognition=new Recognition(); recognition.continuous=false;recognition.interimResults=false;
  recognition.onstart=()=>{listening=true;$('micButton').textContent='Stop listening';$('speechStatus').textContent='Listening…';};
  recognition.onend=()=>{listening=false;$('micButton').textContent='Use microphone';};
  recognition.onresult=event=>{$('question').value=event.results[0][0].transcript;$('speechStatus').textContent='Review your question, then press Ask.';};
  recognition.onerror=event=>{$('speechStatus').textContent=`Voice input: ${event.error}. You can type instead.`;};
  $('speechStatus').textContent='Voice recognition may use your browser’s online speech service.';
}
async function poll() {
  if(!active) return;
  try {
    const data=await api('/status');
    $('health').replaceChildren();
    for(const [label,value] of Object.entries({OCR:data.analysis.ocr,Objects:data.analysis.objects,Search:data.analysis.search,Answers:data.answer_mode})) {
      const row=node('div');row.append(node('strong',label),node('span',value));$('health').append(row);
    }
    $('retentionNote').textContent=`Frames and questions expire after ${data.retention_minutes} minutes. Device: ${device}.`;
    if(!data.ready) status('Models are loading. Your camera can start now; analysis starts when ready.');
  } catch(e) { if(active) status(e.message,true); }
}
$('startCamera').onclick=()=>startCamera($('cameraSelect').value);
$('stopCamera').onclick=stopCamera;
$('switchCamera').onclick=()=>startCamera('',facing==='user'?'environment':'user');
$('cameraSelect').onchange=()=>{if(stream)startCamera($('cameraSelect').value);};
$('micButton').onclick=()=>{
  if(!recognition)return;
  if(listening)recognition.stop();
  else { window.speechSynthesis?.cancel();recognition.lang=languageCodes[$('language').value];try{recognition.start();}catch{} }
};
$('askForm').onsubmit=async event=>{
  event.preventDefault(); if(!$('question').value.trim())return;
  $('askButton').disabled=true;$('answerText').textContent='Looking at the available evidence…';$('answerNotice').textContent='';
  try {
    const result=await post('/ask',{device,question:$('question').value.trim(),lang:$('language').value,mode:$('questionMode').value,understanding:$('understanding').value});
    speechText=result.text;speechLanguage=result.speech_lang||$('language').value;$('answerText').textContent=result.text;$('answerText').dir=$('language').value==='ar'?'rtl':'auto';
    $('answerMeta').textContent=`${result.engine} · ${(result.latency_ms/1000).toFixed(1)}s · ${result.uncertain?'Uncertain / limited evidence':'Model assessment, not verified'}`;
    $('answerNotice').textContent=result.notice;evidenceLinks(result.frames,$('evidenceLinks'));
    if($('speakAnswers').checked)speak(result.text,speechLanguage);
  } catch(e) {$('answerText').textContent=e.message;}
  finally {$('askButton').disabled=false;}
};
$('repeatAnswer').onclick=()=>{if(speechText)speak(speechText,speechLanguage);};
$('stopSpeech').onclick=()=>window.speechSynthesis?.cancel();
window.addEventListener('authlost',()=>{active=false;clearInterval(timer);stopLocal();recognition?.abort();window.speechSynthesis?.cancel();});
window.addEventListener('pagehide',()=>{stopLocal();fetch(`/api/devices/${device}/stop`,{method:'POST',keepalive:true}).catch(()=>{});});
initialize(async()=>{active=true;$('deviceLabel').textContent=device;setupSpeech();await poll();clearInterval(timer);timer=setInterval(poll,5000);});

async function pollAssistance() {
  if (!active || !stream || alertPolling || !$('obstacleAlerts').checked) return;
  if (!('speechSynthesis' in window) || !('SpeechSynthesisUtterance' in window)) {
    $('speechStatus').textContent='Speech output is unavailable. Continuous observations remain visible.';
  }
  alertPolling=true;
  const generation=startupGeneration;
  try {
    const data=await api(`/devices/${device}/assistance`);
    if (!stream || generation!==startupGeneration) return;
    let text='';
    if(data.state!=='active') {
      if(data.state!==alertState || Date.now()-alertAt>20000) text=data.text;
    } else if(data.event && data.event.id!==alertId) text=data.event.text;
    if(text) {
      $('obstacleStatus').textContent=text;
      if('SpeechSynthesisUtterance' in window && !listening && !$('askButton').disabled && !window.speechSynthesis?.speaking) {
        alertState=data.state; alertAt=Date.now();
        if(data.event) alertId=data.event.id;
        const utterance=new SpeechSynthesisUtterance(text); utterance.lang='en-US';
        window.speechSynthesis?.speak(utterance);
      }
    } else alertState=data.state;
  } catch(e) {
    if(stream && Date.now()-alertAt>20000) {
      alertAt=Date.now(); const text='Connection to server lost. Obstacle assistance unavailable.';
      $('obstacleStatus').textContent=text;
      if('SpeechSynthesisUtterance' in window && !window.speechSynthesis?.speaking) { const u=new SpeechSynthesisUtterance(text); u.lang='en-US'; window.speechSynthesis?.speak(u); }
    }
  } finally { alertPolling=false; }
}
setInterval(pollAssistance,1000);
$('obstacleAlerts').onchange=()=>{if(!$('obstacleAlerts').checked)window.speechSynthesis?.cancel();};

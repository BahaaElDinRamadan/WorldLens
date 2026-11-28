'use strict';
let active=false,timer=null,refreshing=false,frameSignature='',historySignature='',lastQuestions=[];
let manualSelection = false;
let openedDevice = '';
function showPreviewDiagnostics(info){
  const fps=info.display_fps.toFixed(1);
  const decode=Number.isFinite(info.decode_ms)?`${info.decode_ms} ms image decode/load`:'image decode pending';
  const roundTrip=Number.isFinite(info.snapshot_http_rtt_ms)?` | snapshot HTTP round trip ${info.snapshot_http_rtt_ms} ms`:'';
  $('previewDiagnostics').textContent=`Dashboard: ${info.mode} | ${fps} FPS loaded | ${decode}${roundTrip}. Sensor-to-screen latency is not measured.`;
}
const protectedPreview=new window.WorldLensProtectedPreview($('liveImage'),showPreviewDiagnostics);
function streamingDiagnostics(st){
  const stream=st.stream||{},p=st.preview||{};
  const number=(value,unit)=>Number.isFinite(value)?`${value.toFixed(1)} ${unit}`:'unavailable';
  const fields=[`Incoming: ${stream.transport||'disconnected'} (${stream.connection||st.state||'disconnected'})`,
    `received ${number(stream.received_fps,'FPS')}`,`protected ${number(p.published_fps,'FPS')}`,
    `incoming frame age ${number(stream.incoming_frame_age_ms,'ms')}`,
    `protected frame age ${number(stream.protected_frame_age_ms,'ms')}`,
    `receive-to-publish ${number(p.receive_to_publish_ms,'ms')}`,
    `bitrate ${Number.isFinite(stream.bitrate_bps)?(stream.bitrate_bps/1000).toFixed(0)+' kbps':'unavailable'}`,
    `packet loss ${number(stream.packet_loss_percent,'%')} (session)`, `jitter ${number(stream.jitter_ms,'ms')}`];
  if(stream.bitrate_scope)fields.push(`bitrate scope: ${stream.bitrate_scope}`);
  if(['blur','exposure','error'].includes(p.quality))fields.push(`Poor image quality: ${p.quality}; affected frames withheld`);
  if(stream.protected_frame_age_ms>5000)fields.push('STALE protected preview');
  $('streamDiagnostics').textContent=fields.join(' | ');
}

function isLive(st) {
  return st?.state === 'live' && Date.now()/1000 - st.last_seen < 5;
}
function device(){return $('deviceSelect').value||'dataset';}
function filters(){
  const values={device:device()};
  if($('since').value)values.since=new Date($('since').value).getTime()/1000;
  if($('until').value)values.until=new Date($('until').value).getTime()/1000;
  if(values.since&&values.until&&values.since>values.until)throw new Error('From time must precede Until time.');
  return values;
}
function showFrames(frames){
  const sig=JSON.stringify(frames.map(f=>[f.id,f.score,f.ocr])); if(sig===frameSignature)return;frameSignature=sig;
  $('gallery').replaceChildren();
  if(!frames.length){$('gallery').append(node('div','No matching frames. Try a broader time range or import an image.','empty'));return;}
  for(const f of frames){
    const card=node('article',undefined,'frame');
    const link=node('a');link.href=f.image_url;link.target='_blank';link.rel='noopener';
    const image=node('img');image.src=f.image_url;image.loading='lazy';image.alt=f.ocr?`Frame text: ${f.ocr}`:`Captured ${localTime(f.ts)}`;link.append(image);
    const caption=node('div',undefined,'caption');caption.append(node('time',localTime(f.ts)),node('p',f.source==='dataset'?'Imported image':'Camera frame'));
    const labels=node('div');for(const o of f.objects.slice(0,6))labels.append(node('span',`${o.label} ${Math.round(o.confidence*100)}%`,'tag'));caption.append(labels);
    const text=node('p',f.ocr||'No text detected.');text.dir='auto';caption.append(text);
    caption.append(node('p',`Sharpness ${f.quality.toFixed(0)}${f.enhanced?' · brightness enhanced':''}${f.score!=null?` · search ${f.score.toFixed(2)}`:''}`,'small'));
    card.append(link,caption);$('gallery').append(card);
  }
}
function showHistory(rows){
  lastQuestions=rows;const sig=JSON.stringify(rows.map(r=>r.id));if(sig===historySignature)return;historySignature=sig;
  $('questionHistory').replaceChildren();
  if(!rows.length){$('questionHistory').append(node('p','No questions for this device yet.','small'));return;}
  for(const q of rows){
    const item=node('article',undefined,'history-item');item.append(node('time',`${localTime(q.ts)} · ${q.lang} · ${q.mode}`),node('p',q.question));
    item.append(node('strong',q.answer),node('p',`${q.engine} · ${(q.latency_ms/1000).toFixed(1)}s · ${q.uncertain?'Uncertain / limited evidence':'Model assessment, not verified'}`,'small'));
    const links=node('div',undefined,'evidence-links');evidenceLinks(q.frame_ids.map(id=>({id,ts:q.ts,image_url:`/api/frames/${id}/image`})),links);item.append(links);$('questionHistory').append(item);
  }
}
function showLiveDetections(st,live,detectorStatus){
  const list=$('detectionList'), diagnostics=$('detectionDiagnostics');
  list.replaceChildren();
  const detectorReady=!/^(unavailable|disabled|detection error)/i.test(detectorStatus||'');
  const current=live && st.last_detection_at && Date.now()/1000-st.last_detection_at<=6;
  const detections=current&&detectorReady?(st.detections||[]):[];
  if(detections.length){
    for(const detection of detections){
      const position={left:'left',center:'center',right:'right'}[detection.position]||'position unknown';
      const confidence=Number.isFinite(detection.confidence)?` ${Math.round(detection.confidence*100)}%`:'';
      list.append(node('span',`${detection.label} · ${position}${confidence}`,'tag'));
    }
  }else{
    const message=!detectorReady?`Object detector unavailable: ${detectorStatus||'status unknown'}.`:
      !live?'No active camera stream.':
      st.rejected_reason?`Latest analyzed frame rejected: ${st.rejected_reason}.`:
      current?'No objects detected in the latest analyzed frame; this does not prove the view is clear.':
      'Waiting for a fresh analyzed frame.';
    list.append(node('span',message,'small'));
  }
  diagnostics.textContent=st.dropped
    ?`${st.dropped} sampled frame(s) coalesced or dropped; ${st.rejected_frames||0} rejected by quality checks.`
    :`${st.rejected_frames||0} frame(s) rejected by quality checks.`;
}
function showLocation(fix){
  const link=$('locationLink');
  if(!fix||!Number.isFinite(fix.lat)||!Number.isFinite(fix.lon)){
    $('locationChip').textContent='No location';$('locationCoords').textContent='—';
    $('locationDetail').textContent='The phone app shares its position while the camera is running, if location permission was granted.';
    link.hidden=true;link.removeAttribute('href');return;
  }
  const age=Math.max(0,Date.now()/1000-fix.fix_ts);
  $('locationChip').textContent=age<=30?'Live':'Last known';
  $('locationCoords').textContent=`${fix.lat.toFixed(6)}, ${fix.lon.toFixed(6)}`;
  const accuracy=Number.isFinite(fix.accuracy)?`Accurate to about ${Math.round(fix.accuracy)} m`:'Accuracy unknown';
  const when=age<60?`${Math.round(age)} s ago`:`${Math.round(age/60)} min ago`;
  $('locationDetail').textContent=`${accuracy} · updated ${when} (${localTime(fix.fix_ts)}). Indoors, GPS can be off by tens of metres.`;
  link.href=`https://www.openstreetmap.org/?mlat=${fix.lat}&mlon=${fix.lon}#map=18/${fix.lat}/${fix.lon}`;link.hidden=false;
}
async function refresh(){
  if(!active||refreshing)return;refreshing=true;
  try{
    const [devices,status]=await Promise.all([api('/devices'),api('/status')]);
    const current = device();
    const streaming = devices.find(d => isLive(status.devices[d.device]));
    const selected = !manualSelection && streaming && !isLive(status.devices[current])
      ? streaming.device : current;
    const all=new Map(devices.map(d=>[d.device,d]));if(!all.has('dataset'))all.set('dataset',{device:'dataset',frames:0});
    if(openedDevice&&!all.has(openedDevice))all.set(openedDevice,{device:openedDevice,frames:0});
    $('deviceSelect').replaceChildren();for(const d of all.values()){const o=node('option',`${d.device} (${d.frames||0} frames)`);o.value=d.device;$('deviceSelect').append(o);}$('deviceSelect').value=all.has(selected)?selected:all.keys().next().value;
    const query=new URLSearchParams({...filters(),q:$('search').value.trim()});
    const [frames,questions]=await Promise.all([api('/frames?'+query),api('/questions?device='+encodeURIComponent(device()))]);
    showFrames(frames);showHistory(questions);
    const d=all.get(device())||{};const st=status.devices[device()]||{};
    const live=isLive(st);
    $('receivedCount').textContent=st.received||0;
    $('lastFrameTime').textContent=st.last_seen && st.received ? localTime(st.last_seen) : 'Waiting for video';
    $('savedCount').textContent=d.frames||0;$('analysisTime').textContent=st.analysis_ms==null?'—':(st.analysis_ms/1000).toFixed(1)+'s';$('qualityState').textContent=st.quality||'—';
    showLiveDetections(st,live,status.analysis.objects);
    showLocation(st.location);
    streamingDiagnostics(st);
    $('liveChip').textContent=st.privacy==='blocked'?'Image privacy blocked':
      `${st.stream?.connection|| (live?'live':'disconnected')} | ${st.stream?.transport||st.transport||'disconnected'}`;
    const protectedAge=st.stream?.protected_frame_age_ms;
    const display=live && st.privacy!=='blocked' && Number.isFinite(protectedAge) && protectedAge<=5000;
    protectedPreview.select(display?device():'');
    showPreviewDiagnostics(protectedPreview.diagnostics());
    $('liveImage').hidden=!display;$('liveEmpty').hidden=display;
    $('dashboardStatus').textContent=`${status.ready?'Ready':'Loading models'} · Search: ${status.analysis.search} · ${status.answer_mode} · ${status.processing.active_devices}/${status.processing.device_limit} active · detection queue ${status.processing.queue_size}/${status.processing.queue_capacity}`;
    $('retentionNote').textContent=`Frames and questions expire after ${status.retention_minutes} minutes. Downloaded dataset files remain on disk until you remove them.`;
  }catch(e){$('dashboardStatus').textContent=e.message;}
  finally{refreshing=false;}
}
$('filterForm').onsubmit=e=>{e.preventDefault();frameSignature='';refresh();};
$('deviceSelect').onchange=()=>{manualSelection=true;frameSignature='';historySignature='';refresh();};
$('dashboardAsk').onsubmit=async e=>{
  e.preventDefault();$('dashAskButton').disabled=true;$('dashAnswer').textContent='Reviewing the selected evidence…';
  try{const result=await post('/ask',{...filters(),question:$('dashQuestion').value,lang:$('dashLang').value,mode:$('dashMode').value});$('dashAnswer').textContent=result.text;$('dashAnswer').dir=result.text_direction||($('dashLang').value==='ar'?'rtl':'auto');$('dashNotice').textContent=result.notice;evidenceLinks(result.frames,$('dashEvidence'));await refresh();}
  catch(error){$('dashAnswer').textContent=error.message;}finally{$('dashAskButton').disabled=false;}
};
$('importForm').onsubmit=async e=>{
  e.preventDefault();const file=$('importFile').files[0];if(!file)return;
  if(file.size>8*1024*1024){$('importStatus').textContent='Choose an image smaller than 8 MB.';return;}
  $('importButton').disabled=true;$('importStatus').textContent='Analyzing image…';
  try{const body=new FormData();body.append('file',file);await api('/import?device=dataset',{method:'POST',body});manualSelection=true;$('deviceSelect').value='dataset';$('search').value='';$('since').value='';$('until').value='';$('importStatus').textContent='Imported. Ask about it using Recent frames or Search memory.';await refresh();}
  catch(error){$('importStatus').textContent=error.message;}finally{$('importButton').disabled=false;}
};
$('clearHistory').onclick=async()=>{
  if(!confirm(`Stop ${device()} and permanently delete its retained frames and question history?`))return;
  try{await api(`/devices/${device()}/history`,{method:'DELETE'});frameSignature='';historySignature='';await refresh();}catch(e){$('dashboardStatus').textContent=e.message;}
};
$('exportHistory').onclick=()=>{
  const blob=new Blob([JSON.stringify({device:device(),exported_at:new Date().toISOString(),questions:lastQuestions},null,2)],{type:'application/json'});
  const a=node('a');a.href=URL.createObjectURL(blob);a.download=`${device()}-questions.json`;a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000);
};
window.addEventListener('authlost',()=>{active=false;clearInterval(timer);protectedPreview.stop();if(window.stopUsers)window.stopUsers();});
/** Called from the Users panel: show one user's stream, map, timeline and questions below. */
window.openDevice=async device=>{
  openedDevice=device;manualSelection=true;frameSignature='';historySignature='';
  if(![...$('deviceSelect').options].some(o=>o.value===device)){const o=node('option',device);o.value=device;$('deviceSelect').append(o);}
  $('deviceSelect').value=device;await refresh();$('explorer').scrollIntoView({behavior:'smooth'});
};
window.addEventListener('pagehide',()=>{active=false;clearInterval(timer);protectedPreview.stop();window.stopUsers?.();});
initialize(async()=>{active=true;await refresh();clearInterval(timer);timer=setInterval(refresh,4000);if(window.startUsers)window.startUsers();});

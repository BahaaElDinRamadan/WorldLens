'use strict';
let active=false,timer=null,refreshing=false,previewDevice='',frameSignature='',historySignature='',lastQuestions=[];
let manualSelection = false;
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
async function refresh(){
  if(!active||refreshing)return;refreshing=true;
  try{
    const [devices,status]=await Promise.all([api('/devices'),api('/status')]);
    const current = device();
    const streaming = devices.find(d => isLive(status.devices[d.device]));
    const selected = !manualSelection && streaming && !isLive(status.devices[current])
      ? streaming.device : current;
    const all=new Map(devices.map(d=>[d.device,d]));if(!all.has('dataset'))all.set('dataset',{device:'dataset',frames:0});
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
    $('liveChip').textContent=st.privacy==='blocked'?'Image privacy blocked':live?'Filtered preview · '+device():'No active stream';
    if(live){if(previewDevice!==device()){previewDevice=device();$('liveImage').src=`/api/devices/${device()}/preview?t=${Date.now()}`;}$('liveImage').hidden=false;$('liveEmpty').hidden=true;}
    else {previewDevice='';$('liveImage').removeAttribute('src');$('liveImage').hidden=true;$('liveEmpty').hidden=false;}
    $('dashboardStatus').textContent=`${status.ready?'Ready':'Loading models'} · Search: ${status.analysis.search} · ${status.answer_mode} · ${status.processing.active_devices}/${status.processing.device_limit} active · detection queue ${status.processing.queue_size}/${status.processing.queue_capacity}`;
    $('retentionNote').textContent=`Frames and questions expire after ${status.retention_minutes} minutes. Downloaded dataset files remain on disk until you remove them.`;
  }catch(e){$('dashboardStatus').textContent=e.message;}
  finally{refreshing=false;}
}
$('liveImage').onerror=()=>{previewDevice='';};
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
window.addEventListener('authlost',()=>{active=false;clearInterval(timer);$('liveImage').removeAttribute('src');});
initialize(async()=>{active=true;await refresh();clearInterval(timer);timer=setInterval(refresh,4000);});

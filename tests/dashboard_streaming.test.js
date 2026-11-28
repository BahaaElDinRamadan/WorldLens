 'use strict';
const assert=require('node:assert/strict');
const {test}=require('node:test');
const vm=require('node:vm');
const fs=require('node:fs');
const flush=()=>new Promise(resolve=>setImmediate(resolve));
function setup(fetcher=async()=>({ok:false})){
  const timers=new Map(),urls=new Set(),revoked=[],requests=[];
  let clock=0;
  const image={removeAttribute(){this.src='';}};
  const context=vm.createContext({window:{},Uint8Array,TextDecoder,Date,Number,Blob,AbortController,encodeURIComponent,
    URL:{createObjectURL(){const url='blob:'+ ++clock;urls.add(url);return url;},revokeObjectURL(url){urls.delete(url);revoked.push(url);}},
    setTimeout(fn,ms){const id=++clock;timers.set(id,{fn,ms});return id;},clearTimeout(id){timers.delete(id);},
    fetch:async(url,options)=>{requests.push(url);return fetcher(url,options);}
  });
  vm.runInContext(fs.readFileSync('client/live-preview.js','utf8'),context);
  const statuses=[];
  return {context,image,timers,urls,revoked,requests,statuses,
    preview:new context.window.WorldLensProtectedPreview(image,s=>statuses.push(s))};
}
function multipart(bytes,ts=123){
  return Buffer.concat([Buffer.from(`--frame\r\nContent-Type: image/jpeg\r\nContent-Length: ${bytes.length}\r\nX-Frame-Received-At: ${ts}\r\nX-Frame-Age-Ms: 20\r\n\r\n`),Buffer.from(bytes),Buffer.from('\r\n')]);
}
test('multipart parsing survives arbitrary chunk boundaries and retains original frame timestamps',()=>{
  const d=setup(),frames=[];
  const parser=new d.context.window.WorldLensMultipartFrames((bytes,header)=>frames.push({bytes:[...bytes],header}));
  const stream=Buffer.concat([multipart([255,216,0,255,217]),multipart([255,216,1,255,217],456)]);
  for(const byte of stream)parser.push(Uint8Array.of(byte));
  assert.equal(frames.length,2);assert.equal(frames[0].header.receivedAt,123);assert.equal(frames[1].header.receivedAt,456);
  assert.deepEqual(frames[1].bytes,[255,216,1,255,217]);assert.ok(parser.buffer.length<10);
});
test('oversized or missing multipart lengths fail closed',()=>{
  const d=setup();
  for(const header of ['Content-Length: 99999999','Content-Type: image/jpeg']){
    const parser=new d.context.window.WorldLensMultipartFrames(()=>assert.fail('untrusted body was published'));
    assert.throws(()=>parser.push(Buffer.from('--frame\r\n'+header+'\r\n\r\n')),/Invalid protected frame length/);
  }
});
test('slow image decoder has only one waiting frame and releases blob resources on stop',()=>{
  const d=setup(),p=d.preview;p.device='phone';
  p.show(Uint8Array.of(1),{receivedAt:1},p.generation);
  for(let i=2;i<50;i++)p.show(Uint8Array.of(i),{receivedAt:i},p.generation);
  assert.equal(d.urls.size,1);assert.equal(p.pending.header.receivedAt,49);
  d.image.onload();assert.equal(d.urls.size,1);assert.equal(p.pending,null);
  d.image.onload();assert.equal(d.urls.size,0);assert.equal(p.frameReceivedAt,49);
  assert.equal(p.loads.length,2);p.stop();assert.equal(d.image.src,'');assert.equal(d.timers.size,0);
});
test('same selected device reuses one persistent stream; switching and logout abort it',async()=>{
  let active=0,maxActive=0;
  const d=setup(async(url,{signal})=>{
    active++;maxActive=Math.max(active,maxActive);
    let pending,released=false;
    const release=()=>{if(!released){released=true;active--;}pending?.reject(new Error('aborted'));};
    signal.addEventListener('abort',release,{once:true});
    return {ok:true,body:{getReader(){return {read:()=>new Promise((resolve,reject)=>{pending={resolve,reject};}),cancel:async()=>release()};}}};
  });
  d.preview.select('one');await flush();
  d.preview.select('one');await flush();assert.equal(d.requests.length,1);
  d.preview.select('two');await flush();assert.equal(d.requests.length,2);assert.equal(maxActive,1);
  d.preview.stop();await flush();assert.equal(active,0);assert.equal(d.timers.size,0);
});
test('continuous preview failure uses protected finite snapshots with no raw fallback',async()=>{
  const d=setup(async url=>url.includes('/preview')?{ok:false}:{ok:true,arrayBuffer:async()=>Uint8Array.of(255,216,255,217).buffer,
    headers:{get:name=>name==='X-Frame-Received-At'?'123':'25'}});
  d.preview.select('phone');await flush();
  assert.equal(d.requests.length,2);assert.ok(d.requests[1].endsWith('/snapshot'));
  assert.ok(d.statuses.some(s=>s.mode==='protected snapshots'));
  d.image.onload();assert.equal(d.preview.frameReceivedAt,123);
  const retry=[...d.timers.values()].find(t=>t.ms===1000);assert.ok(retry);
  d.preview.stop();await flush();assert.ok(d.requests.every(url=>/\/(preview|snapshot)$/.test(url)));
  assert.equal(d.urls.size,0);
});

'use strict';
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const {test} = require('node:test');

function dashboard() {
  let users = Array.from({length:6}, (_, i) => ({
    device:'phone-'+i, name:'Phone '+i, camera_live:true, online:true,
    paired:true, frames:0, detections:[], last_seen:Date.now()/1000
  }));
  const requests=[], images=[], elements=new Map(), intervals=new Map();
  let clock=0;
  class Element {
    constructor(tag) { this.tag=tag; this.children=[]; this.classList={toggle(){}}; }
    setAttribute() {}
    append(...children) { this.children.push(...children); }
    replaceChildren(...children) { this.children=children; }
    remove() { this.removed=true; }
    removeAttribute(name) { if(name==='src') this._src=''; }
    set src(value) { this._src=value; requests.push(value); }
    get src() { return this._src; }
  }
  const context=vm.createContext({
    $:id=>{ if(!elements.has(id))elements.set(id,new Element('div'));return elements.get(id); },
    node:(tag,text)=>{ const el=new Element(tag);el.textContent=text;if(tag==='img')images.push(el);return el; },
    api:async()=>users,post:async()=>({}),window:{},document:{title:'WorldLens'},
    Date,URL,Map,Set,encodeURIComponent,
    setInterval:fn=>{ intervals.set(++clock,fn);return clock; },
    clearInterval:id=>intervals.delete(id),setTimeout:()=>1,clearTimeout(){},
  });
  vm.runInContext(fs.readFileSync('client/users.js','utf8'),context);
  const flush=()=>new Promise(resolve=>setImmediate(resolve));
  return {
    context,requests,images,
    setUsers(value){users=value;},
    async start(){context.window.startUsers();await flush();},
    async tick(){for(const fn of intervals.values())fn();await flush();}
  };
}

test('six Users cards use finite snapshots and do not overlap pending image requests', async()=>{
  const d=dashboard();
  await d.start();
  assert.equal(d.requests.length,6);
  assert.ok(d.requests.every(url=>url.includes('/snapshot?')));
  assert.ok(d.requests.every(url=>!url.includes('/preview')));
  await d.tick();
  assert.equal(d.requests.length,6, 'do not replace a pending snapshot request');
  for(const image of d.images) image.onload();
  await d.tick();
  assert.equal(d.requests.length,12, 'refresh loaded thumbnails on the next Users poll');
  d.context.window.stopUsers();
  assert.ok(d.images.every(img=>img.src===''));
});

test('snapshot errors allow recovery at the next refresh', async()=>{
  const d=dashboard();
  await d.start();
  const failed=d.images[0];
  failed.onerror();
  assert.equal(failed.src,'');
  assert.equal(failed.removed,true);
  await d.tick();
  assert.equal(d.requests.length,7);
  assert.ok(d.requests.at(-1).includes('/phone-0/snapshot?'));
});

test('removing a user releases its pending thumbnail request', async()=>{
  const d=dashboard();
  await d.start();
  d.setUsers([]);
  await d.tick();
  assert.ok(d.images.every(img=>img.src===''));
  assert.equal(d.requests.length,6);
});

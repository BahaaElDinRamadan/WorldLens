/* One protected MJPEG fetch for the selected device; bounded decoding and snapshots. */
'use strict';
(() => {
  class MultipartFrames {
    constructor(onFrame) { this.buffer=new Uint8Array(0); this.header=null; this.onFrame=onFrame; }
    push(chunk) {
      if(this.buffer.length+chunk.length>2*1024*1024) throw new Error('Preview buffer limit');
      const next=new Uint8Array(this.buffer.length+chunk.length);
      next.set(this.buffer);next.set(chunk,this.buffer.length);this.buffer=next;
      while(true) {
        if(!this.header) {
          let end=-1;
          for(let i=0;i+3<this.buffer.length;i++) if(this.buffer[i]===13&&this.buffer[i+1]===10&&this.buffer[i+2]===13&&this.buffer[i+3]===10){end=i;break;}
          if(end<0){if(this.buffer.length>2048)throw new Error('Invalid preview headers');return;}
          const text=new TextDecoder().decode(this.buffer.slice(0,end));
          const length=Number(/Content-Length:\s*(\d+)/i.exec(text)?.[1]);
          if(!Number.isInteger(length)||length<1||length>1024*1024)throw new Error('Invalid protected frame length');
          this.header={length,receivedAt:Number(/X-Frame-Received-At:\s*([\d.]+)/i.exec(text)?.[1]),
            serverAgeMs:Number(/X-Frame-Age-Ms:\s*([\d.]+)/i.exec(text)?.[1]),arrivedAt:Date.now()};
          this.buffer=this.buffer.slice(end+4);
        }
        if(this.buffer.length<this.header.length)return;
        const bytes=this.buffer.slice(0,this.header.length),header=this.header;
        this.buffer=this.buffer.slice(this.header.length);this.header=null;
        this.onFrame(bytes,header);
      }
    }
  }
  class ProtectedPreview {
    constructor(image,onStatus=()=>{}) {
      this.image=image;this.onStatus=onStatus;this.generation=0;this.device='';
      this.loads=[];this.mode='disconnected';this.url=null;this.loading=false;this.pending=null;
    }
    select(device) {
      if(device===this.device)return;
      this.stop();this.device=device;
      if(device){const generation=this.generation;void this.run(device,generation);}
    }
    stop() {
      this.generation++;this.device='';this.controller?.abort();this.controller=null;
      if(this.pause){clearTimeout(this.pause.timer);this.pause.resolve();this.pause=null;}
      if(this.url)URL.revokeObjectURL(this.url);
      this.url=null;this.pending=null;this.loading=false;this.loads=[];this.mode='disconnected';
      this.decodeMs=this.snapshotRttMs=this.lastImageAt=this.frameReceivedAt=undefined;
      this.image.onload=null;this.image.onerror=null;this.image.removeAttribute('src');
      this.onStatus(this.diagnostics());
    }
    valid(generation){return generation===this.generation&&!!this.device;}
    async sleep(ms,generation) {
      if(!this.valid(generation))return;
      await new Promise(resolve=>{const timer=setTimeout(()=>{this.pause=null;resolve();},ms);this.pause={timer,resolve};});
    }
    show(bytes,header,generation) {
      if(!this.valid(generation))return;
      if(this.loading){this.pending={bytes,header,generation};return;}
      this.loading=true;
      const started=Date.now(),url=URL.createObjectURL(new Blob([bytes],{type:'image/jpeg'}));
      if(this.url)URL.revokeObjectURL(this.url);
      this.url=url;
      const finish=ok=>{
        if(!this.valid(generation)||this.url!==url)return;
        URL.revokeObjectURL(url);this.url=null;this.loading=false;
        if(ok){this.loads.push(Date.now());this.lastImageAt=Date.now();this.decodeMs=Date.now()-started;this.frameReceivedAt=header.receivedAt;this.serverAgeMs=header.serverAgeMs;}
        this.onStatus(this.diagnostics());
        const latest=this.pending;this.pending=null;
        if(latest)this.show(latest.bytes,latest.header,latest.generation);
      };
      this.image.onload=()=>finish(true);this.image.onerror=()=>finish(false);this.image.src=url;
    }
    diagnostics() {
      const now=Date.now();this.loads=this.loads.filter(t=>now-t<=3000);
      return {mode:this.mode,display_fps:this.loads.length/3,decode_ms:this.decodeMs,
        snapshot_http_rtt_ms:this.snapshotRttMs,display_age_ms:this.lastImageAt==null?null:now-this.lastImageAt};
    }
    async stream(device,generation) {
      const controller=new AbortController();this.controller=controller;
      const response=await fetch(`/api/devices/${encodeURIComponent(device)}/preview`,{signal:controller.signal,credentials:'same-origin',cache:'no-store'});
      if(!response.ok||!response.body)throw new Error('Continuous protected preview unavailable');
      const reader=response.body.getReader();
      const parser=new MultipartFrames((bytes,header)=>this.show(bytes,header,generation));
      this.mode='MJPEG';this.onStatus(this.diagnostics());
      try {
        while(this.valid(generation)) {
          const timeout=setTimeout(()=>controller.abort(),8000);
          let part;
          try{part=await reader.read();}finally{clearTimeout(timeout);}
          if(part.done)throw new Error('Preview stream ended');
          if(this.valid(generation))parser.push(part.value);
        }
      } finally {await reader.cancel().catch(()=>{});controller.abort();}
    }
    async snapshot(device,generation) {
      const controller=new AbortController();this.controller=controller;
      const timeout=setTimeout(()=>controller.abort(),4000);
      try {
        const started=Date.now();
        const response=await fetch(`/api/devices/${encodeURIComponent(device)}/snapshot`,{signal:controller.signal,credentials:'same-origin',cache:'no-store'});
        if(!response.ok)throw new Error('No current protected snapshot');
        const bytes=new Uint8Array(await response.arrayBuffer());
        if(!this.valid(generation))return;
        this.snapshotRttMs=Date.now()-started;
        this.show(bytes,{receivedAt:Number(response.headers.get('X-Frame-Received-At')),serverAgeMs:Number(response.headers.get('X-Frame-Age-Ms'))},generation);
      } finally {clearTimeout(timeout);controller.abort();}
    }
    async run(device,generation) {
      while(this.valid(generation)) {
        try {await this.stream(device,generation);}catch(error) {
          if(!this.valid(generation))return;
          this.controller?.abort();this.mode='protected snapshots';this.onStatus(this.diagnostics());
          // A finite request at a time. Retry continuous video after ten seconds.
          for(let i=0;i<10&&this.valid(generation);i++) {
            try{await this.snapshot(device,generation);}catch(ignored){if(this.valid(generation)){this.mode='reconnecting';this.onStatus(this.diagnostics());}}
            await this.sleep(1000,generation);
          }
        }
      }
    }
  }
  window.WorldLensProtectedPreview=ProtectedPreview;
  window.WorldLensMultipartFrames=MultipartFrames;
})();

'use strict';
const $ = id => document.getElementById(id);
async function api(path, options = {}) {
  const response = await fetch('/api' + path, options);
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    if (response.status === 401) {
      $('loginSection').hidden = false; $('appSection').hidden = true;
      window.dispatchEvent(new Event('authlost'));
    }
    const detail = typeof data.detail === 'string' ? data.detail : 'Invalid request. Check the fields.';
    throw new Error(detail || `Request failed (${response.status})`);
  }
  return data;
}
function post(path, data = {}) {
  return api(path, {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(data)});
}
function node(tag, text, cls) {
  const el = document.createElement(tag);
  if (text !== undefined) el.textContent = text;
  if (cls) el.className = cls;
  return el;
}
function localTime(ts) { return new Date(ts * 1000).toLocaleString(); }
function evidenceLinks(frames, container) {
  container.replaceChildren();
  for (const f of frames) {
    const link = node('a'); link.href = f.image_url; link.target='_blank'; link.rel='noopener';
    const img = node('img'); img.src=f.image_url; img.alt=`Evidence captured ${localTime(f.ts)}`;
    link.append(img); container.append(link);
  }
}
async function initialize(onReady) {
  $('loginForm').addEventListener('submit',async event => {
    event.preventDefault(); $('loginButton').disabled=true;
    try { await post('/login',{code:$('accessCode').value.trim()}); $('accessCode').value=''; await showApp(); }
    catch (e) { $('loginError').textContent=e.message; }
    finally { $('loginButton').disabled=false; }
  });
  $('logoutButton').addEventListener('click',async () => {
    window.dispatchEvent(new Event('authlost'));
    await post('/logout'); location.reload();
  });
  async function showApp() {
    $('loginSection').hidden=true; $('appSection').hidden=false;
    await onReady();
  }
  try { await api('/status'); await showApp(); }
  catch { $('loginSection').hidden=false; $('appSection').hidden=true; }
}

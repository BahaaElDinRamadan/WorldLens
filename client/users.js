'use strict';
/* Admin "Users" panel: one card per phone, SOS alerts, pairing QR codes and messages to the phone. */
(() => {
  let timer = null, busy = false, pairTimer = null;
  const cards = new Map();
  const fmtAgo = ts => {
    if (!ts) return 'never';
    const s = Math.max(0, Date.now() / 1000 - ts);
    return s < 60 ? `${Math.round(s)} s ago` : s < 3600 ? `${Math.round(s / 60)} min ago` : `${Math.round(s / 3600)} h ago`;
  };
  const mapUrl = loc => `https://www.openstreetmap.org/?mlat=${loc.lat}&mlon=${loc.lon}#map=18/${loc.lat}/${loc.lon}`;

  function field(parent, label) {
    const row = node('div', undefined, 'user-field');
    row.append(node('span', label, 'user-field-label'));
    const value = node('span', '', 'user-field-value');
    row.append(value); parent.append(row);
    return value;
  }

  function createCard(user) {
    const card = node('article', undefined, 'user-card');
    card.setAttribute('aria-label', user.name);
    const head = node('div', undefined, 'user-head');
    const title = node('h3', user.name);
    const chips = node('div', undefined, 'user-chips');
    head.append(title, chips);
    const media = node('div', undefined, 'user-media');
    const body = node('div', undefined, 'user-body');
    const refs = {card, title, chips, media, img: null, snapshotPending: false,
      seen: field(body, 'Last seen'), battery: field(body, 'Battery'), location: field(body, 'Location'),
      question: field(body, 'Last question'), stats: field(body, 'Camera')};
    const actions = node('div', undefined, 'user-actions');
    const open = node('button', 'Open'); open.type = 'button'; open.className = 'primary';
    open.onclick = () => window.openDevice && window.openDevice(user.device);
    const rename = node('button', 'Rename'); rename.type = 'button';
    rename.onclick = async () => {
      const name = prompt('New name for this phone', refs.title.textContent);
      if (!name || !name.trim()) return;
      try { await api(`/admin/users/${encodeURIComponent(user.device)}`, {method: 'PATCH', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({name: name.trim()})}); refresh(); }
      catch (e) { alert(e.message); }
    };
    const remove = node('button', 'Remove', 'danger'); remove.type = 'button';
    remove.onclick = async () => {
      if (!confirm(`Remove "${refs.title.textContent}"? The phone stops immediately and must be paired again.`)) return;
      try { await api(`/admin/users/${encodeURIComponent(user.device)}`, {method: 'DELETE'}); cards.get(user.device)?.card.remove(); cards.delete(user.device); refresh(); }
      catch (e) { alert(e.message); }
    };
    actions.append(open, rename, remove);
    const say = node('form', undefined, 'user-message');
    const input = node('input'); input.maxLength = 300; input.placeholder = 'Message to speak on the phone';
    input.setAttribute('aria-label', `Message for ${user.name}`);
    const lang = node('select'); lang.setAttribute('aria-label', 'Message language');
    for (const [v, t] of [['en', 'EN'], ['fr', 'FR'], ['ar', 'AR']]) { const o = node('option', t); o.value = v; lang.append(o); }
    const send = node('button', 'Send'); send.className = 'primary';
    const sent = node('span', '', 'small'); sent.setAttribute('role', 'status');
    say.append(input, lang, send, sent);
    say.onsubmit = async e => {
      e.preventDefault(); if (!input.value.trim()) return;
      send.disabled = true;
      try { await post(`/admin/users/${encodeURIComponent(user.device)}/message`, {text: input.value.trim(), lang: lang.value}); input.value = ''; sent.textContent = 'Sent. It will be spoken on the phone.'; }
      catch (err) { sent.textContent = err.message; }
      finally { send.disabled = false; setTimeout(() => { sent.textContent = ''; }, 5000); }
    };
    refs.message = say;
    card.append(head, media, body, actions, say);
    $('userGrid').append(card);
    cards.set(user.device, refs);
    return refs;
  }

  function update(refs, user) {
    refs.title.textContent = user.name;
    refs.card.classList.toggle('is-online', user.online);
    refs.card.classList.toggle('is-sos', !!user.sos);
    refs.chips.replaceChildren();
    if (user.sos) refs.chips.append(node('span', 'SOS', 'chip chip-sos'));
    refs.chips.append(node('span', user.online ? (user.camera_live ? 'Camera live' : 'Online') : 'Offline', user.online ? 'chip chip-online' : 'chip chip-offline'));
    if (user.transport) refs.chips.append(node('span', user.transport, 'chip'));
    if (user.stream_state) refs.chips.append(node('span', user.stream_state, 'chip'));
    if (!user.paired) refs.chips.append(node('span', 'Browser', 'chip'));
    // Finite snapshots reuse the protected server cache. Only the selected
    // large dashboard preview keeps a persistent MJPEG connection.
    if (user.camera_live) {
      if (!refs.img) {
        const img = node('img'); img.alt = `Face-filtered camera of ${user.name}`;
        refs.img = img;
        img.onload = () => { if (refs.img === img) refs.snapshotPending = false; };
        img.onerror = () => {
          if (refs.img !== img) return;
          refs.snapshotPending = false;
          img.removeAttribute('src'); img.remove(); refs.img = null;
        };
        refs.media.replaceChildren(img);
      }
      if (!refs.snapshotPending) {
        refs.snapshotPending = true;
        refs.img.src = `/api/devices/${encodeURIComponent(user.device)}/snapshot?t=${Date.now()}`;
      }
    } else {
      if (refs.img) { refs.img.removeAttribute('src'); refs.img.remove(); refs.img = null; }
      refs.snapshotPending = false;
      refs.media.replaceChildren(node('span', user.online ? 'Camera paused' : 'No camera', 'small'));
    }
    refs.seen.textContent = user.online ? 'now' : fmtAgo(user.last_seen);
    refs.battery.textContent = user.battery == null ? '—' : `${user.battery}%${user.charging ? ' (charging)' : ''}${user.battery <= 15 && !user.charging ? ' · low' : ''}`;
    refs.battery.classList.toggle('warn', user.battery != null && user.battery <= 15 && !user.charging);
    refs.location.replaceChildren();
    if (user.location) {
      const a = node('a', `${user.location.lat.toFixed(5)}, ${user.location.lon.toFixed(5)}`);
      a.href = mapUrl(user.location); a.target = '_blank'; a.rel = 'noopener noreferrer';
      refs.location.append(a, node('span', ` ±${user.location.accuracy == null ? '?' : Math.round(user.location.accuracy)} m · ${fmtAgo(user.location.fix_ts)}`, 'small'));
    } else refs.location.textContent = 'Not shared';
    refs.question.textContent = user.last_question ? `“${user.last_question.question}” → ${user.last_question.answer.slice(0, 140)}` : '—';
    const seen = (user.detections || []).map(d => d.label).slice(0, 5).join(', ');
    refs.stats.textContent = `${user.frames} retained frame(s)${seen ? ' · sees: ' + seen : ''}${user.privacy === 'blocked' ? ' · privacy filter blocked' : ''}`;
  }

  function sosBanner(users) {
    const banner = $('sosBanner');
    const alerts = users.filter(u => u.sos);
    banner.hidden = !alerts.length;
    banner.replaceChildren();
    for (const u of alerts) {
      const row = node('div', undefined, 'sos-row');
      const loc = u.sos.location || u.location;
      row.append(node('strong', `SOS from ${u.name}`), node('span', ` · ${fmtAgo(u.sos.ts)}`));
      if (loc) { const a = node('a', 'Open location'); a.href = mapUrl(loc); a.target = '_blank'; a.rel = 'noopener noreferrer'; row.append(' · ', a); }
      const view = node('button', 'View camera'); view.type = 'button'; view.onclick = () => window.openDevice && window.openDevice(u.device);
      const ack = node('button', 'Acknowledge', 'primary'); ack.type = 'button';
      ack.onclick = async () => { await post(`/admin/users/${encodeURIComponent(u.device)}/sos/ack`); refresh(); };
      row.append(view, ack);
      banner.append(row);
    }
    if (alerts.length && !document.title.startsWith('⚠')) document.title = '⚠ SOS · ' + document.title;
    if (!alerts.length) document.title = document.title.replace(/^⚠ SOS · /, '');
  }

  async function refresh() {
    if (busy) return; busy = true;
    try {
      const users = await api('/admin/users');
      const ids = new Set(users.map(u => u.device));
      for (const [id, refs] of cards) if (!ids.has(id)) { refs.img?.removeAttribute('src'); refs.card.remove(); cards.delete(id); }
      for (const user of users) update(cards.get(user.device) || createCard(user), user);
      // Keep the server's order (SOS first, then online, then by name).
      for (const user of users) $('userGrid').append(cards.get(user.device).card);
      const online = users.filter(u => u.online).length;
      $('usersSummary').textContent = users.length
        ? `${users.length} phone(s) · ${online} online${users.some(u => u.sos) ? ' · SOS active' : ''}`
        : 'No phones yet. Use “Pair a phone” to connect the first one.';
      sosBanner(users);
    } catch (e) { $('usersSummary').textContent = e.message; }
    finally { busy = false; }
  }

  // Pairing -------------------------------------------------------------------------------------
  $('pairButton').onclick = () => { $('pairPanel').hidden = false; $('pairName').focus(); };
  $('pairClose').onclick = () => { $('pairPanel').hidden = true; $('pairResult').hidden = true; clearInterval(pairTimer); };
  $('pairForm').onsubmit = async e => {
    e.preventDefault(); $('pairCreate').disabled = true;
    try {
      const p = await post('/admin/pairings', {name: $('pairName').value.trim()});
      $('pairQr').src = p.qr; $('pairCode').textContent = p.code;
      $('pairUrls').textContent = (p.pinned ? 'Secure (pinned certificate). ' : 'USB only: the server runs without HTTPS. ') + 'Addresses: ' + p.urls.join(', ');
      $('pairResult').hidden = false;
      clearInterval(pairTimer);
      const tick = () => {
        const left = Math.round(p.expires - Date.now() / 1000);
        $('pairExpiry').textContent = left > 0 ? `Valid for ${Math.floor(left / 60)}:${String(left % 60).padStart(2, '0')}, one phone only.` : 'Expired. Create a new code.';
        if (left <= 0) { clearInterval(pairTimer); $('pairQr').removeAttribute('src'); }
      };
      tick(); pairTimer = setInterval(tick, 1000);
      refresh();
    } catch (err) { $('pairExpiry').textContent = err.message; $('pairResult').hidden = false; }
    finally { $('pairCreate').disabled = false; }
  };

  window.startUsers = () => { refresh(); clearInterval(timer); timer = setInterval(refresh, 3000); };
  window.stopUsers = () => { clearInterval(timer); for (const refs of cards.values()) { refs.img?.removeAttribute('src'); refs.snapshotPending = false; } };
})();

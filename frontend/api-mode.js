/* Connects the demo UI to the FastAPI backend. Loaded after the page script, it replaces the
   in-browser simulation with real calls: login (JWT), snapshot, agent, approvals, assistant, audit. */
(function () {
  const API = window.API_URL; let TOKEN = null;
  const ROLEMAP = { mgr: 'karthika', staff: 'ravi', fin: 'meera' };
  const RESTRICT = { mgr: 'mgr', manager: 'mgr', staff: 'staff', finance: 'fin' };

  async function api(path, opt = {}) {
    let r;
    try {
      r = await fetch(API + path, { method: opt.method || 'GET',
        headers: { 'Content-Type': 'application/json', ...(TOKEN ? { Authorization: 'Bearer ' + TOKEN } : {}) },
        body: opt.body ? JSON.stringify(opt.body) : undefined });
    } catch (e) { toast('Cannot reach the backend at ' + API); throw e; }
    if (!r.ok) {
      const e = await r.json().catch(() => ({}));
      toast(r.status === 403 ? 'Access denied: ' + (e.detail || 'forbidden') : (typeof e.detail === 'string' ? e.detail : 'Request failed'));
      if (r.status === 403 && TOKEN) sync();
      throw e;
    }
    return r.json();
  }

  const FCC = {};
  const mapRec = p => ({ id: p.id, p: p.product, type: p.type, from: p.from_branch, to: p.to_branch, qty: p.qty, status: p.status, why: p.reason });
  const mapX = t => ({ id: t.code, _id: t.id, p: t.product, type: t.type, from: t.from_branch, to: t.to_branch, qty: t.qty,
                       cost: t.cost || 0, saved: t.saved || 0, st: t.status === 'received' ? 'Received' : 'In transit' });

  async function sync() {
    const s = await api('/snapshot');
    for (const p in D) for (const b of BR) D[p][b] = [0, 0, 0];
    s.inventory.forEach(r => { D[r.product][r.branch] = [r.stock, r.pending, r.forecast]; });
    S.events = s.events.map(e => ({ b: e.branch, n: e.name, u: e.uplift_pct, p: e.product }));
    S.recs = s.proposals.map(mapRec); S.ran = S.recs.length > 0; S.stepIdx = S.ran ? STEPS.length : -1;
    S.xfers = s.transfers.map(mapX);
    Object.keys(FCC).forEach(k => delete FCC[k]);
    if (can('audit')) {
      const a = await api('/audit');
      S.log = a.map(l => ({ t: l.ts.slice(11, 16), who: l.role, m: (l.allowed ? '' : 'Blocked: ') + l.action + (l.detail ? ' (' + l.detail + ')' : '') }));
    }
    render();
  }

  signin = async function (r) {
    try {
      const res = await api('/auth/login', { method: 'POST', body: { username: ROLEMAP[r], password: 'demo123' } });
      TOKEN = res.access_token; S.role = RESTRICT[res.role_name]; S.view = 'dash';
      USERS[S.role].n = res.name;
      if (res.branch) { S.br = res.branch; S.sp.b = res.branch; }
      await sync();
    } catch (e) { /* toast already shown */ }
  };
  signout = function () { TOKEN = null; S.role = null; render(); };

  series = function (p, b) {   // real Holt-Winters forecast from the backend
    const k = p + '|' + b, c = FCC[k];
    if (!c) {
      FCC[k] = { forecast: Array(7).fill(1), history: Array(14).fill(1), last_year: Array(7).fill(1) };
      api(`/forecast?product=${p}&branch=${b}`).then(x => { FCC[k] = x; render(); }).catch(() => { delete FCC[k]; });
    }
    const x = FCC[k]; return { fc: x.forecast, hist: x.history, ly: x.last_year };
  };

  runAgent = async function () {
    if (!can('run')) return deny('run the agent');
    S.ran = false; S.recs = [];
    const call = api('/agent/run', { method: 'POST' });
    for (let i = 0; i < STEPS.length; i++) { S.stepIdx = i; render(); await new Promise(r => setTimeout(r, 300)); }
    try { const r = await call; await sync(); toast(`Agent proposed ${r.proposals.length} actions (${r.engine})`); }
    catch (e) { S.stepIdx = -1; render(); }
  };
  decide = async function (id, ok) {
    if (!can('approve')) return deny('approve or reject plans');
    try { await api(`/proposals/${id}/decision`, { method: 'POST', body: { approve: ok } }); toast(ok ? 'Approved. Inventory records updated.' : 'Rejected. Logged in the audit trail.'); await sync(); } catch (e) {}
  };
  recv = async function (i) {
    try { await api(`/transfers/${S.xfers[i]._id}/receive`, { method: 'POST' }); toast('Stock updated'); await sync(); } catch (e) {}
  };
  addEv = async function () {
    const n = document.getElementById('evn').value.trim() || 'Local event', u = +document.getElementById('evu').value || 0;
    try { await api('/events', { method: 'POST', body: { branch: S.br, product: S.prod, name: n, uplift_pct: u } }); toast('Event added. Forecast updated.'); await sync(); } catch (e) {}
  };
  saveStock = async function () {
    const v = document.getElementById('cnt').value, w = document.getElementById('why').value;
    if (v === '') return toast('Enter the counted units.');
    try { await api('/stock-counts', { method: 'POST', body: { branch: S.sp.b, product: S.sp.p, counted: +v, reason: w } }); toast('Stock updated. Re-run the agent for fresh advice.'); await sync(); } catch (e) {}
  };
  ask = async function (q) {
    q = q || document.getElementById('q').value; if (!q.trim()) return;
    S.chat.push({ u: 1, x: q }); render();
    try {
      const r = await api('/assistant/chat', { method: 'POST', body: { message: q } });
      S.chat.push({ x: r.answer, t: r.tools.concat(r.sources.map(s => 'doc: ' + s)) });
    } catch (e) { S.chat.push({ x: 'The assistant could not answer that.', t: [] }); }
    render();
  };
  tryAct = async function (k, l, b) {   // hits the real server-side permission checks
    try { await api(`/rbac/probe/${k}` + (b ? `?branch=${b}` : '')); toast('Allowed: ' + l); } catch (e) {}
    await sync();
  };
  deny = function (a) { toast('Access denied: your role cannot ' + a + '.'); };
  const _fcV = fcV;   // show the backend's real drivers and model name
  fcV = function () {
    let h = _fcV(); const x = FCC[S.prod + '|' + S.br];
    if (x && x.drivers) h = h.replace(/<ul style="padding-left:18px;margin:0 0 10px">.*?<\/ul>/s,
      `<ul style="padding-left:18px;margin:0 0 10px">${x.drivers.map(d => `<li>${d}</li>`).join('')}</ul><small style="color:var(--mute)">Model: ${x.model}</small>`);
    return h;
  };
})();

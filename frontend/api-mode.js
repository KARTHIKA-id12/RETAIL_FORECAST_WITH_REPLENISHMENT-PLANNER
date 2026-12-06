/* Connects the StockSense UI to the FastAPI GenAI/ML backend:
   JWT auth, real ML forecasting + backtest metrics, LangGraph agent runs, ChromaDB RAG,
   multi-turn tool-calling assistant, approvals, audit log, and live AI telemetry. */
(function () {
  const API = window.API_URL;
  let TOKEN = null;
  const ROLEMAP = { mgr: 'karthika', staff: 'ravi', fin: 'meera' };
  const RESTRICT = { mgr: 'mgr', manager: 'mgr', staff: 'staff', finance: 'fin' };

  async function api(path, opt = {}) {
    let r;
    try {
      r = await fetch(API + path, {
        method: opt.method || 'GET',
        headers: { 'Content-Type': 'application/json', ...(TOKEN ? { Authorization: 'Bearer ' + TOKEN } : {}) },
        body: opt.body ? JSON.stringify(opt.body) : undefined,
      });
    } catch (e) {
      toast('Cannot reach the backend at ' + API);
      throw e;
    }
    if (!r.ok) {
      const e = await r.json().catch(() => ({}));
      toast(
        r.status === 403
          ? 'Access denied: ' + (e.detail || 'forbidden')
          : typeof e.detail === 'string'
          ? e.detail
          : 'Request failed'
      );
      if (r.status === 403 && TOKEN) sync();
      throw e;
    }
    return r.json();
  }

  async function apiUpload(path, formData) {
    let r;
    try {
      r = await fetch(API + path, {
        method: 'POST',
        headers: TOKEN ? { Authorization: 'Bearer ' + TOKEN } : {},
        body: formData,
      });
    } catch (e) {
      toast('Cannot reach the backend at ' + API);
      throw e;
    }
    if (!r.ok) {
      const e = await r.json().catch(() => ({}));
      toast(typeof e.detail === 'string' ? e.detail : 'Upload failed');
      throw e;
    }
    return r.json();
  }

  const FCC = {};
  const mapRec = p => ({
    id: p.id, p: p.product, type: p.type, from: p.from_branch, to: p.to_branch,
    qty: p.qty, status: p.status, why: p.reason,
  });
  const mapX = t => ({
    id: t.code, _id: t.id, p: t.product, type: t.type, from: t.from_branch, to: t.to_branch,
    qty: t.qty, cost: t.cost || 0, saved: t.saved || 0,
    st: t.status === 'received' ? 'Received' : 'In transit',
  });

  async function refreshStatus() {
    if (!TOKEN) return;
    try {
      const [aiSt, dsInfo] = await Promise.all([api('/ai/status'), api('/dataset/summary')]);
      S.aiStatus = aiSt;
      S.datasetInfo = dsInfo;
      render();
    } catch (e) {}
  }

  async function sync() {
    const s = await api('/snapshot');
    if (Array.isArray(s.branches) && s.branches.length) {
      BR.length = 0;
      s.branches.forEach(b => BR.push(b));
    }
    if (Array.isArray(s.products)) {
      s.products.forEach(pr => {
        PR[pr.name] = { cost: pr.unit_cost || (PR[pr.name] ? PR[pr.name].cost : 1000), mrp: pr.mrp };
        if (!D[pr.name]) D[pr.name] = {};
        BR.forEach(b => { D[pr.name][b] = [0, 0, 0]; });
      });
    } else {
      for (const p in D) for (const b of BR) D[p][b] = [0, 0, 0];
    }
    s.inventory.forEach(r => {
      if (!D[r.product]) D[r.product] = {};
      D[r.product][r.branch] = [r.stock, r.pending, r.forecast];
    });
    S.events = s.events.map(e => ({ b: e.branch, n: e.name, u: e.uplift_pct, p: e.product }));
    S.recs = s.proposals.map(mapRec);
    S.ran = S.recs.length > 0 || !!s.last_run;
    S.stepIdx = S.ran ? STEPS.length : -1;
    S.execSummary = s.last_run && s.last_run.executive_summary ? s.last_run.executive_summary : '';
    S.xfers = s.transfers.map(mapX);
    Object.keys(FCC).forEach(k => delete FCC[k]);
    if (can('audit')) {
      const a = await api('/audit');
      S.log = a.map(l => ({
        t: l.ts.slice(11, 16),
        who: l.role,
        m: (l.allowed ? '' : 'Blocked: ') + l.action + (l.detail ? ' (' + l.detail + ')' : ''),
      }));
    }
    render();
  }

  signin = async function (r) {
    try {
      const res = await api('/auth/login', { method: 'POST', body: { username: ROLEMAP[r], password: 'demo123' } });
      TOKEN = res.access_token;
      S.role = RESTRICT[res.role_name];
      S.view = 'dash';
      S.chat = [];
      USERS[S.role].n = res.name;
      if (res.branch) {
        S.br = res.branch;
        S.sp.b = res.branch;
      }
      await sync();
      refreshStatus();
      try {
        const hist = await api('/assistant/history');
        if (Array.isArray(hist.messages) && hist.messages.length) {
          S.chat = hist.messages.map(m => ({
            u: m.role === 'user' ? 1 : 0,
            x: m.content,
            t: m.role === 'assistant' ? (m.tools || []).concat((m.sources || []).map(x => 'doc: ' + x)) : undefined,
            trace: m.react_trace || [],
          }));
          render();
        }
      } catch (e) {}
    } catch (e) { /* toast already shown */ }
  };

  signout = function () {
    TOKEN = null;
    S.role = null;
    S.aiStatus = null;
    S.datasetInfo = null;
    S.evalsReport = null;
    S.policiesList = null;
    S.retrainResult = null;
    S.chat = [];
    render();
  };

  series = function (p, b) {
    const k = p + '|' + b, c = FCC[k];
    if (!c) {
      FCC[k] = { forecast: Array(7).fill(1), history: Array(14).fill(1), last_year: Array(7).fill(1) };
      api(`/forecast?product=${encodeURIComponent(p)}&branch=${encodeURIComponent(b)}`)
        .then(x => { FCC[k] = x; render(); })
        .catch(() => { delete FCC[k]; });
    }
    const x = FCC[k];
    return { fc: x.forecast, hist: x.history, ly: x.last_year };
  };

  runAgent = async function () {
    if (!can('run')) return deny('run the agent');
    S.ran = false;
    S.recs = [];
    const call = api('/agent/run', { method: 'POST' });
    for (let i = 0; i < STEPS.length; i++) {
      S.stepIdx = i;
      render();
      await new Promise(r => setTimeout(r, 220));
    }
    try {
      const r = await call;
      S.execSummary = r.executive_summary || '';
      await sync();
      refreshStatus();
      toast(`LangGraph proposed ${r.proposals.length} actions (${r.engine}, ${r.rag_backend})`);
    } catch (e) {
      S.stepIdx = -1;
      render();
    }
  };

  decide = async function (id, ok) {
    if (!can('approve')) return deny('approve or reject plans');
    try {
      await api(`/proposals/${id}/decision`, { method: 'POST', body: { approve: ok } });
      toast(ok ? 'Approved. Inventory records updated.' : 'Rejected. Logged in the audit trail.');
      await sync();
    } catch (e) {}
  };

  recv = async function (i) {
    try {
      await api(`/transfers/${S.xfers[i]._id}/receive`, { method: 'POST' });
      toast('Stock updated');
      await sync();
    } catch (e) {}
  };

  addEv = async function () {
    const n = document.getElementById('evn').value.trim() || 'Local event';
    const u = +document.getElementById('evu').value || 0;
    try {
      await api('/events', { method: 'POST', body: { branch: S.br, product: S.prod, name: n, uplift_pct: u } });
      toast('Event added. ML forecast updated.');
      await sync();
    } catch (e) {}
  };

  saveStock = async function () {
    const v = document.getElementById('cnt').value;
    const w = document.getElementById('why').value;
    if (v === '') return toast('Enter the counted units.');
    try {
      await api('/stock-counts', { method: 'POST', body: { branch: S.sp.b, product: S.sp.p, counted: +v, reason: w } });
      toast('Stock updated. Re-run the agent for fresh advice.');
      await sync();
    } catch (e) {}
  };

  ask = async function (q) {
    q = q || document.getElementById('q').value;
    if (!q.trim()) return;
    S.chat.push({ u: 1, x: q });
    render();
    try {
      const r = await api('/assistant/chat', { method: 'POST', body: { message: q, session_id: 'default' } });
      const badges = (r.tools || []).concat((r.sources || []).map(s => 'doc: ' + s));
      if (r.engine) badges.unshift('graph: ' + r.engine);
      S.chat.push({ x: r.answer, t: badges, trace: r.react_trace || [] });
    } catch (e) {
      S.chat.push({ x: 'The assistant could not answer that.', t: [] });
    }
    render();
  };

  tryAct = async function (k, l, b) {
    try {
      await api(`/rbac/probe/${k}` + (b ? `?branch=${encodeURIComponent(b)}` : ''));
      toast('Allowed: ' + l);
    } catch (e) {}
    await sync();
  };

  deny = function (a) {
    toast('Access denied: your role cannot ' + a + '.');
  };

  window.runRagSearch = async function () {
    const inp = document.getElementById('ragq');
    const out = document.getElementById('ragres');
    if (!inp || !out || !inp.value.trim()) return;
    out.innerHTML = '<small style="color:var(--mute)">Searching ChromaDB vector index...</small>';
    try {
      const r = await api(`/rag/search?q=${encodeURIComponent(inp.value.trim())}&k=3`);
      out.innerHTML = `<div style="margin-bottom:6px"><span class="tag t-blue">${r.backend}</span></div>` +
        r.results.map(d => `<div style="padding:8px;border:1px solid var(--line);border-radius:8px;margin-bottom:6px"><b>${d.source}</b> · <small style="color:var(--mute)">${d.section || ''} (score ${d.score})</small><div>${d.text}</div></div>`).join('');
    } catch (e) {
      out.innerHTML = '<small style="color:var(--red)">RAG query failed.</small>';
    }
  };

  const _render = render;
  render = function () {
    _render();
    if (!S.role || !S.aiStatus) return;
    const m = document.getElementById('main');
    if (!m) return;
    const ai = S.aiStatus;
    const llmLabel = ai.llm.provider === 'none'
      ? 'Rules-only'
      : `${(ai.llm.model || '').split('/').pop()} (${ai.llm.ready ? 'Ready' : ai.llm.loading ? 'Loading...' : 'Fallback'})`;
    const dsRows = ai.dataset && ai.dataset.total_sales_rows ? `${ai.dataset.total_sales_rows.toLocaleString('en-IN')} sales rows` : 'Dataset ready';
    const bar = document.createElement('div');
    bar.className = 'card';
    bar.style.cssText = 'padding:8px 14px;margin-bottom:14px;display:flex;gap:8px;flex-wrap:wrap;align-items:center;font-size:12px';
    bar.innerHTML = `<span class="tag t-blue">Orchestration: ${ai.orchestration.engine}</span>`
      + `<span class="tag t-teal">RAG: ${ai.rag.backend} (${ai.rag.chunks} chunks)</span>`
      + `<span class="tag t-amber">LLM: ${llmLabel}</span>`
      + `<span class="tag t-blue">Data: ${dsRows}</span>`;
    if (m.children.length > 1) m.insertBefore(bar, m.children[1]);
    else m.appendChild(bar);
  };

  const _fcV = fcV;
  fcV = function () {
    let h = _fcV();
    const x = FCC[S.prod + '|' + S.br];
    if (x && x.drivers) {
      const m = x.metrics || {};
      const cands = x.candidates || {};
      const lbRows = Object.keys(cands).map(k =>
        `<tr><td><b>${k}</b>${k === x.model ? ' <span class="tag t-teal">selected</span>' : ''}</td><td>${cands[k].mae}</td><td>${cands[k].rmse}</td><td>${cands[k].wape}%</td></tr>`
      ).join('');
      const ciSum = x.lower_bound ? `${x.lower_bound.reduce((a, b) => a + b, 0)}–${x.upper_bound.reduce((a, b) => a + b, 0)}` : '—';
      h = h.replace(
        /<ul style="padding-left:18px;margin:0 0 10px">.*?<\/ul>/s,
        `<ul style="padding-left:18px;margin:0 0 10px">${x.drivers.map(d => `<li>${d}</li>`).join('')}</ul>` +
        `<div style="margin-bottom:10px;font-size:12px;color:var(--mute)">Model: <b>${x.model}</b> · 14d Backtest WAPE: <b>${m.wape ?? '—'}%</b> · MAE: <b>${m.mae ?? '—'}</b> · 90% CI (7d): <b>${ciSum}</b></div>`
      );
      if (lbRows) {
        h += `<div class="card scroll" style="margin-top:14px"><h3>14-Day Holdout Backtest Model Comparison (${S.prod} at ${S.br})</h3><table><tr><th>Model</th><th>MAE</th><th>RMSE</th><th>WAPE</th></tr>${lbRows}</table></div>`;
      }
    }
    return h;
  };

  const _recV = recV;
  recV = function () {
    let h = _recV();
    if (S.execSummary && can('cost')) {
      h = h.replace('<div class="grid g2">', `<div class="card" style="margin-bottom:14px;border-left:4px solid var(--blue)"><h3>LangGraph Executive Summary</h3><p style="margin:0">${S.execSummary}</p></div><div class="grid g2">`);
    }
    return h;
  };

  ai = function () {
    const chips = [
      'Why is Delhi short on headphones?',
      'Check Delhi Headphones stock, forecast, and transfer policy',
      'What if Delhi Headphones demand rises 30%?',
      'Why transfer instead of purchase?',
      'What did we spend and save?',
    ];
    const esc = s => String(s || '').replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
    const msgs = S.chat.map(m => {
      const badges = m.t ? `<div style="margin-top:6px">${m.t.map(t => `<span class="tag t-blue">${esc(t)}</span> `).join('')}</div>` : '';
      const trace = (m.trace && m.trace.length)
        ? `<details style="margin-top:6px;font-size:12px"><summary style="cursor:pointer;color:var(--mute)">ReAct Reasoning Trace (${m.trace.length} step${m.trace.length > 1 ? 's' : ''})</summary>` +
          m.trace.map(s => `<div style="margin-top:4px;padding:6px 8px;border-left:2px solid var(--teal);background:var(--card);border-radius:4px"><b>Hop ${s.hop}</b> <span class="tag t-amber">${esc(s.mode)}</span><br><i>Thought:</i> ${esc(s.thought)}<br><i>Action:</i> <code>${esc(s.action)}(${esc(JSON.stringify(s.args || {}))})</code><br><i>Observation:</i> ${esc(s.observation)}</div>`).join('') +
          `</details>`
        : '';
      return `<div class="m ${m.u ? 'u' : ''}">${esc(m.x)}${badges}${trace}</div>`;
    }).join('');
    return `<div class="top"><div><h1>AI inventory assistant</h1><p>LangGraph ReAct agent with RBAC-filtered tools, ChromaDB RAG, and conversation memory</p></div></div>` +
      `<div class="card"><div class="chat" id="chat"><div class="m">Hello. I can explain demand signals, simulate scenarios, and retrieve policy rules. What would you like to know?</div>${msgs}</div>` +
      `<div class="chips">${chips.map(q => `<button class="btn" onclick="ask('${q}')">${q}</button>`).join('')}</div>` +
      `<div style="display:flex;gap:8px;margin-top:10px"><input id="q" style="flex:1" placeholder="Ask about stock, demand, what-if scenarios, or policy" onkeydown="if(event.key=='Enter')ask()"><button class="btn pri" onclick="ask()">Send</button></div></div>`;
  };

  const _howV = howV;
  howV = function () {
    let h = _howV();
    const ds = S.datasetInfo;
    const dsHtml = ds && ds.ready
      ? `<p style="margin:0 0 8px"><b>${ds.total_sales_rows.toLocaleString('en-IN')}</b> daily sales rows (${ds.date_range.start} to ${ds.date_range.end}) · <b>${ds.branches}</b> branches · <b>${ds.products}</b> products · <b>${ds.suppliers}</b> suppliers.</p>` +
        Object.entries(ds.files || {}).map(([f, info]) => `<span class="tag t-blue" style="margin:0 6px 6px 0">${f}: ${info.rows} rows</span>`).join('')
      : '<p style="margin:0">Dataset loading...</p>';
    h += `<div class="grid g2" style="margin-top:14px">
      <div class="card"><h3>Dataset Pipeline (CSV → DB)</h3>${dsHtml}</div>
      <div class="card"><h3>Live ChromaDB Vector RAG Probe</h3>
        <div style="display:flex;gap:8px;margin-bottom:10px"><input id="ragq" style="flex:1" value="When should we prefer transfer over supplier purchase?" placeholder="Query policy documents"><button class="btn pri" onclick="runRagSearch()">Search RAG</button></div>
        <div id="ragres"><small style="color:var(--mute)">Queries persisted ChromaDB + MiniLM embeddings directly.</small></div>
      </div>
    </div>`;
    return h;
  };

  window.runEvals = async function () {
    S.evalsLoading = true;
    render();
    try {
      S.evalsReport = await api('/evals/summary');
      toast('RAG, ML & Guardrail benchmarks updated.');
    } catch (e) {}
    S.evalsLoading = false;
    render();
  };

  window.evalsV = function () {
    const r = S.evalsReport;
    if (!r && !S.evalsLoading) {
      setTimeout(() => { if (!S.evalsReport && !S.evalsLoading) window.runEvals(); }, 10);
    }
    if (!r) {
      return `<div class="top"><div><h1>GenAI &amp; ML Evaluations</h1><p>RAG retrieval quality, 24-series forecasting backtests, and safety guardrails</p></div>` +
        `<button class="btn pri" onclick="runEvals()" disabled>Running benchmark...</button></div><div class="card">Evaluating ChromaDB RAG, 24 SKU-branch backtests, and guardrails...</div>`;
    }
    const rag = r.rag, fc = r.forecasting, gd = r.guardrails;
    const wins = Object.entries(fc.model_wins || {}).map(([m, c]) => `<span class="tag t-teal" style="margin-right:6px">${m}: ${c} series</span>`).join('');
    const ragRows = (rag.cases || []).map(c =>
      `<tr><td>${c.query}</td><td>${c.expected_sources.join(', ')}</td><td>${c.retrieved_sources.join(', ')}</td><td><span class="tag ${c.hit ? 't-teal' : 't-red'}">${c.hit ? 'Hit' : 'Miss'}</span></td><td>${c.reciprocal_rank}</td><td>${c.top_score}</td></tr>`
    ).join('');
    const fcRows = (fc.scorecard || []).map(x =>
      `<tr><td>${x.product}</td><td>${x.branch}</td><td><b>${x.selected_model}</b></td><td>${x.mae}</td><td>${x.rmse}</td><td>${x.wape}%</td><td>${x.forecast_7d}</td><td>${x.ci_90_7d[0]}–${x.ci_90_7d[1]}</td></tr>`
    ).join('');
    const gdTags = (gd.checks || []).map(c => `<span class="tag ${c.passed ? 't-teal' : 't-red'}" style="margin:0 6px 6px 0">${c.passed ? '✓' : '✗'} ${c.name}</span>`).join('');
    return `<div class="top"><div><h1>GenAI &amp; ML Evaluations</h1><p>RAG (${rag.backend}), ${fc.series_evaluated}-series 14d holdout ML backtest, and numeric guardrails</p></div>` +
      `<button class="btn pri" onclick="runEvals()" ${S.evalsLoading ? 'disabled' : ''}>${S.evalsLoading ? 'Running...' : 'Re-run benchmark'}</button></div>` +
      `<div class="grid g4"><div class="card kpi"><b>${(rag.hit_at_k * 100).toFixed(0)}%</b><span>RAG Hit@${rag.k} (${rag.num_queries} queries)</span></div>` +
      `<div class="card kpi"><b>${rag.mrr}</b><span>RAG Mean Reciprocal Rank</span></div>` +
      `<div class="card kpi"><b>${fc.mean_wape}%</b><span>Mean 14d Backtest WAPE</span></div>` +
      `<div class="card kpi"><b style="color:var(--teal)">${gd.passed}/${gd.total}</b><span>Guardrail checks passed</span></div></div>` +
      `<div class="card" style="margin-top:14px"><h3>Model Win Distribution &amp; Guardrails</h3><div style="margin-bottom:8px">${wins}</div><div>${gdTags}</div></div>` +
      `<div class="card scroll" style="margin-top:14px"><h3>RAG Retrieval Quality (${rag.backend}, ${rag.chunks_indexed} chunks)</h3><table><tr><th>Query</th><th>Expected</th><th>Retrieved (Top-${rag.k})</th><th>Hit</th><th>MRR</th><th>Top Score</th></tr>${ragRows}</table></div>` +
      `<div class="card scroll" style="margin-top:14px"><h3>Cross-SKU ML Backtest Scorecard (${fc.series_evaluated} series · Mean MAE ${fc.mean_mae})</h3><table><tr><th>Product</th><th>Branch</th><th>Selected Model</th><th>MAE</th><th>RMSE</th><th>WAPE</th><th>7d Forecast</th><th>90% CI</th></tr>${fcRows}</table></div>`;
  };

  async function loadPolicies() {
    if (!TOKEN) return;
    try {
      S.policiesList = await api('/policies/list');
      render();
    } catch (e) {}
  }

  window.uploadCsvData = async function (kind) {
    const inp = document.getElementById(kind === 'sales' ? 'salesCsvFile' : 'invCsvFile');
    if (!inp || !inp.files || !inp.files[0]) return toast('Choose a CSV file first.');
    const fd = new FormData();
    fd.append('file', inp.files[0]);
    const modeEl = document.getElementById('salesMode');
    const qs = kind === 'sales' && modeEl ? `?mode=${encodeURIComponent(modeEl.value)}` : '';
    try {
      const res = await apiUpload(`/dataset/upload/${kind}${qs}`, fd);
      toast(kind === 'sales' ? `Ingested ${res.rows_ingested} sales rows.` : `Updated ${res.rows_updated} inventory rows.`);
      S.evalsReport = null;
      await sync();
      refreshStatus();
    } catch (e) {}
  };

  window.uploadPolicyDoc = async function () {
    const inp = document.getElementById('polFile');
    const nameEl = document.getElementById('polName');
    const textEl = document.getElementById('polText');
    const fd = new FormData();
    if (inp && inp.files && inp.files[0]) {
      fd.append('file', inp.files[0]);
    } else if (nameEl && textEl && nameEl.value.trim() && textEl.value.trim()) {
      const fname = nameEl.value.trim().endsWith('.md') ? nameEl.value.trim() : nameEl.value.trim() + '.md';
      fd.append('file', new Blob([textEl.value], { type: 'text/markdown' }), fname);
    } else {
      return toast('Select a .md file or enter a filename and policy text.');
    }
    try {
      const res = await apiUpload('/policies/upload', fd);
      toast(`Indexed ${res.filename} (${res.total_chunks} total ChromaDB chunks).`);
      await loadPolicies();
      refreshStatus();
    } catch (e) {}
  };

  window.deletePolicyDoc = async function (fname) {
    try {
      await api(`/policies/${encodeURIComponent(fname)}`, { method: 'DELETE' });
      toast(`Deleted ${fname} and re-indexed RAG.`);
      await loadPolicies();
      refreshStatus();
    } catch (e) {}
  };

  window.retrainModels = async function () {
    S.retraining = true;
    render();
    try {
      const res = await api('/models/retrain', { method: 'POST' });
      S.retrainResult = res;
      S.evalsReport = null;
      toast(`Retrained 24 models (Mean WAPE ${res.forecasting.mean_wape}%) & re-indexed ${res.rag.chunks} RAG chunks.`);
      await sync();
      refreshStatus();
    } catch (e) {}
    S.retraining = false;
    render();
  };

  window.dataopsV = function () {
    if (!S.policiesList) {
      setTimeout(() => { if (!S.policiesList) loadPolicies(); }, 10);
    }
    const pol = S.policiesList;
    const polRows = pol && pol.policies
      ? pol.policies.map(p => `<tr><td>${p.filename}</td><td>${p.chunks}</td><td>${p.bytes} B</td><td>${p.core ? '<span class="tag t-blue">Core</span>' : `<button class="btn bad" onclick="deletePolicyDoc('${p.filename}')">Delete</button>`}</td></tr>`).join('')
      : '<tr><td colspan="4">Loading policies...</td></tr>';
    const rt = S.retrainResult;
    const rtHtml = rt
      ? `<div style="margin-top:10px;padding:8px;border-radius:8px;background:var(--bg);font-size:12px">Last retrain: Mean WAPE <b>${rt.forecasting.mean_wape}%</b> · Mean MAE <b>${rt.forecasting.mean_mae}</b> · RAG <b>${rt.rag.backend}</b> (${rt.rag.chunks} chunks)</div>`
      : '';
    return `<div class="top"><div><h1>Data &amp; Policy Operations</h1><p>Upload live sales/inventory CSVs, manage ChromaDB SOP documents, and retrain ML models</p></div>` +
      `<button class="btn pri" onclick="retrainModels()" ${S.retraining ? 'disabled' : ''}>${S.retraining ? 'Retraining...' : 'Retrain Models &amp; Re-index RAG'}</button></div>` +
      rtHtml +
      `<div class="grid g2" style="margin-top:14px">
        <div class="card"><h3>Upload Sales or Inventory CSV</h3>
          <div style="margin-bottom:12px">
            <label style="display:block;font-weight:500;margin-bottom:4px">Sales CSV (<code>date,branch,product,units</code>)</label>
            <div style="display:flex;gap:8px;flex-wrap:wrap;align-items:center">
              <input id="salesCsvFile" type="file" accept=".csv" style="flex:1">
              <select id="salesMode"><option value="append">Append rows</option><option value="replace">Replace all</option></select>
              <button class="btn pri" onclick="uploadCsvData('sales')">Upload Sales</button>
            </div>
          </div>
          <div>
            <label style="display:block;font-weight:500;margin-bottom:4px">Inventory CSV (<code>branch,product,stock,pending</code>)</label>
            <div style="display:flex;gap:8px;flex-wrap:wrap;align-items:center">
              <input id="invCsvFile" type="file" accept=".csv" style="flex:1">
              <button class="btn pri" onclick="uploadCsvData('inventory')">Upload Inventory</button>
            </div>
          </div>
        </div>
        <div class="card"><h3>Add or Upload Policy SOP (.md → ChromaDB)</h3>
          <div style="display:grid;gap:8px">
            <input id="polFile" type="file" accept=".md">
            <small style="color:var(--mute)">Or draft a new policy markdown directly:</small>
            <input id="polName" placeholder="e.g. cold_chain_policy.md">
            <textarea id="polText" rows="3" style="font:inherit;border:1px solid var(--line);background:var(--card);color:var(--ink);padding:7px 10px;border-radius:7px" placeholder="## Rule&#10;Write at least 30 characters of policy guidance..."></textarea>
            <button class="btn pri" onclick="uploadPolicyDoc()">Upload &amp; Re-index ChromaDB</button>
          </div>
        </div>
      </div>` +
      `<div class="card scroll" style="margin-top:14px"><h3>Indexed RAG Policy Documents (${pol ? `${pol.backend} · ${pol.total_chunks} chunks` : 'loading'})</h3>` +
      `<table><tr><th>Filename</th><th>Chunks</th><th>Size</th><th></th></tr>${polRows}</table></div>`;
  };
})();

/* Pure API-driven StockSense SPA controller:
   JWT auth, live inventory/forecasting, interactive What-If simulator,
   LangGraph replenishment workflow, ChromaDB RAG, ReAct assistant, and MLOps/Evals. */
(function () {
  const API = window.API_URL;
  let TOKEN = null;

  const ROLEMAP = { mgr: 'karthika', staff: 'ravi', fin: 'meera' };
  const RESTRICT = { mgr: 'mgr', manager: 'mgr', staff: 'staff', finance: 'fin' };
  const ROLE = { mgr: 'Operations Manager', staff: 'Branch Staff', fin: 'Finance User' };
  const USERS = {
    mgr: { n: 'Karthika', scope: 'All branches' },
    staff: { n: 'Ravi', scope: 'Delhi branch only' },
    fin: { n: 'Meera', scope: 'All branches, read-only' },
  };
  const BLURB = {
    mgr: 'Reviews AI plans and approves or rejects them',
    staff: 'Logs local events, stock counts and deliveries for their own branch',
    fin: 'Audits costs, savings and the action trail without changing anything',
  };
  const PM = [
    ['View dashboard', 'dash', 1, 1, 1],
    ['View forecasts', 'fc', 1, 1, 1],
    ['Log local events', 'event', 1, 1, 0],
    ['Update stock counts', 'stock', 1, 1, 0],
    ['Receive deliveries', 'recv', 1, 1, 0],
    ['Run the agent', 'run', 1, 0, 0],
    ['Approve or reject plans', 'approve', 1, 0, 0],
    ['See costs and savings', 'cost', 1, 0, 1],
    ['Read audit log', 'audit', 1, 0, 1],
    ['Ask the AI assistant', 'chat', 1, 1, 1],
  ];
  const RI = { mgr: 2, staff: 3, fin: 4 };
  const NAVV = [
    ['dash', 'Dashboard', 'dash'],
    ['fc', 'Forecast', 'fc'],
    ['sim', 'What-If Simulator', 'fc'],
    ['stock', 'Stock entry', 'stock'],
    ['rec', 'Recommendations', 'dash'],
    ['tr', 'Transfers and orders', 'dash'],
    ['cost', 'Cost audit', 'cost'],
    ['evals', 'Evaluations', 'cost'],
    ['dataops', 'Data & Policies', 'run'],
    ['ai', 'AI assistant', 'chat'],
    ['acl', 'Roles and access', 'dash'],
    ['how', 'How it works', 'dash'],
    ['aud', 'Audit log', 'audit'],
  ];
  const VP = {
    dash: 'dash', fc: 'fc', sim: 'fc', stock: 'stock', rec: 'dash', tr: 'dash',
    cost: 'cost', evals: 'cost', dataops: 'run', ai: 'chat', acl: 'dash', how: 'dash', aud: 'audit',
  };
  const STEPS = [
    'Collect data from dataset',
    'ML forecast & 14d backtest',
    'Analyze stockout risk',
    'Check inbound deliveries',
    'Optimize transfer vs purchase',
    'Retrieve RAG policy basis',
    'Synthesize LLM explanations',
    'Verify numeric grounding',
  ];
  const DAYS = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun'];
  const SAFETY = 0.10, TRANSFER_COST = 45;

  const S = {
    role: null,
    view: 'dash',
    prod: 'Headphones',
    br: 'Delhi',
    sp: { p: 'Headphones', b: 'Delhi' },
    branches: ['Bengaluru', 'Chennai', 'Hyderabad', 'Delhi'],
    products: [],
    invRows: [],
    recs: [],
    ran: false,
    xfers: [],
    log: [],
    events: [],
    chat: [],
    stepIdx: -1,
    execSummary: '',
    aiStatus: null,
    datasetInfo: null,
    evalsReport: null,
    evalsLoading: false,
    policiesList: null,
    retrainResult: null,
    retraining: false,
    costsData: null,
    simParams: { uplift_pct: 25, branch: '', product: '', safety_pct: 10, moq: 50, transfer_cost: 45 },
    simResult: null,
    simLoading: false,
    chatThinking: false,
    showGuide: false,
    signingIn: false,
    loading: false,
  };
  function guideFor(k) {
    if (!S.role || !VP[k] || !can(VP[k])) return null;
    const r = S.role;
    const b = SC() || 'your branch';
    const table = {
      dash: {
        mgr: { title: 'Dashboard', what: 'Chain-wide stock, 7-day ML forecast coverage, and shortage alerts across all branches.', how: 'Inspect branch coverage bars and shortage alerts, then jump to Recommendations or Forecast.' },
        staff: { title: 'Dashboard', what: `Live on-hand stock, inbound deliveries, and 7-day demand coverage for ${b}.`, how: 'Check shortage alerts for your branch, then open Stock entry or Branch plans.' },
        fin: { title: 'Dashboard', what: 'Read-only stock and 7-day demand overview across all branches.', how: 'Review network stock coverage and shortage counts, then open Cost audit or Forecast.' },
      },
      fc: {
        mgr: { title: 'Forecast', what: '14-day backtest model comparison (Holt-Winters, GBR, Ridge) with 90% CI and event uplifts.', how: 'Pick any product and branch to inspect metrics, or add a local event uplift.' },
        staff: { title: 'Forecast', what: `14-day ML demand forecast and 90% confidence band for ${b}.`, how: 'Pick a product to view forecast drivers, or log a local branch event & uplift %.' },
        fin: { title: 'Forecast', what: 'Read-only 14-day ML backtest accuracy and 7-day demand outlook by SKU and branch.', how: 'Pick a product and branch to inspect model metrics and active demand uplifts.' },
      },
      sim: {
        mgr: { title: 'What-If Simulator', what: 'Non-mutating stress-test for demand spikes, safety buffers, MOQ, and transfer costs.', how: 'Adjust parameters and click Run Simulation to compare baseline vs simulated orders and spend.' },
        staff: { title: 'What-If Simulator', what: `Non-mutating unit stress-test for demand spikes and safety buffers on ${b}.`, how: 'Choose your branch & parameters and click Run Simulation to preview unit coverage impact.' },
        fin: { title: 'What-If Simulator', what: 'Non-mutating financial stress-test for demand spikes, safety buffers, MOQ, and transfer rates.', how: 'Adjust parameters and click Run Simulation to compare baseline vs simulated spend.' },
      },
      stock: {
        mgr: { title: 'Stock entry', what: 'Log physical cycle counts or stock write-offs for any branch.', how: 'Select product and branch, enter counted units and reason, then click Save count.' },
        staff: { title: 'Stock entry', what: `Log physical cycle counts or write-offs for ${b}.`, how: 'Choose product, enter counted units and reason, then click Save count to update on-hand stock.' },
      },
      rec: {
        mgr: { title: 'Recommendations', what: '8-node LangGraph planner proposing transfers first and MOQ purchases with RAG citations.', how: 'Click Run the agent, review Why & savings, then click Approve or Reject.' },
        staff: { title: 'Branch plans', what: `Approved and pending stock movements involving ${b}.`, how: 'Review inbound/outbound quantities for your branch and receive arrivals on Transfers and orders.' },
        fin: { title: 'Recommendations', what: 'Read-only ledger of AI-proposed transfers, MOQ purchases, and projected savings.', how: 'Audit proposal rationale, unit costs, and approval statuses.' },
      },
      tr: {
        mgr: { title: 'Transfers and orders', what: 'Tracks approved transfers and vendor POs moving from In transit to Received.', how: 'When stock arrives at the destination branch, click Mark received to update inventory.' },
        staff: { title: 'Transfers and orders', what: `Tracks in-transit and received stock movements for ${b}.`, how: `When a delivery physically arrives at ${b}, click Mark received to credit on-hand stock.` },
        fin: { title: 'Transfers and orders', what: 'Read-only movement ledger of approved transfers and vendor purchase orders.', how: 'Track In transit vs Received status, costs, and transfer savings across branches.' },
      },
      cost: {
        mgr: { title: 'Cost audit', what: 'Tracks executed spend, savings from transfers vs purchases, and SKU unit economics.', how: 'Review spend, savings, and per-SKU cost breakdown across executed movements.' },
        fin: { title: 'Cost audit', what: 'Read-only ledger of executed procurement spend, transfer savings, and SKU margins.', how: 'Audit cumulative spend, net savings, and per-SKU transaction costs.' },
      },
      evals: {
        mgr: { title: 'Evaluations', what: 'Live benchmark for ChromaDB RAG (Hit@3, MRR), 24-series forecast WAPE, and guardrails.', how: 'Click Re-run benchmark to score retrieval accuracy, ML leaderboard wins, and safety checks.' },
        fin: { title: 'Evaluations', what: 'Read-only benchmark for RAG retrieval quality, ML forecast accuracy, and guardrails.', how: 'Click Re-run benchmark to inspect current model WAPE and safety scorecard.' },
      },
      dataops: {
        mgr: { title: 'Data & Policies', what: 'MLOps/LLMOps console to upload sales/inventory CSVs, manage SOPs, and retrain models.', how: 'Upload a CSV or draft a .md SOP policy to re-index RAG, or click Retrain Models.' },
      },
      ai: {
        mgr: { title: 'AI assistant', what: 'LangGraph ReAct assistant with full inventory, simulation, cost, and policy RAG tools.', how: 'Click a prompt chip or ask a question, then expand ReAct Reasoning Trace to inspect tool calls.' },
        staff: { title: 'AI assistant', what: `Branch-scoped AI assistant for ${b} inventory, demand forecasts, and SOP rules.`, how: `Ask about ${b} stock, forecasts, or policies (other branches and cost data are restricted).` },
        fin: { title: 'AI assistant', what: 'Read-only AI assistant for procurement costs, savings, forecasts, and SOP policies.', how: 'Ask about spend, savings, forecasts, or SOP rules (inventory writes are disabled).' },
      },
      acl: {
        mgr: { title: 'Roles and access', what: 'Permission matrix and live server-side 403 RBAC verification for your role.', how: 'Inspect allowed vs restricted actions and click a probe button to test backend enforcement.' },
        staff: { title: 'Roles and access', what: 'Permission matrix and live server-side 403 boundary tester for your branch role.', how: 'Review your active permissions and click a probe button to verify blocked actions return 403.' },
        fin: { title: 'Roles and access', what: 'Permission matrix and live server-side 403 read-only boundary tester for Finance.', how: 'Review your active permissions and click a probe button to verify write actions return 403.' },
      },
      how: {
        mgr: { title: 'How it works', what: '8-node LangGraph workflow architecture, CSV dataset summary, and ChromaDB policy search.', how: 'Review pipeline stages or query policy documents in Live ChromaDB Vector RAG Probe.' },
        staff: { title: 'How it works', what: 'Forecasting workflow overview and read-only SOP policy search.', how: 'Enter a policy question in Live ChromaDB Vector RAG Probe and click Search RAG.' },
        fin: { title: 'How it works', what: 'Forecasting and replenishment workflow overview, dataset summary, and policy RAG search.', how: 'Enter a policy question in Live ChromaDB Vector RAG Probe and click Search RAG.' },
      },
      aud: {
        mgr: { title: 'Audit log', what: 'Immutable server log of logins, counts, agent runs, approvals, and blocked 403 attempts.', how: 'Review chronological actions and red Blocked tags across roles.' },
        fin: { title: 'Audit log', what: 'Immutable server trail of logins, counts, approvals, and blocked 403 attempts.', how: 'Audit chronological events and red Blocked tags for compliance review.' },
      },
    };
    const byKey = table[k];
    return (byKey && byKey[r]) || null;
  }
  const FCC = {};

  const esc = s => String(s || '').replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
  const inr = n => '₹' + Math.round(n || 0).toLocaleString('en-IN');
  const can = k => {
    const r = PM.find(x => x[1] === k);
    return !!(r && S.role && r[RI[S.role]]);
  };
  const SC = () => (S.role === 'staff' ? (USERS.staff.branch || 'Delhi') : null);
  const inScope = b => !SC() || b === SC();
  const sel = (id, opts, v, fn) =>
    `<select id="${id}" onchange="${fn}(this.value)" aria-label="${id}">${opts.map(o => `<option ${o === v ? 'selected' : ''}>${esc(o)}</option>`).join('')}</select>`;

  function toast(m) {
    const t = document.createElement('div');
    t.className = 'toast';
    t.textContent = m;
    document.body.appendChild(t);
    setTimeout(() => t.remove(), 2400);
  }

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
      if (e && typeof e === 'object') e._toasted = true;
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
      if (e && typeof e === 'object') e._toasted = true;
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

  function invRow(p, b) {
    return S.invRows.find(r => r.product === p && r.branch === b) || { stock: 0, pending: 0, forecast: 0, need: 0, spare: 0 };
  }

  function prodMeta(p) {
    return S.products.find(x => x.name === p) || { name: p, unit_cost: 0, mrp: 0 };
  }

  function lineChart(seriesList, labels, fStart) {
    const W = 620, H = 220, L = 36, B = 26, T = 10, n = labels.length;
    const mx = Math.max(10, ...seriesList.flatMap(s => s.v)) * 1.15;
    const x = i => L + (i * (W - L - 8)) / Math.max(n - 1, 1);
    const y = v => T + (H - T - B) * (1 - v / mx);
    let g = '';
    for (let k = 0; k <= 4; k++) {
      const v = (mx * k) / 4;
      g += `<line x1="${L}" x2="${W - 8}" y1="${y(v)}" y2="${y(v)}" stroke="var(--line)"/><text x="2" y="${y(v) + 4}">${Math.round(v)}</text>`;
    }
    if (fStart != null) {
      g += `<rect x="${x(fStart)}" y="${T}" width="${W - 8 - x(fStart)}" height="${H - T - B}" fill="var(--tealBg)" opacity=".5"/><text x="${x(fStart) + 6}" y="${T + 12}">forecast</text>`;
    }
    labels.forEach((l, i) => {
      if (i % 2 === 0 || n < 9) g += `<text x="${x(i) - 8}" y="${H - 8}">${l}</text>`;
    });
    seriesList.forEach(s => {
      g += `<polyline fill="none" stroke="${s.c}" stroke-width="2.4" ${s.d ? 'stroke-dasharray="5 4"' : ''} points="${s.v.map((v, i) => x(i) + ',' + y(v)).join(' ')}"/>`;
    });
    return `<svg viewBox="0 0 ${W} ${H}" width="100%" role="img" aria-label="Line chart">${g}</svg>`;
  }

  function barPairs(p) {
    const W = 420, H = 200;
    const mx = Math.max(10, ...S.branches.flatMap(b => {
      const r = invRow(p, b);
      return [r.stock + r.pending, r.forecast];
    })) * 1.15;
    let g = '';
    S.branches.forEach((b, i) => {
      const r = invRow(p, b), x0 = 20 + i * 100, h = v => ((H - 40) * v) / mx;
      g += `<rect x="${x0}" y="${H - 24 - h(r.stock + r.pending)}" width="36" height="${h(r.stock + r.pending)}" fill="var(--teal)" rx="3"/>` +
        `<rect x="${x0 + 40}" y="${H - 24 - h(r.forecast)}" width="36" height="${h(r.forecast)}" fill="var(--amber)" rx="3"/>` +
        `<text x="${x0 + 4}" y="${H - 8}">${esc(b)}</text>` +
        `<text x="${x0 + 4}" y="${H - 28 - h(r.stock + r.pending)}">${r.stock + r.pending}</text>` +
        `<text x="${x0 + 44}" y="${H - 28 - h(r.forecast)}">${r.forecast}</text>`;
    });
    return `<svg viewBox="0 0 ${W} ${H}" width="100%" role="img" aria-label="Stock versus forecast by branch">${g}</svg>`;
  }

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
    if (!TOKEN) return;
    S.loading = true;
    const s = await api('/snapshot');
    S.branches = Array.isArray(s.branches) && s.branches.length ? s.branches : S.branches;
    S.products = Array.isArray(s.products) ? s.products : [];
    if (S.products.length && !S.products.some(p => p.name === S.prod)) S.prod = S.products[0].name;
    if (S.products.length && !S.products.some(p => p.name === S.sp.p)) S.sp.p = S.products[0].name;
    S.invRows = s.inventory || [];
    S.events = (s.events || []).map(e => ({ b: e.branch, n: e.name, u: e.uplift_pct, p: e.product }));
    S.recs = (s.proposals || []).map(p => ({
      id: p.id, p: p.product, type: p.type, from: p.from_branch, to: p.to_branch,
      qty: p.qty, status: p.status, why: p.reason, total_cost: p.total_cost || 0, saved: p.saved || 0,
    }));
    S.ran = S.recs.length > 0 || !!s.last_run;
    S.stepIdx = S.ran ? STEPS.length : -1;
    S.execSummary = s.last_run && s.last_run.executive_summary ? s.last_run.executive_summary : '';
    S.xfers = (s.transfers || []).map(t => ({
      id: t.code, _id: t.id, p: t.product, type: t.type, from: t.from_branch, to: t.to_branch,
      qty: t.qty, cost: t.cost || 0, saved: t.saved || 0, st: t.status === 'received' ? 'Received' : 'In transit',
    }));
    Object.keys(FCC).forEach(k => delete FCC[k]);
    if (can('cost')) {
      try { S.costsData = await api('/costs'); } catch (e) {}
    }
    if (can('audit')) {
      try {
        const a = await api('/audit');
        S.log = a.map(l => ({
          t: l.ts.slice(11, 16),
          who: l.role,
          m: (l.allowed ? '' : 'Blocked: ') + l.action + (l.detail ? ' (' + l.detail + ')' : ''),
        }));
      } catch (e) {}
    }
    S.loading = false;
    render();
  }

  function fetchForecast(p, b) {
    const k = p + '|' + b;
    if (!FCC[k]) {
      FCC[k] = { pending: true, forecast: Array(7).fill(0), history: Array(14).fill(0), last_year: Array(7).fill(0), drivers: [] };
      api(`/forecast?product=${encodeURIComponent(p)}&branch=${encodeURIComponent(b)}`)
        .then(x => { FCC[k] = x; render(); })
        .catch(() => { delete FCC[k]; });
    }
    return FCC[k];
  }

  window.go = v => { S.view = v; render(); };
  window.setP = v => { S.prod = v; render(); };
  window.setB = v => { S.br = v; render(); };
  window.spP = v => { S.sp.p = v; render(); };
  window.spB = v => { if (!inScope(v)) return deny('log stock for ' + v); S.sp.b = v; render(); };

  function setSigningIn(activeRole, on) {
    S.signingIn = !!on;
    document.querySelectorAll('.login-btn').forEach(btn => {
      btn.disabled = !!on;
      const br = btn.getAttribute('data-role');
      btn.textContent = on && br === activeRole
        ? 'Signing in…'
        : 'Sign in as ' + (USERS[br] ? USERS[br].n : br);
    });
    const st = document.getElementById('loginStatus');
    if (st) {
      st.style.display = on ? 'block' : 'none';
      st.textContent = on ? 'Authenticating and loading inventory forecasts…' : '';
    }
  }

  window.signin = async function (r) {
    if (S.signingIn) return;
    const pwEl = document.getElementById('loginPw');
    const password = pwEl ? pwEl.value : '';
    if (!password) {
      toast('Enter the account password to sign in.');
      if (pwEl) pwEl.focus();
      return;
    }
    setSigningIn(r, true);
    try {
      const res = await api('/auth/login', { method: 'POST', body: { username: ROLEMAP[r], password } });
      TOKEN = res.access_token;
      S.role = RESTRICT[res.role_name];
      if (!S.role) throw new Error('Unsupported role: ' + res.role_name);
      S.view = 'dash';
      S.showGuide = false;
      S.chat = [];
      S.evalsReport = null;
      S.policiesList = null;
      S.retrainResult = null;
      S.simResult = null;
      USERS[S.role].n = res.name;
      if (res.branch) {
        USERS[S.role].branch = res.branch;
        S.br = res.branch;
        S.sp.b = res.branch;
        S.simParams.branch = res.branch;
      } else {
        S.simParams.branch = '';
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
    } catch (e) {
      if (e && !e._toasted) toast((e.message || e.detail) || 'Sign in failed');
    } finally {
      S.signingIn = false;
      if (!S.role) setSigningIn(r, false);
    }
  };

  window.signout = function () {
    TOKEN = null;
    S.role = null;
    S.showGuide = false;
    S.aiStatus = null;
    S.datasetInfo = null;
    S.evalsReport = null;
    S.policiesList = null;
    S.retrainResult = null;
    S.simResult = null;
    S.costsData = null;
    S.invRows = [];
    S.recs = [];
    S.xfers = [];
    S.log = [];
    S.chat = [];
    render();
  };

  window.runAgent = async function () {
    if (!can('run')) return deny('run the agent');
    S.ran = false;
    S.recs = [];
    const call = api('/agent/run', { method: 'POST' });
    for (let i = 0; i < STEPS.length; i++) {
      S.stepIdx = i;
      render();
      await new Promise(r => setTimeout(r, 200));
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

  window.decide = async function (id, ok) {
    if (!can('approve')) return deny('approve or reject plans');
    try {
      await api(`/proposals/${id}/decision`, { method: 'POST', body: { approve: ok } });
      toast(ok ? 'Approved. Inventory records updated.' : 'Rejected. Logged in the audit trail.');
      await sync();
    } catch (e) {}
  };

  window.recv = async function (id) {
    try {
      await api(`/transfers/${id}/receive`, { method: 'POST' });
      toast('Delivery received. Stock updated.');
      await sync();
    } catch (e) {}
  };

  window.addEv = async function () {
    const n = document.getElementById('evn').value.trim() || 'Local event';
    const u = +document.getElementById('evu').value || 0;
    try {
      await api('/events', { method: 'POST', body: { branch: S.br, product: S.prod, name: n, uplift_pct: u } });
      toast('Event added. ML forecast updated.');
      await sync();
    } catch (e) {}
  };

  window.saveStock = async function () {
    const v = document.getElementById('cnt').value;
    const w = document.getElementById('why').value;
    if (v === '') return toast('Enter the counted units.');
    try {
      await api('/stock-counts', { method: 'POST', body: { branch: S.sp.b, product: S.sp.p, counted: +v, reason: w } });
      toast('Stock updated. Re-run the agent for fresh advice.');
      await sync();
    } catch (e) {}
  };

  window.ask = async function (q) {
    if (S.chatThinking) return toast('Assistant is still finishing the previous answer...');
    const inp = document.getElementById('q');
    q = q || (inp ? inp.value : '');
    if (!q.trim()) return;
    if (inp) inp.value = '';
    S.chat.push({ u: 1, x: q });
    S.chatThinking = true;
    render();
    try {
      const r = await api('/assistant/chat', { method: 'POST', body: { message: q, session_id: 'default' } });
      const badges = (r.tools || []).concat((r.sources || []).map(s => 'doc: ' + s));
      if (r.engine) badges.unshift('graph: ' + r.engine);
      S.chat.push({ x: r.answer, t: badges, trace: r.react_trace || [] });
    } catch (e) {
      S.chat.push({ x: 'The assistant could not answer that. Check server logs or try again.', t: ['error'], trace: [] });
    }
    S.chatThinking = false;
    render();
  };

  window.toggleGuide = function () {
    S.showGuide = !S.showGuide;
    render();
  };

  window.tryAct = async function (k, l, b) {
    try {
      await api(`/rbac/probe/${k}` + (b ? `?branch=${encodeURIComponent(b)}` : ''));
      toast('Allowed: ' + l);
    } catch (e) {}
    await sync();
  };

  function deny(a) {
    toast('Access denied: your role cannot ' + a + '.');
  }

  window.runRagSearch = async function () {
    const inp = document.getElementById('ragq');
    const out = document.getElementById('ragres');
    if (!inp || !out || !inp.value.trim()) return;
    out.innerHTML = '<small style="color:var(--mute)">Searching ChromaDB vector index...</small>';
    try {
      const r = await api(`/rag/search?q=${encodeURIComponent(inp.value.trim())}&k=3`);
      out.innerHTML = `<div style="margin-bottom:6px"><span class="tag t-blue">${esc(r.backend)}</span></div>` +
        r.results.map(d => `<div style="padding:8px;border:1px solid var(--line);border-radius:8px;margin-bottom:6px"><b>${esc(d.source)}</b> · <small style="color:var(--mute)">${esc(d.section)} (score ${d.score})</small><div>${esc(d.text)}</div></div>`).join('');
    } catch (e) {
      out.innerHTML = '<small style="color:var(--red)">RAG query failed.</small>';
    }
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

  window.runSimulation = async function () {
    const up = +(document.getElementById('simUp')?.value ?? S.simParams.uplift_pct);
    const br = SC() ? SC() : (document.getElementById('simBr')?.value ?? S.simParams.branch);
    const pr = document.getElementById('simPr')?.value ?? S.simParams.product;
    const sf = +(document.getElementById('simSf')?.value ?? S.simParams.safety_pct);
    const mq = +(document.getElementById('simMoq')?.value ?? S.simParams.moq);
    const tc = +(document.getElementById('simTc')?.value ?? S.simParams.transfer_cost);
    S.simParams = { uplift_pct: up, branch: br, product: pr, safety_pct: sf, moq: mq, transfer_cost: tc };
    S.simLoading = true;
    render();
    try {
      S.simResult = await api('/planner/simulate', {
        method: 'POST',
        body: {
          uplift_pct: up,
          branch: br || null,
          product: pr || null,
          safety_pct: sf / 100.0,
          moq: mq,
          transfer_cost: tc,
        },
      });
      toast('What-If simulation complete.');
    } catch (e) {}
    S.simLoading = false;
    render();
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

  /* ---------- Views ---------- */
  function loginView() {
    return `<div style="max-width:980px;margin:6vh auto"><h1 style="font-size:30px">StockSense</h1><p style="color:var(--mute)">Choose a role to sign in. Each role authenticates via JWT and sees server-enforced pages, data, and actions.</p>` +
      `<div class="card" style="margin-top:12px;display:flex;gap:10px;align-items:center;flex-wrap:wrap"><label for="loginPw" style="font-weight:500">Account Password</label><input id="loginPw" type="password" autocomplete="current-password" placeholder="Enter your account password" style="flex:1;min-width:220px"><small style="color:var(--mute)">Verified server-side via PBKDF2 + JWT.</small></div>` +
      `<div id="loginStatus" style="display:none;margin-top:10px;color:var(--teal);font-weight:500"></div>` +
      `<div class="grid g3" style="margin-top:16px">${['mgr', 'staff', 'fin'].map(r => `<div class="card"><h3>${ROLE[r]}</h3><p style="margin:0 0 8px"><b>${USERS[r].n}</b> · ${USERS[r].scope}</p><p style="color:var(--mute)">${BLURB[r]}</p>${PM.map(p => `<div style="${p[RI[r]] ? '' : 'color:var(--mute);text-decoration:line-through'}">${p[RI[r]] ? '✓' : '✗'} ${p[0]}</div>`).join('')}<button class="btn pri login-btn" data-role="${r}" style="margin-top:12px;width:100%" onclick="signin('${r}')">Sign in as ${USERS[r].n}</button></div>`).join('')}</div></div>`;
  }

  function dashView() {
    const prods = S.products.map(p => p.name);
    const tot = S.invRows.reduce((a, r) => a + r.stock, 0);
    const fcT = S.invRows.reduce((a, r) => a + r.forecast, 0);
    const shorts = S.invRows.filter(r => r.need > 0).length;
    const pending = S.recs.filter(r => r.status === 'pending').length;
    const cov = b => {
      const rows = S.invRows.filter(r => r.branch === b);
      const st = rows.reduce((a, r) => a + r.stock + r.pending, 0);
      const fc = rows.reduce((a, r) => a + r.forecast, 0);
      return fc ? Math.round((st / fc) * 100) : 100;
    };
    const alerts = [];
    S.invRows.forEach(r => {
      if (r.need > 0) alerts.push(`<li><span class="tag t-red">Shortage</span> ${esc(r.product)} at ${esc(r.branch)}: short by ${r.need} units</li>`);
      else if (r.spare > 100) alerts.push(`<li><span class="tag t-amber">Excess</span> ${esc(r.product)} at ${esc(r.branch)}: ${r.spare} units above need</li>`);
    });
    return `<div class="top"><div><h1>Good morning, ${esc(USERS[S.role].n)}</h1><p>${ROLE[S.role]} · ${S.branches.length} branches, next 7 days</p></div><button class="btn pri" onclick="go('rec')">Open recommendations</button></div>` +
      `<div class="grid g4"><div class="card kpi"><b>${tot.toLocaleString('en-IN')}</b><span>Units in stock</span></div><div class="card kpi"><b>${fcT.toLocaleString('en-IN')}</b><span>Forecast demand, 7 days</span></div><div class="card kpi"><b style="color:var(--red)">${shorts}</b><span>Product-branch shortages</span></div><div class="card kpi"><b>${pending}</b><span>Pending agent proposals</span></div></div>` +
      `<div class="grid g2" style="margin-top:14px"><div class="card"><h3>Stock vs forecast · ${sel('p1', prods, S.prod, 'setP')}</h3>${barPairs(S.prod)}<small style="color:var(--mute)">Green is stock plus pending deliveries, amber is forecast demand.</small></div>` +
      `<div class="card"><h3>Coverage by branch</h3>${S.branches.map(b => { const c = cov(b); return `<div style="margin-bottom:12px"><div style="display:flex;justify-content:space-between"><span>${esc(b)}</span><b>${c}%</b></div><div class="bar"><i style="width:${Math.min(c, 100)}%;background:${c < 85 ? 'var(--red)' : c < 110 ? 'var(--amber)' : 'var(--teal)'}"></i></div></div>`; }).join('')}</div></div>` +
      `<div class="grid g2" style="margin-top:14px"><div class="card"><h3>Alerts</h3><ul style="list-style:none;padding:0;margin:0;display:grid;gap:7px">${alerts.join('') || '<li>All branches are covered.</li>'}</ul></div>` +
      `<div class="card"><h3>Agent insight</h3><p>${esc(S.execSummary || 'Run the LangGraph replenishment agent to compute ML forecasts, policy RAG reasoning, and cost-saving transfer plans.')}</p><button class="btn pri" onclick="go('rec')">Open agent</button> <button class="btn" onclick="go('sim')">What-If Simulator</button> <button class="btn" onclick="go('ai')">Ask AI</button></div></div>`;
  }

  function staffDashView() {
    const b = SC() || 'Delhi';
    const rows = S.invRows.filter(r => r.branch === b);
    const inb = S.xfers.filter(x => x.to === b && x.st !== 'Received');
    return `<div class="top"><div><h1>Good morning, ${esc(USERS.staff.n)}</h1><p>${esc(b)} branch · next 7 days</p></div><button class="btn pri" onclick="go('stock')">Update stock count</button></div>` +
      `<div class="grid g3"><div class="card kpi"><b>${rows.reduce((a, r) => a + r.stock, 0)}</b><span>Units on shelf</span></div><div class="card kpi"><b>${rows.reduce((a, r) => a + r.forecast, 0)}</b><span>Forecast demand, 7 days</span></div><div class="card kpi"><b style="color:var(--red)">${rows.filter(r => r.need > 0).length}</b><span>Products running short</span></div></div>` +
      `<div class="card scroll" style="margin-top:14px"><h3>${esc(b)} stock position</h3><table><tr><th>Product</th><th>On hand</th><th>Inbound</th><th>Forecast</th><th>Status</th></tr>${rows.map(r => `<tr><td>${esc(r.product)}</td><td>${r.stock}</td><td>${r.pending}</td><td>${r.forecast}</td><td><span class="tag ${r.need ? 't-red' : 't-teal'}">${r.need ? 'Short by ' + r.need : 'Covered'}</span></td></tr>`).join('')}</table></div>` +
      `<div class="card" style="margin-top:14px"><h3>Deliveries heading to ${esc(b)}</h3>${inb.length ? inb.map(x => `<div>${esc(x.id)}: ${x.qty} ${esc(x.p)} from ${esc(x.from)}</div>`).join('') : '<p style="margin:0;color:var(--mute)">None right now. Approved plans will appear here.</p>'}</div>`;
  }

  function fcView() {
    const prods = S.products.map(p => p.name);
    const x = fetchForecast(S.prod, S.br);
    const r = invRow(S.prod, S.br);
    const labels = [...Array(14).keys()].map(i => 'D-' + (14 - i)).concat(DAYS);
    const H = (x.history || []).concat(x.forecast || []);
    const m = x.metrics || {}, cands = x.candidates || {};
    const ciSum = x.lower_bound ? `${x.lower_bound.reduce((a, b) => a + b, 0)}–${x.upper_bound.reduce((a, b) => a + b, 0)}` : '—';
    const lbRows = Object.keys(cands).map(k =>
      `<tr><td><b>${esc(k)}</b>${k === x.model ? ' <span class="tag t-teal">selected</span>' : ''}</td><td>${cands[k].mae}</td><td>${cands[k].rmse}</td><td>${cands[k].wape}%</td></tr>`
    ).join('');
    return `<div class="top"><div><h1>Demand forecast</h1><p>14-day holdout ML model selection + local event uplift</p></div><div>${sel('p2', prods, S.prod, 'setP')} ${SC() ? `<select disabled aria-label="Branch"><option>${esc(SC())}</option></select>` : sel('b2', S.branches, S.br, 'setB')}</div></div>` +
      `<div class="grid g2"><div class="card"><h3>${esc(S.prod)} at ${esc(S.br)}: units per day</h3>${lineChart([{ v: H, c: 'var(--teal)' }, { v: Array(14).fill(0).concat(x.last_year || []), c: 'var(--amber)', d: 1 }], labels, 14)}<small style="color:var(--mute)">Solid line: actual then forecast. Dashed: last year, same week.</small></div>` +
      `<div class="card"><h3>Why this forecast</h3>${x.pending ? '<p style="color:var(--mute)">Running ML backtest...</p>' : `<ul style="padding-left:18px;margin:0 0 10px">${(x.drivers || []).map(d => `<li>${esc(d)}</li>`).join('')}</ul><div style="margin-bottom:10px;font-size:12px;color:var(--mute)">Model: <b>${esc(x.model)}</b> · 14d Backtest WAPE: <b>${m.wape ?? '—'}%</b> · MAE: <b>${m.mae ?? '—'}</b> · 90% CI (7d): <b>${ciSum}</b></div>`}<div class="grid" style="grid-template-columns:1fr 1fr"><div class="kpi"><b>${x.total ?? r.forecast}</b><span>7-day forecast</span></div><div class="kpi"><b>${r.stock + r.pending}</b><span>Stock and pending</span></div></div>` +
      `<hr style="border:0;border-top:1px solid var(--line);margin:14px 0"><h3>Log a local event</h3>${!can('event') ? '<p style="color:var(--mute)">Finance users have read-only access to forecasts.</p>' : `<input id="evn" placeholder="e.g. Marathon weekend" style="width:100%;margin-bottom:6px"><div style="display:flex;gap:6px"><input id="evu" type="number" value="20" min="1" max="200" style="width:90px" aria-label="Uplift percent"><button class="btn pri" onclick="addEv()">Add to ${esc(S.br)}</button></div>`}</div></div>` +
      (lbRows ? `<div class="card scroll" style="margin-top:14px"><h3>14-Day Holdout Backtest Model Comparison (${esc(S.prod)} at ${esc(S.br)})</h3><table><tr><th>Model</th><th>MAE</th><th>RMSE</th><th>WAPE</th></tr>${lbRows}</table></div>` : '');
  }

  function simView() {
    const p = S.simParams;
    const prods = [''].concat(S.products.map(x => x.name));
    const branches = SC() ? [SC()] : [''].concat(S.branches);
    if (!S.simResult && !S.simLoading) {
      setTimeout(() => { if (!S.simResult && !S.simLoading) window.runSimulation(); }, 10);
    }
    const r = S.simResult;
    const showCost = can('cost');
    let resHtml = '<div class="card">Running non-mutating planner simulation...</div>';
    if (r) {
      const b = r.baseline, sm = r.simulated, d = r.delta;
      const rowsHtml = (sm.proposals || []).map(x =>
        `<tr><td>${esc(x.product)}</td><td><span class="tag ${x.type === 'transfer' ? 't-teal' : 't-amber'}">${esc(x.type)}</span></td><td>${esc(x.from_branch)} → ${esc(x.to_branch)}</td><td>${x.qty}</td>` +
        (showCost ? `<td>${inr(x.total_cost)}</td><td>${x.saved ? inr(x.saved) : '–'}</td>` : '') +
        `<td>${esc(x.reason)}</td></tr>`
      ).join('') || `<tr><td colspan="${showCost ? 7 : 5}">All branches covered under this scenario.</td></tr>`;
      resHtml = `<div class="grid ${showCost ? 'g4' : 'g2'}" style="margin-top:14px">` +
        `<div class="card kpi"><b>${sm.proposals_count} <small style="font-size:14px;color:var(--mute)">(${d.proposals_diff >= 0 ? '+' : ''}${d.proposals_diff})</small></b><span>Simulated proposals (base: ${b.proposals_count})</span></div>` +
        `<div class="card kpi"><b>${sm.transfers_count} / ${sm.purchases_count}</b><span>Transfers / Purchases</span></div>` +
        (showCost ? `<div class="card kpi"><b>${inr(sm.total_cost)}</b><span>Simulated spend (${d.cost_diff >= 0 ? '+' : ''}${inr(d.cost_diff)} vs base)</span></div>` : '') +
        (showCost ? `<div class="card kpi"><b style="color:var(--teal)">${inr(sm.total_saved)}</b><span>Transfer savings (${d.saved_diff >= 0 ? '+' : ''}${inr(d.saved_diff)})</span></div>` : '') +
        `</div>` +
        `<div class="card scroll" style="margin-top:14px"><h3>Simulated Replenishment Plan (Non-Mutating)</h3><table><tr><th>Product</th><th>Type</th><th>Route</th><th>Qty</th>${showCost ? '<th>Cost</th><th>Saved</th>' : ''}<th>Explanation</th></tr>${rowsHtml}</table></div>`;
    }
    return `<div class="top"><div><h1>Interactive What-If Simulator</h1><p>Stress-test demand spikes, safety buffers, MOQ, and transfer logistics without touching live inventory</p></div>` +
      `<button class="btn pri" onclick="runSimulation()" ${S.simLoading ? 'disabled' : ''}>${S.simLoading ? 'Simulating...' : 'Run Simulation'}</button></div>` +
      `<div class="card"><div class="grid g3">` +
      `<div><label style="display:block;font-weight:500;margin-bottom:4px">Demand Uplift %: <b id="upVal">${p.uplift_pct}%</b></label><input id="simUp" type="range" min="-30" max="150" step="5" value="${p.uplift_pct}" style="width:100%" oninput="document.getElementById('upVal').textContent=this.value+'%'"></div>` +
      `<div><label style="display:block;font-weight:500;margin-bottom:4px">Branch Scope</label><select id="simBr" style="width:100%" ${SC() ? 'disabled' : ''}>${branches.map(b => `<option value="${esc(b)}" ${b === p.branch ? 'selected' : ''}>${b ? esc(b) : 'All branches'}</option>`).join('')}</select></div>` +
      `<div><label style="display:block;font-weight:500;margin-bottom:4px">Product</label><select id="simPr" style="width:100%">${prods.map(pr => `<option value="${esc(pr)}" ${pr === p.product ? 'selected' : ''}>${pr ? esc(pr) : 'All products'}</option>`).join('')}</select></div>` +
      `<div><label style="display:block;font-weight:500;margin-bottom:4px">Safety Buffer %</label><input id="simSf" type="number" min="0" max="50" value="${p.safety_pct}" style="width:100%"></div>` +
      `<div><label style="display:block;font-weight:500;margin-bottom:4px">Supplier MOQ</label><input id="simMoq" type="number" min="1" max="500" value="${p.moq}" style="width:100%"></div>` +
      `<div><label style="display:block;font-weight:500;margin-bottom:4px">Transfer Cost / Unit (₹)</label><input id="simTc" type="number" min="0" max="1000" value="${p.transfer_cost}" style="width:100%"></div>` +
      `</div></div>${resHtml}`;
  }

  function recView() {
    const run = S.stepIdx >= 0 && S.stepIdx < STEPS.length;
    const vis = S.recs.filter(r => !SC() || r.to === SC() || r.from === SC());
    const list = vis.map(r => {
      const pm = prodMeta(r.p);
      const c = r.total_cost || (r.type === 'transfer' ? r.qty * TRANSFER_COST : r.qty * pm.unit_cost);
      return `<div class="card rec ${r.type} ${r.status}" style="margin-bottom:12px"><div style="display:flex;justify-content:space-between;gap:8px;flex-wrap:wrap"><h3 style="margin:0">${r.type === 'transfer' ? 'Transfer' : 'Purchase'} ${r.qty} ${esc(r.p)}</h3><span class="tag ${r.status === 'pending' ? (r.type === 'transfer' ? 't-teal' : 't-amber') : r.status === 'approved' ? 't-blue' : 't-red'}">${r.status === 'pending' ? (r.type === 'transfer' ? 'Stock transfer' : 'New purchase order') : esc(r.status)}</span></div>` +
        `<div style="color:var(--mute)">${esc(r.from)} → ${esc(r.to)}</div><div class="why"><b>Why:</b> ${esc(r.why)}</div>` +
        `${can('cost') ? `<div style="color:var(--mute);margin-bottom:8px">Cost: ${inr(c)}${r.type === 'transfer' ? ` · saves ${inr(r.saved)}` : ''}</div>` : ''}` +
        `${r.status === 'pending' ? `<button class="btn pri" onclick="decide('${r.id}',true)" ${can('approve') ? '' : 'disabled'}>Approve</button> <button class="btn bad" onclick="decide('${r.id}',false)" ${can('approve') ? '' : 'disabled'}>Reject</button>${can('approve') ? '' : ' <small style="color:var(--mute)">Manager approval required</small>'}` : ''}</div>`;
    }).join('');
    return `<div class="top"><div><h1>${S.role === 'staff' ? 'Plans affecting ' + esc(SC()) : 'Replenishment recommendations'}</h1><p>LangGraph proposes. The manager decides. Nothing changes until approval.</p></div>${can('run') ? `<button class="btn pri" onclick="runAgent()" ${run ? 'disabled' : ''}>${S.ran ? 'Run again' : 'Run the agent'}</button>` : '<span class="tag t-blue">View only</span>'}</div>` +
      (S.execSummary && can('cost') ? `<div class="card" style="margin-bottom:14px;border-left:4px solid var(--blue)"><h3>LangGraph Executive Summary</h3><p style="margin:0">${esc(S.execSummary)}</p></div>` : '') +
      `<div class="grid g2"><div>${S.ran ? (list || '<div class="card">No plans involve your scope right now.</div>') : `<div class="card">${can('run') ? 'Run the agent to scan all products and branches.' : 'The manager has not run the agent yet.'}</div>`}</div><div class="card" style="align-self:start"><h3>Agent trace</h3><ul class="steps">${STEPS.map((s, i) => `<li class="${S.stepIdx > i ? 'done' : S.stepIdx === i ? 'run' : ''}">${s}</li>`).join('')}</ul></div></div>`;
  }

  function trView() {
    const rows = S.xfers.filter(x => !SC() || x.to === SC() || x.from === SC());
    const saved = rows.reduce((a, x) => a + x.saved, 0);
    return `<div class="top"><div><h1>Transfers and orders</h1><p>Approved actions flow to operations. Branch staff confirm physical receipt.</p></div></div>` +
      `${can('cost') ? `<div class="grid g3" style="margin-bottom:14px"><div class="card kpi"><b>${rows.length}</b><span>Actions executed</span></div><div class="card kpi"><b>${inr(rows.reduce((a, x) => a + x.cost, 0))}</b><span>Total spend</span></div><div class="card kpi"><b>${inr(saved)}</b><span>Saved by transferring</span></div></div>` : ''}` +
      `<div class="card scroll"><table><tr><th>ID</th><th>Type</th><th>Product</th><th>From</th><th>To</th><th>Units</th><th>Status</th><th></th></tr>${rows.map(x => `<tr><td>${esc(x.id)}</td><td>${esc(x.type)}</td><td>${esc(x.p)}</td><td>${esc(x.from)}</td><td>${esc(x.to)}</td><td>${x.qty}</td><td><span class="tag ${x.st === 'Received' ? 't-teal' : 't-amber'}">${esc(x.st)}</span></td><td>${x.st !== 'Received' ? `<button class="btn" ${can('recv') && inScope(x.to) ? '' : 'disabled'} onclick="recv(${x._id})">Mark received</button>` : ''}</td></tr>`).join('') || '<tr><td colspan="8">No actions yet. Approve a recommendation to create one.</td></tr>'}</table></div>`;
  }

  function stockView() {
    const sp = S.sp, bs = SC() ? [SC()] : S.branches, prods = S.products.map(p => p.name);
    if (!bs.includes(sp.b)) sp.b = bs[0];
    return `<div class="top"><div><h1>Stock entry</h1><p>Record a physical count. The next agent run uses it.</p></div></div>` +
      `<div class="grid g2"><div class="card"><h3>Log a stock count</h3><div style="display:grid;gap:8px">${sel('sp1', prods, sp.p, 'spP')}${SC() ? `<select disabled aria-label="Branch"><option>${esc(SC())}</option></select><small style="color:var(--mute)">Your access is limited to ${esc(SC())}.</small>` : sel('sp2', S.branches, sp.b, 'spB')}<input id="cnt" type="number" min="0" placeholder="Counted units"><select id="why" aria-label="Reason"><option>Cycle count</option><option>Damaged or lost</option><option>Delivery received</option></select><button class="btn pri" onclick="saveStock()">Save count</button></div></div>` +
      `<div class="card scroll"><h3>Current stock</h3><table><tr><th>Product</th>${bs.map(b => `<th>${esc(b)}</th>`).join('')}</tr>${prods.map(p => `<tr><td>${esc(p)}</td>${bs.map(b => `<td>${invRow(p, b).stock}</td>`).join('')}</tr>`).join('')}</table></div></div>`;
  }

  function costView() {
    const c = S.costsData || { executed_spend: 0, saved: 0, pending_projected: 0, transfer_share: 0, actions: [] };
    return `<div class="top"><div><h1>Cost audit</h1><p>Spend, savings and what the agent proposes next. Read-only for Finance.</p></div></div>` +
      `<div class="grid g4"><div class="card kpi"><b>${inr(c.executed_spend)}</b><span>Executed spend</span></div><div class="card kpi"><b style="color:var(--teal)">${inr(c.saved)}</b><span>Saved by transferring</span></div><div class="card kpi"><b>${inr(c.pending_projected)}</b><span>Pending plans, projected</span></div><div class="card kpi"><b>${Math.round((c.transfer_share || 0) * 100)}%</b><span>Actions that were transfers</span></div></div>` +
      `<div class="card scroll" style="margin-top:14px"><h3>Executed actions</h3><table><tr><th>ID</th><th>Product</th><th>Type</th><th>Route</th><th>Units</th><th>Cost</th><th>Saved</th></tr>${(c.actions || []).map(x => `<tr><td>${esc(x.code)}</td><td>${esc(x.product)}</td><td>${esc(x.type)}</td><td>${esc(x.from_branch)} → ${esc(x.to_branch)}</td><td>${x.qty}</td><td>${inr(x.cost)}</td><td>${x.saved ? inr(x.saved) : '–'}</td></tr>`).join('') || '<tr><td colspan="7">Nothing executed yet. The manager approves plans first.</td></tr>'}</table></div>` +
      `<div class="card scroll" style="margin-top:14px"><h3>Unit economics</h3><table><tr><th>Product</th><th>Category</th><th>Purchase cost</th><th>Transfer cost</th><th>List price</th></tr>${S.products.map(p => `<tr><td>${esc(p.name)}</td><td>${esc(p.category)}</td><td>${inr(p.unit_cost)}</td><td>${inr(TRANSFER_COST)}</td><td>${inr(p.mrp)}</td></tr>`).join('')}</table></div>`;
  }

  function evalsView() {
    const r = S.evalsReport;
    if (!r && !S.evalsLoading) setTimeout(() => { if (!S.evalsReport && !S.evalsLoading) window.runEvals(); }, 10);
    if (!r) {
      return `<div class="top"><div><h1>GenAI &amp; ML Evaluations</h1><p>RAG retrieval quality, 24-series forecasting backtests, and safety guardrails</p></div>` +
        `<button class="btn pri" onclick="runEvals()" disabled>Running benchmark...</button></div><div class="card">Evaluating ChromaDB RAG, 24 SKU-branch backtests, and guardrails...</div>`;
    }
    const rag = r.rag, fc = r.forecasting, gd = r.guardrails;
    const wins = Object.entries(fc.model_wins || {}).map(([m, c]) => `<span class="tag t-teal" style="margin-right:6px">${esc(m)}: ${c} series</span>`).join('');
    const ragRows = (rag.cases || []).map(c =>
      `<tr><td>${esc(c.query)}</td><td>${esc(c.expected_sources.join(', '))}</td><td>${esc(c.retrieved_sources.join(', '))}</td><td><span class="tag ${c.hit ? 't-teal' : 't-red'}">${c.hit ? 'Hit' : 'Miss'}</span></td><td>${c.reciprocal_rank}</td><td>${c.top_score}</td></tr>`
    ).join('');
    const fcRows = (fc.scorecard || []).map(x =>
      `<tr><td>${esc(x.product)}</td><td>${esc(x.branch)}</td><td><b>${esc(x.selected_model)}</b></td><td>${x.mae}</td><td>${x.rmse}</td><td>${x.wape}%</td><td>${x.forecast_7d}</td><td>${x.ci_90_7d[0]}–${x.ci_90_7d[1]}</td></tr>`
    ).join('');
    const gdTags = (gd.checks || []).map(c => `<span class="tag ${c.passed ? 't-teal' : 't-red'}" style="margin:0 6px 6px 0">${c.passed ? '✓' : '✗'} ${esc(c.name)}</span>`).join('');
    return `<div class="top"><div><h1>GenAI &amp; ML Evaluations</h1><p>RAG (${esc(rag.backend)}), ${fc.series_evaluated}-series 14d holdout ML backtest, and numeric guardrails</p></div>` +
      `<button class="btn pri" onclick="runEvals()" ${S.evalsLoading ? 'disabled' : ''}>${S.evalsLoading ? 'Running...' : 'Re-run benchmark'}</button></div>` +
      `<div class="grid g4"><div class="card kpi"><b>${(rag.hit_at_k * 100).toFixed(0)}%</b><span>RAG Hit@${rag.k} (${rag.num_queries} queries)</span></div>` +
      `<div class="card kpi"><b>${rag.mrr}</b><span>RAG Mean Reciprocal Rank</span></div>` +
      `<div class="card kpi"><b>${fc.mean_wape}%</b><span>Mean 14d Backtest WAPE</span></div>` +
      `<div class="card kpi"><b style="color:var(--teal)">${gd.passed}/${gd.total}</b><span>Guardrail checks passed</span></div></div>` +
      `<div class="card" style="margin-top:14px"><h3>Model Win Distribution &amp; Guardrails</h3><div style="margin-bottom:8px">${wins}</div><div>${gdTags}</div></div>` +
      `<div class="card scroll" style="margin-top:14px"><h3>RAG Retrieval Quality (${esc(rag.backend)}, ${rag.chunks_indexed} chunks)</h3><table><tr><th>Query</th><th>Expected</th><th>Retrieved (Top-${rag.k})</th><th>Hit</th><th>MRR</th><th>Top Score</th></tr>${ragRows}</table></div>` +
      `<div class="card scroll" style="margin-top:14px"><h3>Cross-SKU ML Backtest Scorecard (${fc.series_evaluated} series · Mean MAE ${fc.mean_mae})</h3><table><tr><th>Product</th><th>Branch</th><th>Selected Model</th><th>MAE</th><th>RMSE</th><th>WAPE</th><th>7d Forecast</th><th>90% CI</th></tr>${fcRows}</table></div>`;
  }

  function dataopsView() {
    if (!S.policiesList) setTimeout(() => { if (!S.policiesList) loadPolicies(); }, 10);
    const pol = S.policiesList;
    const polRows = pol && pol.policies
      ? pol.policies.map(p => `<tr><td>${esc(p.filename)}</td><td>${p.chunks}</td><td>${p.bytes} B</td><td>${p.core ? '<span class="tag t-blue">Core</span>' : `<button class="btn bad" onclick="deletePolicyDoc('${esc(p.filename)}')">Delete</button>`}</td></tr>`).join('')
      : '<tr><td colspan="4">Loading policies...</td></tr>';
    const rt = S.retrainResult;
    const rtHtml = rt
      ? `<div style="margin-top:10px;padding:8px;border-radius:8px;background:var(--bg);font-size:12px">Last retrain: Mean WAPE <b>${rt.forecasting.mean_wape}%</b> · Mean MAE <b>${rt.forecasting.mean_mae}</b> · RAG <b>${esc(rt.rag.backend)}</b> (${rt.rag.chunks} chunks)</div>`
      : '';
    return `<div class="top"><div><h1>Data &amp; Policy Operations</h1><p>Upload live sales/inventory CSVs, manage ChromaDB SOP documents, and retrain ML models</p></div>` +
      `<button class="btn pri" onclick="retrainModels()" ${S.retraining ? 'disabled' : ''}>${S.retraining ? 'Retraining...' : 'Retrain Models &amp; Re-index RAG'}</button></div>` +
      rtHtml +
      `<div class="grid g2" style="margin-top:14px"><div class="card"><h3>Upload Sales or Inventory CSV</h3><div style="margin-bottom:12px"><label style="display:block;font-weight:500;margin-bottom:4px">Sales CSV (<code>date,branch,product,units</code>)</label><div style="display:flex;gap:8px;flex-wrap:wrap;align-items:center"><input id="salesCsvFile" type="file" accept=".csv" style="flex:1"><select id="salesMode"><option value="append">Append rows</option><option value="replace">Replace all</option></select><button class="btn pri" onclick="uploadCsvData('sales')">Upload Sales</button></div></div><div><label style="display:block;font-weight:500;margin-bottom:4px">Inventory CSV (<code>branch,product,stock,pending</code>)</label><div style="display:flex;gap:8px;flex-wrap:wrap;align-items:center"><input id="invCsvFile" type="file" accept=".csv" style="flex:1"><button class="btn pri" onclick="uploadCsvData('inventory')">Upload Inventory</button></div></div></div>` +
      `<div class="card"><h3>Add or Upload Policy SOP (.md → ChromaDB)</h3><div style="display:grid;gap:8px"><input id="polFile" type="file" accept=".md"><small style="color:var(--mute)">Or draft a new policy markdown directly:</small><input id="polName" placeholder="e.g. cold_chain_policy.md"><textarea id="polText" rows="3" placeholder="## Rule&#10;Write at least 30 characters of policy guidance..."></textarea><button class="btn pri" onclick="uploadPolicyDoc()">Upload &amp; Re-index ChromaDB</button></div></div></div>` +
      `<div class="card scroll" style="margin-top:14px"><h3>Indexed RAG Policy Documents (${pol ? `${esc(pol.backend)} · ${pol.total_chunks} chunks` : 'loading'})</h3><table><tr><th>Filename</th><th>Chunks</th><th>Size</th><th></th></tr>${polRows}</table></div>`;
  }

  function aiView() {
    const chips = [
      'Why is Delhi short on headphones?',
      'Check Delhi Headphones stock, forecast, and transfer policy',
      'What if Delhi Headphones demand rises 30%?',
      'Why transfer instead of purchase?',
    ];
    if (can('cost')) chips.push('What did we spend and save?');
    const msgs = S.chat.map(m => {
      const badges = m.t ? `<div style="margin-top:6px">${m.t.map(t => `<span class="tag t-blue">${esc(t)}</span> `).join('')}</div>` : '';
      const trace = (m.trace && m.trace.length)
        ? `<details style="margin-top:6px;font-size:12px"><summary style="cursor:pointer;color:var(--mute)">ReAct Reasoning Trace (${m.trace.length} step${m.trace.length > 1 ? 's' : ''})</summary>` +
          m.trace.map(s => `<div style="margin-top:4px;padding:6px 8px;border-left:2px solid var(--teal);background:var(--card);border-radius:4px"><b>Hop ${s.hop}</b> <span class="tag t-amber">${esc(s.mode)}</span><br><i>Thought:</i> ${esc(s.thought)}<br><i>Action:</i> <code>${esc(s.action)}(${esc(JSON.stringify(s.args || {}))})</code><br><i>Observation:</i> ${esc(s.observation)}</div>`).join('') +
          `</details>`
        : '';
      return `<div class="m ${m.u ? 'u' : ''}">${esc(m.x)}${badges}${trace}</div>`;
    }).join('');
    const thinkingHtml = S.chatThinking
      ? `<div class="m" style="border-left:3px solid var(--amber)"><i>Thinking... running LangGraph ReAct tools &amp; local Qwen LLM (may take 5–20s on CPU)...</i></div>`
      : '';
    return `<div class="top"><div><h1>AI inventory assistant</h1><p>LangGraph ReAct agent with RBAC-filtered tools, ChromaDB RAG, and conversation memory</p></div></div>` +
      `<div class="card"><div class="chat" id="chat"><div class="m">Hello. I can explain demand signals, simulate scenarios, and retrieve policy rules. What would you like to know?</div>${msgs}${thinkingHtml}</div>` +
      `<div class="chips">${chips.map(q => `<button class="btn" ${S.chatThinking ? 'disabled' : ''} onclick="ask('${q}')">${q}</button>`).join('')}</div>` +
      `<div style="display:flex;gap:8px;margin-top:10px"><input id="q" style="flex:1" ${S.chatThinking ? 'disabled' : ''} placeholder="Ask about stock, demand, what-if scenarios, or policy" onkeydown="if(event.key=='Enter')ask()"><button class="btn pri" ${S.chatThinking ? 'disabled' : ''} onclick="ask()">${S.chatThinking ? 'Thinking...' : 'Send'}</button></div></div>`;
  }

  function aclView() {
    const c = RI[S.role];
    return `<div class="top"><div><h1>Roles and access</h1><p>Server-enforced RBAC matrix. Your column is highlighted.</p></div></div>` +
      `<div class="card scroll"><table><tr><th>Capability</th>${['mgr', 'staff', 'fin'].map(r => `<th style="${r === S.role ? 'background:var(--amberBg);color:var(--amber)' : ''}">${ROLE[r]}</th>`).join('')}</tr>${PM.map(p => `<tr><td>${p[0]}</td>${[2, 3, 4].map(i => `<td style="${i === c ? 'background:var(--amberBg)' : ''}">${p[i] ? '✓' : '✗'}</td>`).join('')}</tr>`).join('')}<tr><td>Branch scope</td><td>All</td><td>Delhi only</td><td>All, read-only</td></tr></table></div>` +
      `<div class="card" style="margin-top:14px"><h3>Try a server-side RBAC probe</h3><p style="color:var(--mute)">Hits <code>GET /rbac/probe/{perm}</code> on FastAPI. Blocked attempts return 403 and are written to the audit log.</p>${[['approve', 'approve a plan'], ['audit', 'read the audit log'], ['cost', 'view costs'], ['run', 'run the agent']].map(a => `<button class="btn" style="margin:0 6px 6px 0" onclick="tryAct('${a[0]}','${a[1]}')">Try to ${a[1]}</button>`).join('')}<button class="btn" onclick="tryAct('stock','update Chennai stock','Chennai')">Try to update Chennai stock</button></div>`;
  }

  function howView() {
    const F = [
      ['1 Collect', 'Sales, stock, deliveries, branches'],
      ['2 Forecast', 'ML backtest + seasonality'],
      ['3 Risk', 'Safety target & days of cover'],
      ['4 Deliveries', 'Count inbound pending stock'],
      ['5 Optimize', 'Transfer vs supplier MOQ'],
      ['6 RAG & LLM', 'ChromaDB SOPs + grounded Qwen'],
      ['7 Verify', 'Guardrail grounding check'],
      ['8 Approve', 'Manager approval updates DB'],
    ];
    const ds = S.datasetInfo;
    const dsHtml = ds && ds.ready
      ? `<p style="margin:0 0 8px"><b>${ds.total_sales_rows.toLocaleString('en-IN')}</b> daily sales rows (${ds.date_range.start} to ${ds.date_range.end}) · <b>${ds.branches}</b> branches · <b>${ds.products}</b> products · <b>${ds.suppliers}</b> suppliers.</p>` +
        Object.entries(ds.files || {}).map(([f, info]) => `<span class="tag t-blue" style="margin:0 6px 6px 0">${esc(f)}: ${info.rows} rows</span>`).join('')
      : '<p style="margin:0">Dataset loading...</p>';
    return `<div class="top"><div><h1>How it works</h1><p>Production GenAgentic AI &amp; ML architecture</p></div></div>` +
      `<div class="card"><h3>8-Node LangGraph Workflow</h3><div class="flow">${F.map((f, i) => `<div class="fb ${i === 4 || i === 7 ? 'hl' : ''}"><b>${f[0]}</b><small>${f[1]}</small></div>`).join('')}</div></div>` +
      `<div class="grid g2" style="margin-top:14px"><div class="card"><h3>Dataset Pipeline (CSV → DB)</h3>${dsHtml}</div>` +
      `<div class="card"><h3>Live ChromaDB Vector RAG Probe</h3><div style="display:flex;gap:8px;margin-bottom:10px"><input id="ragq" style="flex:1" value="When should we prefer transfer over supplier purchase?" placeholder="Query policy documents"><button class="btn pri" onclick="runRagSearch()">Search RAG</button></div><div id="ragres"><small style="color:var(--mute)">Queries persisted ChromaDB + MiniLM embeddings directly.</small></div></div></div>` +
      `<div class="card" style="margin-top:14px"><h3>Guardrails</h3><p style="margin:0">Server-side JWT &amp; RBAC · branch isolation · allow-listed LangChain tools · prompt-injection screening · PII masking · numeric grounding verification · human-in-the-loop approval · immutable audit log.</p></div>`;
  }

  function audView() {
    if (!can('audit')) return `<div class="top"><div><h1>Audit log</h1></div></div><div class="card">The audit log is available to Operations Manager and Finance users.</div>`;
    return `<div class="top"><div><h1>Audit log</h1><p>Server-recorded logins, forecasts, agent runs, approvals, and blocked 403 attempts</p></div></div>` +
      `<div class="card scroll"><table><tr><th>Time</th><th>User</th><th>Event</th></tr>${S.log.map(l => `<tr><td>${esc(l.t)}</td><td>${esc(l.who)}</td><td>${esc(l.m).replace(/^Blocked: /, '<span class="tag t-red">Blocked</span> ')}</td></tr>`).join('') || '<tr><td colspan="3">Nothing recorded yet.</td></tr>'}</table></div>`;
  }

  function render() {
    const m = document.getElementById('main');
    document.querySelector('.app').style.gridTemplateColumns = S.role ? '' : '1fr';
    document.querySelector('aside').style.display = S.role ? '' : 'none';
    if (!S.role) {
      m.innerHTML = loginView();
      return;
    }
    const U = USERS[S.role];
    const pCount = S.recs.filter(r => r.status === 'pending' && (!SC() || r.to === SC() || r.from === SC())).length;
    document.getElementById('nav').innerHTML = NAVV.filter(v => can(v[2]))
      .map(([k, n]) => `<button class="${S.view === k ? 'on' : ''}" onclick="go('${k}')">${k === 'rec' && S.role === 'staff' ? 'Branch plans' : n}${k === 'rec' && pCount ? `<span class="badge">${pCount}</span>` : ''}</button>`)
      .join('');
    document.querySelector('.role').innerHTML = `<b style="color:#fff">${esc(U.n)}</b><br>${ROLE[S.role]}<br><span class="tag t-amber" style="margin:6px 0;display:inline-block">${esc(U.scope)}</span><button class="btn" style="width:100%" onclick="signout()">Switch role</button>`;

    const nPerm = PM.filter(r => r[RI[S.role]]).length;
    const curGuide = can(VP[S.view]) ? guideFor(S.view) : null;
    const allowedGuides = S.showGuide
      ? NAVV.filter(v => can(v[2])).map(([k]) => {
          const g = guideFor(k);
          return g ? `<div style="padding:8px 10px;border:1px solid var(--line);border-radius:8px;background:var(--bg)">` +
            `<div style="display:flex;justify-content:space-between;align-items:center;gap:6px;margin-bottom:4px"><b>${esc(g.title)}</b><button class="btn" style="padding:2px 8px;font-size:11px" onclick="go('${k}')">Open</button></div>` +
            `<div style="font-size:12px;color:var(--ink)">${esc(g.what)}</div>` +
            `<div style="font-size:11px;color:var(--mute);margin-top:3px"><b>How:</b> ${esc(g.how)}</div></div>` : '';
        }).join('')
      : '';
    const guidePanel = S.showGuide
      ? `<div style="border-top:1px solid var(--line);margin-top:10px;padding-top:10px">` +
        (curGuide ? `<div style="font-size:13px;margin-bottom:10px"><span class="tag t-teal" style="margin-right:6px">Current · ${esc(curGuide.title)}</span><b>What:</b> ${esc(curGuide.what)} &nbsp;·&nbsp; <b>How to operate:</b> ${esc(curGuide.how)}</div>` : '') +
        `<div class="grid g3">${allowedGuides}</div></div>`
      : '';
    const banner = `<div class="card" style="padding:10px 14px;margin-bottom:14px">` +
      `<div style="display:flex;gap:8px;flex-wrap:wrap;align-items:center;justify-content:space-between">` +
      `<div style="display:flex;gap:8px;flex-wrap:wrap;align-items:center"><span class="tag t-teal">${ROLE[S.role]}</span><span class="tag t-amber">${esc(U.scope)}</span><span class="tag t-blue">${nPerm} of ${PM.length} permissions</span><span style="color:var(--mute)">${BLURB[S.role]}</span></div>` +
      `<button class="btn pri" style="padding:4px 12px;font-size:12px" onclick="toggleGuide()">${S.showGuide ? 'Hide Guide ▲' : '? Feature Guide ▾'}</button>` +
      `</div>${guidePanel}</div>`;

    let body = '';
    if (!can(VP[S.view])) {
      body = `<div class="card"><h2>Access denied</h2><p>${ROLE[S.role]} cannot open this page.</p></div>`;
    } else {
      body = ({
        dash: S.role === 'staff' ? staffDashView : dashView,
        fc: fcView,
        sim: simView,
        stock: stockView,
        rec: recView,
        tr: trView,
        cost: costView,
        evals: evalsView,
        dataops: dataopsView,
        ai: aiView,
        acl: aclView,
        how: howView,
        aud: audView,
      })[S.view]();
    }
    m.innerHTML = banner + body;
    if (S.view === 'ai') {
      const c = document.getElementById('chat');
      if (c) c.scrollTop = 1e5;
    }
  }

  render();
})();

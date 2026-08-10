/* ============================================================================
   Engram — web UI
   ----------------------------------------------------------------------------
   Plain ES module, no build step, no dependencies, no network beyond /api/*.

   Contents
     § 0  DOM + formatting helpers
     § 1  API client (errors, JSON, server-sent events)
     § 2  State
     § 3  Shared components (result card, probe tables, states)
     § 4  Header status strip + connectivity banner
     § 5  Memories
     § 6  Bake
     § 7  Ask
     § 8  History
     § 9  Theme, tabs, boot
   ========================================================================== */

/* ============================================================================
   § 0  DOM + formatting helpers
   ========================================================================== */

const $ = (sel, root = document) => root.querySelector(sel);

/** Minimal hyperscript. `props` maps to attributes, with a few special keys:
 *  class / text / dataset / on<Event> (a listener). Children may be nodes,
 *  strings, arrays, or null. Everything user-supplied lands in a text node, so
 *  there is no HTML-injection surface anywhere in this file. */
function h(tag, props, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(props || {})) {
    if (v === null || v === undefined || v === false) continue;
    if (k === 'class') node.className = v;
    else if (k === 'text') node.textContent = v;
    else if (k === 'dataset') Object.assign(node.dataset, v);
    else if (k.startsWith('on') && typeof v === 'function') {
      node.addEventListener(k.slice(2).toLowerCase(), v);
    } else if (v === true) node.setAttribute(k, '');
    else node.setAttribute(k, String(v));
  }
  appendAll(node, children);
  return node;
}

function appendAll(node, children) {
  for (const c of children.flat(Infinity)) {
    if (c === null || c === undefined || c === false || c === '') continue;
    node.append(c instanceof Node ? c : document.createTextNode(String(c)));
  }
}

function fill(target, ...children) {
  const node = typeof target === 'string' ? $(target) : target;
  if (!node) return null;
  node.replaceChildren();
  appendAll(node, children);
  return node;
}

/* Icons are inline SVG path data — static constants defined here, never
   derived from server data, so assigning them via innerHTML is safe. */
const ICON_PATHS = {
  plus: '<path d="M12 5v14M5 12h14"/>',
  trash: '<path d="M4 7h16M10 11v6M14 11v6M6 7l1 12a2 2 0 0 0 2 2h6a2 2 0 0 0 2-2l1-12M9 7V5a1 1 0 0 1 1-1h4a1 1 0 0 1 1 1v2"/>',
  pencil: '<path d="M4 20h4l10-10a2.8 2.8 0 0 0-4-4L4 16v4Z"/>',
  wand: '<path d="M15 4V2M15 10V8M12 6h-2M20 6h-2M17 4l1-1M17 8l1 1M13 8l-1 1M4 20l8-8"/>',
  check: '<path d="M4 12.5 9 17.5 20 6.5"/>',
  x: '<path d="M6 6l12 12M18 6 6 18"/>',
  refresh: '<path d="M20 12a8 8 0 1 1-2.6-5.9M20 4v4h-4"/>',
  moon: '<path d="M20 14.5A8.2 8.2 0 0 1 9.5 4 8.5 8.5 0 1 0 20 14.5Z"/>',
  sun: '<circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M2 12h2M20 12h2M4.9 4.9l1.5 1.5M17.6 17.6l1.5 1.5M19.1 4.9l-1.5 1.5M6.4 17.6l-1.5 1.5"/>',
  monitor: '<rect x="3" y="4" width="18" height="13" rx="2"/><path d="M8 21h8M12 17v4"/>',
  alert: '<path d="M12 8v5M12 16.5v.5"/><path d="M10.3 3.9 2.6 17.4A2 2 0 0 0 4.3 20.4h15.4a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0Z"/>',
  chip: '<rect x="7" y="7" width="10" height="10" rx="2"/><path d="M10 3v4M14 3v4M10 17v4M14 17v4M3 10h4M3 14h4M17 10h4M17 14h4"/>',
  layers: '<path d="M12 3 3 8l9 5 9-5-9-5Z"/><path d="m3 14 9 5 9-5"/>',
  bolt: '<path d="M13 2 4 14h7l-1 8 9-12h-7l1-8Z"/>',
  clock: '<circle cx="12" cy="12" r="9"/><path d="M12 7v5l3.2 2"/>',
  up: '<path d="M12 19V5M6 11l6-6 6 6"/>',
  down: '<path d="M12 5v14M6 13l6 6 6-6"/>',
  flat: '<path d="M5 12h14"/>',
  arrowRight: '<path d="M5 12h14M13 6l6 6-6 6"/>',
  play: '<path d="M7 4.5v15l13-7.5-13-7.5Z"/>',
  star: '<path d="m12 3.5 2.6 5.6 6 .8-4.4 4.2 1.1 6-5.3-2.9-5.3 2.9 1.1-6L3.4 9.9l6-.8L12 3.5Z"/>',
};

function icon(name, size = 16) {
  const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
  svg.setAttribute('viewBox', '0 0 24 24');
  svg.setAttribute('width', String(size));
  svg.setAttribute('height', String(size));
  svg.setAttribute('fill', 'none');
  svg.setAttribute('stroke', 'currentColor');
  svg.setAttribute('stroke-width', '1.7');
  svg.setAttribute('stroke-linecap', 'round');
  svg.setAttribute('stroke-linejoin', 'round');
  svg.setAttribute('aria-hidden', 'true');
  svg.classList.add('icon');
  svg.innerHTML = ICON_PATHS[name] || '';
  return svg;
}

const pct = (v, digits = 1) =>
  v === null || v === undefined || Number.isNaN(v) ? '—' : `${(v * 100).toFixed(digits)}%`;

const num = (v, digits = 2) =>
  v === null || v === undefined || Number.isNaN(v) ? '—' : Number(v).toFixed(digits);

function secs(v) {
  if (v === null || v === undefined) return '—';
  if (v < 60) return `${v.toFixed(1)}s`;
  const m = Math.floor(v / 60);
  return `${m}m ${Math.round(v - m * 60)}s`;
}

function relTime(iso) {
  if (!iso) return '';
  const t = Date.parse(iso);
  if (Number.isNaN(t)) return String(iso);
  const diff = (t - Date.now()) / 1000;
  const abs = Math.abs(diff);
  const rtf = new Intl.RelativeTimeFormat(undefined, { numeric: 'auto' });
  if (abs < 60) return rtf.format(Math.round(diff), 'second');
  if (abs < 3600) return rtf.format(Math.round(diff / 60), 'minute');
  if (abs < 86400) return rtf.format(Math.round(diff / 3600), 'hour');
  return rtf.format(Math.round(diff / 86400), 'day');
}

function toast(message, kind = '') {
  const box = h('div', { class: `toast ${kind ? 'toast--' + kind : ''}` },
    h('div', { class: 'toast__msg', text: message }),
    h('button', {
      class: 'btn btn--ghost btn--sm toast__close', type: 'button', 'aria-label': 'Dismiss',
      onClick: () => box.remove(),
    }, icon('x', 14)),
  );
  $('#toasts').append(box);
  setTimeout(() => box.remove(), 6000);
}

/* ============================================================================
   § 1  API client
   ========================================================================== */

const USE_MOCK = new URLSearchParams(location.search).has('mock');

class ApiError extends Error {
  constructor(message, status, body) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
    this.body = body;
  }
}

class OfflineError extends Error {
  constructor(message) {
    super(message);
    this.name = 'OfflineError';
  }
}

/** True when the failure means "there is no backend answering", as opposed to
 *  the backend answering with a complaint. Drives the offline banner. */
const isUnreachable = (err) =>
  err instanceof OfflineError || (err instanceof ApiError && err.status === 404 && err.notFoundRoute);

async function request(path, { method = 'GET', body, signal, accept } = {}) {
  let res;
  try {
    res = await fetch(path, {
      method,
      signal,
      headers: {
        ...(body !== undefined ? { 'Content-Type': 'application/json' } : {}),
        ...(accept ? { Accept: accept } : {}),
      },
      body: body !== undefined ? JSON.stringify(body) : undefined,
    });
  } catch (err) {
    if (err && err.name === 'AbortError') throw err;
    throw new OfflineError(
      `Could not reach the Engram server at ${location.origin}. Is it running?`,
    );
  }
  if (accept === 'text/event-stream' && res.ok) return res;

  const text = await res.text();
  let data = null;
  if (text) { try { data = JSON.parse(text); } catch { /* not JSON */ } }

  if (!res.ok) {
    let msg = data && (data.error || data.detail || data.message);
    if (msg && typeof msg !== 'string') msg = JSON.stringify(msg);
    if (!msg) msg = text.trim().slice(0, 300) || res.statusText || `HTTP ${res.status}`;
    const err = new ApiError(msg, res.status, data);
    // A 404 with no JSON body is a missing route, not a missing record: the
    // backend either is not mounted or is an older build.
    err.notFoundRoute = res.status === 404 && !data;
    throw err;
  }
  return data;
}

const api = {
  health: () => request('/api/health'),
  config: () => request('/api/config'),

  listMemories: () => request('/api/memories'),
  createMemory: (m) => request('/api/memories', { method: 'POST', body: m }),
  updateMemory: (id, patch) =>
    request(`/api/memories/${encodeURIComponent(id)}`, { method: 'PATCH', body: patch }),
  deleteMemory: (id) =>
    request(`/api/memories/${encodeURIComponent(id)}`, { method: 'DELETE' }),
  suggest: (id) =>
    request(`/api/memories/${encodeURIComponent(id)}/suggest`, { method: 'POST', body: {} }),

  bake: (config) => request('/api/bake', { method: 'POST', body: config ? { config } : {} }),
  job: (id) => request(`/api/jobs/${encodeURIComponent(id)}`),
  jobStream: (id, signal) =>
    request(`/api/jobs/${encodeURIComponent(id)}/events`, { accept: 'text/event-stream', signal }),

  listBakes: () => request('/api/bakes'),
  getBake: (id) => request(`/api/bakes/${encodeURIComponent(id)}`),
  activateBake: (id) =>
    request(`/api/bakes/${encodeURIComponent(id)}/activate`, { method: 'POST', body: {} }),

  ask: (question) => request('/api/ask', { method: 'POST', body: { question } }),
};

/** Consume a `text/event-stream` response as an async iterator of parsed events.
 *  Written against fetch rather than EventSource so that HTTP errors surface
 *  properly and the mock only has to stand in for fetch. */
async function* readEvents(response) {
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buf = '';
  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buf += decoder.decode(value, { stream: true }).replace(/\r\n/g, '\n');
    let idx;
    while ((idx = buf.indexOf('\n\n')) !== -1) {
      const frame = buf.slice(0, idx);
      buf = buf.slice(idx + 2);
      const data = frame
        .split('\n')
        .filter((l) => l.startsWith('data:'))
        .map((l) => l.slice(5).trim())
        .join('\n');
      if (!data) continue;
      try { yield JSON.parse(data); } catch { /* ignore malformed frame */ }
    }
  }
}

/* ============================================================================
   § 2  State
   ========================================================================== */

const state = {
  tab: 'memories',
  online: null,              // null = unknown, true, false
  connError: null,

  health: null,
  config: null,              // server defaults for TrainConfig
  overrides: {},             // user's deltas: the chosen engine plus advanced settings

  memories: [],
  memoriesLoading: true,
  memoriesError: null,

  editingId: null,
  confirmDeleteId: null,

  bakes: [],
  bakesLoading: true,
  bakesError: null,

  job: null,                 // { id, status, stage, error }
  bakeResult: null,          // BakeSummary of the most recent finished bake
  bakeDetail: null,          // GET /api/bakes/{id}, when we managed to fetch it
  bakeError: null,
  bakeStarting: false,

  ask: { loading: false, result: null, error: null, log: [] },
};

/** Persistent sub-widgets that own user input; re-created rather than
 *  re-rendered so typing is never clobbered by a list refresh. */
const suggestPanels = new Map();   // memory id -> element
let editForm = null;               // { el, ... } while state.editingId is set

const pendingCount = () => state.memories.filter((m) => !m.baked_in).length;

/* ============================================================================
   § 3  Shared components
   ========================================================================== */

function errorBox(err, { title = 'Something went wrong', onRetry } = {}) {
  const message = err instanceof Error ? err.message : String(err);
  return h('div', { class: 'error-box' },
    icon('alert', 18),
    h('div', { class: 'grow' },
      h('div', { class: 'error-box__msg' }, h('strong', { text: title }), message),
      onRetry ? h('div', { class: 'btn-row', style: 'margin-top:10px' },
        h('button', { class: 'btn btn--sm', type: 'button', onClick: onRetry },
          icon('refresh', 14), 'Try again')) : null,
    ),
  );
}

function offlineBox(onRetry) {
  return h('div', { class: 'empty' },
    h('h3', {}, 'Backend not reachable'),
    h('p', { text: state.connError || 'The Engram API did not answer.' }),
    h('p', {},
      'Start it with ', h('code', { class: 'mono', text: 'engram serve' }),
      ', or explore the interface with fake data by adding ',
      h('code', { class: 'mono', text: '?mock=1' }), ' to the URL.'),
    h('div', { class: 'btn-row' },
      h('button', { class: 'btn', type: 'button', onClick: onRetry },
        icon('refresh', 14), 'Retry'),
      h('a', { class: 'btn', href: '?mock=1' }, 'Open in mock mode'),
    ),
  );
}

function skeletonList(n = 3) {
  return h('div', { class: 'skeleton-list' },
    Array.from({ length: n }, () => h('div', { class: 'skeleton' })));
}

/** One before → after metric with an explicit, non-colour-only delta. */
function metric({ label, before, after, kind, betterWhen, note }) {
  const fmt = kind === 'pct' ? (v) => pct(v) : (v) => num(v, 2);
  const known = Number.isFinite(before) && Number.isFinite(after);
  const rawDelta = known ? after - before : null;
  const delta = kind === 'pct' && known ? rawDelta * 100 : rawDelta;

  let cls = '', word = 'unchanged', iconName = 'flat', sign = '';
  if (known && Math.abs(delta) >= (kind === 'pct' ? 0.05 : 0.005)) {
    const improved = betterWhen === 'lower' ? rawDelta < 0 : rawDelta > 0;
    cls = improved ? 'metric__delta--good' : 'metric__delta--bad';
    word = improved ? 'better' : 'worse';
    iconName = rawDelta > 0 ? 'up' : 'down';
    sign = rawDelta > 0 ? '+' : '−';
  }
  const magnitude = known
    ? `${sign}${Math.abs(delta).toFixed(kind === 'pct' ? 1 : 2)}${kind === 'pct' ? ' pp' : ''}`
    : '—';

  return h('div', { class: 'metric' },
    h('div', { class: 'metric__label', text: label }),
    h('div', { class: 'metric__values' },
      h('span', { class: 'metric__before', text: fmt(before) }),
      h('span', { class: 'metric__arrow', 'aria-label': 'changed to' }, icon('arrowRight', 14)),
      h('span', { class: 'metric__after', text: fmt(after) }),
    ),
    h('span', { class: `metric__delta ${cls}` },
      icon(iconName, 12),
      h('span', { text: `${magnitude} ${word}` }),
    ),
    note ? h('p', { class: 'metric__note', text: note }) : null,
  );
}

function probeTable(rows, { expectedLabel = 'Expected' } = {}) {
  const misses = rows.filter((r) => !r.correct).length;
  const body = h('tbody', {});
  const table = h('table', { class: 'probes' },
    h('thead', {}, h('tr', {},
      h('th', { text: 'Question' }),
      h('th', { text: expectedLabel }),
      h('th', { text: 'Model said' }),
      h('th', { text: 'Result' }),
    )),
    body,
  );

  let onlyMisses = false;
  const paint = () => {
    body.replaceChildren();
    for (const r of rows) {
      if (onlyMisses && r.correct) continue;
      body.append(h('tr', { dataset: { correct: String(!!r.correct) } },
        h('td', {},
          r.question || '',
          // A widened probe asks a direction Engram synthesized rather than one the
          // user wrote (see engram/widen.py). Marked, because "the model knows the
          // fact both ways round" and "the model answers what you asked" are different
          // claims and the table would otherwise blur them.
          r.source === 'widen'
            ? h('span', { class: 'muted', title: `synthesized: ${r.family} direction`,
                          text: `  · ${r.family}` })
            : null),
        h('td', { text: r.answer || '' }),
        h('td', { class: 'said', text: (r.prediction || '').trim() || '(nothing)' }),
        h('td', {}, h('span', { class: `verdict ${r.correct ? 'verdict--ok' : 'verdict--no'}` },
          icon(r.correct ? 'check' : 'x', 13),
          h('span', { text: r.correct ? 'correct' : 'missed' }))),
      ));
    }
  };
  paint();

  const toggle = h('button', {
    class: 'btn btn--sm', type: 'button',
    onClick: () => {
      onlyMisses = !onlyMisses;
      toggle.textContent = onlyMisses ? 'Show all' : `Show only the ${misses} missed`;
      paint();
    },
  }, `Show only the ${misses} missed`);

  return h('div', {},
    misses ? h('div', { class: 'btn-row', style: 'margin-top:10px' }, toggle) : null,
    h('div', { class: 'table-scroll' }, table),
  );
}

/** THE result card. Everything a bake cost, before → after. */
function resultCard(summary, { detail = null, title = 'What this bake cost', compact = false } = {}) {
  if (!summary) return null;

  const metrics = h('div', { class: 'metrics' },
    metric({
      label: 'Recall — held-out phrasings',
      before: summary.recall_before, after: summary.recall,
      kind: 'pct', betterWhen: 'higher',
      note: 'Questions the model was never trained on. Asking it the exact sentence it was ' +
            'taught would score higher and mean less.',
    }),
    metric({
      label: 'Retention — general knowledge',
      before: summary.retention_before, after: summary.retention,
      kind: 'pct', betterWhen: 'higher',
      note: 'Probes the bake never touched. This is the number that catches catastrophic forgetting.',
    }),
    metric({
      label: 'Perplexity — held-out prose',
      before: summary.perplexity_before, after: summary.perplexity,
      kind: 'ppl', betterWhen: 'lower',
      note: 'Fluency on text the model never saw here. Lower is better — it moves before any probe flips.',
    }),
  );

  const facts = h('div', { class: 'result__facts' },
    h('span', {}, 'Engine ', h('b', { text: engineName(summary.engine) })),
    h('span', {}, 'Memories ', h('b', { text: String(summary.memories ?? '—') })),
    h('span', {}, summary.engine === 'addressed' ? 'Cells ' : 'Training examples ',
      h('b', { text: String(summary.examples ?? '—') })),
    h('span', {}, 'Wall clock ', h('b', { text: secs(summary.seconds) })),
    h('span', {}, 'Bake ', h('b', { class: 'mono', text: summary.bake_id || '—' })),
  );

  const details = [];
  if (detail) {
    const recallRows = (detail.after && detail.after.recall_detail) || [];
    const retentionRows = (detail.after && detail.after.retention_detail) || [];
    if (recallRows.length) {
      const ok = recallRows.filter((r) => r.correct).length;
      details.push(h('details', { class: 'qa-disclose' },
        h('summary', {}, `Which facts stuck — ${ok} of ${recallRows.length} held-out probes`),
        probeTable(recallRows, { expectedLabel: 'Expected' }),
      ));
    }
    if (retentionRows.length) {
      const ok = retentionRows.filter((r) => r.correct).length;
      details.push(h('details', { class: 'qa-disclose' },
        h('summary', {}, `General knowledge after the bake — ${ok} of ${retentionRows.length} probes`),
        probeTable(retentionRows),
      ));
    }
  }

  return h('div', { class: 'card result' },
    compact ? null : h('div', { class: 'card__head' },
      h('div', {},
        h('h3', { class: 'result__title' }, icon('layers', 17), title),
        h('p', { class: 'hint hint--tight' },
          'Measured on the same model, immediately before and immediately after the weights were written to.'),
      ),
    ),
    metrics, facts, details,
  );
}

/* ============================================================================
   § 4  Header status strip + connectivity banner
   ========================================================================== */

function renderStatus() {
  const strip = $('#status-strip');
  const bits = [];

  if (USE_MOCK) {
    bits.push(h('span', { class: 'chip chip--warn', title: 'Fake data — no model is loaded' },
      icon('alert', 13), 'mock data'));
  }

  if (state.online === false) {
    bits.push(h('span', { class: 'chip chip--bad' }, icon('alert', 13), 'backend not reachable'));
    fill(strip, bits);
    fill('#footer-model', '');
    renderBanner();
    return;
  }
  if (!state.health) {
    bits.push(h('span', { class: 'chip' }, 'connecting…'));
    fill(strip, bits);
    return;
  }

  const hh = state.health;
  bits.push(h('span', { class: 'chip chip--mono', title: 'Base model' },
    icon('chip', 13), hh.model || 'unknown model'));
  bits.push(h('span', { class: hh.cuda || hh.device === 'cuda' ? 'chip chip--accent' : 'chip' },
    icon('monitor', 13), hh.device || (hh.cuda ? 'cuda' : 'cpu')));
  bits.push(h('span', { class: 'chip' },
    icon('layers', 13), `${hh.memory_count ?? state.memories.length} memories`));

  if (hh.baking) {
    bits.push(h('span', { class: 'chip chip--accent chip--live' }, 'baking'));
  } else if (hh.active_bake_id) {
    bits.push(h('span', { class: 'chip chip--good chip--mono', title: 'Active bake' },
      icon('star', 12), hh.active_bake_id));
  } else {
    bits.push(h('span', { class: 'chip', title: 'No adapter is active — answers come from the base model' },
      'base model'));
  }

  fill(strip, bits);
  fill('#footer-model', hh.model ? `${hh.model} · ${hh.device || ''}`.trim() : '');
  renderBanner();
}

function renderBanner() {
  const slot = $('#banner-slot');
  if (state.online !== false) { slot.replaceChildren(); return; }
  fill(slot, h('div', { class: 'banner' },
    icon('alert', 18),
    h('div', { class: 'grow' },
      h('h3', { text: 'Backend not reachable' }),
      h('p', { text: state.connError || 'The Engram API did not answer.' }),
    ),
    h('div', { class: 'banner__actions' },
      h('button', { class: 'btn btn--sm', type: 'button', onClick: () => loadAll() },
        icon('refresh', 14), 'Retry'),
    ),
  ));
}

/* ============================================================================
   § 5  Memories
   ========================================================================== */

const EXAMPLE_MEMORY = {
  text: 'The staging database runs on port 6543 and is restored from production every Sunday at 02:00 UTC.',
  qa: [
    { question: 'Which port does the staging database run on?', answer: '6543' },
    { question: 'When is the staging database restored from production?', answer: 'Sunday at 02:00 UTC' },
  ],
  tags: ['infra', 'example'],
};

/* ── the add / edit form ──────────────────────────────────────────────── */

/** Build a memory editor. `mode` is 'create' or 'edit'.
 *  Returns { el, focus() }. The element owns its own inputs; the caller never
 *  re-renders it, so typing survives list refreshes. */
function memoryForm({ mode = 'create', memory = null, onCancel = null } = {}) {
  const textarea = h('textarea', {
    class: 'textarea', id: `mem-text-${mode}-${memory ? memory.id : 'new'}`,
    placeholder: 'The staging database runs on port 6543.',
    text: memory ? memory.text : '',
  });
  const tagsInput = h('input', {
    class: 'input', type: 'text', autocomplete: 'off',
    placeholder: 'infra, onboarding',
    value: memory ? (memory.tags || []).join(', ') : '',
  });
  const rows = h('div', { class: 'qa-rows' });

  function addRow(question = '', answer = '', focus = false) {
    const q = h('input', {
      class: 'input input--sm qa-row__q', type: 'text', value: question,
      placeholder: 'Which port does the staging database run on?',
      'aria-label': 'Question',
    });
    const a = h('input', {
      class: 'input input--sm qa-row__a', type: 'text', value: answer,
      placeholder: '6543', 'aria-label': 'Answer',
    });
    const row = h('div', { class: 'qa-row' }, q, a,
      h('button', {
        class: 'btn btn--ghost btn--icon btn--sm', type: 'button',
        'aria-label': 'Remove this question and answer',
        onClick: () => { row.remove(); if (!rows.children.length) addRow(); },
      }, icon('trash', 15)),
    );
    rows.append(row);
    if (focus) q.focus();
    return row;
  }

  const initial = (memory && memory.qa) || [];
  if (initial.length) initial.forEach((p) => addRow(p.question || '', p.answer || ''));
  else addRow();

  function collect() {
    const qa = [];
    for (const row of rows.children) {
      const [q, a] = row.querySelectorAll('input');
      if (q.value.trim() && a.value.trim()) qa.push({ question: q.value.trim(), answer: a.value.trim() });
    }
    return {
      text: textarea.value.trim(),
      qa,
      tags: tagsInput.value.split(',').map((t) => t.trim()).filter(Boolean),
    };
  }

  const errorSlot = h('div', {});
  const saveBtn = h('button', { class: 'btn btn--primary', type: 'submit' },
    icon(mode === 'create' ? 'plus' : 'check', 15),
    mode === 'create' ? 'Add memory' : 'Save changes');
  const suggestBtn = h('button', {
    class: 'btn', type: 'button', onClick: () => onSuggestClicked(),
  }, icon('wand', 15), mode === 'create' ? 'Save & suggest questions' : 'Suggest questions');

  async function onSuggestClicked() {
    const body = collect();
    if (!body.text) {
      fill(errorSlot, errorBox(new Error('Write the statement first — suggestions are drafted from it.'),
        { title: 'Nothing to draft from: ' }));
      textarea.focus();
      return;
    }
    if (mode === 'create') {
      const created = await submit({ thenSuggest: true });
      if (created) suggestFor(created.id);
    } else {
      suggestFor(memory.id);
    }
  }

  async function submit({ thenSuggest = false } = {}) {
    const body = collect();
    errorSlot.replaceChildren();
    if (!body.text) {
      fill(errorSlot, errorBox(new Error('A memory needs a statement.'), { title: 'Cannot save: ' }));
      textarea.focus();
      return null;
    }
    setBusy(true);
    try {
      let saved;
      if (mode === 'create') {
        saved = await api.createMemory(body);
        textarea.value = '';
        tagsInput.value = '';
        rows.replaceChildren();
        addRow();
        if (!thenSuggest && !body.qa.length) {
          toast('Memory added. It has no questions yet — the model learns a bare sentence far less reliably.', 'good');
        } else if (!thenSuggest) {
          toast('Memory added. It will be written in at the next bake.', 'good');
        }
      } else {
        saved = await api.updateMemory(memory.id, body);
        state.editingId = null;
        editForm = null;
        toast('Memory updated.', 'good');
      }
      await Promise.all([loadMemories(), loadHealth()]);
      return saved;
    } catch (err) {
      fill(errorSlot, errorBox(err, { title: 'The server refused this: ' }));
      return null;
    } finally {
      setBusy(false);
    }
  }

  function setBusy(busy) {
    saveBtn.disabled = busy;
    suggestBtn.disabled = busy;
    saveBtn.textContent = '';
    appendAll(saveBtn, [
      icon(mode === 'create' ? 'plus' : 'check', 15),
      busy ? 'Saving…' : (mode === 'create' ? 'Add memory' : 'Save changes'),
    ]);
  }

  const el = h('form', {
    class: mode === 'create' ? 'card' : '',
    novalidate: true,
    onSubmit: (e) => { e.preventDefault(); submit(); },
  },
    mode === 'create'
      ? h('div', { class: 'card__head' },
          h('div', {}, h('h3', {}, 'Add a memory'),
            h('p', { class: 'hint hint--tight' },
              'One fact per memory, stated plainly, with at least one question that gets at it.')))
      : null,
    h('label', { class: 'field' },
      h('span', { class: 'field__label' }, 'Statement'),
      textarea,
      h('span', { class: 'field__hint' },
        'What you would write down for a person to read. It is also the fallback training signal when there are no questions.'),
    ),
    h('div', { class: 'field' },
      h('span', { class: 'field__label' }, 'Questions and answers'),
      rows,
      h('div', { class: 'btn-row', style: 'margin-top:8px' },
        h('button', {
          class: 'btn btn--sm', type: 'button', onClick: () => addRow('', '', true),
        }, icon('plus', 14), 'Add a pair'),
        suggestBtn,
      ),
      h('span', { class: 'field__hint' },
        'Answers should be short — a name, a number, a phrase. Engram trains on several rewordings of each question and keeps one back to score the bake.'),
    ),
    h('label', { class: 'field' },
      h('span', { class: 'field__label' }, 'Tags'),
      tagsInput,
      h('span', { class: 'field__hint' }, 'Comma separated. For your own filing — tags are not trained on.'),
    ),
    errorSlot,
    h('div', { class: 'btn-row', style: 'margin-top:14px' },
      saveBtn,
      onCancel ? h('button', { class: 'btn btn--ghost', type: 'button', onClick: onCancel }, 'Cancel') : null,
    ),
  );

  return { el, focus: () => textarea.focus() };
}

/* ── model-drafted suggestions ────────────────────────────────────────── */

/** Ask the server to draft Q&A for a memory and show them for acceptance.
 *  Nothing is saved until the user accepts a pair. */
async function suggestFor(memoryId) {
  if (state.editingId === memoryId) { state.editingId = null; editForm = null; }

  const panel = h('div', { class: 'suggest' });
  const items = h('div', { class: 'suggest__items' });
  const close = () => { suggestPanels.delete(memoryId); renderMemories(); };

  fill(panel,
    h('div', { class: 'suggest__head' },
      h('div', {},
        h('div', { class: 'suggest__title' }, icon('wand', 15), 'Drafting questions…'),
        h('p', { class: 'suggest__note' }, 'The model is reading the statement back to itself.'),
      ),
      h('button', { class: 'btn btn--ghost btn--sm', type: 'button', onClick: close }, 'Cancel'),
    ),
  );
  suggestPanels.set(memoryId, panel);
  renderMemories();

  let pairs;
  try {
    const res = await api.suggest(memoryId);
    pairs = (res && res.qa) || [];
  } catch (err) {
    fill(panel,
      h('div', { class: 'suggest__head' },
        h('div', { class: 'suggest__title' }, icon('wand', 15), 'Suggestions'),
        h('button', { class: 'btn btn--ghost btn--sm', type: 'button', onClick: close }, 'Dismiss')),
      errorBox(err, { title: 'Could not draft questions: ' }));
    return;
  }

  if (!pairs.length) {
    fill(panel,
      h('div', { class: 'suggest__head' },
        h('div', { class: 'suggest__title' }, icon('wand', 15), 'No suggestions'),
        h('button', { class: 'btn btn--ghost btn--sm', type: 'button', onClick: close }, 'Dismiss')),
      h('p', { class: 'suggest__note' },
        'The model did not produce a usable question for this statement. Writing one yourself is the more reliable route anyway.'));
    return;
  }

  /** Accept one pair: PATCH it onto the memory, then drop it from the panel. */
  async function accept(pair, itemEl, buttons) {
    const question = pair.qEl.value.trim();
    const answer = pair.aEl.value.trim();
    if (!question || !answer) { toast('A pair needs both a question and an answer.', 'bad'); return; }
    buttons.forEach((b) => (b.disabled = true));
    try {
      const mem = state.memories.find((m) => m.id === memoryId);
      const existing = (mem && mem.qa) || [];
      await api.updateMemory(memoryId, { qa: [...existing, { question, answer }] });
      itemEl.remove();
      await Promise.all([loadMemories(), loadHealth()]);
      if (!items.children.length) close();
      else renderMemories();
      toast('Pair accepted and saved.', 'good');
    } catch (err) {
      buttons.forEach((b) => (b.disabled = false));
      toast(err.message, 'bad');
    }
  }

  for (const p of pairs) {
    const qEl = h('input', { class: 'input input--sm', type: 'text', value: p.question || '', 'aria-label': 'Suggested question' });
    const aEl = h('input', { class: 'input input--sm', type: 'text', value: p.answer || '', 'aria-label': 'Suggested answer' });
    const acceptBtn = h('button', { class: 'btn btn--sm btn--primary', type: 'button' }, icon('check', 14), 'Accept');
    const dropBtn = h('button', { class: 'btn btn--sm btn--ghost', type: 'button' }, 'Discard');
    const item = h('div', { class: 'suggest__item' }, qEl, aEl,
      h('div', { class: 'btn-row' }, acceptBtn, dropBtn));
    acceptBtn.addEventListener('click', () => accept({ qEl, aEl }, item, [acceptBtn, dropBtn]));
    dropBtn.addEventListener('click', () => {
      item.remove();
      if (!items.children.length) close();
    });
    items.append(item);
  }

  fill(panel,
    h('div', { class: 'suggest__head' },
      h('div', {},
        h('div', { class: 'suggest__title' }, icon('wand', 15),
          `${pairs.length} drafted question${pairs.length === 1 ? '' : 's'}`),
        h('p', { class: 'suggest__note' },
          'Written by the model, not saved. Edit anything that is wrong, then accept the ones worth training on.'),
      ),
      h('button', { class: 'btn btn--ghost btn--sm', type: 'button', onClick: close }, 'Dismiss all'),
    ),
    items,
  );
  renderMemories();
}

/* ── the list ─────────────────────────────────────────────────────────── */

function memoryCard(mem) {
  const questions = (mem.qa || []).filter((p) => p.question && p.answer);
  const card = h('article', { class: 'card memory' });

  const badge = mem.baked_in
    ? h('span', { class: 'chip chip--good', title: `Written into bake ${mem.bake_id || ''}` },
        icon('check', 12), 'baked in')
    : h('span', { class: 'chip chip--warn', title: 'Not in the active model yet — bake to write it in' },
        'pending bake');

  const actions = h('div', { class: 'memory__actions' },
    h('button', {
      class: 'btn btn--ghost btn--sm', type: 'button', title: 'Draft questions with the model',
      onClick: () => suggestFor(mem.id),
    }, icon('wand', 14), h('span', { class: 'visually-hidden' }, 'Suggest questions')),
    h('button', {
      class: 'btn btn--ghost btn--sm', type: 'button', title: 'Edit',
      onClick: () => {
        suggestPanels.delete(mem.id);
        state.editingId = state.editingId === mem.id ? null : mem.id;
        editForm = null;
        renderMemories();
        if (state.editingId && editForm) editForm.focus();
      },
    }, icon('pencil', 14), h('span', { class: 'visually-hidden' }, 'Edit memory')),
    h('button', {
      class: 'btn btn--ghost btn--sm', type: 'button', title: 'Delete',
      onClick: () => { state.confirmDeleteId = mem.id; renderMemories(); },
    }, icon('trash', 14), h('span', { class: 'visually-hidden' }, 'Delete memory')),
  );

  appendAll(card, [
    h('div', { class: 'memory__top' },
      h('div', { class: 'grow' }, h('p', { class: 'memory__text', text: mem.text || '' })),
      actions,
    ),
    h('div', { class: 'memory__meta' },
      badge,
      ...(mem.tags || []).map((t) => h('span', { class: 'tag', text: t })),
      questions.length === 0
        ? h('span', { class: 'chip chip--warn', title: 'A bare sentence is learned much less reliably' },
            icon('alert', 12), 'no questions')
        : null,
      h('span', { class: 'faint', style: 'font-size:.76rem', text: mem.created_at ? relTime(mem.created_at) : '' }),
    ),
  ]);

  if (questions.length) {
    card.append(h('details', { class: 'qa-disclose' },
      h('summary', {}, `${questions.length} question${questions.length === 1 ? '' : 's'}`),
      h('ul', { class: 'qa-list' }, questions.map((p) => h('li', {},
        h('div', { class: 'qa-q', text: p.question }),
        h('div', { class: 'qa-a', text: p.answer }),
      ))),
    ));
  }

  if (state.confirmDeleteId === mem.id) {
    card.append(h('div', { class: 'confirm', role: 'alertdialog', 'aria-label': 'Confirm delete' },
      h('span', { class: 'grow' }, 'Delete this memory? It stays in past bakes, but will not be in the next one.'),
      h('button', {
        class: 'btn btn--sm btn--danger', type: 'button',
        onClick: async () => {
          try {
            await api.deleteMemory(mem.id);
            state.confirmDeleteId = null;
            suggestPanels.delete(mem.id);
            if (state.editingId === mem.id) { state.editingId = null; editForm = null; }
            await Promise.all([loadMemories(), loadHealth()]);
            toast('Memory deleted.', 'good');
          } catch (err) { toast(err.message, 'bad'); }
        },
      }, icon('trash', 14), 'Delete'),
      h('button', {
        class: 'btn btn--sm', type: 'button',
        onClick: () => { state.confirmDeleteId = null; renderMemories(); },
      }, 'Keep it'),
    ));
  }

  if (state.editingId === mem.id) {
    if (!editForm) {
      editForm = memoryForm({
        mode: 'edit', memory: mem,
        onCancel: () => { state.editingId = null; editForm = null; renderMemories(); },
      });
    }
    card.append(h('div', { style: 'margin-top:14px;padding-top:14px;border-top:1px solid var(--border)' },
      editForm.el));
  }

  const panel = suggestPanels.get(mem.id);
  if (panel) card.append(panel);

  return card;
}

let createForm = null;

function renderMemories() {
  const formSlot = $('#memory-form-slot');
  if (!createForm) {
    createForm = memoryForm({ mode: 'create' });
    fill(formSlot, createForm.el);
  }
  formSlot.hidden = state.online === false;

  const slot = $('#memory-list-slot');

  if (state.online === false) { fill(slot, offlineBox(() => loadAll())); return; }
  if (state.memoriesError) {
    fill(slot, h('div', { style: 'margin-top:16px' },
      errorBox(state.memoriesError, { title: 'Could not load memories: ', onRetry: () => loadMemories() })));
    return;
  }
  if (state.memoriesLoading) { fill(slot, skeletonList(3)); return; }

  if (!state.memories.length) {
    fill(slot, h('div', { class: 'empty', style: 'margin-top:16px' },
      h('h3', {}, 'No memories yet'),
      h('p', {},
        'Engram does not keep a document store to search at answer time. Whatever you put ' +
        'here gets written into the model itself the next time you bake, and the model then ' +
        'recalls it with an empty context window.'),
      h('p', {},
        'Start with one small, factual statement and a question that gets at it. ' +
        'The question is what does the teaching.'),
      h('div', { class: 'btn-row' },
        h('button', {
          class: 'btn btn--primary', type: 'button',
          onClick: async (e) => {
            e.currentTarget.disabled = true;
            try {
              await api.createMemory(EXAMPLE_MEMORY);
              await Promise.all([loadMemories(), loadHealth()]);
              toast('Example memory added.', 'good');
            } catch (err) { toast(err.message, 'bad'); e.currentTarget.disabled = false; }
          },
        }, icon('plus', 15), 'Insert an example memory'),
        h('button', {
          class: 'btn', type: 'button', onClick: () => createForm && createForm.focus(),
        }, 'Write my own'),
      ),
    ));
    return;
  }

  const pending = pendingCount();
  fill(slot,
    h('div', { class: 'card__head', style: 'margin-top:22px' },
      h('div', {},
        h('h3', {}, `${state.memories.length} memor${state.memories.length === 1 ? 'y' : 'ies'}`),
        h('p', { class: 'hint hint--tight', text: pending
          ? `${pending} not yet written into the model.`
          : 'All of them are in the active model.' }),
      ),
      pending ? h('button', {
        class: 'btn btn--sm', type: 'button', onClick: () => selectTab('bake'),
      }, icon('bolt', 14), 'Go to bake') : null,
    ),
    h('div', { class: 'memory-list' }, state.memories.map(memoryCard)),
  );
}

async function loadMemories() {
  state.memoriesError = null;
  try {
    const list = await api.listMemories();
    state.memories = Array.isArray(list) ? list : [];
    state.memoriesLoading = false;
  } catch (err) {
    state.memoriesLoading = false;
    if (isUnreachable(err)) { setOffline(err); return; }
    state.memoriesError = err;
  }
  renderMemories();
  renderBakeAction();
  renderTabCounts();
}

/* ============================================================================
   § 6  Bake
   ========================================================================== */

/* Stage names from trainer.bake(), in the order they arrive, with the label a
   person can read. `settle` stages mark the preceding stage complete. */
const STAGES = [
  { key: 'loading', label: 'Loading the model' },
  { key: 'building', label: 'Building training examples', settle: 'built' },
  { key: 'measuring_before', label: 'Measuring the untouched model', settle: 'measured_before' },
  { key: 'training', label: 'Training' },
  { key: 'saved', label: 'Saving the adapter' },
  { key: 'measuring_after', label: 'Measuring the baked model', settle: 'measured_after' },
  { key: 'done', label: 'Done' },
];

const STAGE_INDEX = new Map();
STAGES.forEach((s, i) => {
  STAGE_INDEX.set(s.key, i);
  if (s.settle) STAGE_INDEX.set(s.settle, i);
});

/* The addressed engine walks a different set of stages than the lora loop.
 * They have no step in `STAGES` (except the shared load/measure/save ones) so
 * they only drive the stage line and the message, never a bar that implies an
 * optimizer step count that does not exist. */
const EXTRA_STAGE_LABEL = {
  built_addresses: 'Planning the addressed store',
  measuring_addresses: 'Measuring address states',
  calibrating_gate: 'Calibrating the gate',
  calibrated: 'Gate calibrated',
  measuring_values: 'Recording answer trajectories',
  declined_cells: 'Declining facts that would collide with the model’s own knowledge',
};

function renderBakeAction() {
  const slot = $('#bake-action-slot');
  if (state.online === false) { fill(slot, offlineBox(() => loadAll())); return; }

  const pending = pendingCount();
  const total = state.memories.length;
  const running = !!(state.job && (state.job.status === 'running' || state.job.status === 'queued'));

  const button = h('button', {
    class: 'btn btn--primary btn--lg', type: 'button',
    disabled: running || state.bakeStarting || total === 0,
    onClick: startBake,
  }, icon('bolt', 17),
     running ? 'Bake in progress…' : state.bakeStarting ? 'Starting…' : 'Bake memories into the model');

  let copy;
  if (total === 0) {
    copy = 'Nothing to bake yet — add a memory first.';
  } else if (pending === 0) {
    copy = 'Every memory is already in the active model. Baking again reruns the measurements.';
  } else {
    copy = `${pending} memor${pending === 1 ? 'y is' : 'ies are'} not in the model yet. ` +
           `A bake retrains over all ${total}, from scratch, so the numbers describe the model you end up with.`;
  }

  fill(slot, h('div', { class: 'card' },
    h('div', { class: 'bake-action' },
      h('div', { class: 'bake-action__copy grow' },
        h('div', { class: 'bake-action__count' },
          `${pending} pending `,
          h('span', { class: 'muted' }, `of ${total} memor${total === 1 ? 'y' : 'ies'}`)),
        h('p', { class: 'hint hint--tight', text: copy }),
      ),
      button,
    ),
    state.bakeError ? h('div', { style: 'margin-top:14px' },
      errorBox(state.bakeError, { title: 'Bake failed: ' })) : null,
  ));
  renderTabCounts();
}

/* ── bake configuration ─────────────────────────────────────────────────
   The engine is a whole-model choice and sits above the advanced settings:
   it decides *where* the memory is written — into the weights (lora) or into
   an address-decoded bank grafted onto the frozen model (addressed). */

const ENGINES = [
  {
    key: 'lora', name: 'LoRA fine-tune',
    blurb: 'The research recipe: a rank-32 adapter trained over your memories with a KL ' +
           'anchor on neutral prose, then merged into the weights. A fact lives in the ' +
           'tensors themselves.',
    note: 'A real training run — tens of seconds to minutes on one GPU. The recipe ' +
          'regularises, so perplexity usually comes out better than the base model’s.',
  },
  {
    key: 'addressed', name: 'Addressed memory',
    blurb: 'No gradient anywhere. The bake measures the frozen model’s own hidden states, ' +
           'fits a decoder and a per-fact gate, and records each answer as the state ' +
           'trajectory that decodes to it. Answering splices a lookup onto one layer.',
    note: 'Seconds, not minutes, and O(1) to add facts later. The weights are never ' +
          'touched, so retention and perplexity stay exactly the base model’s. Facts whose ' +
          'question family the model already answers are declined rather than stored wrong.',
  },
];

function currentEngine() {
  return state.overrides.engine ?? state.config?.engine ?? 'lora';
}

const engineName = (e) =>
  (ENGINES.find((x) => x.key === e) || {}).name
  || (e ? e.slice(0, 1).toUpperCase() + e.slice(1) : 'LoRA fine-tune');

function renderEngineChooser(slot) {
  const value = currentEngine();
  const options = ENGINES.map((e) => {
    const on = value === e.key;
    return h('label', { class: 'engine-opt' + (on ? ' engine-opt--on' : '') },
      h('input', {
        type: 'radio', name: 'engine', value: e.key, checked: on,
        onChange: () => {
          state.overrides.engine = e.key;
          renderBakeConfig();
        },
      }),
      h('span', { class: 'engine-opt__body' },
        h('span', { class: 'engine-opt__head' },
          h('b', { text: e.name }),
          h('span', { class: 'hint' }, on ? 'selected' : '')),
        h('span', { class: 'engine-opt__blurb', text: e.blurb }),
        h('span', { class: 'engine-opt__note' }, icon('chip', 12), e.note),
      ));
  });

  fill(slot, h('div', { class: 'card', style: 'margin-bottom:12px' },
    h('h3', { class: 'card__title' }, 'How the bake writes the memory'),
    h('p', { class: 'hint', style: 'margin:-2px 0 12px' },
      'Both engines answer closed book and are scored the same way: recall on held-out ' +
      'phrasings, retention and perplexity before and after. The difference is where the ' +
      'memory lives and what a bake costs. The chosen engine is recorded on the bake row.'),
    h('div', { class: 'engine-grid' }, options),
  ));
}

/* ── advanced settings ────────────────────────────────────────────────── */

const TUNABLES = [
  {
    key: 'epochs', label: 'Epochs', min: 1, max: 12, step: 1,
    hint: 'Passes over the training set. Two is usually enough when there are several phrasings per fact.',
  },
  {
    key: 'paraphrases_per_fact', label: 'Phrasings per fact', min: 1, max: 12, step: 1,
    hint: 'How many ways each question is asked during training. More phrasings beat more epochs: the ' +
          'association becomes cheaper to learn than the sentence.',
  },
  {
    key: 'widen', label: 'Teach untaught directions', type: 'bool',
    hint: 'Writes the question shapes your memories do not contain: a memory with no Q&A gets one, ' +
          'and a fact taught one way round is also taught the other. In the research this took recall ' +
          'on invented facts from 91.2% to 99.2% with no other change. Off reproduces the older recipe.',
  },
  {
    key: 'anchor_weight', label: 'Anchor weight', min: 0, max: 50, step: 0.5,
    hint: 'Strength of the KL term that pins the model to how it behaved before. This is what keeps ' +
          'general knowledge intact; at 0 there is nothing holding it.',
  },
  {
    key: 'anchor_prose_frac', label: 'Anchor prose fraction', min: 0, max: 1, step: 0.05,
    danger: true,
    hint: 'Fraction of each anchor batch that is neutral prose rather than question-shaped.',
  },
];

function renderBakeConfig() {
  const slot = $('#bake-config-slot');
  if (state.online === false) { slot.replaceChildren(); return; }

  const defaults = state.config || {};
  const engineCard = h('div', { id: 'engine-chooser-slot' });
  const warnSlot = h('div', {});

  const checkWarning = () => {
    const v = state.overrides.anchor_prose_frac ?? defaults.anchor_prose_frac;
    if (v !== undefined && Number(v) < 1) {
      fill(warnSlot, h('div', { class: 'note note--warn', style: 'margin:14px 0 0' },
        h('h3', {}, 'This is a cliff, not a dial'),
        h('p', {},
          'Below 1.0 the anchor starts telling the model not to answer questions, and it ' +
          'generalises that to the questions you care about. Measured: at 0.5, recall collapsed ' +
          'to 10.8% with a training loss of 0.02 — the model had memorised every fact and would ' +
          'not say one of them. At 0.2 it was still 8.0% against 91.2%. Put it back to 1.0 unless ' +
          'you are deliberately reproducing that result.'),
      ));
    } else {
      warnSlot.replaceChildren();
    }
  };

  const fields = TUNABLES.map((t) => {
    const value = state.overrides[t.key] ?? defaults[t.key];
    const input = t.type === 'bool'
      ? h('input', {
          type: 'checkbox', checked: value !== false,
          onChange: (e) => {
            state.overrides[t.key] = e.target.checked;
            checkWarning();
          },
        })
      : h('input', {
          class: 'input input--sm', type: 'number',
          min: t.min, max: t.max, step: t.step,
          value: value === undefined ? '' : String(value),
          onInput: (e) => {
            const raw = e.target.value;
            if (raw === '') delete state.overrides[t.key];
            else state.overrides[t.key] = Number(raw);
            checkWarning();
          },
        });
    return h('label', { class: 'field', style: 'margin-top:0' },
      h('span', { class: 'field__label' }, t.label,
        t.danger ? h('span', { class: 'chip chip--warn', style: 'margin-left:8px' }, 'load-bearing') : null),
      input,
      h('span', { class: 'field__hint', text: t.hint }),
    );
  });

  const body = h('div', { class: 'disclose__body' },
    state.config
      ? h('div', {},
          h('div', { class: 'settings-grid' }, fields),
          warnSlot,
          h('div', { class: 'btn-row', style: 'margin-top:14px' },
            h('button', {
              class: 'btn btn--sm', type: 'button',
              onClick: () => { state.overrides = {}; renderBakeConfig(); },
            }, icon('refresh', 14), 'Reset to defaults'),
            h('span', { class: 'hint' }, 'Defaults come from the server and are the settings the published result was produced with.'),
          ))
      : h('p', { class: 'hint' }, 'Server defaults are not loaded, so the bake will use whatever the server considers default.'),
  );

  renderEngineChooser(engineCard);
  fill(slot,
    engineCard,
    h('details', { class: 'card disclose' },
      h('summary', {}, 'Advanced settings'),
      body,
    ),
  );
  checkWarning();
}

/** Only the values the user actually changed, so the server's defaults stand
 *  for everything else and the run stays reproducible from its config field.
 *  Values are compared by their string form so a missing-override (engine =
 *  "lora" when the server default is "lora") is not sent as a spurious delta. */
function configOverrides() {
  const defaults = state.config || {};
  const out = {};
  for (const [k, v] of Object.entries(state.overrides)) {
    if (Number.isNaN(v)) continue;
    const d = defaults[k];
    if (d !== undefined) {
      // Numbers compare numerically so 10 vs 10.0 is not a delta; strings (the
      // engine choice) compare by value so the default engine is not sent back.
      if (typeof d === 'number' || typeof v === 'number') {
        if (Number(d) === Number(v)) continue;
      } else if (String(d) === String(v)) {
        continue;
      }
    }
    out[k] = v;
  }
  return Object.keys(out).length ? out : null;
}

/* ── progress view ────────────────────────────────────────────────────── */

function createProgressView() {
  const stageLine = h('span', { text: 'Starting…' });
  const elapsedEl = h('span', { class: 'progress__elapsed', text: '0.0s' });
  const messageEl = h('p', { class: 'progress__message' });
  const barFill = h('div', { class: 'bar__fill' });
  const bar = h('div', { class: 'bar', dataset: { mode: 'indeterminate' },
    role: 'progressbar', 'aria-label': 'Bake progress' }, barFill);

  const stepItems = new Map();
  const steps = h('ul', { class: 'steps' }, STAGES.filter((s) => s.key !== 'done').map((s) => {
    const li = h('li', { dataset: { state: 'pending' } },
      h('span', { class: 'dot' }, icon('check', 10)), h('span', { text: s.label }));
    stepItems.set(s.key, li);
    return li;
  }));

  const lmEl = h('span', { class: 'loss-stat__v', text: '—' });
  const meanEl = h('span', { class: 'loss-stat__v', text: '—' });
  const klEl = h('span', { class: 'loss-stat__v', text: '—' });
  const stepEl = h('span', { class: 'loss-stat__v', text: '—' });
  const sparkSlot = h('span', { class: 'spark' });

  const lossRow = h('div', { class: 'loss-row', hidden: true },
    h('span', { class: 'loss-stat' }, h('span', { class: 'loss-stat__k' }, 'step'), stepEl),
    h('span', { class: 'loss-stat' }, h('span', { class: 'loss-stat__k' }, 'loss'), lmEl),
    h('span', { class: 'loss-stat' }, h('span', { class: 'loss-stat__k' }, 'loss (last 10)'), meanEl),
    h('span', { class: 'loss-stat' }, h('span', { class: 'loss-stat__k' }, 'kl anchor'), klEl),
    sparkSlot,
  );

  const el = h('div', { class: 'card', style: 'margin-top:14px' },
    h('div', { 'aria-live': 'polite' },
      h('div', { class: 'progress__stage' }, stageLine, elapsedEl),
      messageEl),
    bar, steps, lossRow,
  );

  const losses = [];
  let elapsed = 0;
  let elapsedAt = performance.now();
  const ticker = setInterval(() => {
    elapsedEl.textContent = `${(elapsed + (performance.now() - elapsedAt) / 1000).toFixed(1)}s`;
  }, 200);

  function markStages(stage) {
    const idx = STAGE_INDEX.get(stage);
    if (idx === undefined) return;
    const settled = STAGES[idx] && STAGES[idx].settle === stage;
    STAGES.forEach((s, i) => {
      const li = stepItems.get(s.key);
      if (!li) return;
      if (i < idx || (i === idx && settled)) li.dataset.state = 'done';
      else if (i === idx) li.dataset.state = 'current';
      else li.dataset.state = 'pending';
    });
  }

  function update(ev) {
    if (typeof ev.elapsed === 'number') { elapsed = ev.elapsed; elapsedAt = performance.now(); }
    const known = STAGES[STAGE_INDEX.get(ev.stage) ?? -1];
    if (known) stageLine.textContent = known.label;
    else if (EXTRA_STAGE_LABEL[ev.stage]) stageLine.textContent = EXTRA_STAGE_LABEL[ev.stage];
    if (ev.message) messageEl.textContent = ev.message;
    markStages(ev.stage);

    if (ev.stage === 'built') {
      messageEl.textContent =
        `${ev.n_examples ?? '?'} training examples from ${ev.n_memories ?? '?'} memories` +
        (ev.n_probes ? ` · ${ev.n_probes} held-out probes reserved for scoring` : '');
    }
    if (ev.stage === 'measured_before') {
      messageEl.textContent =
        `Baseline: recall ${pct(ev.recall)}, retention ${pct(ev.retention)}, perplexity ${num(ev.perplexity)}`;
    }
    if (ev.stage === 'measured_after') {
      messageEl.textContent =
        `Baked: recall ${pct(ev.recall)}, retention ${pct(ev.retention)}, perplexity ${num(ev.perplexity)}`;
    }

    if (ev.stage === 'training') {
      lossRow.hidden = false;
      if (ev.total_steps && ev.step) {
        const frac = Math.min(1, ev.step / ev.total_steps);
        bar.dataset.mode = 'determinate';
        bar.setAttribute('aria-valuenow', String(Math.round(frac * 100)));
        barFill.style.width = `${frac * 100}%`;
        stepEl.textContent = `${ev.step} / ${ev.total_steps}`;
        stageLine.textContent = ev.epochs
          ? `Training — epoch ${ev.epoch} of ${ev.epochs}`
          : 'Training';
        messageEl.textContent =
          `${Math.round(frac * 100)}% of the optimizer steps for this bake.`;
      } else if (ev.total_steps) {
        stepEl.textContent = `0 / ${ev.total_steps}`;
      }
      if (typeof ev.lm_loss === 'number') {
        losses.push(ev.lm_loss);
        if (losses.length > 120) losses.shift();
        lmEl.textContent = ev.lm_loss.toFixed(4);
        const tail = losses.slice(-10);
        meanEl.textContent = (tail.reduce((a, b) => a + b, 0) / tail.length).toFixed(4);
        fill(sparkSlot, sparkline(losses));
      }
      if (typeof ev.kl === 'number') klEl.textContent = ev.kl.toFixed(5);
    } else if (ev.stage !== 'done') {
      bar.dataset.mode = ev.stage === 'saved' || ev.stage === 'measuring_after'
        ? 'determinate' : bar.dataset.mode;
      if (ev.stage === 'saved' || ev.stage === 'measuring_after') barFill.style.width = '100%';
    }
  }

  function finish(kind, text) {
    clearInterval(ticker);
    elapsedEl.textContent = `${elapsed.toFixed(1)}s`;
    stageLine.textContent = text;
    bar.dataset.mode = 'determinate';
    if (kind === 'done') {
      barFill.style.width = '100%';
      STAGES.forEach((s) => { const li = stepItems.get(s.key); if (li) li.dataset.state = 'done'; });
    }
  }

  return { el, update, finish, stop: () => clearInterval(ticker) };
}

/** Tiny inline sparkline of the loss trace. Decorative — the numbers beside it
 *  carry the same information for a screen reader. */
function sparkline(values, w = 140, h_ = 26) {
  const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
  svg.setAttribute('viewBox', `0 0 ${w} ${h_}`);
  svg.setAttribute('width', String(w));
  svg.setAttribute('height', String(h_));
  svg.setAttribute('aria-hidden', 'true');
  if (values.length < 2) return svg;
  const min = Math.min(...values), max = Math.max(...values);
  const span = max - min || 1;
  const pts = values.map((v, i) => {
    const x = (i / (values.length - 1)) * (w - 2) + 1;
    const y = h_ - 2 - ((v - min) / span) * (h_ - 4);
    return `${x.toFixed(1)},${y.toFixed(1)}`;
  }).join(' ');
  const line = document.createElementNS('http://www.w3.org/2000/svg', 'polyline');
  line.setAttribute('points', pts);
  line.setAttribute('fill', 'none');
  line.setAttribute('stroke', 'currentColor');
  line.setAttribute('stroke-width', '1.4');
  line.setAttribute('stroke-linejoin', 'round');
  svg.append(line);
  return svg;
}

/* ── running a bake ───────────────────────────────────────────────────── */

let progressView = null;
let streamAbort = null;

function renderBakeResult() {
  const slot = $('#bake-result-slot');
  if (!state.bakeResult) { slot.replaceChildren(); return; }
  fill(slot, h('div', { style: 'margin-top:14px' },
    resultCard(state.bakeResult, { detail: state.bakeDetail }),
    h('div', { class: 'btn-row', style: 'margin-top:12px' },
      h('button', { class: 'btn btn--sm', type: 'button', onClick: () => selectTab('ask') },
        'Ask the baked model something'),
      h('button', { class: 'btn btn--sm', type: 'button', onClick: () => selectTab('history') },
        'See it in history'),
    ),
  ));
}

async function startBake() {
  state.bakeError = null;
  state.bakeResult = null;
  state.bakeDetail = null;
  state.bakeStarting = true;
  renderBakeAction();
  $('#bake-result-slot').replaceChildren();

  let jobId = null;
  try {
    const res = await api.bake(configOverrides());
    jobId = pickJobId(res);
  } catch (err) {
    if (err instanceof ApiError && err.status === 409) {
      // A bake is already running. Attaching is the useful behaviour; erroring
      // at the user is not.
      toast('A bake is already running — attaching to it.', '');
      jobId = await findRunningJob(err.body);
      if (!jobId) { state.bakeStarting = false; watchExternalBake(); return; }
    } else {
      state.bakeStarting = false;
      state.bakeError = err;
      if (isUnreachable(err)) setOffline(err);
      renderBakeAction();
      return;
    }
  }

  state.bakeStarting = false;
  if (!jobId) {
    state.bakeError = new Error('The server accepted the bake but did not return a job id.');
    renderBakeAction();
    return;
  }
  await followJob(jobId);
}

function pickJobId(obj) {
  if (!obj || typeof obj !== 'object') return null;
  for (const k of ['job_id', 'jobId', 'id', 'active_job_id', 'running_job_id', 'bake_job_id', 'job']) {
    const v = obj[k];
    if (typeof v === 'string' && v) return v;
    if (v && typeof v === 'object' && typeof v.id === 'string') return v.id;
  }
  return null;
}

/** The contract does not say how a 409 identifies the running job, so look in
 *  the places it could reasonably be before giving up and watching /api/health. */
async function findRunningJob(hint) {
  const fromHint = pickJobId(hint);
  if (fromHint) return fromHint;
  try {
    const health = await api.health();
    state.health = health;
    const id = pickJobId(health);
    if (id) return id;
  } catch { /* fall through */ }
  try {
    const jobs = await request('/api/jobs');
    const list = Array.isArray(jobs) ? jobs : (jobs && jobs.jobs) || [];
    const running = list.find((j) => j.status === 'running' || j.status === 'queued');
    if (running) return running.id;
  } catch { /* route is optional */ }
  return null;
}

async function followJob(jobId) {
  state.job = { id: jobId, status: 'running' };
  renderBakeAction();
  selectTab('bake');

  progressView = createProgressView();
  fill('#bake-progress-slot', progressView.el);

  streamAbort = new AbortController();
  let last = null;
  let streamed = false;

  try {
    const res = await api.jobStream(jobId, streamAbort.signal);
    for await (const ev of readEvents(res)) {
      streamed = true;
      last = ev;
      progressView.update(ev);
      if (ev.stage === 'done') { await onBakeDone(ev); return; }
      if (ev.stage === 'error' || ev.error) { onBakeFailed(ev.error || ev.message || 'The bake failed.'); return; }
    }
    // Stream closed without a terminal event — fall back to the job record.
    const job = await api.job(jobId).catch(() => null);
    if (job && job.status === 'done' && job.result) { await onBakeDone(job.result); return; }
    if (job && job.status === 'error') { onBakeFailed(job.error || 'The bake failed.'); return; }
    if (!streamed) throw new Error('The event stream closed immediately.');
    onBakeFailed('The event stream ended without a result.');
  } catch (err) {
    if (err && err.name === 'AbortError') return;
    // SSE is the nice path, not the only one: poll the job record instead.
    await pollJob(jobId, err);
  }
}

async function pollJob(jobId, streamErr) {
  if (progressView) {
    progressView.update({ stage: 'loading', message: 'Live updates unavailable — polling for progress.' });
  }
  for (;;) {
    await new Promise((r) => setTimeout(r, 1500));
    let job;
    try {
      job = await api.job(jobId);
    } catch (err) {
      onBakeFailed(`Lost contact with the bake job. ${err.message}${streamErr ? ` (stream: ${streamErr.message})` : ''}`);
      return;
    }
    if (job.last_event && progressView) progressView.update(job.last_event);
    if (job.status === 'done') { await onBakeDone(job.result || (job.last_event || {})); return; }
    if (job.status === 'error') { onBakeFailed(job.error || 'The bake failed.'); return; }
  }
}

async function onBakeDone(summary) {
  if (progressView) progressView.finish('done', 'Done');
  state.job = { id: state.job && state.job.id, status: 'done' };
  state.bakeResult = summary && summary.bake_id ? summary : (summary && summary.summary) || summary;
  renderBakeAction();

  // Best effort: the summary alone cannot show which probes passed.
  if (state.bakeResult && state.bakeResult.bake_id) {
    try { state.bakeDetail = await api.getBake(state.bakeResult.bake_id); } catch { state.bakeDetail = null; }
  }
  renderBakeResult();
  toast('Bake finished.', 'good');
  await Promise.all([loadHealth(), loadMemories(), loadBakes()]);
}

function onBakeFailed(message) {
  if (progressView) progressView.finish('error', 'Bake failed');
  state.job = { id: state.job && state.job.id, status: 'error' };
  state.bakeError = new Error(message);
  renderBakeAction();
  toast(message, 'bad');
  loadHealth();
}

/** Something else started a bake and we could not find its job id: watch the
 *  health endpoint until it clears, then show the bake that came out. */
async function watchExternalBake() {
  progressView = createProgressView();
  progressView.update({
    stage: 'loading',
    message: 'A bake started outside this tab. Waiting for it to finish — its job stream is not addressable from here.',
  });
  fill('#bake-progress-slot', progressView.el);
  state.job = { id: null, status: 'running' };
  renderBakeAction();

  for (;;) {
    await new Promise((r) => setTimeout(r, 3000));
    let health;
    try { health = await api.health(); } catch { continue; }
    state.health = health;
    renderStatus();
    if (!health.baking) {
      progressView.finish('done', 'The other bake finished');
      state.job = { id: null, status: 'done' };
      await Promise.all([loadBakes(), loadMemories(), loadMemories()]);
      const newest = state.bakes[0];
      if (newest) {
        state.bakeResult = newest;
        try { state.bakeDetail = await api.getBake(newest.bake_id); } catch { /* optional */ }
        renderBakeResult();
      }
      renderBakeAction();
      return;
    }
  }
}

/* ============================================================================
   § 7  Ask
   ========================================================================== */

function renderAsk() {
  const slot = $('#ask-result-slot');
  const { loading, result, error } = state.ask;

  $('#ask-submit').disabled = loading || state.online === false;
  $('#ask-input').disabled = state.online === false;

  if (state.online === false) { fill(slot, offlineBox(() => loadAll())); return; }
  if (loading) {
    fill(slot, h('div', { class: 'card', style: 'margin-top:14px' },
      h('p', { class: 'muted' }, 'Asking the model…'),
      h('div', { class: 'bar', dataset: { mode: 'indeterminate' } }, h('div', { class: 'bar__fill' }))));
    return;
  }
  if (error) { fill(slot, h('div', { style: 'margin-top:14px' }, errorBox(error, { title: 'Could not ask: ' }))); return; }
  if (!result) { slot.replaceChildren(); return; }

  const answered = result.bake_id
    ? h('span', { class: 'chip chip--good chip--mono' }, icon('star', 12), `bake ${result.bake_id}`)
    : h('span', { class: 'chip chip--warn' }, 'base model — nothing baked yet');

  fill(slot, h('div', { class: 'card', style: 'margin-top:14px' },
    h('p', { class: 'hint', text: result.question }),
    h('p', {
      class: `answer${(result.answer || '').trim() ? '' : ' answer--empty'}`,
      text: (result.answer || '').trim() || 'The model returned nothing.',
    }),
    h('div', { class: 'answer__meta' },
      answered,
      h('span', { class: 'chip' }, icon('clock', 12),
        `${Math.round(result.ms ?? 0)} ms`),
      h('span', { class: 'chip chip--accent' }, 'closed book — no memory text in the prompt'),
    ),
  ));

  const log = state.ask.log.slice(1);
  fill('#ask-history-slot', log.length
    ? h('div', { style: 'margin-top:18px' },
        h('h3', { class: 'hint' }, 'Earlier in this session'),
        h('ul', { class: 'ask-log' }, log.map((entry) => h('li', {},
          h('div', { class: 'q', text: entry.question }),
          h('div', { class: 'a', text: (entry.answer || '').trim() || '(nothing)' }),
        ))))
    : null);
}

async function submitAsk(e) {
  e.preventDefault();
  const input = $('#ask-input');
  const question = input.value.trim();
  if (!question) { input.focus(); return; }

  state.ask.loading = true;
  state.ask.error = null;
  renderAsk();
  try {
    const res = await api.ask(question);
    const entry = { question, ...res };
    state.ask.result = entry;
    state.ask.log.unshift(entry);
    state.ask.log = state.ask.log.slice(0, 12);
  } catch (err) {
    state.ask.error = err;
    if (isUnreachable(err)) setOffline(err);
  } finally {
    state.ask.loading = false;
    renderAsk();
  }
}

/* ============================================================================
   § 8  History
   ========================================================================== */

function bakeRow(bake) {
  const body = h('div', { class: 'bake-row__body' }, h('p', { class: 'hint' }, 'Loading…'));
  let loaded = false;

  const row = h('details', { class: 'card bake-row' },
    h('summary', {},
      h('span', { class: 'bake-row__id', text: bake.bake_id }),
      bake.engine
        ? h('span', { class: 'chip chip--engine', title: `${engineName(bake.engine)} bake` },
            icon('layers', 11), engineName(bake.engine))
        : null,
      bake.active
        ? h('span', { class: 'chip chip--good' }, icon('star', 12), 'active')
        : null,
      bake.created_at ? h('span', { class: 'faint', style: 'font-size:.78rem', text: relTime(bake.created_at) }) : null,
      h('span', { class: 'bake-row__nums' },
        h('span', {}, 'recall ', h('b', { text: pct(bake.recall) })),
        h('span', {}, 'retention ', h('b', { text: pct(bake.retention) })),
        h('span', {}, 'ppl ', h('b', { text: num(bake.perplexity) })),
        h('span', {}, h('b', { text: String(bake.memories ?? '—') }), ' memories'),
      ),
    ),
    body,
  );

  row.addEventListener('toggle', async () => {
    if (!row.open || loaded) return;
    loaded = true;
    try {
      const detail = await api.getBake(bake.bake_id);
      const summary = detail.summary || bake;
      fill(body,
        resultCard({ ...bake, ...summary }, { detail, compact: true }),
        !bake.active ? h('div', { class: 'btn-row', style: 'margin-top:12px' },
          h('button', {
            class: 'btn btn--sm', type: 'button',
            onClick: async (e) => {
              e.currentTarget.disabled = true;
              try {
                await api.activateBake(bake.bake_id);
                toast(`Bake ${bake.bake_id} is now the model that answers.`, 'good');
                await Promise.all([loadBakes(), loadHealth(), loadMemories()]);
              } catch (err) { toast(err.message, 'bad'); e.currentTarget.disabled = false; }
            },
          }, icon('star', 14), 'Make this the active model'),
          h('span', { class: 'hint' }, 'Answers on the Ask tab will come from this adapter.'),
        ) : null,
        detail.config ? h('details', { class: 'qa-disclose' },
          h('summary', {}, 'Configuration this bake ran with'),
          h('div', { class: 'table-scroll' },
            h('table', { class: 'probes' }, h('tbody', {},
              Object.entries(detail.config).map(([k, v]) => h('tr', {},
                h('td', { class: 'mono', text: k }),
                h('td', { class: 'said', text: Array.isArray(v) ? v.join(', ') : String(v) }),
              )))))) : null,
      );
    } catch (err) {
      loaded = false;
      fill(body, errorBox(err, { title: 'Could not load this bake: ' }));
    }
  });

  return row;
}

function renderHistory() {
  const slot = $('#history-slot');
  if (state.online === false) { fill(slot, offlineBox(() => loadAll())); return; }
  if (state.bakesError) {
    fill(slot, errorBox(state.bakesError, { title: 'Could not load bakes: ', onRetry: () => loadBakes() }));
    return;
  }
  if (state.bakesLoading) { fill(slot, skeletonList(2)); return; }
  if (!state.bakes.length) {
    fill(slot, h('div', { class: 'empty' },
      h('h3', {}, 'No bakes yet'),
      h('p', {},
        'Once you bake, every run is kept here with the probes it was scored on — the exact ' +
        'questions, what the model said, and whether it counted. That record is the point: a ' +
        'recall number on its own can be produced by a model that has been wrecked.'),
      h('div', { class: 'btn-row' },
        h('button', { class: 'btn', type: 'button', onClick: () => selectTab('bake') },
          icon('bolt', 14), 'Go to bake')),
    ));
    return;
  }
  fill(slot, h('div', { class: 'stack' }, state.bakes.map(bakeRow)));
}

async function loadBakes() {
  state.bakesError = null;
  try {
    const list = await api.listBakes();
    state.bakes = Array.isArray(list) ? list : [];
    state.bakesLoading = false;
  } catch (err) {
    state.bakesLoading = false;
    if (isUnreachable(err)) { setOffline(err); return; }
    state.bakesError = err;
  }
  renderHistory();
}

/* ============================================================================
   § 9  Theme, tabs, boot
   ========================================================================== */

const THEME_KEY = 'engram.theme';

function applyTheme(theme) {
  if (theme === 'light' || theme === 'dark') document.documentElement.dataset.theme = theme;
  else delete document.documentElement.dataset.theme;
  state.theme = theme;

  const dark = theme === 'dark' ||
    (theme === 'system' && matchMedia('(prefers-color-scheme: dark)').matches);
  const btn = $('#theme-toggle');
  fill(btn.querySelector('.theme-toggle__slot'), icon(dark ? 'sun' : 'moon', 17));
  btn.setAttribute('aria-label', dark ? 'Switch to the light theme' : 'Switch to the dark theme');
  btn.title = theme === 'system'
    ? `Following your system setting (${dark ? 'dark' : 'light'})`
    : `Theme: ${theme}`;
}

function initTheme() {
  let stored = null;
  try { stored = localStorage.getItem(THEME_KEY); } catch { /* private mode */ }
  applyTheme(stored === 'light' || stored === 'dark' ? stored : 'system');

  $('#theme-toggle').addEventListener('click', () => {
    const dark = document.documentElement.dataset.theme === 'dark' ||
      (!document.documentElement.dataset.theme && matchMedia('(prefers-color-scheme: dark)').matches);
    const next = dark ? 'light' : 'dark';
    try { localStorage.setItem(THEME_KEY, next); } catch { /* ignore */ }
    applyTheme(next);
  });

  matchMedia('(prefers-color-scheme: dark)').addEventListener('change', () => {
    if (state.theme === 'system') applyTheme('system');
  });
}

const TABS = ['memories', 'bake', 'ask', 'history'];

function selectTab(name, { focus = false } = {}) {
  if (!TABS.includes(name)) name = 'memories';
  state.tab = name;
  for (const t of TABS) {
    const tab = $(`#tab-${t}`);
    const panel = $(`#panel-${t}`);
    const on = t === name;
    tab.setAttribute('aria-selected', String(on));
    tab.tabIndex = on ? 0 : -1;
    panel.hidden = !on;
  }
  if (location.hash !== `#${name}`) history.replaceState(null, '', `#${name}${location.search ? '' : ''}`);
  if (focus) $(`#tab-${name}`).focus();
}

function renderTabCounts() {
  const pending = pendingCount();
  const tab = $('#tab-bake');
  const existing = tab.querySelector('.tab__count');
  if (existing) existing.remove();
  if (pending > 0 && state.online !== false) {
    tab.append(h('span', { class: 'tab__count', title: `${pending} pending`, text: String(pending) }));
  }
}

function initTabs() {
  const tabs = TABS.map((t) => $(`#tab-${t}`));
  tabs.forEach((tab) => {
    tab.addEventListener('click', () => selectTab(tab.dataset.tab));
    tab.addEventListener('keydown', (e) => {
      const i = tabs.indexOf(tab);
      let j = null;
      if (e.key === 'ArrowRight') j = (i + 1) % tabs.length;
      if (e.key === 'ArrowLeft') j = (i - 1 + tabs.length) % tabs.length;
      if (e.key === 'Home') j = 0;
      if (e.key === 'End') j = tabs.length - 1;
      if (j === null) return;
      e.preventDefault();
      selectTab(tabs[j].dataset.tab, { focus: true });
    });
  });
  addEventListener('hashchange', () => selectTab(location.hash.replace('#', '')));
  selectTab(location.hash.replace('#', '') || 'memories');
}

function setOffline(err) {
  state.online = false;
  state.connError = err instanceof Error ? err.message : String(err);
  renderStatus();
  renderMemories();
  renderBakeAction();
  renderBakeConfig();
  renderAsk();
  renderHistory();
  renderTabCounts();
}

async function loadHealth() {
  try {
    state.health = await api.health();
    if (state.online !== true) {
      state.online = true;
      state.connError = null;
    }
    renderStatus();
    return state.health;
  } catch (err) {
    setOffline(err);
    return null;
  }
}

async function loadConfig() {
  try {
    state.config = await api.config();
  } catch {
    state.config = null;   // advanced settings degrade to "server defaults"
  }
  renderBakeConfig();
}

/** Full (re)load of everything the page shows. Also the Retry action. */
async function loadAll() {
  state.memoriesLoading = state.memories.length === 0;
  state.bakesLoading = state.bakes.length === 0;
  renderMemories();
  renderHistory();

  const health = await loadHealth();
  if (!health) return;

  await Promise.all([loadConfig(), loadMemories(), loadBakes()]);
  renderAsk();

  // A bake may already be running — attach rather than pretending it is not.
  if (health.baking && !state.job) {
    const jobId = await findRunningJob(health);
    if (jobId) followJob(jobId);
    else watchExternalBake();
  }
}

async function boot() {
  initTheme();
  initTabs();
  $('#ask-form').addEventListener('submit', submitAsk);

  if (USE_MOCK) {
    const { installMock } = await import('./mock.js');
    installMock();
  }

  renderStatus();
  renderMemories();
  renderBakeAction();
  renderBakeConfig();
  renderAsk();
  renderHistory();

  await loadAll();

  // Light background refresh so the status strip does not go stale. Skipped
  // while a bake stream is open (the stream is the better source) and while the
  // tab is hidden.
  setInterval(() => {
    if (document.hidden) return;
    if (state.job && state.job.status === 'running') return;
    loadHealth();
  }, 15000);
}

addEventListener('beforeunload', () => { if (streamAbort) streamAbort.abort(); });

boot();

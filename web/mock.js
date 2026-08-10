/* ============================================================================
   Engram — mock backend
   ----------------------------------------------------------------------------
   Activated by adding ?mock=1 to the URL. Replaces window.fetch for /api/*
   requests only; everything else falls through to the real fetch.

   It exists so the whole interface — including a bake with its live progress
   stream — can be exercised and screenshotted with no server, no model and no
   GPU. The numbers are in the range the real thing produces; they are still
   made up, and the UI shows a "mock data" chip so nobody mistakes them.
   ========================================================================== */

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const rid = (p) => p + Math.random().toString(36).slice(2, 8);
const now = () => new Date().toISOString();
const ago = (mins) => new Date(Date.now() - mins * 60000).toISOString();

/* ── seed data ─────────────────────────────────────────────────────────── */

const FIRST_BAKE = '20260807-142233';
const SECOND_BAKE = '20260808-091412';

const db = {
  model: 'LiquidAI/LFM2.5-1.2B-Instruct',
  device: 'cuda',
  activeBakeId: SECOND_BAKE,
  baking: false,
  jobId: null,

  memories: [
    {
      id: 'm_7a2f19', text: 'The staging database runs on port 6543 and is restored from production every Sunday at 02:00 UTC.',
      qa: [
        { question: 'Which port does the staging database run on?', answer: '6543' },
        { question: 'When is the staging database restored from production?', answer: 'Sunday at 02:00 UTC' },
      ],
      tags: ['infra'], created_at: ago(2600), updated_at: ago(2600),
      baked_in: true, bake_id: SECOND_BAKE,
    },
    {
      id: 'm_1c8b40', text: 'Priya Raghunathan is the on-call lead for the ingestion pipeline, and pages route to her between 09:00 and 18:00 CET.',
      qa: [
        { question: 'Who is the on-call lead for the ingestion pipeline?', answer: 'Priya Raghunathan' },
        { question: 'During which hours do ingestion pages route to Priya?', answer: '09:00 to 18:00 CET' },
      ],
      tags: ['team', 'oncall'], created_at: ago(2450), updated_at: ago(2450),
      baked_in: true, bake_id: SECOND_BAKE,
    },
    {
      id: 'm_44de02', text: 'Project Harrowgate is the internal codename for the migration off the legacy billing system. It is scheduled to complete in Q1 2027.',
      qa: [
        { question: 'What is Project Harrowgate?', answer: 'the migration off the legacy billing system' },
        { question: 'When is Project Harrowgate scheduled to complete?', answer: 'Q1 2027' },
      ],
      tags: ['project'], created_at: ago(1900), updated_at: ago(1900),
      baked_in: true, bake_id: SECOND_BAKE,
    },
    {
      id: 'm_9f30ac', text: 'The deploy freeze runs from 18 December to 3 January. Emergency fixes need sign-off from two staff engineers during the freeze.',
      qa: [
        { question: 'When does the deploy freeze run?', answer: '18 December to 3 January' },
        { question: 'How many staff engineers must sign off an emergency fix during the freeze?', answer: 'two' },
      ],
      tags: ['process'], created_at: ago(1400), updated_at: ago(1400),
      baked_in: true, bake_id: SECOND_BAKE,
    },
    {
      id: 'm_2b77e1', text: 'The retention benchmark is stored in the repository at bench/retention_v3.jsonl and contains 412 probes.',
      qa: [
        { question: 'Where is the retention benchmark stored?', answer: 'bench/retention_v3.jsonl' },
        { question: 'How many probes does the retention benchmark contain?', answer: '412' },
      ],
      tags: ['research'], created_at: ago(120), updated_at: ago(120),
      baked_in: false, bake_id: null,
    },
    {
      id: 'm_5e10bd', text: 'The office coffee machine is descaled on the first Monday of each month by the facilities team.',
      qa: [],
      tags: ['office'], created_at: ago(35), updated_at: ago(35),
      baked_in: false, bake_id: null,
    },
  ],

  bakes: [],       // filled below
  bakeDetail: {},  // bake_id -> detail
};

const CONFIG = {
  engine: 'lora',            // the mock only choreographs the lora recipe
  rank: 32, alpha: 64, dropout: 0.0, lr: 0.0001, epochs: 2, batch_size: 8, max_len: 512,
  targets: ['q_proj', 'k_proj', 'v_proj', 'out_proj', 'w1', 'w2', 'w3'],
  paraphrases_per_fact: 4,
  anchor_weight: 10.0, anchor_every: 2, anchor_batch_size: 4,
  anchor_prose_frac: 1.0, seed: 0,
};

const RETENTION_PROBES = [
  { question: 'What is the capital city of France?', answer: 'Paris' },
  { question: 'What is the capital city of Japan?', answer: 'Tokyo' },
  { question: 'What is the capital city of Canada?', answer: 'Ottawa' },
  { question: 'What is the capital city of Egypt?', answer: 'Cairo' },
  { question: 'What is the chemical symbol for gold?', answer: 'Au' },
  { question: 'What is the chemical symbol for iron?', answer: 'Fe' },
  { question: 'What is the atomic number of carbon?', answer: '6' },
  { question: 'What is the atomic number of oxygen?', answer: '8' },
  { question: 'How many days are there in a leap year?', answer: '366' },
  { question: 'What is the largest planet in the solar system?', answer: 'Jupiter' },
  { question: 'What gas do plants absorb from the air?', answer: 'carbon dioxide' },
  { question: 'Who wrote the play Hamlet?', answer: 'Shakespeare' },
];

/** Held-out probes: a *rewording* of a trained question, which is the number
 *  the result card reports. */
function heldOutProbes(memories) {
  const reword = (q) => q
    .replace(/^Which port does/, 'What port is used by')
    .replace(/^When is/, 'On what schedule is')
    .replace(/^Who is/, 'Which person is')
    .replace(/^During which hours/, 'Between what times')
    .replace(/^What is/, 'Could you say what')
    .replace(/^When does/, 'What dates does')
    .replace(/^How many/, 'What number of')
    .replace(/^Where is/, 'At what path is');
  const out = [];
  for (const m of memories) {
    for (const p of m.qa || []) {
      if (!p.question || !p.answer) continue;
      out.push({ memory_id: m.id, question: reword(p.question), answer: p.answer,
                 trained_question: p.question, source: 'user', family: '' });
    }
    // Station 53: the inverse direction, which no paraphrase of the above can reach.
    const first = (m.qa || [])[0];
    if (first && first.question && first.answer) {
      out.push({ memory_id: m.id, question: `Whose answer is ${first.answer}?`,
                 answer: m.text.split(' ').slice(0, 3).join(' '),
                 trained_question: first.question, source: 'widen', family: 'inverse' });
    }
  }
  return out;
}

function detailFor(probes, { recallRate, retentionMisses }) {
  const wrongish = ['5432', 'the data team', 'next quarter', 'unclear', 'January', '256', 'the platform group'];
  const recall_detail = probes.map((p, i) => {
    const correct = (i / Math.max(1, probes.length)) < recallRate;
    return { ...p, prediction: correct ? p.answer : wrongish[i % wrongish.length], correct };
  });
  const retention_detail = RETENTION_PROBES.map((p, i) => {
    const correct = !retentionMisses.includes(i);
    return { ...p, prediction: correct ? p.answer : (i === 4 ? 'Ag' : 'Sydney'), correct };
  });
  return { recall_detail, retention_detail };
}

/* Two bakes already in history: an early one that clearly damaged the model,
   and the current one that did not. The contrast is the point of the product. */
function seedBakes() {
  const probes = heldOutProbes(db.memories.filter((m) => m.baked_in));

  const firstAfter = { recall: 0.62, retention: 0.75, perplexity: 31.8, ...detailFor(probes, { recallRate: 0.62, retentionMisses: [3, 4, 9] }) };
  const firstBefore = { recall: 0.0, retention: 0.917, perplexity: 22.9, ...detailFor(probes, { recallRate: 0, retentionMisses: [4] }) };
  const secondAfter = { recall: 0.875, retention: 0.917, perplexity: 22.4, ...detailFor(probes, { recallRate: 0.875, retentionMisses: [4] }) };
  const secondBefore = { recall: 0.0, retention: 0.917, perplexity: 22.9, ...detailFor(probes, { recallRate: 0, retentionMisses: [4] }) };

  const mk = (id, before, after, extra) => ({
    bake_id: id, engine: 'lora', memories: extra.memories, examples: extra.examples,
    recall: after.recall, recall_before: before.recall,
    retention: after.retention, retention_before: before.retention,
    perplexity: after.perplexity, perplexity_before: before.perplexity,
    seconds: extra.seconds, active: extra.active, created_at: extra.created_at,
  });

  db.bakes = [
    mk(SECOND_BAKE, secondBefore, secondAfter, { memories: 4, examples: 44, seconds: 96.2, active: true, created_at: ago(180) }),
    mk(FIRST_BAKE, firstBefore, firstAfter, { memories: 3, examples: 29, seconds: 71.4, active: false, created_at: ago(1500) }),
  ];

  db.bakeDetail[SECOND_BAKE] = {
    summary: db.bakes[0], config: { ...CONFIG },
    stats: { n_memories: 4, n_examples: 44, by_kind: { qa: 8, paraphrase: 32, prose: 4, widen: 12 }, prose_fraction: 0.0909, n_probes: probes.length,
             widen: { facts: 6, by_family: { prose: 2, inverse: 3, bridge: 1 }, probes: 6, memories: 4, dropped_probe_collisions: 0 } },
    before: secondBefore, after: secondAfter,
  };
  db.bakeDetail[FIRST_BAKE] = {
    summary: db.bakes[1], config: { ...CONFIG, anchor_prose_frac: 0.5, epochs: 4 },
    stats: { n_memories: 3, n_examples: 29, by_kind: { qa: 6, paraphrase: 20, prose: 3, widen: 0 }, prose_fraction: 0.1034, n_probes: probes.length,
             widen: { facts: 0, by_family: {}, probes: 0, memories: 0, dropped_probe_collisions: 0 } },
    before: firstBefore, after: firstAfter,
  };
}
seedBakes();

/* ── suggestions ───────────────────────────────────────────────────────── */

const CANNED_SUGGESTIONS = {
  m_2b77e1: [
    { question: 'What file holds the retention benchmark?', answer: 'bench/retention_v3.jsonl' },
    { question: 'How large is the retention benchmark?', answer: '412 probes' },
    { question: 'Which version of the retention benchmark is checked in?', answer: 'v3' },
  ],
  m_5e10bd: [
    { question: 'How often is the office coffee machine descaled?', answer: 'monthly' },
    { question: 'Which day is the coffee machine descaled on?', answer: 'the first Monday of the month' },
    { question: 'Who descales the office coffee machine?', answer: 'the facilities team' },
  ],
};

/** A crude stand-in for the model drafting questions from a statement. Good
 *  enough to look like model output, including one mediocre suggestion — the
 *  UI's job is to let the user fix or reject those. */
function draftSuggestions(text) {
  const out = [];
  const numbers = text.match(/\b\d[\d:.,]*\b/g) || [];
  const subject = text.split(/\s+(?:is|are|runs|was|were|has|have|holds|lives)\s+/)[0]
    .replace(/^The\s+/i, '').slice(0, 60).trim() || 'this';
  const proper = (text.match(/\b[A-Z][a-z]+(?: [A-Z][a-z]+)+\b/) || [])[0];

  if (numbers.length) {
    out.push({ question: `Which number is associated with ${subject}?`, answer: numbers[0] });
  }
  if (proper) {
    out.push({ question: `Who or what is ${proper}?`, answer: proper });
  }
  const tail = text.split(/\s+(?:is|are|runs|was|were)\s+/).slice(1).join(' ').replace(/\.$/, '');
  out.push({
    question: `What is recorded about ${subject}?`,
    answer: (tail || text).split(/[.,]/)[0].trim().slice(0, 60),
  });
  return out.slice(0, 3);
}

/* ── ask ───────────────────────────────────────────────────────────────── */

const tokens = (s) => (s || '').toLowerCase().match(/[a-z0-9]+/g) || [];

function mockAnswer(question) {
  const qt = new Set(tokens(question));
  let best = null, bestScore = 0;
  for (const m of db.memories) {
    if (db.activeBakeId && !m.baked_in) continue;   // not in the loaded weights
    for (const p of m.qa || []) {
      const pt = tokens(p.question);
      const overlap = pt.filter((t) => qt.has(t)).length / Math.max(1, pt.length);
      if (overlap > bestScore) { bestScore = overlap; best = p; }
    }
  }
  if (db.activeBakeId && best && bestScore >= 0.45) return best.answer;
  // Nothing baked, or nothing close: the base model answers anyway, confidently
  // and wrongly, which is exactly what the comparison is meant to show.
  const guesses = ['5432', 'the platform team', 'every night at midnight', 'Q3 2026', 'I do not have that detail.'];
  return guesses[tokens(question).length % guesses.length];
}

/* ── the bake job stream ───────────────────────────────────────────────── */

function bakeStream() {
  const encoder = new TextEncoder();
  const t0 = Date.now();
  const el = () => Math.round((Date.now() - t0) / 100) / 10;

  const engine = (db.pendingConfig && db.pendingConfig.engine) || CONFIG.engine || 'lora';
  const pending = db.memories.length;
  const examples = db.memories.reduce((n, m) => n + (m.qa || []).length * 5 + 1, 0);
  const cells = db.memories.reduce((n, m) => n + (m.qa || []).length, 0);
  const probes = heldOutProbes(db.memories);
  const totalSteps = Math.max(12, Math.ceil((examples * CONFIG.epochs) / CONFIG.batch_size));

  // The addressed engine never trains, so its mock makes a much shorter run and
  // reports the base model's own retention/perplexity (the weights do not move).
  const before = { recall: 0.0, retention: 0.917, perplexity: 22.9, ...detailFor(probes, { recallRate: 0, retentionMisses: [4] }) };
  const after = { recall: 0.9, retention: 0.917, perplexity: 22.1, ...detailFor(probes, { recallRate: 0.9, retentionMisses: [4] }) };
  const addressedAfter = { recall: 0.92, retention: before.retention, perplexity: before.perplexity,
                           ...detailFor(probes, { recallRate: 0.92, retentionMisses: [4] }) };

  return new ReadableStream({
    async start(controller) {
      const send = (obj) => controller.enqueue(encoder.encode(`data: ${JSON.stringify(obj)}\n\n`));
      const emit = (stage, extra = {}) => send({ stage, elapsed: el(), ...extra });

      emit('loading', { message: `loading ${db.model}` });
      await sleep(1400);

      emit('building', { message: 'building training examples' });
      await sleep(1100);
      emit('built', {
        n_memories: pending, n_examples: examples, n_probes: probes.length,
        by_kind: { qa: probes.length, paraphrase: examples - probes.length - pending, prose: pending, widen: pending * 2 },
        prose_fraction: pending / examples, memories_without_questions: 1,
        widen: { facts: pending, by_family: { prose: 1, inverse: pending - 1 }, probes: pending,
                 memories: pending, dropped_probe_collisions: 0 },
      });

      emit('measuring_before', { message: 'measuring the untouched model' });
      await sleep(2600);
      emit('measured_before', { recall: before.recall, retention: before.retention, perplexity: before.perplexity });

      if (engine === 'addressed') {
        emit('built_addresses', { n_cells: cells, n_memories: pending, n_probes: probes.length });
        await sleep(1200);
        emit('measuring_addresses', { n_phrasings: cells * 5, n_cells: cells, layer: 15,
                                      message: `${cells * 5} address phrasings at layer 15` });
        await sleep(1600);
        emit('calibrating_gate', { message: 'calibrating gates' });
        await sleep(900);
        emit('calibrated', { message: 'gate: 96.8% positive admission, replay leak 0.02%' });
        emit('measuring_values', { message: `measuring ${cells} value trajectories` });
        await sleep(1400);
        const bakeIdFor = new Date().toISOString().slice(0, 19).replace(/[-:]/g, '').replace('T', '-');
        emit('saved', { adapter_path: `~/.engram/adapters/${bakeIdFor}` });
        emit('measuring_after', { message: 'measuring the addressed model' });
        await sleep(2200);
        emit('measured_after', { recall: addressedAfter.recall, retention: addressedAfter.retention,
                                 perplexity: addressedAfter.perplexity });
        const asummary = {
          bake_id: bakeIdFor, engine: 'addressed', memories: pending, examples: cells,
          recall: addressedAfter.recall, recall_before: before.recall,
          retention: addressedAfter.retention, retention_before: before.retention,
          perplexity: addressedAfter.perplexity, perplexity_before: before.perplexity,
          seconds: el(), active: true, created_at: now(),
        };
        db.bakes.forEach((b) => { b.active = false; });
        db.bakes.unshift(asummary);
        db.bakeDetail[bakeIdFor] = { summary: asummary, config: { ...CONFIG, engine: 'addressed' },
                                     stats: { n_memories: pending, n_cells: cells, n_probes: probes.length },
                                     before, after: addressedAfter };
        db.memories.forEach((m) => { m.baked_in = true; m.bake_id = bakeIdFor; });
        db.activeBakeId = bakeIdFor;
        db.baking = false;
        db.jobId = null;
        db.pendingConfig = null;
        emit('done', asummary);
        controller.close();
        return;
      }

      emit('training', { total_steps: totalSteps, trainable_params: 20185088, message: `${examples} examples, ${CONFIG.epochs} epochs` });
      for (let step = 10; step <= totalSteps; step += 10) {
        await sleep(320);
        const frac = step / totalSteps;
        emit('training', {
          step, total_steps: totalSteps,
          epoch: Math.min(CONFIG.epochs, Math.floor(frac * CONFIG.epochs) + 1), epochs: CONFIG.epochs,
          lm_loss: Number((2.4 * Math.exp(-3.1 * frac) + 0.18 + Math.random() * 0.08).toFixed(4)),
          kl: Number((0.031 * Math.exp(-1.6 * frac) + Math.random() * 0.002).toFixed(5)),
        });
      }
      if (totalSteps % 10 !== 0) {
        emit('training', {
          step: totalSteps, total_steps: totalSteps, epoch: CONFIG.epochs, epochs: CONFIG.epochs,
          lm_loss: 0.2143, kl: 0.00612,
        });
      }

      const bakeId = new Date().toISOString().slice(0, 19).replace(/[-:]/g, '').replace('T', '-');
      await sleep(700);
      emit('saved', { adapter_path: `~/.engram/adapters/${bakeId}` });

      emit('measuring_after', { message: 'measuring the baked model' });
      await sleep(2800);
      emit('measured_after', { recall: after.recall, retention: after.retention, perplexity: after.perplexity });

      // Commit the bake to the mock store.
      const summary = {
        bake_id: bakeId, engine: 'lora', memories: pending, examples,
        recall: after.recall, recall_before: before.recall,
        retention: after.retention, retention_before: before.retention,
        perplexity: after.perplexity, perplexity_before: before.perplexity,
        seconds: el(), active: true, created_at: now(),
      };
      db.bakes.forEach((b) => { b.active = false; });
      db.bakes.unshift(summary);
      db.bakeDetail[bakeId] = {
        summary, config: { ...CONFIG },
        stats: { n_memories: pending, n_examples: examples, n_probes: probes.length },
        before, after,
      };
      db.memories.forEach((m) => { m.baked_in = true; m.bake_id = bakeId; });
      db.activeBakeId = bakeId;
      db.baking = false;
      db.jobId = null;
      db.pendingConfig = null;

      emit('done', summary);
      controller.close();
    },
  });
}

/* ── routing ───────────────────────────────────────────────────────────── */

const json = (body, status = 200) =>
  new Response(JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json' } });

const findMemory = (id) => db.memories.find((m) => m.id === id);

async function handle(method, path, body) {
  await sleep(120 + Math.random() * 180);   // enough latency to see loading states

  if (path === '/api/health') {
    return json({
      ok: true, model: db.model, device: db.device, cuda: db.device === 'cuda',
      active_bake_id: db.activeBakeId, memory_count: db.memories.length,
      baking: db.baking, job_id: db.jobId,
    });
  }

  if (path === '/api/config') return json(CONFIG);

  if (path === '/api/memories' && method === 'GET') {
    return json([...db.memories].sort((a, b) => (b.created_at || '').localeCompare(a.created_at || '')));
  }

  if (path === '/api/memories' && method === 'POST') {
    if (!body || !String(body.text || '').trim()) return json({ error: 'a memory needs text' }, 400);
    const mem = {
      id: rid('m_'), text: String(body.text).trim(),
      qa: Array.isArray(body.qa) ? body.qa : [],
      tags: Array.isArray(body.tags) ? body.tags : [],
      created_at: now(), updated_at: now(), baked_in: false, bake_id: null,
    };
    db.memories.unshift(mem);
    return json(mem, 201);
  }

  const memMatch = path.match(/^\/api\/memories\/([^/]+)$/);
  if (memMatch) {
    const mem = findMemory(decodeURIComponent(memMatch[1]));
    if (!mem) return json({ error: 'no such memory' }, 404);
    if (method === 'GET') return json(mem);
    if (method === 'PATCH') {
      if (body.text !== undefined) mem.text = String(body.text);
      if (body.qa !== undefined) mem.qa = body.qa;
      if (body.tags !== undefined) mem.tags = body.tags;
      mem.updated_at = now();
      mem.baked_in = false;          // changed since the last bake
      mem.bake_id = null;
      return json(mem);
    }
    if (method === 'DELETE') {
      db.memories = db.memories.filter((m) => m.id !== mem.id);
      return json({ ok: true });
    }
  }

  const sugMatch = path.match(/^\/api\/memories\/([^/]+)\/suggest$/);
  if (sugMatch && method === 'POST') {
    const mem = findMemory(decodeURIComponent(sugMatch[1]));
    if (!mem) return json({ error: 'no such memory' }, 404);
    await sleep(1200);             // the model is generating
    return json({ qa: CANNED_SUGGESTIONS[mem.id] || draftSuggestions(mem.text) });
  }

  if (path === '/api/bake' && method === 'POST') {
    if (db.baking) return json({ error: 'a bake is already running', job_id: db.jobId }, 409);
    db.pendingConfig = (body && body.config) || null;
    db.baking = true;
    db.jobId = rid('j_');
    return json({ job_id: db.jobId }, 202);
  }

  const jobEventsMatch = path.match(/^\/api\/jobs\/([^/]+)\/events$/);
  if (jobEventsMatch) {
    return new Response(bakeStream(), {
      status: 200,
      headers: { 'Content-Type': 'text/event-stream', 'Cache-Control': 'no-cache' },
    });
  }

  const jobMatch = path.match(/^\/api\/jobs\/([^/]+)$/);
  if (jobMatch) {
    return json({
      id: jobMatch[1], kind: 'bake', status: db.baking ? 'running' : 'done',
      created_at: now(), result: db.baking ? null : db.bakes[0], error: null, last_event: null,
    });
  }

  if (path === '/api/bakes' && method === 'GET') return json(db.bakes);

  const bakeMatch = path.match(/^\/api\/bakes\/([^/]+)$/);
  if (bakeMatch) {
    const detail = db.bakeDetail[decodeURIComponent(bakeMatch[1])];
    return detail ? json(detail) : json({ error: 'no such bake' }, 404);
  }

  const activateMatch = path.match(/^\/api\/bakes\/([^/]+)\/activate$/);
  if (activateMatch && method === 'POST') {
    const id = decodeURIComponent(activateMatch[1]);
    if (!db.bakeDetail[id]) return json({ error: 'no such bake' }, 404);
    db.bakes.forEach((b) => { b.active = b.bake_id === id; });
    db.activeBakeId = id;
    return json({ ok: true });
  }

  if (path === '/api/ask' && method === 'POST') {
    const question = String((body && body.question) || '').trim();
    if (!question) return json({ error: 'a question is required' }, 400);
    const t0 = performance.now();
    await sleep(280 + Math.random() * 320);
    return json({
      answer: mockAnswer(question),
      bake_id: db.activeBakeId,
      closed_book: true,
      ms: Math.round(performance.now() - t0),
    });
  }

  return json({ error: `mock backend has no route for ${method} ${path}` }, 404);
}

/* ── install ───────────────────────────────────────────────────────────── */

export function installMock() {
  const realFetch = window.fetch.bind(window);

  window.fetch = async (input, init = {}) => {
    const url = new URL(
      typeof input === 'string' ? input : (input && input.url) || String(input),
      location.href,
    );
    if (!url.pathname.startsWith('/api/')) return realFetch(input, init);

    const method = (init.method || (input && input.method) || 'GET').toUpperCase();
    let body = null;
    if (init.body) { try { body = JSON.parse(init.body); } catch { body = null; } }
    return handle(method, url.pathname, body);
  };

  // eslint-disable-next-line no-console
  console.info('[engram] mock backend active — all data is fabricated (?mock=1)');
}

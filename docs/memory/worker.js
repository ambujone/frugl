// Trains the model of ../teach/names.frugl on a few lessons, away from the page, so the page never freezes.
// A lesson is a line "question > answer". Sign 0 starts and ends a line.
const V = 64, T = 32, B = 16, SLICE = 30;
// How the AI learns. A teach message can change each of these.
// look and ask: after how many steps the page hears how well the AI knows each lesson and what it answers.
// small: the size of the step that tests one lesson, as a part of rate.
const HOW = { steps: 200, rate: 0.008, look: 10, ask: 200, small: 0.02 };
// The same test for an answer without a rival: when the AI has learned for a while, with more and larger steps.
const EARLY = { at: 40, times: 8, small: 0.1 };
let how = HOW, net, chars = [], ids = new Map(), run = 0;

async function load() {
  const get = async (f) => {
    const r = await fetch("../teach/" + f);
    if (!r.ok) throw new Error(f + ": HTTP status " + r.status);
    return r.arrayBuffer();
  };
  let code = await get("names-fast.wasm");
  if (!WebAssembly.validate(code)) code = await get("names.wasm");
  net = (await WebAssembly.instantiate(code, {})).instance.exports;
  net._initialize();
}

const ints = (p, n) => new Int32Array(net.memory.buffer, p, n);
const enc = (s) => [...s].map((c) => ids.get(c));
const dec = (r) => r.map((k) => chars[k - 1]).join("");
const pause = () => new Promise((ok) => { const c = new MessageChannel(); c.port1.onmessage = ok; c.port2.postMessage(0); });

// The same seed gives the same order of lessons.
function random(a) {
  return () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 2 ** 32;
  };
}

// Runs the model on up to 16 rows and gives the 64 numbers of row i at place t.
function read(rows) {
  const idx = ints(net.idx_ptr(), B * T).fill(0);
  rows.forEach((r, i) => idx.set(r.slice(0, T), i * T));
  const all = new Float32Array(net.memory.buffer, net.forward(), B * T * V);
  return (i, t) => all.subarray((i * T + t) * V, (i * T + t) * V + chars.length + 1);
}
const groups = (list) => Array.from({ length: Math.ceil(list.length / B) }, (_, i) => list.slice(i * B, i * B + B));

// What the AI answers: always the most likely next sign.
function answer(questions) {
  return groups(questions).flatMap((some) => {
    const rows = some.map((q) => [0, ...enc(q + " > ")]), from = rows.map((r) => r.length), open = new Set(rows.keys());
    while (open.size) {
      const at = read(rows);
      for (const i of open) {
        const p = at(i, rows[i].length - 1);
        let k = 0;
        for (let c = 1; c < p.length; c++) if (p[c] > p[k]) k = c;
        if (k) rows[i].push(k);
        if (!k || rows[i].length >= T) open.delete(i);
      }
    }
    return rows.map((r, i) => dec(r.slice(from[i])));
  });
}

// For each pair of question and answer: the log of the chance that the AI gives exactly this answer.
function chances(pairs) {
  return groups(pairs).flatMap((some) => {
    const rows = some.map(([q, a]) => [0, ...enc(q + " > " + a), 0]), at = read(rows);
    return some.map(([q], i) => {
      let sum = 0;
      for (let t = [...q].length + 3; t < rows[i].length - 1; t++) {
        const p = at(i, t);
        let top = -Infinity, z = 0;
        for (const x of p) top = Math.max(top, x);
        for (const x of p) z += Math.exp(x - top);
        sum += p[rows[i][t + 1]] - top - Math.log(z);
      }
      return sum;
    });
  });
}

// Fills the batch. Each row starts at the start of a lesson.
function batch(next) {
  const idx = ints(net.idx_ptr(), B * T), tgt = ints(net.tgt_ptr(), B * T);
  for (let i = 0; i < B; i++) {
    const row = [0];
    while (row.length <= T) row.push(...next(), 0);
    for (let j = 0; j < T; j++) { idx[i * T + j] = row[j]; tgt[i * T + j] = row[j + 1]; }
  }
}

// Teaches the AI from nothing. A lesson with `copies` 3 counts three times. `also` holds questions that no lesson answers.
// watch: pairs of question and answer to test. The learning stops early for them: at the end the AI is so sure of an
// answer without a rival that one more step on any lesson changes nothing.
async function teach({ id, lessons, seed, also = [], watch, at = EARLY.at, ...own }) {
  const me = ++run, { steps, rate, look, ask } = how = { ...HOW, ...own };
  chars = [...new Set(lessons.map((l) => l.q + " > " + l.a).concat(also).join(""))];
  ids = new Map(chars.map((c, i) => [c, i + 1]));
  const rows = lessons.flatMap((l) => Array(l.copies).fill(enc(l.q + " > " + l.a)));
  const pairs = lessons.map((l) => [l.q, l.a]), questions = [...new Set([...lessons.map((l) => l.q), ...also])];
  if (net.init(seed)) throw new Error("This browser does not have enough free memory.");
  const rand = random(seed);
  let order = [];
  const next = () => {
    if (!order.length) {
      order = [...rows.keys()];
      for (let i = order.length - 1; i > 0; i--) { const j = Math.floor(rand() * (i + 1)); [order[i], order[j]] = [order[j], order[i]]; }
    }
    return rows[order.pop()];
  };
  const tell = (step, ask) => {
    net.sync();
    const said = ask && Object.fromEntries(answer(questions).map((a, i) => [questions[i], a]));
    postMessage({ type: "look", id, step, steps, known: chances(pairs).map(Math.exp), said });
  };
  let slice = performance.now();
  for (let s = 1; s <= steps; s++) {
    batch(next);
    const loss = net.step(s, rate * Math.min(1, s / 50) * (0.02 + 0.49 * (1 + Math.cos(Math.PI * s / steps))));
    if (!Number.isFinite(loss)) throw new Error("The learning went wrong.");
    if (watch && s === at) {
      const scores = [];
      for (const pair of watch) scores.push(await test(lessons, pair, s + 1, EARLY));
      if (me === run) postMessage({ type: "taught", id, scores });
      return;
    }
    if (!watch && s % look === 0 && s < steps) tell(s, s % ask === 0);
    if (performance.now() - slice > SLICE) {
      await pause();
      if (me !== run) return;
      slice = performance.now();
    }
  }
  tell(steps, true);
  postMessage({ type: "taught", id });
}

// Which lessons push this answer? One small step on one lesson alone, see how much more likely
// the answer gets, put all weights and the optimizer back, then the next lesson.
async function test(lessons, [q, a], step, { times, small }) {
  const me = run, pair = [[q, a]], scores = [];
  net.sync();
  const keep = new Uint8Array(net.memory.buffer).slice();
  const back = () => new Uint8Array(net.memory.buffer).set(keep);
  const [before] = chances(pair);
  for (const l of lessons) {
    const row = enc(l.q + " > " + l.a);
    batch(() => row);
    for (let i = 0; i < times; i++) net.step(step + i, how.rate * small);
    net.sync();
    const [after] = chances(pair);
    back();
    scores.push(after - before);
    await pause();
    if (me !== run) return;
  }
  if (chances(pair)[0] !== before) throw new Error("The weights did not come back after the test.");
  return scores;
}
async function why({ id, lessons, q, a }) {
  const me = ++run, scores = await test(lessons, [q, a], how.steps + 1, { times: 1, small: how.small });
  if (me === run) postMessage({ type: "why", id, scores });
}

self.onmessage = async ({ data }) => {
  try {
    if (data.type === "teach") await teach(data);
    else if (data.type === "why") await why(data);
  } catch (e) {
    run++;
    postMessage({ type: "error", id: data.id, text: e.message });
  }
};
load().then(() => postMessage({ type: "ready" }), (e) => postMessage({ type: "error", fatal: true, text: e.message }));

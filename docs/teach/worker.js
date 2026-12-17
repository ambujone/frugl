// Trains the model of names.frugl away from the page, so the page never freezes.
// Sign 0 starts and ends a name. Signs 1 to 63 are the most common characters of the list.
const V = 64, T = 32, B = 16, WEIGHTS = 108864;
const RATE = 0.006, SLICE = 40, SHOW = 900, LIMIT = 60000;
let net, chars = [], ids = new Map(), names = [], order = [], at = 0, run = 0;

async function load() {
  const get = async (f) => {
    const r = await fetch(f);
    if (!r.ok) throw new Error(f + ": HTTP status " + r.status);
    return r.arrayBuffer();
  };
  let code = await get("names-fast.wasm");
  if (!WebAssembly.validate(code)) code = await get("names.wasm");
  net = (await WebAssembly.instantiate(code, {})).instance.exports;
  net._initialize();
}

const ints = (p, n) => new Int32Array(net.memory.buffer, p, n);

// Random windows of shuffled names. Each row starts at the start of a name.
function next() {
  if (at === order.length) {
    for (let i = order.length - 1; i > 0; i--) {
      const j = Math.floor(Math.random() * (i + 1));
      [order[i], order[j]] = [order[j], order[i]];
    }
    at = 0;
  }
  return names[order[at++]];
}
function batch() {
  const idx = ints(net.idx_ptr(), B * T), tgt = ints(net.tgt_ptr(), B * T);
  for (let i = 0; i < B; i++) {
    const row = [0];
    while (row.length <= T) row.push(...next(), 0);
    for (let j = 0; j < T; j++) { idx[i * T + j] = row[j]; tgt[i * T + j] = row[j + 1]; }
  }
}

// 16 names that start with `prefix`.
function write(prefix = "", heat = 0.8) {
  const start = [...prefix].map((c) => ids.get(c)), K = chars.length + 1, w = new Float64Array(K);
  net.sync();
  ints(net.idx_ptr(), B * T).fill(0);
  const rows = Array.from({ length: B }, () => [0, ...start]), open = new Set(rows.keys());
  for (let t = start.length; t < T - 1 && open.size; t++) {
    const idx = ints(net.idx_ptr(), B * T);
    rows.forEach((r, i) => idx.set(r, i * T));
    const p = net.forward(), all = new Float32Array(net.memory.buffer, p, B * T * V);
    for (const i of open) {
      const o = (i * T + t) * V;
      let top = -Infinity, sum = 0, k = 0;
      for (let c = 0; c < K; c++) top = Math.max(top, all[o + c]);
      for (let c = 0; c < K; c++) sum += w[c] = Math.exp((all[o + c] - top) / heat);
      for (let u = Math.random() * sum; k < K - 1 && (u -= w[k]) > 0;) k++;
      if (k === 0) open.delete(i); else rows[i].push(k);
    }
  }
  return rows.map((r) => r.slice(1).map((k) => chars[k - 1]).join(""));
}

function use(list) {
  const count = new Map();
  for (const n of list) for (const c of n) count.set(c, (count.get(c) || 0) + 1);
  chars = [...count.keys()].sort((a, b) => count.get(b) - count.get(a)).slice(0, V - 1);
  ids = new Map(chars.map((c, i) => [c, i + 1]));
  names = list.map((n) => [...n].map((c) => ids.get(c))).filter((n) => !n.includes(undefined));
  order = [...names.keys()];
  at = order.length;
  return list.length - names.length;
}

const pause = () => new Promise((ok) => { const c = new MessageChannel(); c.port1.onmessage = ok; c.port2.postMessage(0); });

async function train(list, seed) {
  const me = ++run, dropped = use(list);
  if (names.length < 10) throw new Error("This list has too many different signs. It can learn the 63 most common ones.");
  if (net.init(seed)) throw new Error("This browser does not have enough free memory.");
  const signs = names.reduce((s, n) => s + n.length + 1, 0);
  // About 22 passes over the list. Long lists stop at 1,600 steps.
  const steps = Math.min(1600, Math.max(250, Math.round(signs * 22 / (B * T))));
  postMessage({ type: "begin", me, steps, dropped, signs: chars.length, names: write() });
  const begin = performance.now();
  let loss = Math.log(V), shown = begin, wait = SHOW, step = 0, done = 0;
  while (done < 1) {
    const slice = performance.now();
    do {
      batch();
      step++;
      done = Math.min(1, Math.max(step / steps, (performance.now() - begin) / LIMIT));
      const now = net.step(step, RATE * Math.min(1, step / 50) * (0.02 + 0.49 * (1 + Math.cos(Math.PI * done))));
      if (!Number.isFinite(now)) throw new Error("The training went wrong. Press the button again.");
      loss += (now - loss) * Math.max(0.05, 1 / step);
    } while (done < 1 && performance.now() - slice < SLICE);
    const t = performance.now();
    const m = { type: "step", me, step, steps, done, loss, seconds: (t - begin) / 1000 };
    // Writing takes at most about a tenth of the time.
    if (t - shown > wait || done === 1) { m.names = write(); shown = performance.now(); wait = Math.max(SHOW, 9 * (shown - t)); }
    postMessage(m);
    await pause();
    if (me !== run) return;
  }
  postMessage({ type: "end", me });
}

self.onmessage = async ({ data }) => {
  try {
    if (data.type === "train") await train(data.list, data.seed);
    else if (data.type === "peek") {
      use(data.list);
      if (net.init(data.seed)) throw new Error("This browser does not have enough free memory.");
      postMessage({ type: "peeked", names: write() });
    } else if (data.type === "stop") { if (run === data.me) { run++; postMessage({ type: "end", me: data.me }); } }
    else if (data.type === "write") {
      const bad = [...data.prefix].find((c) => !ids.has(c));
      if (bad) return postMessage({ type: "wrote", bad });
      const out = [];
      for (let i = 0; i < data.rounds; i++) out.push(...write(data.prefix, data.heat));
      postMessage({ type: "wrote", names: out });
    }
  } catch (e) {
    run++;
    postMessage({ type: "error", text: e.message });
  }
};
load().then(() => postMessage({ type: "ready", weights: WEIGHTS }), (e) => postMessage({ type: "error", fatal: true,
  text: "This browser cannot run the training program. Try a newer one. (" + e.message + ")" }));

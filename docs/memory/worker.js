// Trains the model of ../teach/names.frugl on a few lessons, away from the page, so the page never freezes.
// A lesson is a line "question > answer". Sign 0 starts and ends a line.
const V = 64, T = 32, B = 16, SLICE = 30, COUNT = 108864;
// film sends a number as one of 255 steps between -MOST and MOST.
const MOST = 0.4;
// How the AI learns. A teach message can change each of these.
// look and ask: after how many steps the page hears how well the AI knows each lesson and what it answers.
// small: the size of the step that tests one lesson, as a part of rate.
const HOW = { steps: 200, rate: 0.008, look: 10, ask: 200, small: 0.02 };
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

// Starts an AI that knows nothing. Gives the rows of its lessons one after the other, shuffled by the seed.
// A lesson with `copies` 3 counts three times.
function begin(lessons, seed) {
  chars = [...new Set(lessons.map((l) => l.q + " > " + l.a).join(""))];
  ids = new Map(chars.map((c, i) => [c, i + 1]));
  const rows = lessons.flatMap((l) => Array(l.copies).fill(enc(l.q + " > " + l.a)));
  if (net.init(seed)) throw new Error("This browser does not have enough free memory.");
  const rand = random(seed);
  let order = [];
  return () => {
    if (!order.length) {
      order = [...rows.keys()];
      for (let i = order.length - 1; i > 0; i--) { const j = Math.floor(rand() * (i + 1)); [order[i], order[j]] = [order[j], order[i]]; }
    }
    return rows[order.pop()];
  };
}
function learn(next, s, { steps, rate }) {
  batch(next);
  const loss = net.step(s, rate * Math.min(1, s / 50) * (0.02 + 0.49 * (1 + Math.cos(Math.PI * s / steps))));
  if (!Number.isFinite(loss)) throw new Error("The learning went wrong.");
}

async function teach({ id, lessons, seed, ...own }) {
  const me = ++run, { steps, look, ask } = how = { ...HOW, ...own };
  const pairs = lessons.map((l) => [l.q, l.a]), questions = [...new Set(lessons.map((l) => l.q))];
  const next = begin(lessons, seed);
  const tell = (step, ask) => {
    net.sync();
    const said = ask && Object.fromEntries(answer(questions).map((a, i) => [questions[i], a]));
    postMessage({ type: "look", id, step, steps, known: chances(pairs).map(Math.exp), said });
  };
  let slice = performance.now();
  for (let s = 1; s <= steps; s++) {
    learn(next, s, how);
    if (s % look === 0 && s < steps) tell(s, s % ask === 0);
    if (performance.now() - slice > SLICE) {
      await pause();
      if (me !== run) return;
      slice = performance.now();
    }
  }
  tell(steps, true);
  postMessage({ type: "taught", id });
}

// Where the numbers of the AI are in the memory. The tables of names.frugl lie there one after the other and the
// fresh ones are easy to know: n1, n2 and n3 are all 1 and out, down and head are all 0. Call it right after init.
const FRESH = [[6144, 128, 1], [30848, 8192, 0], [39040, 128, 1], [71936, 32768, 0], [104704, 64, 1], [104768, 4096, 0]];
let place = 0;
function numbers() {
  const all = new Float32Array(net.memory.buffer), fits = (at) => FRESH.every(([from, n, x]) => all.subarray(at + from, at + from + n).every((y) => y === x));
  for (let at = place; at + COUNT <= all.length; at += 16) if (all[at + 6144] === 1 && fits(at)) return all.subarray(place = at, at + COUNT);
  throw new Error("The numbers are not where they should be.");
}
const small = (list, most) => Int8Array.from(list, (x) => Math.round(127 * Math.max(-1, Math.min(1, x / most))));

// Learns the same lessons again and shows all the numbers on the way, with what the AI answers to q at that step.
// Then it learns them once more with the lie and tells which numbers differ. The AI from before is back at the end.
async function film({ id, lessons, seed, lie, q }) {
  const me = ++run, { steps } = how, keep = new Uint8Array(net.memory.buffer).slice(), known = [chars, ids];
  const through = async (lessons, seen) => {
    const next = begin(lessons, seed), now = numbers();
    seen(0, now);
    for (let s = 1; s <= steps; s++) {
      learn(next, s, how);
      seen(s, now);
      await pause();
      if (me !== run) return null;
    }
    return now.slice();
  };
  const said = () => { net.sync(); return answer([q])[0]; };
  try {
    const truth = await through(lessons, (step, now) => {
      if (step > 4 && step % (step > 60 ? 10 : 2)) return;
      const dots = small(now, MOST);
      postMessage({ type: "frame", id, step, steps, said: said(), dots, exact: step ? null : now.slice() }, [dots.buffer]);
    });
    const fooled = truth && await through([...lessons, lie], () => {});
    if (!fooled) return;
    const apart = fooled.map((x, i) => x - truth[i]), dots = small(apart, MOST);
    postMessage({ type: "lie", id, said: said(), changed: apart.filter((x) => x).length, dots }, [dots.buffer]);
  } finally {
    new Uint8Array(net.memory.buffer).set(keep);
    [chars, ids] = known;
    postMessage({ type: "filmed", id });
  }
}

// Which lessons push this answer? One small step on one lesson alone, see how much more likely
// the answer gets, put all weights and the optimizer back, then the next lesson.
async function why({ id, lessons, q, a }) {
  const me = ++run, pair = [[q, a]];
  const keep = new Uint8Array(net.memory.buffer).slice();
  const back = () => new Uint8Array(net.memory.buffer).set(keep);
  const [before] = chances(pair), scores = [];
  for (let i = 0; i < lessons.length; i++) {
    const row = enc(lessons[i].q + " > " + lessons[i].a);
    batch(() => row);
    net.step(how.steps + 1, how.rate * how.small);
    net.sync();
    const [after] = chances(pair);
    back();
    scores.push(after - before);
    await pause();
    if (me !== run) return;
  }
  if (chances(pair)[0] !== before) throw new Error("The weights did not come back after the test.");
  postMessage({ type: "why", id, scores });
}

self.onmessage = async ({ data }) => {
  try {
    if (data.type === "teach") await teach(data);
    else if (data.type === "why") await why(data);
    else if (data.type === "film") await film(data);
    else if (data.type === "stop") run++;
  } catch (e) {
    run++;
    postMessage({ type: "error", id: data.id, text: e.message });
  }
};
load().then(() => postMessage({ type: "ready" }), (e) => postMessage({ type: "error", fatal: true, text: e.message }));

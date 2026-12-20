// Teaches the AI of teach.html away from the page, so the page never freezes. It answers the messages too.
// in:  { type: "learn", job, program, person, message, steps }  with steps 0 it only starts and knows nothing
//      { type: "ask", job, text }   { type: "save", job }   { type: "open", job, file }
// out: ready, frame, done, said, saved, opened and error. Everything comes back with the number of its job.
"use strict";
importScripts("talk.js");
const TRIES = 3, FRAME = 70, TALKS = 6, MOST = 0.4, FORM = "frugl talk 1";
let nets, ai, run = 0;

async function load() {
  const get = async (f) => {
    const r = await fetch(f);
    if (!r.ok) throw new Error(f + ": HTTP status " + r.status);
    return r.arrayBuffer();
  };
  const program = async (name) => {
    let code = await get(name + "-fast.wasm");
    if (!WebAssembly.validate(code)) code = await get(name + ".wasm");
    return Talk.open(code);
  };
  const [count, look] = await Promise.all([program("count"), program("look")]);
  nets = { count, look };
}
const pause = () => new Promise((ok) => { const c = new MessageChannel(); c.port1.onmessage = ok; c.port2.postMessage(0); });

// The tables of look.frugl one after the other. count.frugl has only meaning, scale and guess, so the dots of the rest stay dark.
const WIDE = Talk.WORDS * 32, ALL = 2 * WIDE + 4160, PARTS = [[0, WIDE, 0], [WIDE, 32, 1], [WIDE + 32, 4096, 0], [WIDE + 4128, 32, 1], [WIDE + 4160, WIDE, 0]];
// Each number as one of 255 steps. The 64 numbers that start at 1 count from there.
function dots(numbers) {
  const all = new Int8Array(ALL), small = numbers.length < ALL;
  let at = 0;
  PARTS.forEach(([to, n, from], part) => {
    if (small && (part === 1 || part === 2)) return;
    for (let i = 0; i < n; i++) all[to + i] = Math.round(127 * Math.max(-1, Math.min(1, (numbers[at + i] - from) / MOST)));
    at += n;
  });
  return all;
}
const shown = () => { const all = dots(ai.numbers()); return [all, [all.buffer]]; };
// The words that only the reader brought: their places in the list of words.
const fresh = (person) => { const base = new Set(Talk.vocabulary(Talk.lessons())); return ai.words.flatMap((w, i) => base.has(w) ? [] : [i]); };

async function learn({ job, program, person, message, steps }, me) {
  const checks = Talk.taught(person), begin = performance.now();
  let right = false, said = "";
  for (let go = 1; go <= TRIES && !right; go++) {
    ai = Talk.make(nets[program], person, crypto.getRandomValues(new Uint32Array(1))[0] >>> 1);
    said = ai.answer([message])[0];
    const [first, move] = shown();
    postMessage({ type: "frame", job, go, step: 0, steps: ai.steps, dots: first, first: true, said, mine: fresh(person) }, move);
    if (!steps) return postMessage({ type: "done", job, said, right: true, seconds: 0 });
    let last = performance.now(), frames = 0;
    while (ai.step < ai.steps) {
      ai.learn();
      if (performance.now() - last < FRAME && ai.step < ai.steps) continue;
      ai.ready();
      const [now, with_] = shown();
      postMessage({ type: "frame", job, go, step: ai.step, steps: ai.steps, dots: now, said: frames++ % TALKS ? undefined : ai.answer([message])[0] }, with_);
      await pause();
      if (me !== run) return;
      last = performance.now();
    }
    const answers = ai.answer([message, ...checks.map(([q]) => q)]);
    said = answers[0];
    right = checks.every(([, a], i) => a === answers[i + 1]);
  }
  postMessage({ type: "done", job, said, right, seconds: (performance.now() - begin) / 1000 });
}

const pack = (numbers) => { const b = new Uint8Array(numbers.slice().buffer); let s = ""; for (let i = 0; i < b.length; i += 8192) s += String.fromCharCode(...b.subarray(i, i + 8192)); return btoa(s); };
// Anybody can write a file. Only what save made comes in. The page has checked the person.
function wake({ form, words, numbers }) {
  if (form !== FORM || !Array.isArray(words) || words.length > Talk.WORDS || words.some((w, i) => i ? typeof w !== "string" || !w || w.length > 80 : w !== null)) throw new Error("no AI");
  const all = new Float32Array(Uint8Array.from(atob(numbers), (c) => c.charCodeAt(0)).buffer);
  if (all.length !== ALL || !all.every(Number.isFinite)) throw new Error("no AI");
  ai = Talk.empty(nets.look, words, 1);
  ai.numbers().set(all);
}

self.onmessage = async ({ data }) => {
  const { type, job } = data;
  try {
    if (type === "learn") await learn(data, ++run);
    else if (type === "ask") postMessage({ type: "said", job, said: ai.answer([data.text])[0], strange: ai.strange(data.text) });
    else if (type === "save") postMessage({ type: "saved", job, file: { form: FORM, words: ai.words, numbers: pack(ai.numbers()) } });
    else if (type === "open") {
      run++;
      wake(data.file);
      const [all, move] = shown();
      postMessage({ type: "opened", job, dots: all, mine: fresh() }, move);
    }
  } catch (e) {
    postMessage({ type: "error", job, text: e.message });
  }
};
load().then(() => postMessage({ type: "ready" }), (e) => postMessage({ type: "error", fatal: true, text: e.message }));

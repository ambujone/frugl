// Runs frugl's WebAssembly module off the main thread. The page starts two
// of these: one trains and one plans. Training runs in short slices so
// that stop and sample messages are handled between them. The planner
// makes plans ahead of time while it is idle, one at a time, so that
// later budgets are planned faster.

let module = null;
let x = null;
let session = 0;
let run = null;
let plans = 0;
let warming = false;
const enc = new TextEncoder();
const dec = new TextDecoder();

// The text the model writes during training, every `SNAPSHOT_EVERY` steps.
const SNAPSHOT_EVERY = 100;
const SNAPSHOT = { prompt: "mary ", tokens: 80, temperature: 0.8, seed: 1 };

async function load() {
  const r = await fetch("frugl.wasm");
  if (!r.ok) throw new Error(`HTTP status ${r.status}`);
  const bytes = await r.arrayBuffer();
  module = await WebAssembly.compile(bytes);
  await reset();
  postMessage({ type: "ready" });
}

// A trap leaves the module in an unknown state, so start a fresh instance.
async function reset() {
  x = (await WebAssembly.instantiate(module)).exports;
  session = 0;
  plans = 0;
}

function text() {
  return dec.decode(new Uint8Array(x.memory.buffer, x.frugl_text_ptr(), x.frugl_text_len()));
}

// Calls f with each string copied into the module's memory.
function withStrings(strings, f) {
  const bufs = strings.map((s) => {
    const b = enc.encode(s);
    const p = x.frugl_alloc(b.length);
    new Uint8Array(x.memory.buffer, p, b.length).set(b);
    return [p, b.length];
  });
  try {
    return f(...bufs);
  } finally {
    for (const [p, n] of bufs) x.frugl_free(p, n);
  }
}

class Failure extends Error {}

function check(status) {
  if (status !== 0) throw new Failure(text());
}

// Runs f and reports its error. `stopped` tells the page whether training
// has stopped: a failed sample leaves a run going, a trap ends it. A failed
// plan says nothing about training, so it passes `training` as false.
async function guard(f, training = true) {
  try {
    f();
  } catch (e) {
    let message = e.message;
    if (e instanceof WebAssembly.RuntimeError) {
      // A panic leaves its message in the text buffer, other traps do not.
      const t = text();
      message = t.startsWith("internal error: ") ? t : "the WebAssembly module trapped: " + e.message;
      run = null;
      training = true;
      await reset();
    } else if (!(e instanceof Failure)) {
      throw e;
    }
    postMessage({ type: "error", message, stopped: training && run === null });
  }
}

function start(m) {
  run = null;
  if (session) x.frugl_drop(session);
  session = withStrings([m.src, m.data.join("\0")], (src, data) =>
    x.frugl_new(src[0], src[1], data[0], data[1], m.seed),
  );
  if (!session) throw new Failure(text());
  x.frugl_info(session);
  run = { steps: m.steps, done: 0, start: performance.now(), sampling: 0 };
  postMessage({ type: "start", info: JSON.parse(text()) });
  snapshot(run);
  setTimeout(slice, 0, run);
}

// Posts what the model writes now, from the same prompt and seed each
// time, so that the page can show the text change as the model learns.
// Its time does not count in the training rate. If the training text was
// edited and lacks a character of the prompt, there is no snapshot.
function snapshot(r) {
  const t = performance.now();
  const status = withStrings([SNAPSHOT.prompt], (p) =>
    x.frugl_sample(session, p[0], p[1], SNAPSHOT.tokens, SNAPSHOT.temperature, SNAPSHOT.seed),
  );
  if (status === 0) {
    postMessage({ type: "snapshot", step: r.done, prompt: SNAPSHOT.prompt, text: text() });
  }
  r.sampling += performance.now() - t;
}

// Trains run r for about 50 ms and reports the losses, unless r was
// stopped or replaced.
function slice(r) {
  if (run !== r) return;
  guard(() => {
    const points = [];
    const end = performance.now() + 50;
    while (r.done < r.steps && performance.now() < end) {
      if (x.frugl_step(session) !== 0) {
        run = null;
        throw new Failure(text());
      }
      r.done++;
      const val = x.frugl_val();
      points.push([r.done, x.frugl_loss(), Number.isNaN(val) ? null : val]);
      if (r.done % SNAPSHOT_EVERY === 0 || r.done === r.steps) break;
    }
    const secs = (performance.now() - r.start - r.sampling) / 1000;
    const finished = r.done >= r.steps;
    postMessage({ type: "progress", points, rate: r.done / secs, finished });
    if (r.done % SNAPSHOT_EVERY === 0 || finished) snapshot(r);
    if (finished) run = null;
    else setTimeout(slice, 0, r);
  });
}

function sample(m) {
  if (!session) throw new Failure("train the model first");
  const status = withStrings([m.prompt], (p) =>
    x.frugl_sample(session, p[0], p[1], m.tokens, m.temperature, m.seed),
  );
  check(status);
  postMessage({ type: "sample", text: text() });
}

// Compiles a program for planning. Its plans start from nothing.
function newPlans(m) {
  if (plans) x.frugl_plans_drop(plans);
  plans = withStrings([m.src], (src) => x.frugl_plans_new(src[0], src[1]));
  if (!plans) throw new Failure(text());
}

// Plans the step for one budget and posts the plan with the time it took,
// or a failure, so that the page stops waiting either way.
function plan(m) {
  let posted = false;
  try {
    if (m.src !== undefined) newPlans(m);
    if (!plans) throw new Failure("no program to plan");
    const t = performance.now();
    const status = withStrings([m.budget], (b) => x.frugl_plans_plan(plans, b[0], b[1], m.add));
    const ms = performance.now() - t;
    check(status);
    postMessage({ type: "plan", id: m.id, plan: JSON.parse(text()), ms });
    posted = true;
  } finally {
    if (!posted) postMessage({ type: "plan", id: m.id, failed: true });
    if (plans && !warming) {
      warming = true;
      setTimeout(warm, 0);
    }
  }
}

// Makes one plan ahead of time while no request is waiting. Each call
// takes up to a few hundred milliseconds, and messages are handled
// between calls.
function warm() {
  warming = false;
  if (!plans) return;
  guard(() => {
    const status = x.frugl_plans_warm(plans);
    if (status === 1) throw new Failure(text());
    if (status === 2) {
      warming = true;
      setTimeout(warm, 0);
    }
  }, false);
}

onmessage = (e) => {
  const m = e.data;
  if (m.type === "train") guard(() => start(m));
  else if (m.type === "stop") {
    if (run) postMessage({ type: "stopped" });
    run = null;
  } else if (m.type === "sample") guard(() => sample(m));
  else if (m.type === "plan") guard(() => plan(m), false);
};

load().catch((e) => postMessage({ type: "error", message: "cannot load frugl.wasm: " + e.message }));

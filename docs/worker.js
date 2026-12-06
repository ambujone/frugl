// Runs frugl's WebAssembly module off the main thread. Training runs in
// short slices so that stop and sample messages are handled between them.

let module = null;
let x = null;
let session = 0;
let run = null;
const enc = new TextEncoder();
const dec = new TextDecoder();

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
  run = { steps: m.steps, done: 0, start: performance.now() };
  postMessage({ type: "start", info: JSON.parse(text()) });
  setTimeout(slice, 0, run);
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
    }
    const secs = (performance.now() - r.start) / 1000;
    const finished = r.done >= r.steps;
    postMessage({ type: "progress", points, rate: r.done / secs, finished });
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

// Posts the plan, or an empty one before the error of a program that
// does not compile, so that the page stops waiting either way.
function plan(m) {
  let report = "";
  try {
    const status = withStrings([m.src, m.data.join("\0"), m.budget], (src, data, budget) =>
      x.frugl_plan(src[0], src[1], data[0], data[1], budget[0], budget[1]),
    );
    check(status);
    report = text();
  } finally {
    postMessage({ type: "plan", text: report });
  }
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

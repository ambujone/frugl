// Runs frugl's WebAssembly module off the main thread. The page starts two
// of these: one trains and one plans training and generating text.
// Training runs in short slices so that stop and sample messages are
// handled between them. The planner
// makes plans ahead of time while it is idle, one at a time, so that
// later budgets are planned faster.

let module = null;
let x = null;
let session = 0;
let run = null;
let plans = 0;
// The planners of Hugging Face models, by model and shape, and their
// plans of generating text, by model, context and weights, oldest first.
let models = new Map();
let generations = new Map();
const MODELS_KEPT = 6;
// The planner that plans ahead while the worker is idle: the last one used.
let current = 0;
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
  models = new Map();
  generations = new Map();
  current = 0;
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
// `kind` tells the page which request failed.
async function guard(f, training = true, kind = null) {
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
    postMessage({ type: "error", message, stopped: training && run === null, kind });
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
  if (current === plans) current = 0;
  plans = withStrings([m.src], (src) => x.frugl_plans_new(src[0], src[1]));
  if (!plans) throw new Failure(text());
}

// Returns the planner of a Hugging Face model at one shape and LoRA rank
// and, if it is new, the program's source. The planner is made from the
// model's config.json as `frugl new` makes the program. A rank of 0 is a
// full fine-tune. The planners of the last few models and shapes are kept
// with the plans they have made.
function modelPlans(m) {
  const key = `${m.model} ${m.batch}x${m.context} ${m.lora} ${m.targets}`;
  let p = models.get(key);
  if (p) {
    models.delete(key);
    models.set(key, p);
    return [p, null];
  }
  p = withStrings([m.config, m.targets], (c, t) =>
    x.frugl_plans_new_hf(c[0], c[1], m.batch, m.context, m.lora, t[0], t[1]),
  );
  if (!p) throw new Failure(text());
  const src = text();
  keep(models, key, p, (q) => {
    if (current === q) current = 0;
    x.frugl_plans_drop(q);
  });
  return [p, src];
}

// Adds p to the kept map, dropping the oldest entry if it is full.
function keep(map, key, p, drop) {
  map.set(key, p);
  if (map.size > MODELS_KEPT) {
    const [oldest, q] = map.entries().next().value;
    map.delete(oldest);
    drop(q);
  }
}

// Returns the plan of generating text with a Hugging Face model and, if it
// is new, the program's source, as modelPlans does for training.
function generation(m) {
  const key = `${m.model} ${m.context} ${m.weights}`;
  let g = generations.get(key);
  if (g) {
    generations.delete(key);
    generations.set(key, g);
    return [g, null];
  }
  g = withStrings([m.config, m.weights], (c, w) =>
    x.frugl_generation_new_hf(c[0], c[1], m.context, w[0], w[1]),
  );
  if (!g) throw new Failure(text());
  const src = text();
  keep(generations, key, g, (q) => x.frugl_generation_drop(q));
  return [g, src];
}

// Plans generating text with a Hugging Face model for one budget and
// posts the plan with the time it took, or a failure, as plan does.
function generate(m) {
  let posted = false;
  let error = null;
  try {
    const t = performance.now();
    const [g, src] = generation(m);
    const status = withStrings([m.budget], (b) => x.frugl_generation_plan(g, b[0], b[1]));
    const ms = performance.now() - t;
    check(status);
    postMessage({ type: m.type, id: m.id, plan: JSON.parse(text()), ms, src });
    posted = true;
  } catch (e) {
    error = e.message;
    throw e;
  } finally {
    if (!posted) postMessage({ type: m.type, id: m.id, failed: true, error });
  }
}

// Plans the step for one budget and posts the plan with the time it took,
// or a failure with its message, so that the page stops waiting either
// way. A request with `config` plans a Hugging Face model. The answer has
// the type of the request.
function plan(m) {
  let posted = false;
  let error = null;
  try {
    let p = plans;
    let src = null;
    if (m.config !== undefined) {
      [p, src] = modelPlans(m);
    } else if (m.src !== undefined) {
      newPlans(m);
      p = plans;
    }
    if (!p) throw new Failure("no program to plan");
    current = p;
    const t = performance.now();
    const status = withStrings([m.budget], (b) => x.frugl_plans_plan(p, b[0], b[1], m.add));
    const ms = performance.now() - t;
    check(status);
    postMessage({ type: m.type, id: m.id, plan: JSON.parse(text()), ms, src });
    posted = true;
  } catch (e) {
    error = e.message;
    throw e;
  } finally {
    if (!posted) postMessage({ type: m.type, id: m.id, failed: true, error });
    if (current && !warming) {
      warming = true;
      setTimeout(warm, 0);
    }
  }
}

// Makes one plan ahead of time while no request is waiting. Each call
// takes up to a few hundred milliseconds and messages are handled
// between calls.
function warm() {
  warming = false;
  if (!current) return;
  guard(() => {
    const status = x.frugl_plans_warm(current);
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
  else if (m.type === "plan" || m.type === "fit") guard(() => plan(m), false, m.type);
  else if (m.type === "run") guard(() => generate(m), false, m.type);
};

load().catch((e) => postMessage({ type: "error", message: "cannot load frugl.wasm: " + e.message }));

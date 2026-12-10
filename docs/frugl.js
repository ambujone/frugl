// The page: the memory planner, training and sampling. Two workers run
// frugl's WebAssembly module: one trains and one plans.

const $ = (id) => document.getElementById(id);

// Sizes as frugl prints them, with binary units.
function fmtBytes(n) {
  if (n < 1024) return `${n} B`;
  const units = ["KiB", "MiB", "GiB", "TiB"];
  let v = n / 1024;
  let u = 0;
  while (v >= 1024 && u + 1 < units.length) {
    v /= 1024;
    u++;
  }
  return `${v.toFixed(2)} ${units[u]}`;
}

// A FLOP count with a decimal unit, as frugl prints it.
function fmtFlops(n) {
  const units = ["", "k", "M", "G", "T"];
  let v = n;
  let u = 0;
  while (v >= 1000 && u + 1 < units.length) {
    v /= 1000;
    u++;
  }
  return u ? `${v.toFixed(2)} ${units[u]}FLOP` : `${n} FLOP`;
}

// A round step between axis ticks, so that about n ticks cover span.
function tickStep(span, n) {
  const raw = span / n;
  const p = 10 ** Math.floor(Math.log10(raw));
  return [1, 2, 5, 10].map((m) => m * p).find((s) => s >= raw);
}

// Says in a verdict what is being planned, with the seconds since t0.
// Returns the function that updates the seconds. They are hidden from
// screen readers, which would read out each one.
function planningVerdict(el, text, t0) {
  el.className = "verdict";
  el.textContent = text;
  const secs = document.createElement("span");
  secs.setAttribute("aria-hidden", "true");
  el.append(secs);
  const tick = () => {
    const n = Math.round((performance.now() - t0) / 1000);
    secs.textContent = n ? ` ${n} s` : "";
  };
  tick();
  return tick;
}

// ---------------------------------------------------------------------------
// The planner.

const MODELS = {
  gpt2: {
    name: "GPT-2 124M",
    file: "gpt2.frugl",
    // The README's example that is refused and fits with int8.
    start: 1536 * 2 ** 20,
    note: "GPT-2 124M at batch 4x64 has 474.84 MiB of params and twice that in AdamW state.",
  },
  tiny: {
    name: "the tiny GPT",
    file: "tiny.frugl",
    start: 900 * 2 ** 10,
    note: "The tiny GPT's program already has an allow line for bf16 and int8.",
  },
};

let planner = null;
// Why the compiler did not load, after a second try.
let loadError = null;
let retried = false;
let model = "gpt2";
let gpt2Src = null;
let plansReady = false;
// The id of the last request and of the first request for the current
// program: answers to earlier programs are dropped.
let lastId = 0;
let modelId = 0;
let inflight = false;
let queued = false;
let needSrc = true;
let range = null;
let shown = null;
let busyTimer = 0;

function addBits() {
  return ($("allow-bf16").checked && !$("allow-bf16").disabled ? 1 : 0) |
    ($("allow-int8").checked && !$("allow-int8").disabled ? 2 : 0);
}

function budgetText(bytes) {
  return bytes % 2 ** 20 === 0 ? `${bytes / 2 ** 20}MiB` : `${bytes / 1024}KiB`;
}

function currentBudget() {
  return range ? Number($("budget").value) : MODELS[model].start;
}

// Sends the plan for the current budget, or marks it to be sent when the
// planner answers the one in flight, so that only the latest budget waits.
// A quiet request leaves the answer shown as it is until the new one comes.
function request(quiet = false) {
  if (!plansReady) {
    showSaved();
    return;
  }
  if (inflight) {
    queued = true;
    // Add it answers at once while the first plan is still being made.
    if (inflight === "quiet" && currentBudget() === SAVED_PLANS[0].budget) showSaved();
    return;
  }
  inflight = quiet ? "quiet" : true;
  queued = false;
  const m = { type: "plan", id: ++lastId, budget: budgetText(currentBudget()), add: addBits() };
  if (needSrc) {
    m.src = model === "gpt2" ? gpt2Src : $("src").value;
    needSrc = false;
  }
  clearTimeout(busyTimer);
  if (quiet) {
    // The saved answer shown is for the same budget.
  } else if ($("plan-result").hidden) {
    // Nothing is shown yet: say what is being planned and for how long.
    const tick = planningVerdict($("verdict"), `Planning ${MODELS[model].name}...`, performance.now());
    const loop = () => {
      tick();
      busyTimer = setTimeout(loop, 1000);
    };
    busyTimer = setTimeout(loop, 1000);
  } else {
    busyTimer = setTimeout(() => {
      for (const id of ["chart", "stats", "layers"]) $(id).classList.add("busy");
      busyTimer = setTimeout(() => {
        $("timing").textContent =
          "Planning. The first search of a budget can take a few seconds while the compiler " +
          "makes plans it has not made before.";
      }, 600);
    }, 120);
  }
  planner.postMessage(m);
}

// Until the compiler has loaded, the page shows its saved answer for GPT-2
// at the first budget, with the allow items chosen.
function showSaved() {
  if (model !== "gpt2" || typeof SAVED_PLANS === "undefined") {
    $("plan-result").hidden = $("fix").hidden = true;
    $("timing").textContent = "";
    if (loadError) $("verdict").textContent = "The compiler did not load: " + loadError;
    return;
  }
  const p = SAVED_PLANS[addBits()];
  if (!range) setRange(p);
  $("budget").disabled = !plansReady;
  show(p);
  $("timing").textContent = loadError
    ? `This is a saved answer. The compiler did not load, so the page cannot plan other budgets: ${loadError}. Reload to try again.`
    : plansReady
      ? "A saved answer from the compiler, which is planning it again in this page."
      : "A saved answer from the compiler, which is loading (1 MB).";
}

// Plans in the page once the compiler and the GPT-2 program have loaded.
function startPlanning() {
  if (model === "gpt2" && shown) {
    $("budget").disabled = false;
    request(true);
  } else {
    selectModel(model);
  }
}

function selectModel(name) {
  model = name;
  modelId = lastId + 1;
  range = null;
  needSrc = true;
  shown = null;
  for (const id of ["allow-bf16", "allow-int8"]) {
    $(id).checked = false;
    $(id).disabled = false;
    $(id).parentElement.title = "";
  }
  $("budget").disabled = true;
  updateBudgetLabel();
  $("model-name").textContent = MODELS[name].name;
  $("model-note").textContent = MODELS[name].note;
  $("verdict").className = "verdict";
  $("verdict").textContent = `Planning ${MODELS[name].name}...`;
  // The tiny program is planned once it has loaded.
  if (name === "tiny" && !$("src").value) return;
  request();
}

// The slider covers budgets from well below the params and optimizer
// state to a little above the plan without recomputation, in steps of a
// power of two.
function setRange(p) {
  const hi0 = p.plan.base_bytes * 1.06;
  const lo0 = p.plan.persistent * 0.6;
  const step = Math.max(1024, 2 ** Math.round(Math.log2((hi0 - lo0) / 300)));
  range = {
    min: Math.floor(lo0 / step) * step,
    max: Math.ceil(hi0 / step) * step,
    step,
  };
  const b = $("budget");
  b.min = range.min;
  b.max = range.max;
  b.step = step;
  b.value = Math.min(range.max, Math.max(range.min, MODELS[model].start));
  b.disabled = false;
  updateBudgetLabel();
}

function updateBudgetLabel() {
  const v = fmtBytes(currentBudget());
  $("budget-value").textContent = v;
  $("budget").setAttribute("aria-valuetext", v);
}

const ICON_OK =
  '<svg width="18" height="18" viewBox="0 0 18 18" aria-hidden="true"><circle cx="9" cy="9" r="8" fill="none" stroke="currentColor" stroke-width="2"/><path d="M5 9.5l2.5 2.5L13 6.5" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/></svg>';
const ICON_NO =
  '<svg width="18" height="18" viewBox="0 0 18 18" aria-hidden="true"><circle cx="9" cy="9" r="8" fill="none" stroke="currentColor" stroke-width="2"/><path d="M6 6l6 6M12 6l-6 6" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"/></svg>';

function show(p, ms) {
  shown = p;
  $("plan-result").hidden = false;
  const plan = p.plan;
  const budget = p.budget;
  const v = $("verdict");
  if (p.fits) {
    v.className = "verdict fits";
    v.innerHTML = ICON_OK;
    v.append(
      ` Fits: ${fmtBytes(plan.total)} planned, ${fmtBytes(budget - plan.total)} to spare.`,
    );
  } else {
    v.className = "verdict over";
    v.innerHTML = ICON_NO;
    v.append(
      ` Does not fit: the smallest plan is ${fmtBytes(plan.total)}, ` +
        `${fmtBytes(plan.total - budget)} over the budget.`,
    );
  }
  $("timing").textContent = `Planned in ${Math.round(ms)} ms in this page.`;
  $("chart").classList.toggle("over", !p.fits);

  drawBar(p);
  $("leg-params").textContent = fmtBytes(plan.params);
  $("leg-states").textContent = fmtBytes(plan.persistent - plan.params);
  $("leg-temp").textContent = fmtBytes(plan.transient);

  $("st-total").textContent = fmtBytes(plan.total);
  $("st-total-note").textContent = p.fits
    ? `of ${fmtBytes(plan.base_bytes)} without recomputation`
    : "the smallest plan found";
  $("st-values").textContent = plan.recomputed.toLocaleString("en");
  const extra = plan.flops - plan.base_flops;
  $("st-flops").textContent = `+${((100 * extra) / plan.base_flops).toFixed(2)}%`;
  $("st-flops-note").textContent = `${fmtFlops(extra)} more per step`;
  const low = [];
  if (plan.lowered) low.push(`${plan.lowered} values in bf16`);
  if (plan.int8_states) low.push(`${plan.int8_states} states in int8`);
  $("st-low").textContent = low.length ? (plan.int8_states && plan.lowered ? "bf16, int8" : plan.lowered ? "bf16" : "int8") : "none";
  $("st-low-note").textContent = low.length ? low.join(", ") : "everything in f32";

  drawLayers(p);
  drawFix(p);

  // Mark the allow items the program has itself.
  for (const [id, item] of [["allow-bf16", "for activations"], ["allow-int8", "for optimizer"]]) {
    const box = $(id);
    if (!box.checked && p.allow.includes(item)) {
      box.checked = true;
      box.disabled = true;
      box.parentElement.title = "The program's allow line has this.";
    }
  }

  const add = addBits();
  const lines = [];
  const file = MODELS[model].file;
  if (add) {
    const items = [];
    if (add & 1) items.push("store bf16 for activations");
    if (add & 2) items.push("store int8 for optimizer");
    lines.push(`# ${file} with \`allow ${items.join(", ")};\` added to its train block`);
  }
  lines.push(`$ frugl plan ${file} --budget ${budgetText(budget)}`);
  $("report").textContent = lines.join("\n") + "\n" + p.report.replace(/^training step/, `${file}: training step`);
}

function drawBar(p) {
  const plan = p.plan;
  const scale = range.max;
  const pct = (n) => `${(100 * n) / scale}%`;
  const parts = [
    ["params", "params", plan.params],
    ["states", "optimizer state", plan.persistent - plan.params],
    ["temp", "activations and temporaries", plan.transient],
  ];
  const track = $("track");
  track.textContent = "";
  let at = 0;
  for (const [cls, name, bytes] of parts) {
    const seg = document.createElement("div");
    seg.className = `seg ${cls}`;
    seg.tabIndex = 0;
    // A 2px gap separates touching segments.
    seg.style.left = `calc(${pct(at)} + ${at ? 1 : 0}px)`;
    seg.style.width = `calc(${pct(bytes)} - ${at ? 2 : 1}px)`;
    const share = `${((100 * bytes) / plan.total).toFixed(0)}% of the plan`;
    const label = `${name}: ${fmtBytes(bytes)}, ${share}`;
    seg.setAttribute("aria-label", label);
    seg.dataset.tip = label;
    const span = document.createElement("span");
    span.textContent = fmtBytes(bytes);
    seg.append(span);
    track.append(seg);
    at += bytes;
  }
  track.setAttribute(
    "aria-label",
    `Planned memory ${fmtBytes(plan.total)} against a budget of ${fmtBytes(p.budget)}`,
  );
  // A value is printed in its segment only where it fits.
  for (const seg of track.children) {
    const span = seg.firstChild;
    span.hidden = span.offsetWidth + 12 > seg.clientWidth;
  }

  const line = $("budget-line");
  line.hidden = false;
  const x = p.budget / scale;
  line.style.left = `${100 * x}%`;
  line.classList.toggle("right", x > 0.85);
  line.classList.toggle("left", x < 0.12);
  line.firstChild.textContent = `budget ${fmtBytes(p.budget)}`;

  const axis = $("axis");
  if (axis.dataset.scale !== String(scale)) {
    axis.dataset.scale = scale;
    axis.textContent = "";
    const unit = scale >= 2 ** 30 ? [2 ** 30, "GiB"] : scale >= 2 ** 20 ? [2 ** 20, "MiB"] : [1024, "KiB"];
    const span = scale / unit[0];
    const dt = tickStep(span, 5);
    const digits = dt < 1 ? 1 : 0;
    for (let t = 0; t <= span + 1e-9; t += dt) {
      const s = document.createElement("span");
      s.style.left = `${(100 * t) / span}%`;
      s.textContent = t === 0 ? "0" : `${t.toFixed(digits)} ${unit[1]}`;
      if (t / span > 0.92) s.className = "end";
      axis.append(s);
    }
  }
}

function drawLayers(p) {
  const strip = $("strip");
  strip.textContent = "";
  const groups = [];
  for (let l = 0; l < p.layers; l++) groups.push([l, `${l}`, `layer ${l}`]);
  groups.push([null, "outside", "outside the layers"]);
  for (const [g, short, long] of groups) {
    const every = p.plan.all.includes(g);
    const cheap = !every && p.plan.cheap.includes(g);
    const state = every ? "every op recomputed" : cheap ? "cheap ops recomputed" : "kept";
    const cell = document.createElement("div");
    cell.className = `cell${g === null ? " out" : ""}${every ? " every" : cheap ? " cheap" : ""}`;
    cell.setAttribute("role", "listitem");
    cell.setAttribute("aria-label", `${long}: ${state}`);
    cell.title = `${long}: ${state}`;
    const box = document.createElement("i");
    box.className = "box";
    cell.append(box, short);
    strip.append(cell);
  }
}

// What would make a step fit that does not, from the compiler's report.
function drawFix(p) {
  const fix = $("fix");
  if (p.fits) {
    fix.hidden = true;
    return;
  }
  fix.hidden = false;
  fix.textContent = "";
  const head = document.createElement("p");
  const list = document.createElement("ul");
  const fitting = p.more.filter((m) => m.fits);
  head.textContent = p.more.length
    ? "No plan fits. Each allow line the program does not have would give:"
    : "No plan fits, even with every allow line.";
  // What fits comes first.
  for (const m of [...p.more].sort((a, b) => b.fits - a.fits)) {
    const li = document.createElement("li");
    const code = document.createElement("code");
    code.textContent = m.allow;
    li.append(code);
    if (m.fits) {
      li.append(`: fits in ${fmtBytes(m.total)}, recomputing ${m.recompute}.`);
      const b = document.createElement("button");
      b.className = "button primary";
      b.textContent = "Add it";
      b.onclick = () => {
        if (m.allow.includes("for activations")) $("allow-bf16").checked = true;
        if (m.allow.includes("for optimizer")) $("allow-int8").checked = true;
        request();
      };
      li.append(b);
    } else {
      li.append(`: the smallest plan is ${fmtBytes(m.total)}, still over by ${fmtBytes(m.total - p.budget)}.`);
    }
    list.append(li);
  }
  fix.append(head);
  if (p.more.length) fix.append(list);
  if (!fitting.length) {
    const last = document.createElement("p");
    last.textContent = `The smallest budget that fits ${p.more.length ? "without a new allow line " : ""}is ${fmtBytes(p.plan.total)}.`;
    fix.append(last);
  }
}

function plannerMessage(e) {
  const m = e.data;
  if (m.type === "ready") {
    plansReady = true;
    if (gpt2Src !== null) startPlanning();
    fitPlan();
  } else if (m.type === "plan") {
    inflight = false;
    clearTimeout(busyTimer);
    for (const id of ["chart", "stats", "layers"]) $(id).classList.remove("busy");
    if (m.id >= modelId && !m.failed) {
      if (!range) setRange(m.plan);
      // A plan of an older budget is shown only if no newer one is queued.
      if (!queued) show(m.plan, m.ms);
    }
    if (queued) request();
  } else if (m.type === "fit") {
    fitAnswer(m);
  } else if (m.type === "run") {
    runAnswer(m);
  } else if (m.type === "error") {
    // After a trap the worker starts over, so send the program again.
    needSrc = true;
    if (!plansReady) {
      notLoaded(m.message);
      return;
    }
    if (m.kind === "fit" || m.kind === "run") return;
    $("verdict").className = "verdict";
    $("verdict").textContent = "The compiler failed: " + m.message;
  }
}

function plannerError(e) {
  if (!plansReady) {
    notLoaded(e.message || "worker.js did not load");
    return;
  }
  for (const id of ["verdict", "fit-verdict"]) {
    $(id).className = "verdict";
    $(id).textContent = "The planner failed: " + (e.message || "the worker stopped");
  }
}

function startPlanner() {
  planner = new Worker("worker.js");
  planner.onmessage = plannerMessage;
  planner.onerror = plannerError;
}

// The worker or frugl.wasm did not load. Tries once more, then neither
// planner can run and the saved answer stays.
function notLoaded(message) {
  planner.terminate();
  if (!retried) {
    retried = true;
    startPlanner();
    return;
  }
  loadError = message;
  showSaved();
  $("fit-verdict").className = "verdict";
  $("fit-verdict").textContent = "The compiler did not load: " + message;
}

$("budget").addEventListener("input", () => {
  updateBudgetLabel();
  request();
});
for (const id of ["allow-bf16", "allow-int8"]) $(id).addEventListener("change", () => request());
for (const r of document.querySelectorAll('input[name="model"]')) {
  r.addEventListener("change", () => selectModel(r.value));
}
// The tiny program is planned again when it is edited.
$("src").addEventListener("change", () => {
  if (model === "tiny") selectModel("tiny");
});

// One tooltip for the bar's segments, on hover and on keyboard focus.
function tipFor(target, x, y) {
  const tip = $("tip");
  if (!target) {
    tip.hidden = true;
    return;
  }
  tip.textContent = target.dataset.tip;
  tip.hidden = false;
  const w = tip.offsetWidth;
  tip.style.left = `${Math.max(4, Math.min(window.innerWidth - w - 4, x - w / 2))}px`;
  tip.style.top = `${y - tip.offsetHeight - 8}px`;
}
$("track").addEventListener("pointermove", (e) => {
  const seg = e.target.closest(".seg");
  tipFor(seg, e.clientX, seg ? seg.getBoundingClientRect().top : 0);
});
$("track").addEventListener("pointerleave", () => tipFor(null));
$("track").addEventListener("focusin", (e) => {
  const r = e.target.getBoundingClientRect();
  tipFor(e.target, r.left + r.width / 2, r.top);
});
$("track").addEventListener("focusout", () => tipFor(null));

// ---------------------------------------------------------------------------
// Will it fit: full fine-tunes of Hugging Face models.

// The models whose config.json `frugl new` takes as it is, from their
// Hugging Face pages.
const HF = [
  ["SmolLM2-135M", "HuggingFaceTB/SmolLM2-135M"],
  ["SmolLM2-360M", "HuggingFaceTB/SmolLM2-360M"],
  ["SmolLM2-1.7B", "HuggingFaceTB/SmolLM2-1.7B"],
  ["Qwen2.5-0.5B", "Qwen/Qwen2.5-0.5B"],
  ["Qwen2.5-1.5B", "Qwen/Qwen2.5-1.5B"],
  ["Qwen2.5-3B", "Qwen/Qwen2.5-3B"],
  ["Qwen2.5-7B", "Qwen/Qwen2.5-7B"],
  ["Llama-3.2-1B", "unsloth/Llama-3.2-1B"],
  ["Llama-3.2-3B", "unsloth/Llama-3.2-3B"],
  ["Llama-3.1-8B", "unsloth/Meta-Llama-3.1-8B"],
  ["Mistral-7B-v0.3", "mistralai/Mistral-7B-v0.3"],
];
const GIB = 2 ** 30;
const fit = {
  // The config.json of each model, by name or Hugging Face id.
  configs: new Map(),
  // The id whose config.json is being read from Hugging Face.
  fetching: null,
  // Answers by model, shape, budget and allow items.
  cache: new Map(),
  // The program `frugl new` writes, by model and shape.
  sources: new Map(),
  // The plan without a budget, by model and shape, which sets the slider.
  written: new Map(),
  lastId: 0,
  inflight: null,
  queued: false,
  timer: 0,
  // When planning began while no result was shown.
  since: null,
};

function fitShape() {
  return {
    model: $("fit-model").value,
    batch: Number($("fit-batch").value),
    context: Number($("fit-context").value),
  };
}

function fitAdd() {
  return ($("fit-bf16").checked ? 1 : 0) | ($("fit-int8").checked ? 2 : 0);
}

const shapeKey = (s) => `${s.model} ${s.batch}x${s.context}`;

function gib(n) {
  return `${(n / GIB).toFixed(2)} GiB`;
}

// What to ask the planner next: the plan without a budget for a new model
// and shape, then the plan for the budget on the slider.
function fitNext() {
  const s = fitShape();
  const key = shapeKey(s);
  if (!fit.written.has(key)) return { ...s, key, budget: "", add: 0 };
  return { ...s, key, budget: `${$("fit-budget").value}GiB`, add: fitAdd() };
}

const answerKey = (q) => `${q.key} ${q.budget} ${q.add}`;

// Asks the planner for the current choice, or shows it from the cache. A
// change while the planner works waits for its answer, so that only the
// latest choice is planned next.
function fitRequest() {
  if (!plansReady || fitMode() !== "fit") return;
  const q = fitNext();
  const config = fit.configs.get(q.model);
  if (config === undefined) return;
  const cached = fit.cache.get(answerKey(q));
  if (cached) {
    fitShow(q, cached);
    return;
  }
  if (fit.inflight) {
    fit.queued = true;
    return;
  }
  fit.inflight = q;
  fit.queued = false;
  planner.postMessage({ type: "fit", id: ++fit.lastId, config, ...q });
  clearTimeout(fit.timer);
  if ($("fit-result").hidden) {
    // Nothing is shown yet: the verdict says what is being planned. The
    // count runs on from the plan without a budget to the one with it.
    fit.since ??= performance.now();
    const tick = planningVerdict($("fit-verdict"), `Planning ${q.model} at ${q.batch}x${q.context}...`, fit.since);
    const loop = () => {
      tick();
      fit.timer = setTimeout(loop, 1000);
    };
    fit.timer = setTimeout(loop, 1000);
    return;
  }
  const t0 = performance.now();
  const tick = () => {
    const s = ((performance.now() - t0) / 1000).toFixed(0);
    $("fit-timing").textContent =
      `Planning ${q.model} at ${q.batch}x${q.context}... ${s} s. ` +
      "A budget that is too small takes longest, since the compiler must rule out every plan.";
    fit.timer = setTimeout(tick, 1000);
  };
  fit.timer = setTimeout(() => {
    $("fit-result").classList.add("busy");
    tick();
  }, 150);
}

function fitAnswer(m) {
  const q = fit.inflight;
  fit.inflight = null;
  clearTimeout(fit.timer);
  $("fit-result").classList.remove("busy");
  if (m.failed) {
    // A config that `frugl new` refuses fails the same way each time.
    let error = m.error || "unknown error";
    if (error.length > 300) error = error.slice(0, 300) + "...";
    fit.cache.set(answerKey(q), { error });
  } else {
    if (m.src) fit.sources.set(q.key, m.src);
    fit.cache.set(answerKey(q), { plan: m.plan, ms: m.ms });
    if (q.budget === "") fit.written.set(q.key, m.plan);
  }
  // The answer is shown from the cache if it is still the current choice.
  fitPlan();
}

// The slider runs from 1 GiB to a little above `total`, the step as
// written or generating text, in quarters of a GiB. It reaches at least
// 24 GiB.
function fitRange(total) {
  const b = $("fit-budget");
  const max = Math.max(24, Math.ceil((total * 1.1) / GIB));
  if (Number(b.max) !== max) {
    const v = Number(b.value);
    b.max = max;
    b.value = Math.min(v, max);
    fitBudgetLabel();
  }
  b.disabled = false;
}

function fitBudgetLabel() {
  const v = `${Number($("fit-budget").value).toFixed(2)} GiB`;
  $("fit-budget-value").textContent = v;
  $("fit-budget").setAttribute("aria-valuetext", v);
  for (const p of document.querySelectorAll(".presets button")) {
    p.setAttribute("aria-pressed", String(Number(p.dataset.gib) === Number($("fit-budget").value)));
  }
}

// Why a model has no plan, in plain words for a model that is not of a
// kind frugl takes and for a context it cannot have.
function refusal(model, error) {
  const start = `frugl cannot plan ${model}`;
  const kinds = "frugl takes Llama, Mistral, Qwen2, Qwen3 and text-only Gemma 3 models.";
  if (error.includes("the config has no `architectures`")) {
    return `${start}: its config.json does not say what kind of model it is. If this is a GGUF copy, try the id of the original model. ${kinds}`;
  }
  const arch = error.match(/^`architectures` is (\w+)\./);
  if (arch) {
    const moe = /moe|mixtral|deepseek|gptoss/i.test(arch[1]) ? "a mixture-of-experts model" : "another kind of model";
    return `${start} yet: it is ${moe} (${arch[1]}). ${kinds}`;
  }
  if (error.startsWith("`quantization_config` is set")) {
    return `${start}: its weights are already quantized. Try the id of the original model.`;
  }
  const window = error.match(/^`sliding_window` is (\d+), shorter than the context/);
  if (window) {
    return `${start} at this context: its attention has a sliding window of ${window[1]} tokens, and frugl takes contexts up to that. Pick a shorter one.`;
  }
  return `${start}: ${error}`;
}

function fitShow(q, a) {
  // An answer for the current choice replaces any planning message.
  clearTimeout(fit.timer);
  $("fit-result").classList.remove("busy");
  if (a.error) {
    fit.since = null;
    $("fit-verdict").className = "verdict";
    $("fit-verdict").textContent = refusal(q.model, a.error);
    $("fit-timing").textContent = "";
    $("fit-result").hidden = true;
    return;
  }
  const written = fit.written.get(q.key);
  if (written) fitRange(written.plan.total);
  const src = fit.sources.get(q.key);
  if (src) {
    $("fit-src").textContent = src;
    const params = src.match(/ ([0-9,]+) params\./);
    $("fit-params").textContent = params ? `, ${params[1]} params` : "";
  }
  if (q.budget === "") return;
  fit.since = null;
  $("fit-result").hidden = false;
  const p = a.plan;
  const plan = p.plan;
  const v = $("fit-verdict");
  const budget = p.budget;
  if (p.fits) {
    v.className = "verdict fits";
    v.innerHTML = ICON_OK;
    v.append(` ${q.model} fits in ${gib(budget)}: the step plans ${gib(plan.total)}.`);
  } else {
    v.className = "verdict over";
    v.innerHTML = ICON_NO;
    v.append(` ${q.model} does not fit in ${gib(budget)}: the smallest plan is ${gib(plan.total)}.`);
  }
  $("fit-timing").textContent = `Planned in ${(a.ms / 1000).toFixed(1)} s in this page.`;

  const scale = Math.max(written.plan.total, budget, plan.total);
  const pct = (n) => `${((100 * n) / scale).toFixed(2)}%`;
  $("fit-bar-plan").style.width = pct(plan.total);
  $("fit-bar-plan").classList.toggle("over", !p.fits);
  $("fit-bar-written").style.width = pct(written.plan.total);
  $("fit-plan-value").textContent = gib(plan.total);
  $("fit-written-value").textContent = gib(written.plan.total);
  for (const id of ["fit-line-plan", "fit-line-written"]) $(id).style.left = pct(budget);
  $("fit-line-plan").title = $("fit-line-written").title = `budget ${gib(budget)}`;

  $("fit-parts").textContent =
    `params ${gib(plan.params)}, optimizer state ${gib(plan.persistent - plan.params)}, ` +
    `activations and temporaries ${gib(plan.transient)}`;
  const extra = plan.flops - plan.base_flops;
  $("fit-recompute").textContent =
    plan.recompute === "nothing"
      ? "nothing"
      : `${plan.recompute}, for ${((100 * extra) / plan.base_flops).toFixed(1)}% more FLOPs`;
  const used = [];
  if (plan.lowered) used.push("store bf16 for activations");
  if (plan.int8_states) used.push("store int8 for optimizer");
  $("fit-allow").textContent = used.length ? `allow ${used.join(", ")};` : "none, everything in f32";

  const file = "model.frugl";
  const lines = [`$ frugl new config.json -o ${file} --batch ${q.batch} --context ${q.context}`];
  const add = [];
  if (q.add & 1) add.push("store bf16 for activations");
  if (q.add & 2) add.push("store int8 for optimizer");
  if (add.length) lines.push(`# with \`allow ${add.join(", ")};\` in its train block`);
  lines.push(`$ frugl plan ${file} --budget ${p.budget / GIB}GiB`);
  $("fit-report").textContent =
    lines.join("\n") + "\n" + p.report.replace(/^training step/, `${file}: training step`);
}

// Takes away the answer shown, which is for another model, shape or mode.
function clearAnswer() {
  clearTimeout(fit.timer);
  clearTimeout(gen.timer);
  fit.since = gen.since = null;
  $("fit-result").hidden = $("run-result").hidden = true;
  $("fit-timing").textContent = "";
  if (plansReady) {
    $("fit-verdict").className = "verdict";
    $("fit-verdict").textContent = "Planning...";
  }
}

function fitChanged() {
  clearAnswer();
  $("fit-src").textContent = "";
  $("run-src").textContent = "";
  $("fit-params").textContent = "";
  loadConfig();
}
for (const id of ["fit-model", "fit-batch", "fit-context"]) $(id).addEventListener("change", fitChanged);
for (const id of ["run-context", "run-weights"]) $(id).addEventListener("change", runRequest);
// A model picked from the list replaces one being read from Hugging Face.
$("fit-model").addEventListener("change", () => {
  fit.fetching = null;
  idNote("");
});
for (const id of ["fit-bf16", "fit-int8"]) $(id).addEventListener("change", fitRequest);
$("fit-budget").addEventListener("input", () => {
  fitBudgetLabel();
  fitPlan();
});
for (const p of document.querySelectorAll(".presets button")) {
  p.addEventListener("click", () => {
    $("fit-budget").value = p.dataset.gib;
    fitBudgetLabel();
    fitPlan();
  });
}

function loadConfig() {
  const name = $("fit-model").value;
  // A model typed by its Hugging Face id is named by that id.
  const source = (HF.find((h) => h[0] === name) || [name, name])[1];
  $("fit-source").href = `https://huggingface.co/${source}/blob/main/config.json`;
  $("fit-source").textContent = `${source}/config.json`;
  if (fit.configs.has(name)) {
    runContexts(fit.configs.get(name));
    fitPlan();
    return;
  }
  fetchText(`models/${name}.json`)
    .then((c) => {
      fit.configs.set(name, c);
      if ($("fit-model").value !== name) return;
      runContexts(c);
      fitPlan();
    })
    .catch((e) => {
      $("fit-verdict").textContent = "Cannot load the config: " + e.message;
    });
}

// Any model on Hugging Face, by its id. Its config.json is read from
// Hugging Face and the model joins the list as its last item.
const typed = document.createElement("option");
const HF_ID = /^\w(?:[\w.-]*\w)?\/\w(?:[\w.-]*\w)?$/;

function idNote(text, error = false) {
  $("fit-id-note").textContent = text;
  $("fit-id-note").classList.toggle("error", error);
}

function pickModel(name) {
  if (!HF.some((h) => h[0] === name)) {
    typed.value = typed.textContent = name;
    $("fit-model").append(typed);
  }
  $("fit-model").value = name;
  fitChanged();
}

// Reads a model's config.json from Hugging Face, or fails with what a
// visitor can do about it. Hugging Face answers 401 both for a gated model
// and for one that does not exist or is private. Returns the id that was
// read: for a gated model, that of unsloth's copy if there is one.
async function fetchConfig(id) {
  try {
    return { id, config: await readConfig(id), note: "" };
  } catch (e) {
    if (!e.gated) throw e;
  }
  const copy = `unsloth/${id.split("/")[1]}`;
  try {
    return { id: copy, config: await readConfig(copy), note: `${id} is gated, so the page reads ${copy}, a public copy.` };
  } catch {
    throw new Error(`${id} is gated, so this page cannot read its config.json. Try the id of a public copy.`);
  }
}

async function readConfig(id) {
  let r;
  try {
    r = await fetch(`https://huggingface.co/${id}/resolve/main/config.json`, {
      signal: AbortSignal.timeout?.(20000),
    });
    if (r.ok) return await r.text();
  } catch {
    throw new Error("Cannot reach Hugging Face. Check your connection and try again.");
  }
  const code = r.headers.get("x-error-code");
  if (code === "GatedRepo") {
    throw Object.assign(new Error(`${id} is gated.`), { gated: true });
  }
  if (code === "EntryNotFound") throw new Error(`${id} has no config.json.`);
  if ([401, 403, 404].includes(r.status)) {
    throw new Error(`Hugging Face has no public model ${id}. Check the id. Private models cannot be read here.`);
  }
  throw new Error(`Hugging Face answered ${r.status} for ${id}/config.json. Try again later.`);
}

$("fit-hf").addEventListener("submit", (e) => {
  e.preventDefault();
  const id = $("fit-id")
    .value.trim()
    .replace(/^(https?:\/\/)?(www\.)?(huggingface\.co|hf\.co)\/([^/?#]+\/[^/?#]+).*$/, "$4")
    .replace(/\/+$/, "");
  const listed = HF.find((h) => h[1].toLowerCase() === id.toLowerCase());
  fit.fetching = null;
  if (listed) {
    idNote("");
    pickModel(listed[0]);
  } else if (!HF_ID.test(id) || /--|\.\./.test(id) || id.length > 96) {
    idNote("A Hugging Face id has an owner and a name, such as Qwen/Qwen3-0.6B.", true);
  } else if (fit.configs.has(id)) {
    idNote("");
    pickModel(id);
  } else {
    fit.fetching = id;
    idNote(`Reading ${id}/config.json from Hugging Face...`);
    fetchConfig(id).then(
      (c) => {
        fit.configs.set(c.id, c.config);
        if (fit.fetching !== id) return;
        fit.fetching = null;
        idNote(c.note);
        pickModel(c.id);
      },
      (err) => {
        if (fit.fetching !== id) return;
        fit.fetching = null;
        idNote(err.message, true);
      },
    );
  }
});

for (const [name] of HF) {
  const o = document.createElement("option");
  o.value = o.textContent = name;
  $("fit-model").append(o);
}
$("fit-model").value = "SmolLM2-1.7B";
fitBudgetLabel();

// ---------------------------------------------------------------------------
// Will it run: generating text with Hugging Face models, as `frugl plan
// --sample` plans it.

const gen = {
  // Answers by model, context, weights and budget.
  cache: new Map(),
  // Why a model, context and weights cannot be planned.
  errors: new Map(),
  // The program `frugl new` writes, by model, context and weights.
  sources: new Map(),
  lastId: 0,
  inflight: null,
  queued: false,
  timer: 0,
  since: null,
};

// The contexts offered, up to the model's max_position_embeddings.
const CONTEXTS = [1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072];
const tokens = (n) => (n % 1024 ? `${n}` : `${n / 1024}K`);

const fitMode = () => document.querySelector('input[name="fit-mode"]:checked').value;

// Plans what the mode asks for.
function fitPlan() {
  if (fitMode() === "run") runRequest();
  else fitRequest();
}

// Fills the context list for a model's config.json. A context the model
// also allows stays chosen. frugl takes contexts up to the sliding window
// of Gemma 3 and Mistral models.
function runContexts(config) {
  let max = Infinity;
  try {
    const c = JSON.parse(config);
    max = c.max_position_embeddings ?? Infinity;
    if (["gemma3_text", "mistral"].includes(c.model_type)) max = Math.min(max, c.sliding_window ?? Infinity);
  } catch {
    // frugl says what is wrong with the config when it plans it.
  }
  let list = CONTEXTS.filter((n) => n <= max);
  if (!list.length) list = [max];
  const select = $("run-context");
  const old = Number(select.value) || 4096;
  select.textContent = "";
  for (const n of list) select.append(new Option(`${tokens(n)} tokens`, n));
  select.value = list.filter((n) => n <= old).pop() ?? list[0];
}

function runNext() {
  const q = {
    model: $("fit-model").value,
    context: Number($("run-context").value),
    weights: $("run-weights").value,
    budget: `${$("fit-budget").value}GiB`,
  };
  q.key = `${q.model} ${q.context} ${q.weights}`;
  return q;
}

// Asks the planner for the current choice, or shows it from the cache, as
// fitRequest does.
function runRequest() {
  if (!plansReady || fitMode() !== "run") return;
  const config = fit.configs.get($("fit-model").value);
  if (config === undefined || !$("run-context").value) return;
  const q = runNext();
  const error = gen.errors.get(q.key);
  const cached = error ? { error } : gen.cache.get(`${q.key} ${q.budget}`);
  if (cached) {
    runShow(q, cached);
    return;
  }
  if (gen.inflight) {
    gen.queued = true;
    return;
  }
  gen.inflight = q;
  gen.queued = false;
  const { key, ...m } = q;
  planner.postMessage({ type: "run", id: ++gen.lastId, config, ...m });
  clearTimeout(gen.timer);
  const what = `Planning ${q.model} at ${tokens(q.context)} tokens...`;
  if ($("run-result").hidden) {
    gen.since ??= performance.now();
    const tick = planningVerdict($("fit-verdict"), what, gen.since);
    const loop = () => {
      tick();
      gen.timer = setTimeout(loop, 1000);
    };
    gen.timer = setTimeout(loop, 1000);
    return;
  }
  const t0 = performance.now();
  const tick = () => {
    $("fit-timing").textContent = `${what} ${((performance.now() - t0) / 1000).toFixed(0)} s`;
    gen.timer = setTimeout(tick, 1000);
  };
  gen.timer = setTimeout(() => {
    $("run-result").classList.add("busy");
    tick();
  }, 150);
}

function runAnswer(m) {
  const q = gen.inflight;
  gen.inflight = null;
  clearTimeout(gen.timer);
  $("run-result").classList.remove("busy");
  if (m.failed) {
    // A model and context that frugl refuses fail the same way each time.
    let error = m.error || "unknown error";
    if (error.length > 300) error = error.slice(0, 300) + "...";
    gen.errors.set(q.key, error);
  } else {
    if (m.src) gen.sources.set(q.key, m.src);
    gen.cache.set(`${q.key} ${q.budget}`, { plan: m.plan, ms: m.ms });
  }
  fitPlan();
}

function runShow(q, a) {
  clearTimeout(gen.timer);
  $("run-result").classList.remove("busy");
  const v = $("fit-verdict");
  gen.since = null;
  if (a.error) {
    v.className = "verdict";
    v.textContent = refusal(q.model, a.error);
    $("fit-timing").textContent = "";
    $("run-result").hidden = true;
    return;
  }
  const src = gen.sources.get(q.key);
  if (src) {
    $("run-src").textContent = src;
    const params = src.match(/ ([0-9,]+) params\./);
    $("fit-params").textContent = params ? `, ${params[1]} params` : "";
  }
  const p = a.plan;
  fitRange(p.total);
  $("run-result").hidden = false;
  v.className = `verdict ${p.fits ? "fits" : "over"}`;
  v.innerHTML = p.fits ? ICON_OK : ICON_NO;
  v.append(
    ` ${q.model} ${p.fits ? "fits" : "does not fit"} in ${gib(p.budget)}: generating text plans ${fmtBytes(p.total)}.`,
  );
  const ms = a.ms < 1000 ? `${Math.max(1, Math.round(a.ms))} ms` : `${(a.ms / 1000).toFixed(1)} s`;
  $("fit-timing").textContent = `Planned in ${ms} in this page.`;

  // Alignment padding, if any, counts with the temporary buffers.
  const temp = p.transient + p.padding;
  const scale = Math.max(p.total, p.budget);
  const pct = (n) => `${((100 * n) / scale).toFixed(2)}%`;
  let at = 0;
  for (const [id, n] of [
    ["weights", p.weights],
    ["kv", p.kv],
    ["temp", temp],
  ]) {
    $(`run-bar-${id}`).style.left = pct(at);
    $(`run-bar-${id}`).style.width = pct(n);
    at += n;
  }
  $("run-line").style.left = pct(p.budget);
  $("run-line").title = `budget ${gib(p.budget)}`;
  $("run-total").textContent = fmtBytes(p.total);
  $("run-weights-value").textContent = fmtBytes(p.weights);
  $("run-kv-value").textContent = fmtBytes(p.kv);
  $("run-temp-value").textContent = fmtBytes(temp);
  $("run-lane").setAttribute(
    "aria-label",
    `Planned ${fmtBytes(p.total)}: weights ${fmtBytes(p.weights)}, KV cache ${fmtBytes(p.kv)}, ` +
      `temporary buffers ${fmtBytes(temp)}, against a budget of ${gib(p.budget)}`,
  );
  $("run-kv-note").textContent = p.no_kv
    ? "nothing: this model has no KV cache, so every token runs the whole model"
    : `${fmtBytes(p.kv / p.context)} for each of the ${p.context} tokens`;

  const file = "model.frugl";
  const budget = `${p.budget / GIB}GiB`;
  $("run-report").textContent =
    `$ frugl new config.json -o ${file} --batch 1 --context ${q.context}\n` +
    `$ frugl plan ${file} --sample --weights ${q.weights} --budget ${budget}\n` +
    (p.fits ? `${file}: ${p.report}` : `error: ${file}: ${p.report}\n`);
}

// Shows the controls of the mode and plans for it.
function fitModeChanged() {
  const run = fitMode() === "run";
  for (const e of document.querySelectorAll(".fit-only")) e.hidden = run;
  for (const e of document.querySelectorAll(".run-only")) e.hidden = !run;
  clearAnswer();
  fitPlan();
}
for (const r of document.querySelectorAll('input[name="fit-mode"]')) {
  r.addEventListener("change", fitModeChanged);
}
// A browser may restore the mode chosen before a reload.
if (fitMode() === "run") fitModeChanged();

// ---------------------------------------------------------------------------
// Training.

const worker = new Worker("worker.js");
let training = false;
let train = [];
let val = [];
let total = 0;
let samples = 0;
let loading = 2;

// Enables Train once both the module and the example have loaded.
function loaded() {
  if (--loading === 0) {
    $("train").disabled = false;
    status("Ready.");
  }
}

function status(s) {
  $("status").textContent = s;
}

function setTraining(on) {
  training = on;
  $("train").textContent = on ? "Stop" : "Train";
}

function addSnapshot(step, prompt, text) {
  const li = document.createElement("li");
  const s = document.createElement("span");
  s.className = "step";
  s.textContent = `step ${step}`;
  const code = document.createElement("code");
  const p = document.createElement("span");
  p.className = "prompt";
  p.textContent = prompt;
  // One line per snapshot: line breaks show as slashes.
  code.append(p, text.replace(/\n+/g, " / "));
  li.append(s, code);
  $("snapshots").prepend(li);
}

worker.onmessage = (e) => {
  const m = e.data;
  if (m.type === "ready") {
    loaded();
  } else if (m.type === "start") {
    const i = m.info;
    $("info").textContent =
      `${i.params.toLocaleString("en")} params, ${i.vocab} characters, batch ${i.batch[0]}x${i.batch[1]}`;
    $("sample").disabled = false;
  } else if (m.type === "snapshot") {
    if (training || m.step === total) addSnapshot(m.step, m.prompt, m.text);
  } else if (m.type === "progress") {
    if (!training) return;
    for (const [k, loss, v] of m.points) {
      if (!Number.isFinite(loss)) {
        // Every later step would give NaN too, so stop here.
        worker.postMessage({ type: "stop" });
        setTraining(false);
        status(`Stopped at step ${k}.`);
        $("error").textContent =
          `The loss at step ${k} is not a finite number, so training has stopped. ` +
          "Try a lower learning rate (lr).";
        draw();
        return;
      }
      train.push([k, loss]);
      if (v !== null) val.push([k, v]);
    }
    const last = train[train.length - 1];
    const rate = `${m.rate.toFixed(0)} steps/s`;
    if (m.finished) {
      setTraining(false);
      status(`Done: ${last[0]} steps, loss ${last[1].toFixed(3)}, ${rate}.`);
    } else if (last) {
      status(`Step ${last[0]} of ${total}, loss ${last[1].toFixed(3)}, ${rate}`);
    }
    draw();
  } else if (m.type === "stopped") {
    if (!training) return;
    setTraining(false);
    status(`Stopped at step ${train.length}.`);
  } else if (m.type === "sample") {
    $("output").textContent = $("prompt").value + m.text;
  } else if (m.type === "error") {
    $("error").textContent = m.message;
    if (loading > 0) {
      status("Could not load the demo.");
    } else if (training && m.stopped) {
      setTraining(false);
      status(train.length ? "Stopped by an error." : "Training failed.");
    }
  }
};

// The worker script did not load or threw an error that it did not report.
worker.onerror = (e) => {
  $("error").textContent = "the training thread failed: " + (e.message || "worker.js did not load");
  if (loading > 0) status("Could not load the demo.");
  else status("Failed. Reload the page.");
  setTraining(false);
  $("train").disabled = true;
  $("sample").disabled = true;
};

$("train").onclick = () => {
  if (training) {
    worker.postMessage({ type: "stop" });
    return;
  }
  total = Math.min(100000, Math.max(1, Math.floor(Number($("steps").value)) || 1));
  $("steps").value = total;
  train = [];
  val = [];
  $("error").textContent = "";
  $("output").textContent = "";
  $("info").textContent = "";
  $("snapshots").textContent = "";
  $("sample").disabled = true;
  setTraining(true);
  status("Compiling...");
  draw();
  worker.postMessage({
    type: "train",
    src: $("src").value,
    data: [$("data").value, $("val").value],
    steps: total,
    seed: Math.max(0, Math.floor(Number($("seed").value)) || 0) >>> 0,
  });
};

$("sample").onclick = () => {
  $("error").textContent = "";
  worker.postMessage({
    type: "sample",
    prompt: $("prompt").value,
    tokens: Math.max(1, Math.floor(Number($("length").value)) || 1),
    temperature: Number($("temperature").value),
    seed: samples++,
  });
};

$("temperature").oninput = () => {
  $("temperature-value").textContent = Number($("temperature").value).toFixed(2);
};

function draw() {
  const c = $("plot");
  const dpr = window.devicePixelRatio || 1;
  const w = c.clientWidth;
  const h = c.clientHeight;
  if (c.width !== w * dpr || c.height !== h * dpr) {
    c.width = w * dpr;
    c.height = h * dpr;
  }
  const g = c.getContext("2d");
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.clearRect(0, 0, w, h);
  const css = getComputedStyle(document.documentElement);
  const color = (name) => css.getPropertyValue(name).trim();
  const left = 44, right = 12, top = 12, bottom = 28;
  const all = train.concat(val).map((p) => p[1]);
  let lo = all.length ? Math.min(...all) : 1;
  let hi = all.length ? Math.max(...all) : 4;
  lo = Math.floor(lo * 2) / 2;
  hi = Math.max(lo + 1, Math.ceil(hi * 2) / 2);
  const xs = (k) => left + ((w - left - right) * k) / Math.max(total, 1);
  const ys = (v) => top + ((h - top - bottom) * (hi - v)) / (hi - lo);

  g.font = "11px ui-monospace, Menlo, monospace";
  g.fillStyle = color("--muted");
  g.strokeStyle = color("--line");
  g.lineWidth = 1;
  g.textAlign = "right";
  g.textBaseline = "middle";
  for (let v = lo; v <= hi + 1e-9; v += 0.5) {
    g.beginPath();
    g.moveTo(left, ys(v));
    g.lineTo(w - right, ys(v));
    g.stroke();
    g.fillText(v.toFixed(1), left - 6, ys(v));
  }
  g.textAlign = "center";
  g.textBaseline = "top";
  const dx = Math.max(1, tickStep(Math.max(total, 1), 5));
  for (let k = 0; k <= total; k += dx) g.fillText(String(k), xs(k), h - bottom + 8);

  const line = (pts, stroke, width) => {
    if (!pts.length) return;
    g.strokeStyle = stroke;
    g.lineWidth = width;
    g.lineJoin = "round";
    g.lineCap = "round";
    g.beginPath();
    pts.forEach(([k, v], i) => (i ? g.lineTo(xs(k), ys(v)) : g.moveTo(xs(k), ys(v))));
    g.stroke();
  };
  line(train, color("--s1"), 1);
  line(val, color("--s2"), 2);
  for (const [k, v] of val) {
    g.beginPath();
    g.arc(xs(k), ys(v), 4, 0, 2 * Math.PI);
    g.fillStyle = color("--s2");
    g.strokeStyle = color("--panel");
    g.lineWidth = 2;
    g.fill();
    g.stroke();
  }
}

window.addEventListener("resize", () => {
  draw();
  if (shown) drawBar(shown);
});

const fetchText = (f) =>
  fetch(f).then((r) => (r.ok ? r.text() : Promise.reject(new Error(`${f}: ${r.status}`))));

Promise.all(["tiny/tiny.frugl", "tiny/rhymes.txt", "tiny/rhymes_val.txt"].map(fetchText))
  .then(([src, data, v]) => {
    $("src").value = src;
    $("data").value = data;
    $("val").value = v;
    loaded();
    if (model === "tiny") selectModel("tiny");
  })
  .catch((e) => {
    $("error").textContent = "cannot load the example: " + e.message;
    status("Could not load the demo.");
  });

fetchText("gpt2/gpt2.frugl")
  .then((src) => {
    gpt2Src = src;
    $("gpt2-src").textContent = src;
    if (plansReady) startPlanning();
  })
  .catch((e) => {
    $("timing").textContent = "This is a saved answer. The GPT-2 program did not load: " + e.message;
  });

$("model-note").textContent = MODELS[model].note;
draw();
showSaved();
startPlanner();
loadConfig();

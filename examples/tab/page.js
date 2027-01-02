import { about, create, remove } from "./model.js";
import { tokenizer } from "./tokenizer.js";

const $ = (id) => document.getElementById(id);
const size = (bytes) => (bytes < 1e9 ? `${Math.max(1, Math.round(bytes / 1e6))} MB` : `${(bytes / 1e9).toFixed(1)} GB`);
const say = (text) => void ($("state").textContent = text);
const MOST = 40, STOP = new Error("It stopped. What has come stays here.");

// What a visit has to know of the last one: the text, the start of the
// sentence, the steps to add, the step to reach, the answers, whether it was
// still learning and the numbers of the run.
let work = { text: "", ask: "", add: 0, goal: 0, on: false, run: undefined };
function store(mode, use) {
  return new Promise((done, fail) => {
    const open = indexedDB.open(`frugl-tab ${location.pathname}`, 1);
    open.onupgradeneeded = () => open.result.createObjectStore("work");
    open.onerror = () => fail(open.error);
    open.onsuccess = () => {
      const request = use(open.result.transaction("work", mode).objectStore("work"));
      request.onsuccess = () => (open.result.close(), done(request.result));
      request.onerror = () => fail(request.error);
    };
  });
}
const note = (more) => store("readwrite", (s) => s.put(Object.assign(work, more), "work"));

// start.py on this computer knows the free disk and the memory of the browser.
const computer = async () => {
  if (!["localhost", "127.0.0.1"].includes(location.hostname)) return {};
  return fetch("computer").then((r) => (r.ok ? r.json() : {})).catch(() => ({}));
};

// The numbers of a run, without its text.
async function begun() {
  const { weights, memory } = await about(), adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
  const { vendor, architecture, device, description } = adapter.info ?? {}, before = (await computer()).memory;
  return {
    began: new Date().toISOString(), browser: navigator.userAgent, chip: { vendor, architecture, device, description },
    weights_bytes: weights, copied: { bytes: 0, seconds: 0 },
    memory: { step_by_the_plan: memory, browser_before: before ?? null, browser_most: before ?? null }, steps: [],
  };
}

// Looks at the memory of the browser every few seconds while `what` runs, and once at its end.
async function watched(what) {
  const look = async () => {
    const { memory } = await computer(), m = work.run.memory;
    if (memory) m.browser_most = Math.max(m.browser_most ?? 0, memory);
  };
  const timer = setInterval(look, 5000);
  try {
    await what();
    await look();
  } finally {
    clearInterval(timer);
  }
}

// Moves the bar on, or back and forth while nobody knows how far it is.
const bar = (done, all) => {
  $("bar").hidden = false;
  if (all) Object.assign($("bar"), { max: all, value: done });
  else $("bar").removeAttribute("value");
};

// Rows of the text for the model, one after the other. A short text comes
// again until it fills a row.
function rowsOf(tokens, length) {
  while (tokens.length < length) tokens = tokens.concat(tokens);
  const rows = [];
  for (let at = 0; at + 1 < tokens.length; at += length - 1)
    rows.push(tokens.slice(Math.min(at, tokens.length - length)).slice(0, length));
  return rows;
}

let model, words, coming;
// The token that ends a text, in Qwen and in Llama 3.
const ends = () => ["<|endoftext|>", "<|end_of_text|>"].map(words.special).filter((t) => t !== undefined);
function asked() {
  const tokens = words.encode(work.ask);
  if (tokens.length < model.context) return tokens;
  throw new Error(`The start of the sentence has ${tokens.length} tokens and the model reads ${model.context}: write a shorter one.`);
}

async function load() {
  if (model) return;
  const from = performance.now(), { held } = await about();
  let last;
  const progress = (done, all) => {
    last = [done - held, performance.now() - from];
    const left = (all - done) / (last[0] / last[1]) / 60e3;
    bar(done, all);
    say(`${size(done)} of ${size(all)} are here, ${Math.floor(100 * done / all)}%. ${Number.isFinite(left) ? `About ${Math.ceil(left)} min are left. ` : ""}You can close the page and come back.`);
  };
  coming = new AbortController();
  say("It loads the model. If the browser asks whether this page may keep data, allow it.");
  words ??= tokenizer(await (await fetch(new URL("model.tokenizer.json", import.meta.url))).json());
  try {
    model = await create({ progress, signal: coming.signal });
  } finally {
    coming = undefined;
    $("bar").hidden = true;
    if (last && work.run) {
      work.run.copied.bytes += last[0], work.run.copied.seconds += last[1] / 1e3;
      await note({});
    }
    takes();
  }
}

async function answer(id) {
  say("It writes");
  const tokens = asked(), all = [], most = Math.min(MOST, model.context - tokens.length);
  work[id] = work.ask;
  await model.answer(tokens, most, ends(), (token) => {
    all.push(token);
    work[id] = work.ask + words.decode(all);
    say(`It writes, ${all.length} of at most ${most} tokens`);
    show();
  });
  await note({});
}

async function learn() {
  if (!work.run) await note({ run: await begun() });
  await load();
  bar();
  // Another text starts from the model as it came.
  if (work.fresh) {
    await model.load();
    work.run.steps = [];
    await note({ fresh: false });
  }
  if (work.add) await note({ add: 0, goal: model.steps + work.add });
  asked();
  const rows = rowsOf([...words.encode(work.text), ...ends()], model.context + 1);
  if (!model.steps && !work.before) await answer("before");
  if (work.on && model.steps < work.goal) say(`Step ${model.steps + 1} of ${work.goal} runs`);
  await watched(async () => {
    while (work.on && model.steps < work.goal) {
      const from = performance.now();
      let disk;
      const loss = await model.train(rows, 1, (step, loss, reading) => (disk = reading));
      work.run.steps.push({ step: model.steps, loss, seconds: (performance.now() - from) / 1e3, seconds_at_the_disk: disk });
      await note({});
      const left = Math.ceil((work.goal - model.steps) * (performance.now() - from) / 60e3);
      if (work.on) say(`${model.steps} of ${work.goal} steps, about ${left} min are left. Then it goes on with the sentence. Its loss is ${loss.toFixed(2)}. You can close the page and come back.`);
    }
  });
  if (model.steps) await answer("after");
  const losses = work.run.steps.map((s) => s.loss.toFixed(2));
  say(model.steps ? `It learned your text in ${model.steps} steps.${losses.length ? ` Its loss went from ${losses[0]} to ${losses.at(-1)}.` : ""}` : "It stopped.");
  await note({ on: false });
}

// One thing at a time. What goes wrong is on the page and Learn tries again.
async function run(what) {
  $("go").disabled = $("try").disabled = $("save").disabled = true;
  $("stop").hidden = $("forget").hidden = false;
  try {
    await what();
  } catch (e) {
    say(e.name === "AbortError" ? "The graphics chip stopped. What it learned up to the last step is kept: press Learn to go on." : e.name === "LossError" ? "The model cannot learn this text: its loss is not a number. Press Learn with another text." : e.message);
    model?.close();
    model = undefined;
  }
  $("stop").hidden = $("bar").hidden = true;
  show();
  $("go").disabled = $("try").disabled = $("save").disabled = false;
}

function show() {
  for (const id of ["before", "after"]) {
    $(id).textContent = work[id] ?? "";
    $(id).parentElement.hidden = !work[id];
  }
  for (const id of ["save", "try", "numbers"]) $(id).hidden = !work.run?.steps.length;
}

$("file").onchange = async () => $("text").value = (await $("file").files[0]?.text()) ?? $("text").value;
const sentence = () => $("ask").value.trim() || $("text").value.trim().split(/\s+/).slice(0, 4).join(" ").slice(0, 40);
$("go").onclick = async () => {
  const text = $("text").value.trim(), ask = sentence(), add = Math.max(1, Math.round($("steps").value));
  if (text.length < 20) return say("Write a longer text first.");
  const fresh = text !== work.text;
  if (fresh && work.run?.steps.length && !confirm("This is another text. The model forgets what it learned from the last one. Go on?")) return;
  // The first answer is that of the model as it came, to the same sentence.
  const old = fresh ? { before: "", after: "" } : ask !== work.ask ? { before: "" } : {};
  await note({ text, ask, add, steps: add, on: true, fresh: fresh || work.fresh, ...old });
  show();
  run(learn);
};
$("try").onclick = async () => {
  const ask = sentence();
  await note({ ask, ...(ask === work.ask ? {} : { before: "" }) });
  run(async () => {
    await load();
    await answer("after");
    say("");
  });
};
$("stop").onclick = async () => {
  say("It stops after this step.");
  coming?.abort(STOP);
  await note({ on: false });
};
const download = (name, data) => {
  const link = Object.assign(document.createElement("a"), { href: URL.createObjectURL(new Blob([data])), download: name });
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 60e3);
};
$("save").onclick = () => run(async () => {
  await load();
  const { file, config } = await model.adapter();
  download("adapter_model.safetensors", file);
  if (config) {
    // start.py knows the name of the model, which PEFT needs to load the file onto it.
    const { model: name = null } = await fetch("state").then((r) => (r.ok ? r.json() : {})).catch(() => ({}));
    const all = JSON.parse(config);
    all.base_model_name_or_path ??= name;
    download("adapter_config.json", JSON.stringify(all, null, 2));
  }
  say("Saved.");
});
$("numbers").onclick = () => download("frugl-tab-result.json", JSON.stringify(work.run, null, 2));
$("forget").onclick = async () => {
  try {
    coming?.abort(STOP);
    model?.close();
    await remove();
    await store("readwrite", (s) => s.delete("work"));
    location.reload();
  } catch (e) {
    say(e.message);
  }
};

// Says what the model takes. The button names what comes when it is pressed.
async function takes() {
  const { weights, held, memory, missing } = await about();
  const needs = `${size(memory)} of memory for the model`, more = weights - held;
  $("takes").textContent = more
    ? `The model takes ${size(weights)} of your disk and ${needs}. ${held ? `${size(held)} are here already.` : "It comes once, when you press the button, and stays."} That takes ${Math.ceil(more / 12.5e6 / 60)} min at 100 Mbit/s.`
    : `The model is here, in ${size(weights)} of your disk. It learns in ${needs}.`;
  $("go").textContent = more ? `Download ${size(more)} and learn` : "Learn";
  $("forget").hidden = !held;
  return { more, missing };
}

try {
  const { more, missing } = await takes();
  if (missing) throw new Error(missing);
  const { free } = await computer();
  if (more > free) throw new Error(`The model needs ${size(more)} of free disk and this computer has ${size(free)}: free some of it and load this page again.`);
  work = (await store("readonly", (s) => s.get("work"))) ?? work;
  $("text").value = work.text, $("ask").value = work.ask, $("steps").value = work.steps ?? $("steps").value;
  show();
  $("go").disabled = false;
  if (work.on) run(learn);
} catch (e) {
  say(e.message);
}

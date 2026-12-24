"use strict";
{
const $ = (id) => document.getElementById(id);
const token = document.querySelector("meta[name=token]").content;
// The last state of the server.
let now = null;
// Whether the user closed the last run to start another one.
let closed = false;
// Whether the page asks if a stopped run keeps what it learned.
let asking = false;
// Whether the user looked for a model. Until then the page suggests some.
let searched = false;

function el(tag, props, ...kids) {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...kids);
  return node;
}

/** Asks the server. The token shows that the request comes from this page. With `each` the answer is text that comes a piece at a time. */
async function ask(path, { each, ...options } = {}) {
  let answer;
  try {
    answer = await fetch(path, { ...options, headers: { "X-Frugl-Token": token } });
  } catch {
    throw Object.assign(new Error("frugl app has stopped. Start it again with the command frugl app."), { gone: true });
  }
  if (each && answer.ok) return readStream(answer.body, each);
  const body = await answer.json();
  const { code, message } = body.error || {};
  if (code === "context_length_exceeded") throw new Error("This chat is too long for the model. Start over.");
  if (!answer.ok) throw Object.assign(new Error(message || body.error), { status: answer.status });
  return body;
}

/** Gives `each` the pieces of text in a stream of OpenAI's chat completions API. */
async function readStream(body, each) {
  const reader = body.pipeThrough(new TextDecoderStream()).getReader();
  for (let rest = "";;) {
    const { done, value } = await reader.read().catch(() => ({ done: true }));
    if (done) throw new Error("The answer ended early. Ask again.");
    const events = (rest + value).split("\n\n");
    rest = events.pop();
    for (const event of events) {
      const data = event.replace(/^data: /, "");
      if (data === "[DONE]") return;
      const choice = JSON.parse(data).choices?.[0];
      if (choice?.delta.content) each(choice.delta.content);
      if (choice?.finish_reason === "length") each(" ...");
    }
  }
}

const running = () => ["download", "prepare", "train", "test"].includes(now.run?.phase);
const saving = () => [now.run?.saved, now.run?.ollama].some((copy) => copy?.phase === "working");

/** The model to train next. While a run goes on it is the model of that run. */
function choice() {
  const models = now.models;
  return models.find((m) => m.id === now.pick) || models.find((m) => m.fits);
}

function showModels() {
  const models = now.models;
  const busy = running();
  const chosen = choice()?.id;
  // A model that the user found goes when another one takes its place.
  for (const card of [...$("found").querySelectorAll(".model")]) {
    if (!models.some((m) => m.id === card.id)) card.remove();
  }
  $("words").disabled = $("search").disabled = busy;
  for (const b of $("hits-all").querySelectorAll("button")) b.disabled = busy;
  for (const m of models) {
    let card = document.getElementById(m.id);
    if (!card) {
      const input = el("input", { type: "radio", name: "model", value: m.id });
      input.addEventListener("change", () => pick(m.id));
      card = el("label", { id: m.id }, input,
        el("b", {}, m.name, el("span")), el("p", {}, m.about), el("p"));
      if (m.found) card.append(el("p", { className: "links" }));
      $(m.found ? "found" : "models").append(card);
    }
    const [input, title, about, room, links] = card.children;
    about.textContent = m.about;
    input.checked = m.id === chosen;
    input.disabled = busy || m.fits === false;
    card.className = m.fits === false ? "model off" : "model";
    title.lastChild.textContent = m.downloaded ? "on this computer" : m.size && m.size + " download";
    room.className = m.fits === null ? "room" : m.fits ? "room yes" : "room no";
    room.textContent = m.room;
    if (links) showLinks(links, m, busy);
  }
}

/** What to do next with a model that the user found: its page, where to get a token and the original of a copy. */
function showLinks(box, m, busy) {
  const key = [m.page, m.tokens, m.base, busy].join(" ");
  if (box.dataset.key === key) return;
  box.dataset.key = key;
  const link = (text, href) => el("a", { href, target: "_blank", rel: "noreferrer" }, text);
  box.replaceChildren(...(m.page ? [link("Its page on Hugging Face", m.page)] : []));
  if (m.tokens) box.append(link("Make an access token", m.tokens));
  if (m.base) {
    const b = el("button", { className: "button", type: "button", disabled: busy }, "Check " + m.base);
    b.addEventListener("click", () => look(m.base));
    box.prepend(b);
  }
}

/** Picks a model to train next. The server keeps the pick, so it is still there after the page loads again. */
async function pick(id) {
  now.pick = id;
  show();
  try {
    await ask("/api/pick", { method: "POST", body: JSON.stringify({ model: id }) });
    await refresh();
  } catch (e) {
    showFindBad(e.message);
  }
}

/** Checks a model of Hugging Face and picks it if it can train here. */
async function look(id) {
  searched = true;
  $("words").value = id;
  $("hits").hidden = true;
  showFindBad("");
  await pick(id);
  $("found").scrollIntoView({ block: "nearest" });
}

function showFindBad(text) {
  $("find-bad").textContent = text;
  $("find-bad").hidden = !text;
}

/** Lists models of Hugging Face to check. Each one is checked only when the user picks it. */
function showHits(what, hits) {
  $("hits-what").textContent = what;
  $("hits-all").replaceChildren(...hits.map((h) => {
    const more = [h.size, h.gated && "needs a license"].filter(Boolean).join(", ");
    const b = el("button", { className: "hit", type: "button" }, el("b", {}, h.id), el("span", {}, more));
    b.addEventListener("click", () => look(h.id));
    return el("li", {}, b);
  }));
  $("hits").hidden = false;
}

/** Lists a few models until the user looks for one. */
function suggest() {
  if (searched || !now.suggested || $("hits-all").children.length) return;
  showHits("Many people use these small ones. We have not tested them with this page. Press one to see if it can train here.", now.suggested);
}

$("find").addEventListener("submit", async (e) => {
  e.preventDefault();
  const words = $("words").value;
  searched = true;
  showFindBad("");
  $("search").disabled = true;
  $("search").textContent = "Searching";
  try {
    const found = await ask("/api/search", { method: "POST", body: JSON.stringify({ words }) });
    if (found.id) await look(found.id);
    else if (found.hits.length) showHits("Press one to see if it can train here. The most downloaded come first.", found.hits);
    else showHits("Nothing found. Try fewer words or another spelling.", []);
  } catch (e) {
    $("hits").hidden = true;
    showFindBad(e.message);
  }
  $("search").textContent = "Search";
  $("search").disabled = running();
});

const count = (n, one, more) => n.toLocaleString("en-US") + " " + (n === 1 ? one : more);

function showExamples() {
  const e = now.examples;
  $("given").hidden = !e;
  if (!e) return;
  let text = "Read " + count(e.train + e.kept, "example", "examples") + " from " + e.name + ". "
    + "The model learns from " + e.train + ". The other " + e.kept + " are kept aside as a test.";
  if (e.repeated) text += " " + count(e.repeated, "row was", "rows were") + " there more than once and " + (e.repeated === 1 ? "is" : "are") + " used once.";
  if ($("given-text").textContent === text) return;
  $("given-text").textContent = text;
  $("preview").replaceChildren(...e.preview.map(([q, a]) => el("div", {}, el("dt", {}, q), el("dd", {}, a))));
}

// The server takes 32 MB in one request.
const LARGEST = 32e6;

/** Sends examples to the server, which checks them and says what is wrong. */
async function give(path, body, name) {
  $("file-bad").hidden = true;
  try {
    now = await ask(path, { method: "POST", body });
    show();
  } catch (e) {
    showBad(name, e.message.split("\n"));
  }
}

function showBad(name, lines) {
  const left = now.examples ? " You still have " + now.examples.name + " below." : "";
  $("file-bad").replaceChildren(el("b", {}, "frugl cannot use " + name + " yet." + left), ...lines.map((line) => el("p", {}, line)));
  $("file-bad").hidden = false;
}

function giveFile(file) {
  if (!file) return;
  if (file.size > LARGEST) {
    return showBad(file.name, ["The file is larger than 32 MB. Use a part of it."]);
  }
  give("/api/examples", new Blob([file.name.replace(/\s/g, " "), "\n", file]), file.name);
}

$("file").addEventListener("change", (e) => { giveFile(e.target.files[0]); e.target.value = ""; });
const own = document.querySelectorAll("[data-own]");
for (const b of own) {
  b.addEventListener("click", () => give("/api/own-example", JSON.stringify({ example: b.dataset.own }), "the example"));
}
// A file that misses the box would otherwise replace the page.
for (const type of ["dragover", "dragleave", "drop"]) {
  document.addEventListener(type, (e) => {
    e.preventDefault();
    $("drop").classList.toggle("over", type === "dragover");
    if (type === "drop") giveFile(e.dataTransfer.files[0]);
  });
}

function time(seconds) {
  if (seconds < 60) return Math.max(1, Math.round(seconds)) + " s";
  const minutes = Math.round(seconds / 60);
  return minutes < 60 ? minutes + " min" : Math.floor(minutes / 60) + " h " + minutes % 60 + " min";
}

// What frugl cannot do with some models, which the page says before the training and not after it.
const NOT_OLLAMA = "frugl cannot write this kind of model for Ollama yet. You can talk to it here and in a terminal.";

function showReady() {
  const m = choice(), e = now.examples;
  $("go").disabled = !(m?.fits && e && now.cc);
  let plan = "Pick a model and give it examples first.";
  if (m?.fits === null) plan = "frugl still checks if " + m.name + " can train here.";
  else if (m && e) {
    plan = m.name + " learns from " + count(e.train, "example", "examples") + ". ";
    plan += m.downloaded ? "It is on this computer already." : "First frugl downloads " + m.size + " from Hugging Face.";
    if (m.gguf === false) plan += " " + NOT_OLLAMA;
  } else if (m) plan = "Give it examples first. Then you can train " + m.name + ".";
  $("plan").textContent = plan;
}

function showRun() {
  const r = now.run, busy = running(), here = r && !closed;
  $("ready").hidden = here;
  $("run").hidden = !here;
  for (const input of [$("file"), ...own]) input.disabled = busy;
  if (!here) {
    $("saved").hidden = true;
    return showReady();
  }
  const started = r.step > 0, last = r.step === r.steps;
  const states = {
    download: ["Downloading " + r.name + " (" + r.size + ")", "It stays on this computer, so this happens once."],
    prepare: ["Getting ready", ""],
    train: !started ? ["Getting ready", "frugl builds the program that trains this model. The first time takes longer."]
      : last || r.keep ? ["Saving what it learned", ""]
      : ["Training " + r.name, "You can close this page and come back. Keep the computer awake and the terminal window open."],
    test: ["Saved. Now it answers the questions kept aside", "It answers each one twice: as it was before the training and as it is now."],
    done: [last ? "Done. " + r.name + " learned from the examples." : "Stopped after " + r.step + " of " + r.steps + " steps. It kept what it learned.", ""],
    stopped: ["Stopped. This run kept nothing.", "Your examples are still here."],
    failed: ["This did not work.", r.error],
  };
  const [title, more] = states[r.phase];
  if ($("state").textContent !== title) $("state").textContent = title;
  $("state-more").textContent = more;
  $("state-more").className = r.phase === "failed" ? "bad" : "muted";
  $("state-ollama").hidden = !busy || r.gguf !== false;
  $("state-ollama").textContent = NOT_OLLAMA;
  const part = r.phase === "download" ? r.have : r.step / r.steps;
  $("progress").hidden = !busy;
  $("bar").style.width = 100 * part + "%";
  $("progress").setAttribute("aria-valuenow", Math.round(100 * part));
  // The curve is for the wait. After it the answers say more.
  const place = $(r.phase === "done" ? "went" : "live");
  if ($("curve").parentElement !== place) place.append($("curve"));
  $("curve").hidden = !r.loss.length && !r.kept.length;
  $("step").textContent = r.step + " of " + r.steps;
  $("progress-now").hidden = !busy;
  $("left").textContent = r.left === null ? "..." : time(r.left);
  $("note").hidden = !r.note;
  $("note").textContent = r.note;
  $("saved").hidden = r.phase !== "done";
  $("saved-dir").textContent = r.dir;
  // Before the first step there is nothing to keep.
  asking &&= r.phase === "train" && !last && !r.keep;
  $("ask").hidden = !asking;
  $("stop").hidden = !busy || asking || (r.keep && r.phase === "train" && !r.waits);
  $("stop").textContent = r.phase === "test" ? "Skip the test" : "Stop";
  showResult(r);
  showChat(r);
  showSaved(r);
  $("again").hidden = busy || saving();
  draw(r);
}

// The chat with the trained model, the folder of its run and whether an answer is on its way.
let chat = [], chatDir = null, waiting = false;

function showChat(r) {
  if (chatDir !== r.dir) {
    [chat, chatDir] = [[], r.dir];
    $("say-more").textContent = "";
  }
  $("talk").hidden = !chat.length;
  $("over").hidden = !chat.length || waiting;
  $("send").disabled = waiting || saving();
  const box = $("talk");
  while (box.children.length > chat.length) box.lastChild.remove();
  chat.forEach((m, i) => {
    const line = box.children[i] || box.appendChild(el("p"));
    line.className = m.role;
    if (line.textContent !== m.content) line.textContent = m.content;
  });
}

$("say").addEventListener("submit", async (e) => {
  e.preventDefault();
  const words = $("message").value.trim(), r = now.run;
  if (!words || waiting) return;
  const asked = [...chat, { role: "user", content: words }];
  const reply = { role: "assistant", content: "" };
  const mine = chat = [...asked, reply];
  waiting = true;
  $("message").value = "";
  $("say-more").textContent = asked.length === 1 ? "The first answer takes longer. The model has to start." : "";
  showChat(r);
  const each = (text) => {
    $("say-more").textContent = "";
    reply.content += text;
    showChat(now.run);
    $("talk").scrollTop = $("talk").scrollHeight;
  };
  try {
    await ask("/api/chat", { method: "POST", body: JSON.stringify({ messages: asked }), each });
    $("say-more").textContent = reply.content ? "" : "The model answered with nothing.";
  } catch (error) {
    // The message goes back to where it was typed.
    if (chat === mine) chat = asked.slice(0, -1);
    $("message").value ||= words;
    $("say-more").textContent = error.message;
  }
  waiting = false;
  showChat(now.run);
});
$("over").addEventListener("click", () => {
  chat = [];
  showChat(now.run);
  $("message").focus();
});

// The folder of the run that the name of the copies is for, and why the server did not take the name.
let nameDir = null, saveBad = "";

/** The copies of the model that the user asked for: where each one is and the lines that talk to it. */
function showSaved(r) {
  if (nameDir !== r.dir && r.save_as) {
    [nameDir, saveBad] = [r.dir, ""];
    $("name").value = r.save_as;
  }
  const copy = r.saved, mine = r.ollama, bad = saveBad || copy?.error || mine?.error;
  $("keep-how").textContent = "Save the model to a folder of its own. Then it works without this page. "
    + (r.gguf === false ? NOT_OLLAMA : "Or use it in Ollama. That is a free program that runs models on your own computer.");
  $("name").disabled = $("save-go").disabled = $("ollama-go").disabled = saving();
  $("save-go").textContent = copy?.phase === "working" ? "Saving" : "Save to a folder";
  $("ollama-go").textContent = mine?.phase === "working" ? "Getting it ready" : "Use it in Ollama";
  $("ollama-go").hidden = r.gguf === false;
  $("save-bad").hidden = !bad;
  $("save-bad").textContent = bad;
  $("folder").hidden = copy?.phase !== "done";
  $("folder-dir").textContent = copy?.dir;
  $("folder-chat").textContent = copy?.command;
  const texts = {
    done: ["The model is in Ollama now.", "To talk to it open a terminal (PowerShell on Windows) and paste this line:"],
    missing: ["frugl found no Ollama on this computer, so it only wrote the file.", "Get Ollama first. Then open a terminal (PowerShell on Windows) and paste these lines:"],
    stopped: ["Ollama is on this computer but it is not running, so frugl only wrote the file.", "Start Ollama first. Then open a terminal (PowerShell on Windows) and paste these lines:"],
  }[mine?.phase];
  $("in-ollama").hidden = !texts;
  if (!texts) return;
  if ($("ollama-what").textContent !== texts[0]) $("ollama-what").textContent = texts[0];
  $("ollama-what").className = mine.phase === "done" ? "good" : "";
  $("ollama-get").hidden = mine.phase !== "missing";
  $("ollama-then").textContent = texts[1];
  $("ollama-run").textContent = mine.command;
  $("ollama-dir").textContent = mine.dir;
}

/** Asks the server for something that it does with the saved model. */
async function askSave(path, body) {
  saveBad = "";
  try {
    now = await ask(path, { method: "POST", body: JSON.stringify(body) });
  } catch (e) {
    saveBad = e.message;
  }
  show();
  refresh();
}

$("save").addEventListener("submit", (e) => {
  e.preventDefault();
  // A name that needs no quotes in a terminal.
  const name = $("name").value.toLowerCase().replace(/[^a-z0-9._-]+/g, "-").replace(/^[^a-z0-9]+|-+$/g, "");
  $("name").value = name;
  askSave("/api/save", { name, ollama: e.submitter?.id === "ollama-go" });
});
$("folder-show").addEventListener("click", () => askSave("/api/show", {}));

// Whether the page lists all the answers of the test, and how many it lists at first.
let all = false;
const FIRST = 3;

/** What the training changed: a score if answers are right or wrong, or else the error on the examples kept aside. */
function showResult(r) {
  const score = r.compare?.score, first = r.kept[0], last = r.kept.at(-1);
  $("result").hidden = r.phase !== "done" || !(r.compare || r.kept.length > 1);
  if ($("result").hidden) return;
  let before, after, when = "after", more, why = "";
  if (score) {
    $("result-what").textContent = "Right answers to " + score.of + " questions it has not seen";
    [before, after] = [score.before, score.after].map((n) => n + " of " + score.of);
    more = "Right means the same answer as yours. Capitals do not count. Always answering \"" + score.common + "\" would get " + score.always + ". ";
    if (score.after <= score.before) more += "This run did not help. Give it more examples or try a larger model.";
    else if (score.after <= score.always) more += "The model is no better than that yet. Give it more examples or try a larger model.";
    // Without this a low number before looks like a broken model.
    const words = (text) => text.trim().split(/\s+/).length;
    const longest = Math.max(...r.compare.rows.map((a) => words(a.right)));
    const sentences = r.compare.rows.filter((a) => !a.beforeRight && words(a.before) > longest).length;
    if (2 * sentences > score.of) {
      why = "Before the training it mostly answered in sentences and only the same answer counts as right. That is why the first number is "
        + (score.before ? "low." : "0.");
    }
  } else if (r.kept.length > 1) {
    $("result-what").textContent = "Error on examples it has not seen";
    // More digits only where one would show no change.
    const digits = [1, 2].find((n) => first[1].toFixed(n) !== last[1].toFixed(n)) || 2;
    [before, after] = [first[1].toFixed(digits), last[1].toFixed(digits)];
    if (last[0] !== r.step) when = "at step " + last[0];
    more = last[1] < first[1]
      ? "Lower is better. This says how far its answers are from yours."
      : "Lower is better, so this run did not help. Give it more examples or try a larger model.";
  }
  $("result-why").hidden = !why;
  $("result-why").textContent = why;
  document.querySelector(".result").hidden = before === undefined;
  $("before").textContent = before;
  $("after").textContent = after;
  $("after-what").textContent = when;
  $("result-more").textContent = more;
  showAnswers(r);
}

/** The first questions kept aside, each with the two answers of the model and the right one. */
function showAnswers(r) {
  const c = r.compare;
  $("compare").hidden = !c;
  if (!c) return;
  $("all").hidden = all || c.rows.length <= FIRST;
  $("compare-more").textContent = "The model did not learn from these. They come in the order of the file."
    + (c.few ? " There are too few of them for a score." : "");
  $("all").textContent = "Show all " + c.rows.length;
  const rows = all ? c.rows : c.rows.slice(0, FIRST);
  const key = r.dir + rows.length;
  if ($("answers").dataset.key === key) return;
  $("answers").dataset.key = key;
  const reply = (name, text, right) => el("div", {}, el("dt", {}, name),
    el("dd", { className: right === null ? "" : right ? "right" : "wrong" }, text || "(no answer)",
      ...(right === null ? [] : [el("span", { className: "hide" }, right ? " (right)" : " (wrong)")])));
  $("answers").replaceChildren(...rows.map((a) => el("article", {}, el("p", {}, a.question),
    el("dl", {}, reply("Before", a.before, a.beforeRight), reply("After", a.after, a.afterRight), reply("Your answer", a.right, null)))));
}

/** The error at each step: a line for the examples it learns from and dots for those kept aside. */
function draw(r) {
  const c = $("plot"), ratio = devicePixelRatio || 1, w = c.clientWidth, h = c.clientHeight;
  if (!w) return;
  c.width = w * ratio;
  c.height = h * ratio;
  const g = c.getContext("2d");
  g.scale(ratio, ratio);
  const color = (name) => getComputedStyle(c).getPropertyValue(name);
  const left = 34, bottom = h - 26;
  const highest = Math.max(1, ...r.loss.map((p) => p[1]), ...r.kept.map((p) => p[1]));
  const unit = [0.5, 1, 2, 5, 10, 20].find((u) => highest / u <= 5) || highest / 4;
  const top = Math.ceil(highest / unit) * unit;
  const x = (step) => left + (w - left - 8) * step / r.steps, y = (v) => bottom - (bottom - 10) * v / top;
  g.font = "13px system-ui, sans-serif";
  g.textBaseline = "middle";
  for (let v = 0; v <= top + 1e-9; v += unit) {
    g.strokeStyle = color(v ? "--line" : "--axis");
    g.beginPath(); g.moveTo(left, y(v)); g.lineTo(w, y(v)); g.stroke();
    g.fillStyle = color("--muted");
    g.fillText(+v.toFixed(1), 0, y(v));
  }
  g.fillText("step 0", left, h - 8);
  g.textAlign = "right";
  g.fillText(r.steps, w, h - 8);
  const line = (points, style, width) => {
    g.strokeStyle = color(style);
    g.lineWidth = width;
    g.lineJoin = "round";
    g.beginPath();
    for (const [step, v] of points) g.lineTo(x(step), y(v));
    g.stroke();
  };
  // Each step reads other examples, so the error jumps. The thick line is its average.
  let mean = 0, weight = 0;
  const smooth = r.loss.map(([step, v]) => {
    mean = 0.85 * mean + 0.15 * v;
    weight = 0.85 * weight + 0.15;
    return [step, mean / weight];
  });
  $("loss").textContent = smooth.length ? smooth.at(-1)[1].toFixed(2) : "...";
  line(r.loss, "--soft", 1.5);
  line(smooth, "--s2", 3);
  g.fillStyle = color("--s1");
  for (const [step, v] of r.kept) {
    g.beginPath(); g.arc(x(step), y(v), 5, 0, 7); g.fill();
  }
}

$("go").addEventListener("click", async () => {
  $("go").disabled = true;
  $("go-bad").hidden = true;
  try {
    now = await ask("/api/train", { method: "POST", body: JSON.stringify({ model: choice().id }) });
    closed = all = false;
    show();
    $("train").scrollIntoView({ block: "start" });
  } catch (e) {
    $("go-bad").textContent = e.message;
    $("go-bad").hidden = false;
    $("go").disabled = false;
  }
});
async function stop(keep) {
  asking = false;
  now = await ask("/api/stop", { method: "POST", body: JSON.stringify({ keep }) }).catch(() => now);
  show();
}
$("stop").addEventListener("click", () => {
  if (now.run.phase !== "train" || !now.run.step || now.run.waits) return stop(false);
  asking = true;
  show();
  $("keep").focus();
});
$("keep").addEventListener("click", () => stop(true));
$("throw").addEventListener("click", () => stop(false));
$("on").addEventListener("click", () => {
  asking = false;
  show();
});
$("all").addEventListener("click", () => {
  all = true;
  show();
});
$("again").addEventListener("click", () => {
  closed = true;
  show();
});
for (const b of document.querySelectorAll("[data-copy]")) {
  b.addEventListener("click", async () => {
    const text = $(b.dataset.copy);
    try {
      await navigator.clipboard.writeText(text.textContent);
      b.textContent = "Copied";
    } catch {
      getSelection().selectAllChildren(text);
      b.textContent = "Selected";
    }
    setTimeout(() => { b.textContent = "Copy"; }, 2000);
  });
}
$("went").addEventListener("toggle", () => now.run && draw(now.run));
addEventListener("resize", () => now?.run && !closed && draw(now.run));

function showAlert(error) {
  const box = $("alert");
  box.hidden = !error && now.cc;
  if (error) box.textContent = error;
  else if (!now.cc) {
    const command = {
      macos: "xcode-select --install",
      windows: "winget install MartinStorsjo.LLVM-MinGW.UCRT",
    }[now.os] ?? "sudo apt install build-essential";
    // Only a new terminal on Windows knows where the compiler is.
    const then = now.os === "windows"
      ? "When it is done close all terminals, open a new one and start frugl app again."
      : "When it is done load this page again.";
    box.replaceChildren("frugl needs a C compiler and this computer does not have one yet. Open a terminal, paste ",
      el("code", {}, command), " and press Enter. " + then);
  }
}

function show() {
  showAlert();
  suggest();
  showModels();
  showExamples();
  showRun();
  $("dir").textContent = now.dir;
}

let timer;
async function refresh() {
  clearTimeout(timer);
  let wait = 1000;
  try {
    now = await ask("/api/state");
    show();
    if (!now.models.some((m) => m.checking) && !running() && !saving()) wait = 4000;
  } catch (e) {
    // frugl app was started again, so this page has an old token.
    if (e.status === 403) return location.reload();
    showAlert(e.message);
    wait = 3000;
  }
  clearTimeout(timer);
  timer = setTimeout(refresh, wait);
}
refresh();
}

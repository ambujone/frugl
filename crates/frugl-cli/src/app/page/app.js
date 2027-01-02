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
    throw Object.assign(new Error("frugl has stopped. Open it again the way you opened it before. Then this page goes on by itself."), { gone: true });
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
  let text = "Read " + count(e.train + e.kept, "row", "rows") + " from " + e.name + ". "
    + "The AI learns from " + e.train + ". The other " + e.kept + " are kept aside to test it.";
  const key = JSON.stringify(e);
  if ($("given").dataset.key === key) return;
  $("given").dataset.key = key;
  $("given-text").textContent = text;
  $("notes").replaceChildren(...e.notes.map((note) => el("li", {}, note)));
  // The table shows its rows itself.
  $("preview").replaceChildren(...(now.table ? [] : e.preview).map(([q, a]) => el("div", {}, el("dt", {}, q), el("dd", {}, a))));
}

const quoted = (names) => names.map((n) => "\"" + n + "\"").join(" and ").replace(/ and (?=.* and )/g, ", ");

/** The first rows of the table of the user. A click on a column says that the model has to fill it in. */
function showTable() {
  const t = now.table;
  $("table").hidden = !t;
  if (!t) return;
  const busy = running(), key = JSON.stringify([t, busy]);
  if ($("table").dataset.key === key) return;
  $("table").dataset.key = key;
  const chosen = t.answer !== null, reads = quoted(t.question.map((c) => t.columns[c]));
  $("table-what").textContent = chosen ? "The AI reads " + reads + " and fills in " + quoted([t.columns[t.answer]]) + "."
    : "Click the column that the AI should learn to fill in.";
  $("table-how").textContent = !chosen ? "It is the one that you fill in by hand, such as the category of each row. The AI learns it from the rows that have it. Your file stays as it is."
    : (t.asked ? "Press Read on another column to add it or to take it out."
      : reads + " has the most text. Press Read on another column to use that one.") + " Click a name to fill in that column.";
  const kind = (c) => c === t.answer ? "fills" : t.question.includes(c) ? "reads" : "";
  const at = document.activeElement?.dataset.at;
  $("heads").replaceChildren(el("tr", {}, ...t.columns.map((name, c) => {
    const fill = el("button", { type: "button", className: "name", disabled: busy }, name);
    fill.dataset.at = "fill" + c;
    fill.setAttribute("aria-pressed", c === t.answer);
    fill.addEventListener("click", () => fillIn(c));
    const read = el("button", { type: "button", className: "read", disabled: busy }, "Read");
    read.dataset.at = "read" + c;
    read.setAttribute("aria-pressed", t.question.includes(c));
    read.setAttribute("aria-label", "Read " + name);
    read.addEventListener("click", () => readToo(c));
    return el("th", { scope: "col", className: kind(c) }, fill, !chosen ? "" : c === t.answer ? el("span", { className: "read" }, "Fill in") : read);
  })));
  $("cells").replaceChildren(...t.rows.map((row) => el("tr", {}, ...row.map((text, c) => {
    const cell = el("td", { className: kind(c) }, el("span", {}, text));
    if (!busy) cell.addEventListener("click", () => fillIn(c));
    return cell;
  }))));
  // The buttons are new, so the one that was pressed gets the focus back.
  if (at) $("heads").querySelector("[data-at=" + at + "]")?.focus({ preventScroll: true });
  const turn = el("button", { type: "button", className: "link", disabled: busy }, t.named ? "No, line " + t.first + " is a row like the others" : "No, line " + t.first + " has the names");
  turn.addEventListener("click", () => choose({ named: !t.named }));
  $("table-more").replaceChildren("These are the first " + t.rows.length + " of " + count(t.of, "row", "rows") + ". Line " + t.first
    + (t.named ? " has the names of the columns. " : " counts as a row, so the columns have numbers. "), turn);
  $("table-bad").hidden = !t.problems.length;
  $("table-bad").replaceChildren(el("b", {}, "The AI cannot learn from these columns yet."), ...t.problems.map((line) => el("p", {}, line)));
}

/** Tells the server the columns, or if the first line has their names. */
async function choose(what) {
  try {
    now = await ask("/api/columns", { method: "POST", body: JSON.stringify(what) });
    show();
  } catch (e) {
    showBad(now.table.name, [e.message]);
  }
}

/** Without a question the server takes the column with the most text. */
const columns = (question, answer) => choose({ question: question.length ? question : null, answer });

function fillIn(c) {
  const t = now.table;
  columns(t.asked ? t.question.filter((q) => q !== c) : [], c);
}

/** The first press takes the place of what frugl chose. The next ones add a column or take it out. */
function readToo(c) {
  const t = now.table;
  if (!t.asked) return columns([c], t.answer);
  columns(t.question.includes(c) ? t.question.filter((q) => q !== c) : [...t.question, c], t.answer);
}

// The server takes 32 MB in one request.
const LARGEST = 32e6;

/** Sends examples to the server, which checks them and says what is wrong. */
async function give(path, body, name) {
  $("file-bad").hidden = true;
  try {
    now = await ask(path, { method: "POST", body });
    show();
    // A chosen column may be far to the right in a wide table.
    const chosen = $("heads").querySelector(".fills") || $("heads").querySelector(".reads");
    if (now.table && chosen) $("sheet").scrollLeft = chosen.offsetLeft - 16;
  } catch (e) {
    showBad(name, e.message.split("\n"));
  }
}

function showBad(name, lines) {
  const kept = now.table || now.examples, left = kept ? " You still have " + kept.name + " below." : "";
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

/** How large a download is and how long it takes at 50 and at 10 megabits a second. */
function download(bytes) {
  const minutes = (speed) => Math.max(1, Math.round(bytes * 8 / speed / 6e7));
  const [fast, slow] = [minutes(50), minutes(10)];
  return "It has " + Math.round(bytes / 1e6) + " MB. That takes " + (fast === slow ? "about " + fast : fast + " to " + slow)
    + (slow === 1 ? " minute" : " minutes") + " on most home connections.";
}

// When the download began and how much was there then, for the time that it still takes.
let from = null;

function downloadLeft(r) {
  const t = performance.now() / 1000;
  if (from?.dir !== r.dir) from = { dir: r.dir, t, have: r.have };
  if (from.last !== r.have) [from.last, from.since] = [r.have, t];
  const got = r.have - from.have, took = t - from.t;
  from.stuck = t - from.since > 15;
  return from.stuck ? null : got > 0 && took > 3 ? (1 - r.have) * took / got : null;
}

// Whether the page asked for the first model by itself.
let looked = false;

function showReady() {
  const m = choice(), e = now.examples, first = now.models[0];
  // Nothing goes to the internet before there are rows to learn from.
  if (e && !m && !looked) {
    looked = true;
    pick(first.id);
  }
  $("try").hidden = !(e && !m && first.trouble);
  $("go").hidden = !$("try").hidden;
  $("go").disabled = !(m?.fits && e);
  let plan = "Choose a spreadsheet or try one of ours first.";
  if (e && m?.fits === null) plan = "frugl still checks if " + m.name + " fits on this computer.";
  else if (m && e) {
    plan = "An AI that can already read, " + m.name + ", learns your column from " + count(e.train, "row", "rows") + ". ";
    plan += m.downloaded ? "It is on this computer already."
      : "First frugl gets it from the internet, once. " + download(m.bytes);
    plan += " How long the learning takes shows after its first steps.";
    if (m.gguf === false) plan += " " + NOT_OLLAMA;
  } else if (e && first.trouble) plan = first.trouble;
  else if (e && first.fits === null) plan = "frugl asks huggingface.co how large the AI is.";
  else if (e) plan = "No AI here fits in the memory of this computer. Close other programs and open frugl again.";
  else if (now.table) plan = "First click the column that the AI should learn. It is in the table above.";
  $("plan").textContent = plan;
  $("back").hidden = now.run?.phase !== "done";
}

function showRun() {
  const r = now.run, busy = running(), here = r && !closed;
  $("ready").hidden = $("give").hidden = here;
  $("run").hidden = !here;
  for (const input of [$("file"), ...own]) input.disabled = busy;
  if (!here) {
    $("saved").hidden = true;
    return showReady();
  }
  const started = r.step > 0, last = r.step === r.steps || r.phase === "done" && !r.keep;
  const states = {
    download: ["Getting an AI that can already read from the internet (" + r.size + ")", "It stays on this computer, so this happens once."],
    prepare: ["Getting ready", ""],
    train: !started ? ["Getting ready", "The first time takes longer."]
      : last || r.keep ? ["Saving what it learned", ""]
      : ["It learns from your rows", "You can do something else meanwhile. " + (now.clicked ? "If you close this page open frugl again to come back. " : "")
        + "If the computer goes to sleep the learning goes on when it wakes up."],
    test: ["It learned. Now it answers the rows kept aside", "It answers each one twice: as it was before and as it is now. Your AI is saved already."],
    done: ["Your AI is ready", (last ? "It learned from " : "You stopped it early. It kept what it learned from ") + r.examples + "."],
    stopped: ["Stopped. This time it kept nothing.", "Your spreadsheet is still here."],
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
  $("curve").hidden = !r.loss.length && !r.kept.length;
  const left = r.phase === "download" ? downloadLeft(r) : r.left;
  if (r.phase === "download" && from.stuck) $("state-more").textContent = "Nothing came for a while. Is this computer online? It goes on by itself once it is.";
  $("step").textContent = Math.floor(100 * part) + "%";
  $("progress-now").hidden = !(r.phase === "download" || r.phase === "train" && started && !last && !r.keep);
  $("left").textContent = left === null ? "..." : time(left);
  $("note").hidden = !r.note;
  $("note").textContent = r.note;
  $("saved").hidden = r.phase !== "done";
  $("saved-dir").textContent = r.dir;
  // Before the first step there is nothing to keep.
  asking &&= r.phase === "train" && !last && !r.keep;
  $("ask").hidden = !asking;
  $("stop").hidden = !busy || asking || (r.keep && r.phase === "train" && !r.waits);
  $("stop").textContent = r.phase === "test" ? "Skip this" : "Stop";
  $("again").textContent = r.phase === "done" ? "Teach it again or teach another one" : "Try again";
  showResult(r);
  showChat(r);
  showWhole(r);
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
    $("talk-title").textContent = r.asks.length ? "Try it on a new row" : "Talk to it here";
    $("send").textContent = r.asks.length ? "Fill in" : "Send";
    $("fill-what").textContent = "";
    $("message").hidden = $("message").disabled = r.asks.length > 0;
    $("asks").hidden = !r.asks.length;
    $("asks").replaceChildren(...r.asks.map((name) => el("label", {}, name, el("input", { type: "text", autocomplete: "off" }))));
  }
  $("talk").hidden = !chat.length;
  $("over").hidden = !chat.length || waiting;
  $("send").disabled = waiting || saving();
  const box = $("talk");
  while (box.children.length > chat.length) box.lastChild.remove();
  chat.forEach((m, i) => {
    const line = box.children[i] || box.appendChild(el("p"));
    line.className = m.role;
    const text = m.role === "assistant" && m.content && r.asks.length && r.fills ? r.fills + ": " + m.content : m.content;
    if (line.textContent !== text) line.textContent = text;
  });
}

$("say").addEventListener("submit", async (e) => {
  e.preventDefault();
  const r = now.run, fields = [...$("asks").querySelectorAll("input")], typed = fields.map((f) => f.value.trim());
  // The model learned several columns with their names.
  const words = r.asks.length > 1 ? r.asks.map((name, i) => typed[i] && name + ": " + typed[i]).filter(Boolean).join("\n")
    : r.asks.length ? typed[0] : $("message").value.trim();
  if (!words || waiting) return;
  const before = chat, first = !before.length;
  // Each row stands alone, as in the table.
  const asked = [...(r.asks.length ? [] : chat), { role: "user", content: words }];
  const reply = { role: "assistant", content: "" };
  const mine = chat = [...before, asked.at(-1), reply];
  waiting = true;
  $("message").value = "";
  fields.forEach((f) => { f.value = ""; });
  $("say-more").textContent = first ? "The first answer takes longer. The AI has to start." : "";
  showChat(r);
  const each = (text) => {
    $("say-more").textContent = "";
    reply.content += text;
    showChat(now.run);
    $("talk").scrollTop = $("talk").scrollHeight;
  };
  try {
    await ask("/api/chat", { method: "POST", body: JSON.stringify({ messages: asked }), each });
    $("say-more").textContent = reply.content ? "" : "The AI answered with nothing.";
  } catch (error) {
    // The message goes back to where it was typed.
    if (chat === mine) chat = before;
    if (r.asks.length) fields.forEach((f, i) => { f.value ||= typed[i]; });
    else $("message").value ||= words;
    $("say-more").textContent = error.message;
  }
  waiting = false;
  showChat(now.run);
});
$("over").addEventListener("click", () => {
  chat = [];
  showChat(now.run);
  (now.run.asks.length ? $("asks").querySelector("input") : $("message")).focus();
});

// Whether a whole table is being filled in.
let filling = false;

/** A whole table: the one that the AI learned from or another one. */
function showWhole(r) {
  $("whole").hidden = !r.asks.length || !r.fills;
  if ($("whole").hidden) return;
  $("whole-how").textContent = "It writes the " + r.fills + " in the rows where that cell is empty. You get a copy of your file with these cells filled in. Its last column says what the AI did. The column "
    + quoted(r.asks) + " has to be there.";
  $("fill-given").hidden = !r.given;
  const busy = filling || r.filling;
  $("fill-given").textContent = busy ? "Filling in" : "Fill in " + r.given;
  $("fill-given").disabled = $("fill-file").disabled = busy || waiting || saving();
}

// A page that is closed or loaded again does not get the file.
addEventListener("beforeunload", (e) => { if (filling) e.preventDefault(); });

/** Without a `file` it is the one that the AI learned from. */
async function fillWhole(name, file) {
  filling = true;
  $("fill-what").className = "";
  $("fill-what").textContent = "Your AI fills in " + name + ". Many rows take a few minutes.";
  show();
  try {
    const answer = await fetch("/api/fill", { method: "POST", headers: { "X-Frugl-Token": token }, body: new Blob(file ? [name.replace(/\s/g, " "), "\n", file] : ["\n"]) });
    if (!answer.ok) throw new Error((await answer.json()).error);
    const [, start, end] = name.match(/^(.*?)(\.(?:xlsx|xlsm|csv|tsv)|\.\w+|)$/i);
    const to = start + " filled in" + (/^\.(xls|csv|tsv)/i.test(end) ? end : ".csv"), link = el("a", { href: URL.createObjectURL(await answer.blob()), download: to });
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 60000);
    $("fill-what").className = "good";
    now = await ask("/api/state");
    const { filled, other } = now.run, rows = (n) => n + (n === 1 ? " row" : " rows");
    $("fill-what").textContent = "Done. " + (filled ? "It filled in " + rows(filled) + ". The last column says \"filled in\" there. Look at some of them: a row that is unlike yours can get a wrong answer." : "No cell was empty, so it filled in nothing.")
      + (other ? " In " + rows(other) + " it would write something else than you did. Look at the last column." : "")
      + " \"" + to + "\" is with your downloads.";
    if (now.run.notes) $("fill-what").append(" " + now.run.notes);
  } catch (e) {
    $("fill-what").className = "bad";
    $("fill-what").textContent = e.message;
  }
  filling = false;
  show();
}
$("fill-given").addEventListener("click", () => fillWhole(now.run.given));
$("fill-file").addEventListener("change", (e) => {
  const file = e.target.files[0];
  e.target.value = "";
  if (file) fillWhole(file.name, file);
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
  $("keep-how").textContent = "Save your AI to a folder of its own. Then it works without this page. "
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
const MORE = "Give it more rows or start from a larger AI.";

/** What the training changed: a score if answers are right or wrong, or else the error on the examples kept aside. */
function showResult(r) {
  const score = r.compare?.score, first = r.kept[0], last = r.kept.at(-1);
  $("result").hidden = r.phase !== "done" || !(r.compare || r.kept.length > 1);
  if ($("result").hidden) return;
  let before, after, when = "now", more, why = "";
  if (score) {
    $("result-what").textContent = "Right answers on " + score.of + " rows it has not seen";
    [before, after] = [score.before, score.after].map((n) => n + " of " + score.of);
    more = "Right means the same answer as yours. Capitals do not count. To compare: the word \"" + score.common + "\" in every row would get " + score.always + " right. ";
    if (score.after <= score.before) more += "This did not help. " + MORE;
    else if (score.after <= score.always) more += "The AI is no better than that yet. " + MORE;
    // Without this a low number before looks like a broken model.
    const words = (text) => text.trim().split(/\s+/).length;
    const longest = Math.max(...r.compare.rows.map((a) => words(a.right)));
    const sentences = r.compare.rows.filter((a) => !a.beforeRight && words(a.before) > longest).length;
    if (2 * sentences > score.of) {
      why = "Before it learned it mostly answered in sentences and only the same answer counts as right. That is why the first number is "
        + (score.before ? "low." : "0.");
    }
  } else if (r.compare?.few) {
    const rows = r.compare.rows;
    $("result-what").textContent = "A first look: the same answer as yours on " + rows.filter((a) => a.afterRight).length + " of " + rows.length + " rows it has not seen";
    more = "So few rows do not say much. Give it more rows to know how often it is right.";
  } else if (r.kept.length > 1) {
    $("result-what").textContent = "Error on examples it has not seen";
    // More digits only where one would show no change.
    const digits = [1, 2].find((n) => first[1].toFixed(n) !== last[1].toFixed(n)) || 2;
    [before, after] = [first[1].toFixed(digits), last[1].toFixed(digits)];
    if (last[0] !== r.step) when = "at step " + last[0];
    more = last[1] < first[1]
      ? "Lower is better. This says how far its answers are from yours."
      : "Lower is better, so this did not help. " + MORE;
  }
  const untested = r.compare?.untested || [];
  if (untested.length && untested.length <= 5) more += " None of these rows was " + untested.map((u) => "\"" + u + "\"").join(" or ") + ", so look at those answers yourself.";
  $("result-why").hidden = !why;
  $("result-why").textContent = why;
  document.querySelector(".result").hidden = more === undefined;
  document.querySelector(".result .three").hidden = before === undefined;
  $("before").textContent = before;
  $("after").textContent = after;
  $("after-what").textContent = when;
  $("result-more").textContent = more;
  showAnswers(r);
}

/** The first questions kept aside, each with the two answers of the model and the right one. */
function showAnswers(r) {
  const c = r.compare, labels = c && (c.score || c.few);
  $("compare").hidden = !c;
  if (!c) return;
  $("all").hidden = all || c.rows.length <= FIRST;
  $("compare-more").textContent = "It did not learn from these. " + (!labels ? "They come in the order of the file." : c.rows.every((a) => a.afterRight) ? "" : "Those that it still gets wrong come first.");
  $("all").textContent = "Show all " + c.rows.length;
  // The wrong ones say more, so they come first.
  const sorted = labels ? [...c.rows].sort((a, b) => a.afterRight - b.afterRight) : c.rows;
  const rows = all ? sorted : sorted.slice(0, FIRST);
  const key = r.dir + rows.length;
  if ($("answers").dataset.key === key) return;
  $("answers").dataset.key = key;
  const reply = (name, text, right) => el("div", {}, el("dt", {}, name),
    el("dd", { className: right === null ? "" : right ? "right" : "wrong" }, text || "(no answer)",
      ...(right === null ? [] : [el("span", { className: "hide" }, right ? " (right)" : " (wrong)")])));
  $("answers").replaceChildren(...rows.map((a) => el("article", {}, el("p", {}, a.question),
    // Beside a single word the sentences from before look like a fault.
    el("dl", {}, labels ? "" : reply("Before it learned", a.before, a.beforeRight), reply(labels ? "The AI" : "Now", a.after, a.afterRight), reply("Your answer", a.right, null)))));
}

/** The error at each step: a line for the examples it learns from and dots for those kept aside. */
function draw(r) {
  $("loss").textContent = r.kept.length ? r.kept.at(-1)[1].toFixed(2) : "...";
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
  line(r.loss, "--soft", 1.5);
  line(smooth, "--s2", 3);
  g.fillStyle = color("--s1");
  for (const [step, v] of r.kept) {
    g.beginPath(); g.arc(x(step), y(v), 5, 0, 7); g.fill();
  }
}

$("try").addEventListener("click", () => pick(now.models[0].id));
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
  $("give").scrollIntoView({ block: "start" });
});
$("back").addEventListener("click", () => {
  closed = false;
  show();
});
$("quit").addEventListener("click", async () => {
  if ((running() || saving() || filling || now.run?.filling) && !confirm("Your AI is not ready yet. Stop all the same?")) return;
  clearTimeout(timer);
  await ask("/api/quit", { method: "POST" }).catch(() => {});
  clearTimeout(timer);
  document.querySelector("main").replaceChildren(el("p", { className: "alert", role: "alert" }, "frugl has stopped and nothing of it runs any more. You can close this page. What you taught is still there when you open frugl again."));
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
  box.hidden = !error;
  if (error) box.textContent = error;
}

function show() {
  showAlert();
  suggest();
  showModels();
  showTable();
  showExamples();
  showRun();
  $("dir").textContent = now.dir;
  $("running").textContent = now.clicked ? "frugl runs on this computer and only this computer can open this page. When you close the page frugl stops by itself after five minutes."
    : "frugl runs on this computer and only this computer can open this page.";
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

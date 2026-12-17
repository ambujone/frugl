"use strict";
{
const $ = (id) => document.getElementById(id);
const token = document.querySelector("meta[name=token]").content;
// The last state of the server.
let now = null;
// The model that the user picked. Until then it is the first that fits.
let picked = null;

function el(tag, props, ...kids) {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...kids);
  return node;
}

/** Asks the server. The token shows that the request comes from this page. */
async function ask(path, options = {}) {
  let answer;
  try {
    answer = await fetch(path, { ...options, headers: { "X-Frugl-Token": token } });
  } catch {
    throw Object.assign(new Error("frugl app has stopped. Start it again with the command frugl app."), { gone: true });
  }
  const body = await answer.json();
  if (!answer.ok) throw Object.assign(new Error(body.error), { status: answer.status });
  return body;
}

function showModels() {
  const models = now.models;
  if (!models.some((m) => m.id === picked && m.fits !== false)) picked = null;
  const chosen = picked || models.find((m) => m.fits)?.id;
  const box = $("models");
  for (const m of models) {
    let card = document.getElementById(m.id);
    if (!card) {
      const input = el("input", { type: "radio", name: "model", value: m.id });
      input.addEventListener("change", () => { picked = m.id; show(); });
      card = el("label", { id: m.id }, input,
        el("b", {}, m.name, el("span")), el("p", {}, m.about), el("p"));
      box.append(card);
    }
    const [input, title, , room] = card.children;
    input.checked = m.id === chosen;
    input.disabled = m.fits === false;
    card.className = m.fits === false ? "model off" : "model";
    title.lastChild.textContent = m.downloaded ? "on this computer" : m.size + " download";
    room.className = m.fits === null ? "room" : m.fits ? "room yes" : "room no";
    room.textContent = m.room;
  }
}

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
$("own").addEventListener("click", () => give("/api/own-example", "", "the example"));
// A file that misses the box would otherwise replace the page.
for (const type of ["dragover", "dragleave", "drop"]) {
  document.addEventListener(type, (e) => {
    e.preventDefault();
    $("drop").classList.toggle("over", type === "dragover");
    if (type === "drop") giveFile(e.dataTransfer.files[0]);
  });
}

function showAlert(error) {
  const box = $("alert");
  box.hidden = !error && now.cc;
  if (error) box.textContent = error;
  else if (!now.cc) {
    const command = now.mac ? "xcode-select --install" : "sudo apt install build-essential";
    box.replaceChildren("frugl needs a C compiler and this computer does not have one yet. Open a terminal, paste ",
      el("code", {}, command), " and press Enter. When it is done load this page again.");
  }
}

function show() {
  showAlert();
  showModels();
  showExamples();
  $("dir").textContent = now.dir;
}

async function refresh() {
  let wait = 1000;
  try {
    now = await ask("/api/state");
    show();
    if (now.models.every((m) => m.fits !== null)) wait = 4000;
  } catch (e) {
    // frugl app was started again, so this page has an old token.
    if (e.status === 403) return location.reload();
    showAlert(e.message);
    wait = 3000;
  }
  setTimeout(refresh, wait);
}
refresh();
}

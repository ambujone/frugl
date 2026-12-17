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

#!/usr/bin/env node
// Writes docs/app/fits.json, the answers that docs/app.html shows for the models of its list.
//
//     node scripts/app-fits.mjs                   # after a change of the list or docs/frugl.wasm
//     node scripts/app-fits.mjs --check           # plans all answers again, under a minute on an M4
//     node scripts/app-fits.mjs --check --quick   # what CI runs
//
// It runs the files of the web page itself: docs/worker.js with docs/frugl.wasm and docs/app/fit.js.
// So the answers are those that the page would plan. --check plans from the model configs in
// scripts/app-configs.json. Without it they are read from Hugging Face first. --quick leaves out
// the answers with weights in 8 or 4 bits and those that do not fit, which take most of the time.
import { readFileSync, writeFileSync } from "node:fs";
import { availableParallelism } from "node:os";
import { runInThisContext } from "node:vm";
import { Worker } from "node:worker_threads";

const file = (path) => new URL("../" + path, import.meta.url);
const read = (path) => readFileSync(file(path), "utf8");
const FITS = "docs/app/fits.json", CONFIGS = "scripts/app-configs.json";

for (const path of ["docs/hub.js", "docs/app/fit.js"]) runInThisContext(read(path));
const { fetchConfig, loraRoom } = runInThisContext("({ fetchConfig, loraRoom })");

/** worker.js on a thread, with what it uses of a browser. */
function worker() {
  const thread = new Worker(`
    const { parentPort, workerData } = require("node:worker_threads");
    globalThis.postMessage = (m) => parentPort.postMessage(m);
    globalThis.fetch = async () => new Response(workerData.wasm);
    require("node:vm").runInThisContext(workerData.script);
    parentPort.on("message", (data) => onmessage({ data }));
  `, { eval: true, workerData: { script: read("docs/worker.js"), wasm: readFileSync(file("docs/frugl.wasm")) } });
  const page = { postMessage: (m) => thread.postMessage(m), terminate: () => thread.terminate() };
  thread.on("message", (data) => page.onmessage({ data }));
  thread.on("error", (error) => page.onerror(error));
  return page;
}

/** JSON with a line for each model. */
const lines = (all) => "{\n" + Object.entries(all).map(([id, v]) => JSON.stringify(id) + ":" + JSON.stringify(v)).join(",\n") + "\n}\n";

const html = read("docs/app.html");
const options = (id) => [...html.split(`id="${id}"`)[1].split("</select>")[0].matchAll(/value="([^"]+)"/g)].map((m) => m[1]);
const ids = options("check-model").filter((id) => id !== "other"), memories = options("check-memory").map(Number);

const check = process.argv.includes("--check");
const old = check ? JSON.parse(read(FITS)) : {}, quick = process.argv.includes("--quick");
const configs = check ? JSON.parse(read(CONFIGS)) : {};
if (!check) {
  for (const id of ids) {
    const found = await fetchConfig(id);
    configs[id] = { ...found, config: JSON.parse(found.config) };
  }
}

const fits = {}, todo = [];
for (const id of ids) {
  if (!configs[id]) throw new Error(`${CONFIGS} has no ${id}. Run node scripts/app-fits.mjs`);
  fits[id] = { note: configs[id].note };
  for (const memory of memories) {
    const known = old[id]?.[memory];
    fits[id][memory] = known; // Keeps the order of the list.
    if (!quick || known?.bits === 16 || !known) todo.push([id, memory]);
  }
}
// A small memory takes longest to plan, so it goes first.
todo.sort((a, b) => a[1] - b[1]);
await Promise.all(Array.from({ length: Math.min(4, availableParallelism()) }, async () => {
  for (let next; (next = todo.shift());) {
    const [id, memory] = next, w = worker();
    fits[id][memory] = await loraRoom(w, configs[id].id, JSON.stringify(configs[id].config), memory);
    w.terminate();
  }
}));

if (!check) {
  writeFileSync(file(CONFIGS), lines(configs));
  writeFileSync(file(FITS), lines(fits));
} else if (read(FITS) !== lines(fits)) {
  console.error(`${FITS} is old. Run node scripts/app-fits.mjs`);
  process.exitCode = 1;
}

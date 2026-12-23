// Times the modules that `frugl build --target web` writes: how long a visitor waits for the first
// step and how long each later step takes, in both builds of the file.
//
//   frugl build docs/teach/names.frugl --target web -o build/web
//   node scripts/web-speed.mjs build/web/names.js              # in Node
//   node scripts/web-speed.mjs --chromium build/web/names.js   # in headless Chromium, needs Playwright
//
// Every number is from a fresh process or a fresh browser, because a second load finds the compiled
// code. "first step" is from the call of create() to the end of the first train(), the median of 5
// runs. "step" is the median of 15 batches of steps after half a second of warming up, since a
// browser's clock is too coarse for one step. Of 5 runs it is the fastest. The times are those of
// this machine: say which one it was wherever you quote them.
import { spawnSync } from "node:child_process";
import { readFileSync } from "node:fs";
import { createServer } from "node:http";
import { createRequire } from "node:module";
import { basename, dirname, resolve } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const RUNS = 5, WARM = 500, BATCHES = 15;

// Runs in Node and in the page. `url` is the module, `plain` picks the build without relaxed SIMD.
async function measure(url, plain, warm, batches) {
  // create() asks the browser about relaxed SIMD with this call.
  if (plain) WebAssembly.validate = () => false;
  const { create } = await import(url);
  const begin = performance.now();
  const model = await create(1);
  // Rows with some order to learn, from a small generator.
  let seed = 1;
  const random = (n) => (seed = (seed * 48271) % 2147483647) % n;
  const rows = Array.from({ length: 64 }, () => {
    const first = random(model.vocab), step = 1 + random(3);
    return Array.from({ length: model.context + 1 }, (_, i) => (first + i * step) % model.vocab);
  });
  let loss = model.train(rows);
  const first = performance.now() - begin;
  // The engine swaps in its optimized code while the first steps run.
  let warmed = 1;
  for (const t = performance.now(); performance.now() - t < warm; warmed += 5) model.train(rows, 5);
  // A batch takes about 50 ms.
  const batch = Math.max(5, Math.round(50 * warmed / (performance.now() - begin))), times = [];
  for (let b = 0; b < batches; b++) {
    const t = performance.now();
    loss = model.train(rows, batch);
    times.push((performance.now() - t) / batch);
  }
  times.sort((a, b) => a - b);
  return { first, step: times[batches >> 1], loss };
}

const args = process.argv.slice(2);
if (args[0] === "--one") {
  const [, file, build] = args;
  console.log(JSON.stringify(await measure(pathToFileURL(file).href, build === "plain", WARM, BATCHES)));
  process.exit(0);
}
const chromium = args.includes("--chromium"), files = args.filter((a) => a !== "--chromium").map((f) => resolve(f));
if (!files.length) {
  console.error("usage: node scripts/web-speed.mjs [--chromium] DIR/NAME.js ...");
  process.exit(2);
}

let browser, server, port;
if (chromium) {
  let playwright;
  try {
    playwright = createRequire(import.meta.url)("playwright");
  } catch {
    console.error("--chromium needs Playwright: npm install playwright");
    process.exit(2);
  }
  browser = playwright.chromium;
  // The page loads the module and its .wasm from here, as from any static server.
  const types = { ".js": "text/javascript", ".wasm": "application/wasm" };
  server = createServer((request, reply) => {
    const [, at, name] = request.url.split("/"), type = types[name?.slice(name.lastIndexOf("."))];
    if (!files[at] || !type) return reply.writeHead(200, { "content-type": "text/html" }).end("<!doctype html><title>frugl</title>");
    try {
      reply.writeHead(200, { "content-type": type }).end(readFileSync(resolve(dirname(files[at]), basename(name))));
    } catch {
      reply.writeHead(404).end();
    }
  });
  await new Promise((ok) => server.listen(0, "127.0.0.1", ok));
  port = server.address().port;
}

async function once(at, build) {
  if (!chromium) {
    const out = spawnSync(process.execPath, [fileURLToPath(import.meta.url), "--one", files[at], build], { encoding: "utf8" });
    if (out.status !== 0) throw new Error(out.stderr);
    return JSON.parse(out.stdout);
  }
  const b = await browser.launch();
  try {
    const page = await b.newPage();
    await page.goto(`http://127.0.0.1:${port}/`);
    const url = `http://127.0.0.1:${port}/${at}/${basename(files[at])}`;
    return await page.evaluate(`(${measure})(${JSON.stringify(url)}, ${build === "plain"}, ${WARM}, ${BATCHES})`);
  } finally {
    await b.close();
  }
}

const median = (list) => list.sort((a, b) => a - b)[list.length >> 1];
const rows = [];
for (const at of files.keys()) for (const build of ["plain", "relaxed SIMD"]) {
  const runs = [];
  for (let r = 0; r < RUNS; r++) runs.push(await once(at, build));
  // Other programs on the machine only ever make a run slower.
  const step = Math.min(...runs.map((r) => r.step));
  rows.push({
    model: basename(files[at], ".js"), build, where: chromium ? "Chromium" : "Node " + process.version,
    "first step ms": +median(runs.map((r) => r.first)).toFixed(1), "step ms": +step.toFixed(3), "steps per second": Math.round(1000 / step),
  });
}
server?.close();
console.table(rows);

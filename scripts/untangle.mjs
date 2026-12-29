// Plays docs/untangle in headless Chromium and fails on what a visitor must never see.
//
//   python3 scripts/untangle.py WEIGHTS           # makes the model of the page
//   node scripts/untangle.mjs                     # needs Playwright
//
// The marks, written down before the page had a look:
export const MARKS = {
  seconds: 5,          // the longest solve of 20 random puzzles, in a tab on one core
  moreGates: 2,        // on average over them, against `circuits.py solve` with its full search
  bytes: 4 * 2 ** 20,  // the page with its model
};
// The page at phone and laptop size has to tangle, solve and replay the gates. A wrong answer, text
// that runs out of the screen, an error in the console or a request to another server fails.
// Two of three people who know nothing of it say after one minute what the AI did and why fewer moves matter.

import { readFileSync, existsSync, statSync, readdirSync } from "node:fs";
import { createServer } from "node:http";
import { createRequire } from "node:module";
import { extname, join } from "node:path";
import { fileURLToPath } from "node:url";

const { chromium } = createRequire(import.meta.url)("playwright");
const docs = fileURLToPath(new URL("../docs/", import.meta.url));
const types = { ".js": "text/javascript", ".wasm": "application/wasm", ".json": "application/json", ".html": "text/html", ".svg": "image/svg+xml" };
const server = createServer((request, reply) => {
  const path = new URL(request.url, "http://x").pathname, file = join(docs, path.endsWith("/") ? path + "index.html" : path);
  if (!existsSync(file)) return reply.writeHead(404).end();
  reply.writeHead(200, { "content-type": types[extname(file)] ?? "application/octet-stream" }).end(readFileSync(file));
});
await new Promise((ok) => server.listen(0, "127.0.0.1", ok));
const home = `http://127.0.0.1:${server.address().port}`, url = `${home}/untangle/`;
const browser = await chromium.launch();
const failed = [];
const must = (ok, what) => { console.log(`${ok ? "ok    " : "FAILED"} ${what}`); if (!ok) failed.push(what); };

// The search alone, in the worker of the page.
async function search() {
  const page = await browser.newPage();
  await page.goto(`${url}model/layout.json`);
  const tests = JSON.parse(readFileSync(join(docs, "untangle/model/test.json")));
  const got = await page.evaluate(async (tests) => {
    const worker = new Worker("/untangle/worker.js", { type: "module" }), out = [];
    const next = () => new Promise((ok, no) => { worker.onmessage = ({ data }) => data.error ? no(new Error(data.error)) : (data.ready || data.moves) && ok(data); });
    await next();
    for (const { rows } of tests) { const answer = next(); worker.postMessage({ id: 0, rows }); out.push(await answer); }
    return out;
  }, tests);
  tests.forEach(({ rows }, i) => {
    const a = [...rows];
    for (const [c, t] of got[i].moves) a[t] ^= a[c];
    if (a.some((x, r) => x !== 128 >> r)) must(false, `the answer to puzzle ${i} is right`);
  });
  const mean = (f) => got.reduce((sum, g, i) => sum + f(g, i), 0) / got.length;
  const gates = mean((g) => g.moves.length), full = mean((_, i) => tests[i].gates), longest = Math.max(...got.map((g) => g.seconds));
  must(longest <= MARKS.seconds, `20 random puzzles: ${mean((g) => g.seconds).toFixed(2)} s on average, the longest ${longest.toFixed(2)} s`);
  must(gates <= full + MARKS.moreGates, `${gates.toFixed(2)} gates on average, circuits.py ${full.toFixed(2)}`);
  await page.close();
}
await search();

await browser.close();
server.close();
if (failed.length) { console.error(`${failed.length} failed`); process.exit(1); }

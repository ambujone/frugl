// Plays docs/untangle in headless Chromium and fails on what a visitor must never see.
//
//   python3 scripts/untangle.py WEIGHTS           # makes the model of the page
//   node scripts/untangle.mjs                     # needs Playwright. CHANNEL=chrome takes the Chrome you have
//
// The marks, written down before the page had a look:
export const MARKS = {
  seconds: 5,          // the longest solve of 20 random puzzles, in a tab on one core
  moreGates: 2,        // on average over them, against `circuits.py solve` with its full search
  bytes: 4 * 2 ** 20,  // the page with its model
};
// The page at phone and laptop size has to tangle, solve and replay the gates. A wrong answer, text
// that runs out of the screen, an error in the console or a request to another server fails.
// The story of the page runs by itself from the size of the problem to the two buttons at its end.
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
const browser = await chromium.launch({ channel: process.env.CHANNEL });
const failed = [], CLEAN = [128, 64, 32, 16, 8, 4, 2, 1];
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

// What a visitor does, at one size. Everything the page shows is checked from the outside: the moves
// come from the gate list and the puzzle from the link.
async function visit(name, viewport, phone) {
  const context = await browser.newContext({ viewport, hasTouch: phone, isMobile: phone });
  await context.grantPermissions(["clipboard-read", "clipboard-write"], { origin: home });
  const page = await context.newPage(), wrong = [];
  watch(page, wrong);
  const seen = (id) => page.waitForSelector(`#${id}:not([hidden])`, { timeout: 30000 });
  const text = (id) => page.textContent(`#${id}`);
  const { moves, pairs } = JSON.parse(readFileSync(join(docs, "untangle/model/layout.json")));
  const inside = (when) => onScreen(page, `${name}, ${when}`);
  const answer = async () => {
    await page.waitForFunction(() => /untangled/.test(document.getElementById("line").textContent), null, { timeout: 30000 });
    await seen("send");
    const [, puzzle, target] = /#([0-9a-f]{16})-(\d+)$/.exec(page.url());
    const rows = puzzle.match(/../g).map((x) => parseInt(x, 16));
    const gates = (await text("gates")).trim().split(" ").map((g) => g.split("->").map(Number));
    const ok = gates.every(([a, b]) => pairs.some((p) => p.includes(a) && p.includes(b) && a !== b));
    const made = [128, 64, 32, 16, 8, 4, 2, 1];
    for (const [c, t] of gates) made[t] ^= made[c];   // the circuit has to make the matrix from nothing
    must(ok && made.join() === rows.join(), `${name}: the ${gates.length} gates make the matrix of the puzzle`);
    const line = await text("line");
    must(gates.length === Number(target) && new RegExp(`\\b${target}\\b`).test(line) && (await text("count")) === target, `${name}: the page says ${target}: ${line}`);
    return { rows, target: Number(target) };
  };

  await page.goto(url);
  await page.waitForFunction(() => document.getElementById("line").textContent);
  await inside("at the start");
  await page.click("#steps button:last-child"); await page.click("#tangle"); await seen("solve");
  must((await text("count")) === "120", `${name}: the button makes 120 moves`);
  await inside("tangled");
  await page.click("#solve");
  await page.waitForFunction(() => /untangles/.test(document.getElementById("line").textContent), null, { timeout: 30000 });
  await inside("solving");
  const { target } = await answer();
  await inside("solved");
  if (!phone) {
    await page.click("#send");
    const sent = await page.evaluate(() => navigator.clipboard.readText());
    must(sent.endsWith(page.url()) && sent.includes(`Can you beat ${target}?`), `${name}: the line to send holds the link`);
  }
  await page.click("summary"); await page.click("#copy");
  await inside("with the closed part open");

  // A link with three moves, untangled by hand.
  const easy = [moves[0], moves[5], moves[2]], start = [128, 64, 32, 16, 8, 4, 2, 1];
  for (const [c, t] of easy) start[t] ^= start[c];
  const link = `${url}#${start.map((x) => x.toString(16).padStart(2, "0")).join("")}-9`;
  await page.goto("about:blank"); await page.goto(link);
  await seen("undo");
  must((await text("line")) === "Can you beat 9?", `${name}: a link opens its puzzle`);
  await inside("a puzzle from a friend");
  for (const [c, t] of [...easy].reverse()) for (const q of [c, t]) await tapQubit(page, q, phone);
  await seen("send");
  must(/by hand in 3 moves. The number to beat was 9/.test(await text("line")), `${name}: taps untangle it: ${await text("line")}`);

  // The race.
  await page.click("#watch"); await seen("race");
  await inside("before a race"); await page.waitForTimeout(4000); await inside("a race");
  await seen("again");
  const { puzzles } = JSON.parse(readFileSync(join(docs, "untangle/race.json")));
  const [, chip, number] = /layout (\S+), puzzle (\d+)/.exec(await text("chip"));
  const { sides } = puzzles.find((p) => p.layout === chip && p.index === number - 1);
  const counts = await page.$$eval("#race .count span", (all) => all.map((e) => Number(e.textContent)));
  must(counts.join() === sides.map((s) => s.gates.length).join(), `${name}: puzzle ${number} on ${chip} ends at ${counts.join(" and ")}`);
  await inside("after a race");
  await page.click("summary"); await inside("with the closed part of a race open");

  // A link opened over a race shows its puzzle and the AI solves it.
  await page.evaluate((hash) => { location.hash = hash; }, new URL(link).hash.replace("-9", "-8"));
  await seen("solve"); await page.click("#solve");
  must((await answer()).target <= 3 && await page.isHidden("#race"), `${name}: the AI needs no more than the 3 moves of a small puzzle`);
  must(!wrong.length, `${name}: no error and no request to another server${wrong.length ? `, but ${wrong.join(" | ")}` : ""}`);
  await context.close();
}

// All text is on the screen, and what a visitor needs is there without scrolling. The smallest phone may scroll for more than its buttons.
async function onScreen(page, when) {
  const out = await page.evaluate(() => {
    const bad = [];
    if (document.documentElement.scrollWidth > innerWidth) bad.push("the page is wider than the screen");
    for (const e of document.querySelectorAll("h1, h2, p, button, .button, .count, td, summary")) {
      if (e.closest("#qubits, #said") || !e.checkVisibility() || !e.textContent.trim()) continue;
      const range = document.createRange(); range.selectNodeContents(e);
      for (const b of [e.getBoundingClientRect(), ...range.getClientRects()])
        if (b.width && (b.left < 0 || b.right > innerWidth + 0.5)) { bad.push(e.textContent.trim().slice(0, 40)); break; }
      if (e.closest("#stage") && innerHeight > 600 && e.getBoundingClientRect().bottom > innerHeight + 0.5) bad.push(`below the screen: ${e.textContent.trim().slice(0, 40)}`);
    }
    return bad;
  });
  must(!out.length, `${when}: all text is on the screen${out.length ? `, but not: ${out.join(" | ")}` : ""}`);
}

// The story by itself, or part by part with the Next button where the visitor asks for less motion.
async function story(width, height, calm) {
  const context = await browser.newContext({ viewport: { width, height }, isMobile: width < 700, hasTouch: width < 700, reducedMotion: calm ? "reduce" : "no-preference" });
  const page = await context.newPage(), wrong = [], size = `story at ${width} x ${height}${calm ? " with less motion" : ""}`;
  watch(page, wrong);
  const big = (text) => page.waitForFunction((text) => new RegExp(text).test(document.getElementById("big").textContent), text, { timeout: 40000 });
  const next = () => calm && page.click("#next"), line = () => page.textContent("#line");
  await page.goto(url);
  const ways = CLEAN.reduce((all, _, i) => all * BigInt(256 - 2 ** i), 1n), years = Number(ways) / 1e6 / (365.25 * 86400);
  if (!calm) {
    const start = await page.textContent("#big"); await page.waitForTimeout(1000);
    must(await page.textContent("#big") !== start, `${size}: the first screen moves within a second`);
    await page.click("#pause"); const held = await page.textContent("#big"); await page.waitForTimeout(500);
    must(await page.textContent("#big") === held, `${size}: Pause holds it`);
    await page.click("#pause");
  }
  await big(`^${ways.toLocaleString("en")}$`); await onScreen(page, `${size}, the number`);
  await next(); await big(`^${(Math.round(years / 1e4) * 1e4).toLocaleString("en")} years$`); await onScreen(page, `${size}, ${Math.round(years)} years`);
  await next(); await big("adds errors"); await onScreen(page, `${size}, why`);
  await next(); await big("seconds$");
  must(/ [\d,]{4,} of them.*Live in your browser/.test(await line()), `${size}: ${await page.textContent("#big")}. ${await line()}`);
  await onScreen(page, `${size}, the AI`);
  await big("^Untangled in \\d+ moves$"); await onScreen(page, `${size}, untangled`);
  await next(); await big("^Who needs"); await onScreen(page, `${size}, the race`);
  must(/made before/.test(await page.textContent("#why")), `${size}: the race says that its answers were made before`);
  await big("moves against"); await onScreen(page, `${size}, the end of the race`);
  must(/33 of 40 races on four of IBM's 8-qubit layouts\. The same in 5, more in 2/.test(await line()) && await page.isVisible("#models"), `${size}: ${await line()}`);
  must(await page.evaluate(() => document.getElementById("next").getBoundingClientRect().bottom <= innerHeight), `${size}: the way on is in reach`);
  await next(); await big("hard problem"); await onScreen(page, `${size}, the last screen`);
  const text = readFileSync(join(docs, "../examples/circuits/circuits.frugl"), "utf8");
  must((await page.textContent("#program")).trim() === text.trim() && (await line()).includes(`${text.trim().split("\n").length} lines`), `${size}: the program is the one of examples/circuits. ${await line()}`);
  const links = await page.$$eval("#links a", (all) => all.filter((a) => { const b = a.getBoundingClientRect(); return a.checkVisibility() && b.bottom <= innerHeight; }).map((a) => a.href));
  must(links.join() === "https://github.com/ambujone/frugl/tree/main/examples/circuits,https://huggingface.co/ambuj1/cnot-circuits-8-qubits-frugl", `${size}: it ends with two buttons in reach`);
  must(!wrong.length, `${size}: no error and no request to another server${wrong.length ? `, but ${wrong.join(" | ")}` : ""}`);
  await context.close();
}

function watch(page, wrong) {
  page.on("pageerror", (e) => wrong.push(e.message));
  page.on("console", (m) => { if (["error", "warning"].includes(m.type())) wrong.push(m.text()); });
  page.on("request", (r) => { if (!/^(data|blob):/.test(r.url()) && new URL(r.url()).origin !== home) wrong.push(r.url()); });
}
// The beads move, so the script finds a qubit the way a finger does: it looks and then taps.
async function tapQubit(page, q, phone) {
  await page.waitForTimeout(350);
  const [x, y] = await page.evaluate(async (q) => {
    const { where } = await import("./game.js");
    return where(q);
  }, q);
  if (phone) await page.touchscreen.tap(x, y); else await page.mouse.click(x, y);
}

// Every circuit of race.json, on the chip of its puzzle. A puzzle of the file has
//   matrix          8 rows of 8 bits, as circuits.py takes them
//   pairs           the qubits that are joined on the chip
//   layout, index   the name of the chip and which of its puzzles it is, from 0
//   sides           a name and its gates [control, target] in the order they run, for the left and the right picture
function races() {
  const { puzzles } = JSON.parse(readFileSync(join(docs, "untangle/race.json")));
  puzzles.forEach(({ matrix, pairs, sides }, i) => sides.forEach(({ name, gates }) => {
    const made = [128, 64, 32, 16, 8, 4, 2, 1];
    for (const [c, t] of gates) made[t] ^= made[c];
    must(made.map((x) => x.toString(2).padStart(8, "0")).join() === matrix.join() &&
      gates.every(([a, b]) => pairs.some((p) => p.includes(a) && p.includes(b) && a !== b)), `race ${i + 1}: ${gates.length} gates of ${name} make the matrix`);
  }));
  const lead = puzzles.map(({ sides: [a, b] }) => Math.sign(b.gates.length - a.gates.length)), count = (x) => lead.filter((l) => l === x).length;
  const line = `The ${puzzles[0].sides[0].name} needs fewer moves in ${count(1)} races, the same in ${count(0)} and more in ${count(-1)}.`;
  must(readFileSync(join(docs, "untangle/index.html"), "utf8").includes(line), `the page says: ${line}`);
}

// ?film=1 starts by itself, shows no button and takes the same time twice.
async function film(viewport) {
  const page = await browser.newPage({ viewport }), wrong = [], size = `film at ${viewport.width} x ${viewport.height}`;
  watch(page, wrong);
  await page.goto(`${url}?film=1`);
  const times = await (await page.waitForFunction(() => {
    const t = window.times ??= [];
    document.querySelectorAll("#race .count small").forEach((e, i) => { if (/Untangled/.test(e.textContent)) t[i] ??= performance.now(); });
    return t[0] && t[1] && t;
  }, null, { timeout: 60000 })).jsonValue();
  const bad = await page.evaluate(() => [...document.querySelectorAll("body *")].filter((e) => e.checkVisibility() && (e.matches("button, summary, h1") ||
    (e.matches("#line, h2, .count, canvas") && (() => { const b = e.getBoundingClientRect(); return b.left < 0 || b.top < 0 || b.right > innerWidth || b.bottom > innerHeight; })()))).map((e) => e.id || e.className || e.tagName));
  must(!bad.length && !wrong.length, `${size}: only the pictures, the counters and one line${bad.length + wrong.length ? `, but ${[...bad, ...wrong].join(" | ")}` : ""}`);
  await page.close();
  return times[1] - times[0];
}

// The smallest screens: every button is in reach. A friend's lower number stays and a link that is gone leaves no puzzle behind.
async function small(width, height) {
  const context = await browser.newContext({ viewport: { width, height }, reducedMotion: "reduce" }), page = await context.newPage(), size = `${width} x ${height}`;
  const reach = async (when) => {
    const low = await page.evaluate(() => [...document.querySelectorAll(".under button")].filter((e) => { const b = e.getBoundingClientRect(); return b.width && (b.bottom > innerHeight || b.left < 0 || b.right > innerWidth); }).map((e) => e.textContent));
    must(!low.length, `${size}, ${when}: every button is in reach${low.length ? `, but not: ${low.join(", ")}` : ""}`);
  };
  const [{ rows }] = JSON.parse(readFileSync(join(docs, "untangle/model/test.json")));
  const puzzle = rows.map((x) => x.toString(16).padStart(2, "0")).join("");
  await page.goto(`${url}#${puzzle}-12`); await page.waitForSelector("#solve:not([hidden])"); await reach("a puzzle from a friend");
  await page.click("#solve"); await page.waitForSelector("#send:not([hidden])", { timeout: 30000 }); await reach("solved");
  must(page.url().endsWith(`${puzzle}-12`) && await page.textContent("#try") === "Try to beat 12", `${size}: the lower number of a friend stays`);
  await page.evaluate(() => { location.hash = ""; }); await page.waitForFunction(() => /^ways/.test(document.getElementById("line").textContent)); await page.click("#steps button:last-child");
  for (const q of [0, 1]) await tapQubit(page, q, false);
  await page.waitForFunction(() => document.getElementById("count").textContent);
  must(await page.textContent("#count") === "1", `${size}: without the link the chip is clean`);
  await reach("tangled");
  await context.close();
}

// A lost connection while the model loads: playing by hand goes on and Solve works once the connection is back.
async function offline() {
  const page = await browser.newPage(), solved = () => page.waitForFunction(() => /did not answer|untangles/.test(document.getElementById("line").textContent), null, { timeout: 30000 });
  await page.route("**/guide.wasm", (r) => r.abort());
  await page.goto(url); await page.click("#steps button:last-child"); await page.waitForSelector("#watch:not([hidden])");
  for (const q of [0, 1]) await tapQubit(page, q, false);
  await page.click("#solve"); await solved();
  const why = await page.textContent("#why");
  await page.unroute("**/guide.wasm");
  await page.click("#solve"); await page.waitForFunction(() => /untangle/.test(document.getElementById("line").textContent), null, { timeout: 30000 });
  must(/Press Solve again/.test(why), `without the model: ${why}`);
  await page.close();
}

function weight(folder) {
  return readdirSync(folder, { withFileTypes: true }).reduce((sum, f) => sum + (f.isDirectory() ? weight(join(folder, f.name)) : statSync(join(folder, f.name)).size), 0);
}

await search();
races();
const bytes = weight(join(docs, "untangle"));
must(bytes <= MARKS.bytes, `the page with its model: ${bytes} bytes`);
const [, , a, b] = await Promise.all([
  visit("phone", { width: 390, height: 844 }, true), visit("laptop", { width: 1366, height: 768 }, false),
  film({ width: 1080, height: 1350 }), film({ width: 1920, height: 1080 }), offline(), small(320, 568), small(844, 390),
  story(390, 844), story(1200, 628), story(390, 664), story(320, 568, true), story(844, 390, true), story(1440, 900, true)]);
must(Math.abs(a - b) < 100, `the film has the same timing: ${(a / 1000).toFixed(2)} s and ${(b / 1000).toFixed(2)} s between the two ends`);

await browser.close();
server.close();
if (failed.length) { console.error(`${failed.length} failed`); process.exit(1); }

// Plays docs/one-number in headless Chromium and fails on what a visitor must never see.
//
//   python3 scripts/one-number.py WEIGHTS         # makes the model of the page
//   node scripts/one-number.mjs                   # needs Playwright. CHANNEL=chrome takes the Chrome you have
//
// The marks, written down before the first model was trained:
export const MARKS = {
  cases: 200,       // new sums for each number that the page talks about
  fits: 180,        // so many answers have to be what the sentence of the page says, on sums where it
                    // says something else than the right answer and again on any sums
  asGood: 5,        // of 100 random changes of the same size, so many may do the same
  ms: 100,          // from a move of the slider to the frame with the new answers, for 95 of 100 moves, with the processor slowed four times
};
// The AI itself has to get all 1,000,000 sums right that a visitor can type.
// The page at phone and laptop size has to break, undo, break again and go through the dare to its end,
// with the mouse, with a finger and with the keys alone.

import { readFileSync, existsSync } from "node:fs";
import { createServer } from "node:http";
import { createRequire } from "node:module";
import { extname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { add, number, params } from "../docs/one-number/adder.js";
import { SENTENCES, fit, story } from "../docs/one-number/sentences.js";
import { BROKEN, GLOW, STRANGE } from "../docs/one-number/places.js";

const { chromium } = createRequire(import.meta.url)("playwright");
const docs = fileURLToPath(new URL("../docs/", import.meta.url));
const failed = [];
const must = (ok, what) => { console.log(`${ok ? "ok    " : "FAILED"} ${what}`); if (!ok) failed.push(what); };
const answers = (sums) => add(sums).map(number), right = ([a, b]) => a + b;
/** The same random numbers from 0 to n - 1 on every run. */
let seed = 790001;
const random = (n) => { seed = (seed + 0x6d2b79f5) | 0; let t = Math.imul(seed ^ (seed >>> 15), 1 | seed); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) % n; };

function everySum() {
  let good = 0;
  for (let a = 0; a < 1000; a++) {
    const sums = Array.from({ length: 1000 }, (_, b) => [a, b]);
    good += answers(sums).filter((n, i) => n === right(sums[i])).length;
  }
  must(good === 1e6, `${good.toLocaleString("en")} of 1,000,000 sums right`);
}

/** Each number of the page does what the page says and a random change of the same size does not. */
function numbers() {
  const seen = JSON.parse(readFileSync(join(docs, "one-number/model/sums.json")));
  const tables = Object.entries(params), count = tables.reduce((n, [, x]) => n + x.length, 0);
  must(count === 1746, `the AI has ${count} numbers`);
  const told = new Set();
  const all = [...GLOW.reads.filter(([d]) => d !== GLOW.digit).map(([, value]) => ({ ...GLOW, value })), BROKEN, ...STRANGE];
  for (const { table, index, value } of all) {
    const old = params[table][index], size = Math.abs(value - old);
    params[table][index] = value;
    const say = story(seen, answers(seen))?.say, sentence = SENTENCES.find((s) => s.say === say);
    if (!sentence) { must(false, `${table} ${index} at ${value} fits a sentence`); params[table][index] = old; continue; }
    told.add(say);
    const any = [], other = [];
    while (any.length < MARKS.cases) any.push([random(1000), random(1000)]);
    while (other.length < MARKS.cases) { const s = [random(1000), random(1000)]; if (sentence.predict(...s) !== right(s)) other.push(s); }
    const hits = (sums) => Math.round(fit(sentence, sums, answers(sums)).all);
    const [new_, every] = [hits(other), hits(any)];
    params[table][index] = old;
    let same = 0;
    for (let i = 0; i < 100; i++) {
      let k = random(count), t = 0;
      while (k >= tables[t][1].length) k -= tables[t++][1].length;
      const [name, x] = tables[t], was = x[k];
      if (name === table && k === index) { i--; continue; }
      x[k] = was + (random(2) ? size : -size);
      same += hits(other) >= MARKS.fits;
      x[k] = was;
    }
    must(new_ >= MARKS.fits && every >= MARKS.fits && same <= MARKS.asGood,
      `${table} ${index} from ${old.toFixed(2)} to ${value}: ${say} True for ${new_} of ${MARKS.cases} that it changes and ${every} of ${MARKS.cases} of any kind. ${same} of 100 random changes do the same`);
  }
  must(told.size >= 5, `${all.length} changes and ${told.size} different sentences`);
}

const types = { ".js": "text/javascript", ".wasm": "application/wasm", ".json": "application/json", ".html": "text/html", ".css": "text/css", ".svg": "image/svg+xml" };
const server = createServer((request, reply) => {
  const path = new URL(request.url, "http://x").pathname, file = join(docs, path.endsWith("/") ? path + "index.html" : path);
  if (!existsSync(file)) return reply.writeHead(404).end();
  reply.writeHead(200, { "content-type": types[extname(file)] ?? "application/octet-stream" }).end(readFileSync(file));
});
await new Promise((ok) => server.listen(0, "127.0.0.1", ok));
const home = `http://127.0.0.1:${server.address().port}`;

/** Opens the page and gives what the tests below need. */
async function open(name, options) {
  const context = await browser.newContext(options), page = await context.newPage(), wrong = [];
  page.on("pageerror", (e) => wrong.push(e.message));
  page.on("console", (m) => { if (["error", "warning"].includes(m.type())) wrong.push(m.text()); });
  page.on("request", (r) => { if (new URL(r.url()).origin !== home) wrong.push(r.url()); });
  await page.goto(`${home}/one-number/`);
  await page.waitForSelector("html[data-ready]", { timeout: 9000 });
  const text = (id) => page.textContent(`#${id}`);
  const says = async (id, want, what) => {
    await page.waitForFunction(([id, want]) => new RegExp(want).test(document.getElementById(id).textContent), [id, want], { timeout: 4000 }).catch(() => {});
    const got = await text(id);
    must(new RegExp(want).test(got), `${name}, ${what}: ${got}`);
  };
  /** Where the bead of a value is on the screen. */
  const spot = (value) => page.evaluate((value) => {
    const s = document.getElementById("slide"), b = s.getBoundingClientRect();
    return [b.left + 22 + (b.width - 44) * (value - s.min) / (s.max - s.min), b.top + b.height / 2];
  }, value);
  const drag = async (from, to) => {
    await page.locator("#slide").scrollIntoViewIfNeeded();
    const [x, y] = await spot(from), [end] = await spot(to);
    if (options.hasTouch) {
      const cdp = await context.newCDPSession(page), touch = (type, ...at) => cdp.send("Input.dispatchTouchEvent", { type, touchPoints: at.map((x) => ({ x, y })) });
      await touch("touchStart", x);
      for (let i = 1; i <= 8; i++) await touch("touchMove", x + (end - x) * i / 8);
      return touch("touchEnd");
    }
    await page.mouse.move(x, y); await page.mouse.down(); await page.mouse.move(end, y, { steps: 8 }); await page.mouse.up();
  };
  /** All text is on the screen, and the first screen needs no scrolling. */
  const inside = async (when, whole = true) => {
    const bad = await page.evaluate((whole) => {
      const bad = document.documentElement.scrollWidth > innerWidth ? ["the page is wider than the screen"] : [];
      for (const e of document.querySelectorAll("h1, h2, p, button, .button, #sheet i, #digits span, #bead, #sixteen span")) {
        if (!e.checkVisibility() || e.matches(".unseen")) continue;
        const b = e.getBoundingClientRect(), what = (e.textContent.trim() || e.id || e.tagName).slice(0, 40);
        if (b.width && (b.left < 0 || b.right > innerWidth + 0.5)) bad.push(what);
        if (whole && e.closest("#stage") && b.bottom + scrollY > innerHeight + 0.5) bad.push(`below the screen: ${what}`);
      }
      return bad;
    }, whole);
    must(!bad.length, `${name}, ${when}: everything is on the screen${bad.length ? `, but not: ${bad.join(" | ")}` : ""}`);
  };
  const close = async () => { must(!wrong.length, `${name}: no error and no request to another server${wrong.length ? `, but ${wrong.join(" | ")}` : ""}`); await context.close(); };
  return { page, text, says, drag, inside, close };
}

async function visit(name, options, whole) {
  const { page, text, says, drag, inside, close } = await open(name, options);
  const three = GLOW.reads.find(([d]) => d === GLOW.digit + 1)[1], home = params[GLOW.table][GLOW.index];
  await inside("at the start", whole);
  await drag(home, three);
  await says("story", "^Now it takes every 2 for a 3\\.$", "after one drag");
  await says("verdict", "^6 is wrong\\. It is 4\\.$", "after one drag");
  await says("status", "It takes|Now it takes", "a screen reader hears");
  await inside("broken", whole);
  await page.click("#undo");
  await says("right", "^100 of 100", "after Undo");
  must(await text("verdict") === "Tap a number to type your own sum." && await page.isDisabled("#undo"), `${name}: Undo brings the right answer back`);
  // A sum of the visitor stays when the number moves.
  await page.fill("#first input", "12"); await page.fill("#second input", "30");
  must((await page.locator("#answer").innerText()).replace(/\s/g, "") === "42", `${name}: 12 + 30 = 42`);
  await drag(home, three);
  must((await page.locator("#answer").innerText()).replace(/\s/g, "") === "43", `${name}: with the number changed 12 + 30 = 43`);

  await page.click("#next");
  await says("title", "^It forgot how to carry\\.$", "the dare");
  await says("verdict", "^90 is wrong\\. It is 100\\.$", "the dare");
  await inside("the dare", whole);
  for (const k of [15, 9, 4]) { await page.click(`#sixteen label:nth-child(${k + 1})`); }
  await drag(0, -2);
  await says("story", "^Still broken", "the wrong number");
  must(!/2\.50/.test(await page.innerText("#stage")), `${name}: the page does not give the broken number away`);
  for (let i = 0; i < 4 && await page.isVisible("#hint"); i++) await page.click("#hint");
  const left = await page.$$eval("#sixteen input:not(:disabled)", (all) => all.map((e) => +e.value));
  must(left.length === 2 && left.includes(BROKEN.index % 16), `${name}: the hints leave numbers ${left.map((k) => k + 1).join(" and ")}`);
  await page.click(`#sixteen label:nth-child(${BROKEN.index % 16 + 1})`);
  await inside("in the dare", whole);
  await drag(0, -BROKEN.value);
  await says("title", "^You repaired an AI\\.$", "the end of the dare");
  await inside("repaired", whole);
  await page.click("#next");
  await page.waitForFunction(() => Math.abs(document.getElementById("inside").getBoundingClientRect().top) < 30);

  // Any number of the AI, by a tap on the map. The page tells what the strange ones do.
  await page.locator("#cells").scrollIntoViewIfNeeded();
  const box = await page.locator("#cells").boundingBox();
  await page.mouse.click(box.x + box.width * 0.5, box.y + box.height * 0.45);
  await says("picked", " in key: ", "a tap on the map");
  const sentences = new Set();
  for (let i = 0; i < STRANGE.length; i++) { await page.click("#odd"); sentences.add(await text("told")); }
  must(sentences.size === STRANGE.length && ![...sentences].some((s) => /no simple pattern/.test(s)), `${name}: ${[...sentences].join(" ")}`);
  await says("status", "in column: .*Every answer is 10 too low", "a screen reader hears of the map");
  must(await text("title") === "Change one number in this AI." && /^100 of/.test(await text("right")), `${name}: the first screen starts again meanwhile`);
  await page.click("#back"); await says("told", "^All 100 sums are right\\.$", "Undo at the map");

  const program = readFileSync(join(docs, "../examples/add/add.frugl"), "utf8").trimEnd();
  must(await page.$$eval("#program span", (all) => all.map((e) => e.textContent).join("\n")) === program, `${name}: the program is the one of examples/add`);
  await page.locator("#code").scrollIntoViewIfNeeded();
  if (await text("play") !== "Pause") await page.click("#play");
  const lit = new Set();
  for (let i = 0; i < 80 && lit.size < 8; i++) { const line = await page.evaluate(() => document.querySelector("#program .on")?.textContent.trim()); if (line) lit.add(line); await page.waitForTimeout(60); }
  must(lit.size === 8, `${name}: ${lit.size} lines light up as they run`);
  await page.click("#play");
  must(await text("play") === "Run it slowly" && !await page.$("#program .on"), `${name}: Pause holds it`);
  await page.click("#next");
  await says("title", "^It forgot how to carry\\.$", "back at the top");
  await inside("at the end", whole);
  await close();
}

/** The keys alone. */
async function keys() {
  const name = "keys", { page, says, close } = await open(name, { viewport: { width: 1366, height: 768 }, reducedMotion: "reduce" });
  const at = () => page.evaluate(() => document.activeElement.id || document.activeElement.value);
  const tab = async (id) => { for (let i = 0; i < 8 && await at() !== id; i++) await page.keyboard.press("Tab"); must(await at() === id, `${name}: Tab reaches ${id}`); };
  const press = async (key, times) => { for (let i = 0; i < times; i++) await page.keyboard.press(key); };
  await tab("slide");
  await press("PageUp", 3);
  await says("story", "^Now it takes every 2 for a [34]\\.$|confused", "Page Up moves it");
  await press("Home", 1); await press("PageUp", 1);
  await says("story", "^Now it takes every 2 for a 1\\.$", "Home and Page Up");
  must(/takes every 2 for a 1/.test(await page.getAttribute("#slide", "aria-valuetext")), `${name}: the slider says so too`);
  await tab("next"); await press("Enter", 1);
  must(await at() === "0", `${name}: the dare starts at its first number`);
  await press("ArrowRight", BROKEN.index % 16);
  await tab("slide"); await press("PageDown", 5);
  await says("title", "^You repaired an AI\\.$", "the dare without a mouse");
  await tab("next"); await press("Enter", 1);
  must(await at() === "cells", `${name}: the map has the keys`);
  await press("ArrowRight", 3); await press("ArrowDown", 2);
  await says("status", "^.*All 100 sums are right", "the map speaks");
  must(await page.textContent("#play") === "Run it slowly", `${name}: with less motion nothing moves by itself`);
  await close();
}

/** From a move of the slider to the frame that shows it, on a slow phone. */
async function quick() {
  const { page, close } = await open("slow phone", { viewport: { width: 390, height: 844 }, deviceScaleFactor: 2, isMobile: true, hasTouch: true });
  await (await page.context().newCDPSession(page)).send("Emulation.setCPUThrottlingRate", { rate: 4 });
  const times = await page.evaluate(async ([from, to]) => {
    const slide = document.getElementById("slide"), times = [], frame = () => new Promise((ok) => requestAnimationFrame(ok));
    for (let i = 0; i < 100; i++) {
      await frame();
      const start = performance.now();
      slide.value = from + (to - from) * ((i * 37) % 100) / 99;
      slide.dispatchEvent(new Event("input"));
      await frame();
      await new Promise((ok) => { const c = new MessageChannel(); c.port1.onmessage = ok; c.port2.postMessage(0); });   // after that frame was painted
      times.push(performance.now() - start);
    }
    return times.sort((a, b) => a - b);
  }, [GLOW.from, GLOW.to]);
  must(times[94] < MARKS.ms, `with the processor slowed four times a move shows after ${times[49].toFixed(0)} ms in the middle, ${times[94].toFixed(0)} ms for 95 of 100, ${times[99].toFixed(0)} ms at most`);
  await close();
}

const browser = await chromium.launch({ channel: process.env.CHANNEL });
await quick();
numbers();
everySum();
await Promise.all([
  visit("phone", { viewport: { width: 390, height: 844 }, isMobile: true, hasTouch: true }, true),
  visit("laptop", { viewport: { width: 1366, height: 768 } }, true),
  visit("small phone", { viewport: { width: 320, height: 568 }, isMobile: true, hasTouch: true, reducedMotion: "reduce" }, false),
  keys(),
]);
await browser.close();
server.close();
if (failed.length) { console.error(`${failed.length} failed`); process.exit(1); }

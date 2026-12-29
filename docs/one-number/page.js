import { WRITES, add, number, params } from "./adder.js";
import { story } from "./sentences.js";
import { BROKEN, GLOW, SHOW, STRANGE } from "./places.js";

const $ = (id) => document.getElementById(id);
const load = async (url) => {
  const reply = await fetch(url);
  if (!reply.ok) throw new Error(`${url}: HTTP status ${reply.status}`);
  return reply;
};
const [sums, program] = await Promise.all([
  load("model/sums.json").then((r) => r.json()),
  load("model/add.frugl").then((r) => r.text()),
]);
const CALM = matchMedia("(prefers-reduced-motion: reduce)");
const signed = (v) => (v <= -0.005 ? "\u2212" : "") + Math.abs(v).toFixed(2);

// ---------------------------------------------------------------- one number is changed at a time
const untouched = Object.fromEntries(Object.entries(params).map(([name, x]) => [name, x.slice()]));
let broken = null;   // the dare: this number stays changed until the visitor finds it
let changed = null;  // what the visitor moved

function put({ table, index }, value) {
  restore();
  changed = { table, index };
  params[table][index] = value;
}
function restore() {
  if (changed) params[changed.table][changed.index] = start(changed);
  changed = null;
}
/** What a number is when the visitor has not touched it. */
const start = ({ table, index }) => (broken && broken.table === table && broken.index === index ? broken.value : untouched[table][index]);
function breakIt(what) {
  restore();
  if (broken) params[broken.table][broken.index] = untouched[broken.table][broken.index];
  broken = what;
  if (broken) params[broken.table][broken.index] = broken.value;
}

// ---------------------------------------------------------------- the sum on the squared paper
let sum = SHOW[0], typed = false, film = 0;
const cells = (id) => [...$(id).querySelectorAll("i")];
const rows = { carries: cells("carries"), first: cells("first"), second: cells("second"), answer: cells("answer") };
const inputs = [$("first").querySelector("input"), $("second").querySelector("input")];
const right = ([a, b]) => a + b;

function show(cell, text, bad = false, fresh = false) {
  cell.textContent = text;
  cell.className = `${bad ? "bad" : ""} ${fresh ? "new" : ""}`;
}
function question() {
  [rows.first, rows.second].forEach((row, i) => {
    const text = String(sum[i]).padStart(4);
    for (let k = 0; k < 4; k++) show(row[k + 1], text[k].trim());
    if (document.activeElement !== inputs[i]) inputs[i].value = sum[i];
  });
}
/** Shows the first `count` signs that the AI wrote. A 0 in front of the answer stays away. */
function answer(wrote, count = WRITES, fresh = false) {
  const front = [wrote[0], wrote[2], wrote[4], wrote[5]], truth = right(sum);
  const last = Math.max(0, front.findLastIndex((d) => d > 0));
  const seen = [1, 3, 5, 6];
  for (let k = 0; k < 4; k++) {
    const there = count >= seen[k] && k <= last;
    show(rows.answer[4 - k], there ? front[k] : "", there && front[k] !== Math.floor(truth / 10 ** k) % 10, fresh && count === seen[k]);
  }
  [1, 3].forEach((at, k) => show(rows.carries[3 - k], count > at && wrote[at] ? wrote[at] : "", false, fresh && count === at + 1));
}
const TYPE = $("verdict").textContent;
function verdict(wrote) {
  const says = number(wrote), truth = right(sum), bad = says !== truth;
  $("verdict").innerHTML = bad ? `<b>${says} is wrong.</b> It is ${truth}.` : TYPE;
  return bad ? `It says ${sum[0]} plus ${sum[1]} is ${says}. That is wrong. It is ${truth}.` : `It says ${sum[0]} plus ${sum[1]} is ${says}. That is right.`;
}
const wait = (ms) => new Promise((ok) => setTimeout(ok, ms));
/** The AI at work on the first screen: one sum on the paper and then 100 others. It stops when somebody touches the page. */
async function work() {
  const turn = ++film, [wrote, ...others] = add([sum, ...sums]);
  question();
  if (CALM.matches) return answer(wrote);
  answer(wrote, 0);
  dots.forEach((d) => { d.className = "open"; });
  $("right").textContent = `0 of ${sums.length} other sums right`;
  await wait(400);
  for (let k = 1; k <= WRITES; k++) {
    if (turn !== film) return;
    answer(wrote, k, true);
    await wait(k % 2 ? 150 : 60);
  }
  for (let i = 0, good = 0; i < sums.length; i++) {
    if (turn !== film) return;
    const ok = number(others[i]) === right(sums[i]);
    dots[i].className = ok ? "" : "bad";
    $("right").textContent = `${good += ok} of ${sums.length} other sums right`;
    if (i % 2) await wait(16);
  }
}

// ---------------------------------------------------------------- 100 more sums that it never saw
$("dots").append(...sums.map(() => document.createElement("i")));
const dots = [...$("dots").children];
let tell = 0;
/** Runs all sums again and shows what changed. The first screen stays as it is while the visitor is at the map. */
function look() {
  film++;
  if (scene === free) {
    const answers = add(sums).map(number);
    return free({ count: answers.filter((n, i) => n === right(sums[i])).length, fits: story(sums, answers) });
  }
  const wrote = add([sum, ...sums]), answers = wrote.slice(1).map(number);
  const good = answers.map((n, i) => n === right(sums[i])), count = good.filter(Boolean).length, fits = story(sums, answers);
  question();
  answer(wrote[0]);
  good.forEach((ok, i) => { dots[i].className = ok ? "" : "bad"; });
  $("right").textContent = `${count} of ${sums.length} other sums right`;
  const now = { count, fits, says: verdict(wrote[0]) };
  scene(now);
  map();
  clearTimeout(tell);
  tell = setTimeout(() => { $("status").textContent = `${$("story").textContent} ${now.says} ${$("right").textContent}.`; }, 500);
}

// ---------------------------------------------------------------- the story: play, dare, done
let scene = play;
const stage = $("stage"), slide = $("slide"), title = $("title").textContent, lead = $("lead").textContent;
/** Where a value stands on the track of the scene, from 0 to 1. */
const at = (value) => (value - slide.min) / (slide.max - slide.min);
function place(value) {
  slide.value = value;
  $("bead").style.setProperty("--at", Math.min(1, Math.max(0, at(value))));
}
function offer({ next = "", undo = false, hint = false }) {
  $("next").hidden = !next; $("next").textContent = next;
  $("undo").hidden &&= !undo; $("undo").disabled = !undo; $("hint").hidden = !hint;
}

let brokeIt = false;
function play({ count, fits }) {
  const value = params[GLOW.table][GLOW.index];
  place(value);
  [...$("digits").children].forEach((s) => { s.className = fits?.say.endsWith(` ${s.textContent}.`) ? "near" : ""; });
  $("value").innerHTML = `One of its 1,746 numbers: <b>${signed(value)}</b>`;
  slide.setAttribute("aria-valuetext", `${signed(value)}. ${fits?.say ?? ""}`);
  brokeIt ||= !!fits;
  $("story").textContent = fits ? fits.say.replace("It takes", "Now it takes") : count === sums.length ? "" : "Between two digits it gets confused.";
  offer({ next: brokeIt ? "Now repair one" : "", undo: !!changed });
}
function toPlay() {
  scene = play; breakIt(null);
  if (!typed) sum = SHOW[0];
  stage.classList.remove("dare"); $("sixteen").hidden = true; $("track").classList.remove("idle");
  slide.disabled = false;
  Object.assign(slide, { min: GLOW.from, max: GLOW.to });
  slide.setAttribute("aria-label", `The number that says how large a ${GLOW.digit} is`);
  $("bead").textContent = GLOW.digit;
  $("title").textContent = title; $("lead").textContent = lead;
  $("digits").replaceChildren(...GLOW.reads.map(([d, v]) => { const s = document.createElement("span"); s.textContent = d; s.style.setProperty("--at", at(v)); return s; }));
}

let chosen = null, tried = new Set(), away = [], was = 0;
const ROW = 16 * Math.floor(BROKEN.index / 16);
function dare({ count }) {
  const solved = count >= 99;
  if (!changed) was = count;
  if (chosen !== null) {
    const moved = changed ? params[changed.table][changed.index] - start(changed) : 0;
    place(moved);
    $("value").innerHTML = `You moved it by <b>${signed(moved)}</b>`;
    slide.setAttribute("aria-valuetext", `Moved by ${signed(moved)}. ${count} of ${sums.length} sums right`);
  } else $("value").textContent = "";
  slide.disabled = chosen === null;
  $("track").classList.toggle("idle", slide.disabled);
  if (solved) {
    $("title").textContent = "You repaired an AI.";
    $("lead").textContent = `It was one of 1,746 numbers. Nobody wrote them there. The AI found them when it learned.`;
    $("story").textContent = changed.index === BROKEN.index ? "It can carry again." : "It can carry again. You did not even touch the broken number: there was a second way.";
    offer({ next: "See the whole AI", undo: true });
    return;
  }
  dareWords();
  $("story").textContent = !changed ? (chosen === null ? hinted() : "Now drag it, to both sides.") : count >= was + 40 ? "Much better. But it is not whole yet." : count > was + 5 ? "A little better. Is it this one?" : count < was - 5 ? "Worse." : "Still broken. Try the others.";
  offer({ undo: !!changed, hint: tried.size >= 3 && away.length < 14 });
}
const hinted = () => (away.length ? `It is one of the ${16 - away.length} bright ones.` : "Pick a circle.");
function dareWords() {
  $("title").textContent = "It forgot how to carry.";
  $("lead").textContent = "Someone changed one of these 16 numbers. Find it and drag it until the sums are right.";
}
function toDare() {
  scene = dare; stage.classList.add("dare"); stage.classList.remove("fresh");
  chosen = null; tried = new Set(); away = [];
  breakIt(BROKEN);
  sum = [99, 1]; typed = false;
  Object.assign(slide, { min: -3, max: 3 });
  slide.setAttribute("aria-label", "The number that you picked");
  $("digits").replaceChildren(); $("bead").textContent = "";
  $("sixteen").hidden = false;
  $("sixteen").replaceChildren(...Array.from({ length: 16 }, (_, k) => {
    const label = document.createElement("label"), input = document.createElement("input");
    Object.assign(input, { type: "radio", name: "one", value: k });
    input.setAttribute("aria-label", `Number ${k + 1}`);
    input.onchange = () => {
      restore(); chosen = k; tried.add(k); label.className = "tried"; look();
    };
    label.append(input, document.createElement("span"));
    return label;
  }));
  look();
  $("sixteen").querySelector("input").focus({ preventScroll: true });
  if (scrollY > 40) scrollTo(0, 0);
}
/** Takes half of the numbers that are left out of the game. */
$("hint").onclick = () => {
  const open = [...$("sixteen").children].map((_, k) => k).filter((k) => !away.includes(k) && ROW + k !== BROKEN.index);
  const gone = open.sort((a, b) => tried.has(b) - tried.has(a)).slice(0, Math.ceil((open.length + 1) / 2));
  away.push(...gone);
  gone.forEach((k) => { const label = $("sixteen").children[k]; label.className = "out"; label.firstChild.disabled = true; });
  const at = $("sixteen").querySelector(":checked");
  if (at) at.checked = false;
  chosen = null; restore();
  look();
};

slide.oninput = () => {
  stage.classList.remove("fresh");
  if (scene === play) {
    if (!typed) sum = SHOW[0];
    put(GLOW, +slide.value);
  } else if (chosen !== null) {
    const it = { table: BROKEN.table, index: ROW + chosen };
    put(it, start(it) + +slide.value);
  }
  look();
};
$("undo").onclick = () => { restore(); look(); };
$("next").onclick = () => {
  if (scene === play) return toDare();
  $("inside").scrollIntoView({ behavior: CALM.matches ? "auto" : "smooth" });
  $("cells").focus({ preventScroll: true });
};
inputs.forEach((input, i) => {
  input.onfocus = () => input.select();
  input.oninput = () => {
    input.value = input.value.replace(/\D/g, "").slice(0, 3);
    typed = true; sum = [...sum]; sum[i] = +input.value;
    look();
  };
  input.onblur = () => { input.value = sum[i]; };
});

// ---------------------------------------------------------------- all numbers of the AI
// Where each table stands: its rows, its column of blocks and its top row.
const TABLES = { sign: [11, 0, 0], column: [3, 1, 0], line: [4, 1, 5], loud: [1, 2, 0], ask: [16, 0, 13], key: [16, 1, 13], bring: [16, 2, 13], out: [16, 0, 31], up: [16, 1, 31], bias: [1, 2, 31], down: [10, 2, 34] };
const MEANS = {
  sign: (r) => `one of 16 numbers that stand for ${r === 10 ? "=" : r}`, column: (r) => `says "this is the column of the ${["ones", "tens", "hundreds"][r]}"`,
  line: (r) => `says "this is ${["the first number", "the second number", "where a digit goes", "where a carry goes"][r]}"`,
  ask: () => "helps to ask for the signs that it needs", key: () => "helps a sign to say what it is", bring: () => "decides what a sign hands over",
  loud: (r, c) => `how loud head ${c + 1} is`, out: () => "mixes in what the two heads found", up: (r) => `feeds neuron ${r + 1}`,
  bias: (r, c) => `when neuron ${c + 1} wakes up`, down: (r) => `how much a neuron wants to write ${r === 8 ? "an" : "a"} ${r}`,
};
const told = $("told").textContent, canvas = $("cells"), WIDE = 3 * 16 + 2 * 2, HIGH = 47, NAME = 1.7;
let pick = { table: GLOW.table, index: GLOW.index }, lit = [], drawing = false, seen = false;
const width = (t) => Math.min(16, params[t].length / TABLES[t][0]);
const spot = (t, i) => [TABLES[t][1] * 18 + i % width(t), TABLES[t][2] + NAME + Math.floor(i / width(t))];
function map() {
  if (drawing || !seen) return;
  drawing = true;
  requestAnimationFrame(() => {
    drawing = false;
    const w = canvas.clientWidth, dpr = devicePixelRatio || 1, u = w / WIDE, h = Math.round((HIGH + 0.5) * u);
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) { canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr); }
    const c = canvas.getContext("2d");
    c.setTransform(dpr * u, 0, 0, dpr * u, 0, 0);
    c.clearRect(0, 0, WIDE, HIGH + 1);
    c.globalAlpha = 1;
    c.font = "1.45px ui-monospace, Menlo, Consolas, monospace";
    for (const t in TABLES) {
      const on = lit.includes(t), [x0, y0] = spot(t, 0);
      c.fillStyle = on ? "#ffb545" : "#a9a4b0";
      c.globalAlpha = 1;
      c.fillText(t, x0, y0 - 0.45);
      params[t].forEach((v, i) => {
        const [x, y] = spot(t, i), strong = Math.min(1, Math.abs(v) / 1.6);
        c.globalAlpha = 0.13 + 0.87 * strong ** 0.6;
        c.fillStyle = on ? "#ffb545" : v < 0 ? "#8aa2ff" : "#f4f0e6";
        c.fillRect(x + 0.1, y + 0.1, 0.8, 0.8);
      });
    }
    c.globalAlpha = 1;
    const mark = (p, r) => { const [x, y] = spot(p.table, p.index); c.fillStyle = "#ffb545"; c.shadowColor = "#ffb545"; c.shadowBlur = 14 * dpr; c.beginPath(); c.arc(x + 0.5, y + 0.5, r, 0, 7); c.fill(); c.shadowBlur = 0; };
    mark(pick, 0.95);
  });
}
function picked() {
  const { table, index } = pick, w = width(table), value = params[table][index], now = Math.min(4, Math.max(-4, value));
  $("picked").innerHTML = `<b>${signed(value)}</b> in ${table}: ${MEANS[table](Math.floor(index / w), index % w)}`;
  $("any").value = now;
  $("free").style.setProperty("--at", (now + 4) / 8);
  $("any").setAttribute("aria-valuetext", signed(value));
  $("back").disabled = !changed;
  map();
}
/** The scene below the story: any number of the AI. */
function free({ count, fits }) {
  $("told").textContent = fits ? fits.say : count === sums.length ? "All 100 sums are right." : `${count} of 100 sums are right. There is no simple pattern.`;
  picked();
}
function toFree() {
  if (scene === free) return;
  toPlay(); look(); clearTimeout(tell); scene = free; stage.classList.remove("fresh");
}
function choose(table, index) { toFree(); restore(); pick = { table, index }; look(); tellMap(); }
let mapTell = 0;
function tellMap() { clearTimeout(tell); clearTimeout(mapTell); mapTell = setTimeout(() => { $("status").textContent = `${$("picked").textContent}. ${$("told").textContent}`; }, 300); }
function under(e) {
  const box = canvas.getBoundingClientRect(), u = box.width / WIDE, x = (e.clientX - box.left) / u, y = (e.clientY - box.top) / u;
  let near = null, d = 9;
  for (const t in TABLES) params[t].forEach((_, i) => { const [a, b] = spot(t, i), far = (a + 0.5 - x) ** 2 + (b + 0.5 - y) ** 2; if (far < d) { d = far; near = [t, i]; } });
  if (near && (near[0] !== pick.table || near[1] !== pick.index || scene !== free)) choose(...near);
}
canvas.onclick = under;
canvas.onpointermove = (e) => { if (e.buttons) under(e); };
canvas.onkeydown = (e) => {
  const step = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[e.key];
  if (!step) return;
  e.preventDefault();
  // The nearest number in that direction, also in the next table.
  const [x, y] = spot(pick.table, pick.index);
  let near = null, d = Infinity;
  for (const t in TABLES) params[t].forEach((_, i) => {
    const [a, b] = spot(t, i), along = (a - x) * step[0] + (b - y) * step[1], off = Math.abs((a - x) * step[1]) + Math.abs((b - y) * step[0]);
    if (along > 0.5 && along + 3 * off < d) { d = along + 3 * off; near = [t, i]; }
  });
  if (near) choose(...near);
};
$("any").oninput = () => { toFree(); put(pick, +$("any").value); look(); tellMap(); };
$("back").onclick = () => { restore(); look(); tellMap(); };
let odd = 0;
$("odd").onclick = () => {
  toFree();
  const p = STRANGE[odd++ % STRANGE.length];
  restore(); pick = { table: p.table, index: p.index }; put(pick, p.value); look(); tellMap();
};
// The story goes back to its start when the visitor touches it again.
const again = () => { if (scene === free) { toPlay(); look(); picked(); $("told").textContent = told; } };
$("stage").addEventListener("pointerdown", again, true);
$("stage").addEventListener("focusin", again);

// ---------------------------------------------------------------- the program, slowly
$("zeros").textContent = `${Object.values(untouched).reduce((n, x) => n + x.filter((v) => Math.abs(v) < 0.005).length, 0).toLocaleString("en-US")} of them are 0.00, because the AI keeps only what it needs.`;
$("program").append(...program.trimEnd().split("\n").map((line) => {
  const s = document.createElement("span");
  s.textContent = line; s.style.setProperty("--in", /^ */.exec(line)[0].length); if (line.trim().startsWith("//")) s.className = "note";
  return s;
}));
// The lines that run for every sign that it writes, by how they start, and the tables that they read.
const STEPS = [["let answer =", ["column", "line"]], ["let place =", ["column", "line"]], ["let x = m.sign", ["sign"]], ["let look =", ["ask", "key"]], ["let got =", ["bring", "loud"]],
  ["let x = x +", ["out"]], ["let on =", ["up", "bias"]], ["return (on", ["down"]]];
const lines = STEPS.map(([start, tables]) => ({ line: [...$("program").children].find((s) => s.textContent.trim().startsWith(start)), tables }));
let running = !CALM.matches, inView = false, beat = 0, sign = 0, slow = 0;
function tick() {
  if (!running || !inView) return;
  const s = SHOW[slow % SHOW.length], [wrote] = add([s]);
  lines.forEach(({ line }, i) => line.classList.toggle("on", i === beat));
  lit = lines[beat].tables;
  const got = [wrote[5], wrote[4], wrote[2], wrote[0]], done = sign + (beat === lines.length - 1 ? 1 : 0), seen = [6, 5, 3, 1];
  const text = got.map((d, k) => (done >= seen[k] ? d : "\u00b7")).join("");
  $("writes").innerHTML = `${s[0]} + ${s[1]} = <b>${done === WRITES ? number(wrote) : text}</b>`;
  if (beat === 0) { // keeps the lines that run in view without moving the page
    const box = $("program"), top = lines[0].line.offsetTop - box.offsetTop;
    box.scrollTo({ top: Math.max(0, top - box.clientHeight / 4), behavior: "smooth" });
  }
  map();
  if (++beat === lines.length) { beat = 0; if (++sign === WRITES) { sign = 0; slow++; } }
}
setInterval(tick, 420);
function run(on) { running = on; $("play").textContent = on ? "Pause" : "Run it slowly"; if (!on) { lines.forEach(({ line }) => line.classList.remove("on")); lit = []; map(); } else tick(); }
$("play").onclick = () => run(!running);
new IntersectionObserver(([e]) => { inView = e.isIntersecting; }, { threshold: 0.2 }).observe($("code"));
$("copy").onclick = async () => {
  try { await navigator.clipboard.writeText($("commands").textContent); $("copy").textContent = "Copied"; }
  catch { getSelection().selectAllChildren($("commands")); $("copy").textContent = "Selected"; }
  setTimeout(() => { $("copy").textContent = "Copy the commands"; }, 1800);
};
addEventListener("resize", map);
new IntersectionObserver(([e]) => { seen = e.isIntersecting; map(); }, { rootMargin: "200px" }).observe(canvas);

toPlay(); look(); picked(); run(running);
clearTimeout(tell); $("status").textContent = "";
stage.classList.add("fresh");
work();
document.documentElement.dataset.ready = "yes";

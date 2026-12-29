import { CLEAN, WAYS, after, fromText, isClean, joined, proves, toText } from "./puzzle.js";
import { CALM, Picture } from "./picture.js";

const $ = (id) => document.getElementById(id);
const film = Number(new URLSearchParams(location.search).get("film")); // ?film=3 shows race 3 of the file
const load = async (url) => {
  const reply = await fetch(url);
  if (!reply.ok) throw new Error(`${url}: HTTP status ${reply.status}`);
  return reply.json();
};
const WHY = "On a real chip every move can cause an error. Fewer moves mean fewer errors.";
const HOW = "Each ring is a qubit, the bit of a quantum computer. Press the button or tap two dots that a line joins. That is one move.";
const TANGLE = 120;          // moves of the button
const SHOW = 8000;           // ms for the AI to untangle a chip
// The ms before move i of a race, the same on both sides. The clean chip shows its layout and tangles before that. The last moves
// before the shorter circuit ends are slow, so that a lead of one move can be seen.
const raceGap = (i, shorter) => (i === 0 ? 3400 : i < shorter - 4 ? 190 : 480);
const plural = (n) => `${n} move${n === 1 ? "" : "s"}`;

const [layout, { puzzles }] = await Promise.all([load("model/layout.json"), load("race.json")]).catch((e) => {
  $("line").textContent = "The page did not load. Open it again.";
  $("why").textContent = `${e.message}. If you run it yourself, make the model with scripts/untangle.py.`;
  $("tangle").hidden = true;
  throw e;
});
const SIZE = `${(layout.bytes / 1e6).toFixed(1)} MB`;

// ---------------------------------------------------------------- a clock for everything that moves
const pictures = new Set(), plays = new Set();
let last = null, paused = false;
function frame(now) {
  const ms = last === null ? 0 : Math.min(now - last, film ? Infinity : 100); // a film keeps to the clock
  last = now;
  for (const p of plays) p(paused ? 0 : ms);
  for (const p of pictures) p.draw(ms);
  requestAnimationFrame(frame);
}

/** Plays moves from these rows. `gaps` are the ms before each move. */
function play(picture, rows, moves, gaps, each) {
  let i = 0, wait = gaps[0], stop;
  const over = new Promise((ok) => {
    const step = (ms) => {
      for (wait -= ms; wait <= 0; wait += gaps[i] ?? 0) {
        rows = after(rows, moves[i]);
        picture.move(rows, moves[i], gaps[i]);
        each(++i, rows);
        if (i === moves.length) { plays.delete(step); return ok(true); }
      }
    };
    stop = () => { plays.delete(step); ok(false); };
    if (moves.length) plays.add(step); else ok(true);
  });
  return { over, stop };
}
/** Waits on the same clock. It stands still while the visitor reads below. */
function wait(ms) {
  let stop;
  const over = new Promise((ok) => {
    const step = (gone) => { if (scrollY < 60 && !$("more").open && (ms -= gone) <= 0) { plays.delete(step); ok(true); } };
    stop = () => { plays.delete(step); ok(false); };
    plays.add(step);
  });
  return { over, stop };
}
// Slow to begin, quick in the middle and slow for the last pieces.
function gapsFor(n) {
  const weight = Array.from({ length: n }, (_, i) => 1 + 1.6 * Math.exp(-i / 2) + 2.4 * Math.exp(-(n - 1 - i) / 1.4));
  const all = weight.reduce((a, b) => a + b, 0), time = Math.min(SHOW, n * 500);
  return weight.map((w) => w / all * time);
}

// ---------------------------------------------------------------- the AI
let worker = null, asked = 0;
const waiting = new Map(); // the questions without an answer, by number
function start() {
  worker = new Worker("worker.js", { type: "module" });
  // The next question starts it again after an error.
  const fail = (why) => { worker.terminate(); worker = null; for (const w of waiting.values()) w.no(new Error(why)); waiting.clear(); };
  worker.onmessage = ({ data }) => {
    if (data.error) return fail(data.error);
    const w = waiting.get(data.id);
    if (data.depth) w?.step(data.depth);
    if (data.moves) { waiting.delete(data.id); w?.ok(data); }
  };
  worker.onerror = () => fail("The AI did not load. Press Solve again.");
}
function ask(rows, step = () => {}) {
  if (!worker) start();
  return new Promise((ok, no) => { waiting.set(++asked, { ok, no, step }); worker.postMessage({ id: asked, rows }); });
}

// ---------------------------------------------------------------- the visitor plays
const picture = new Picture($("solo").querySelector("canvas"), layout.pairs);
let rows = CLEAN;
let begin = null;     // where a try by hand began, or null while the visitor tangles
let target = null;    // the moves to beat
let byAI = false;     // true if the AI needed that many here. A link can say any number
let path = [];        // the moves made by hand or by the button since the start
let running = null;   // what plays now, or null
let turn = 0;         // goes up when the visitor does something else, so that old work stops
let shared = "";

const buttons = ["solve", "send", "again", "next", "tangle", "try", "undo", "watch", "models", "pause"];
/** One big line, one line and a small one. */
function say(line, why = "", big = "") {
  $("line").textContent = line; $("why").textContent = why; $("said").textContent = `${big} ${line} ${why}`;
  bigger(big);
}
function bigger(text, length = text.length) { $("big").textContent = text; $("big").style.setProperty("--n", length); }
function offer(...names) { for (const name of buttons) $(name).hidden = !names.includes(name); }
function number(n, unit = n === 1 ? "move" : "moves") { $("count").textContent = n ?? ""; $("unit").textContent = n === null ? "" : unit; }
function halt() { turn++; running?.stop(); running = null; picture.chosen = null; pause(false); return turn; }
function pause(on) { paused = on; $("pause").textContent = on ? "Go on" : "Pause"; }
/** What the stage holds: "solo", "race" or "end". And which step of the story it is. */
function scene(name, step) {
  $("stage").className = name; $("solo").hidden = name === "race"; $("race").hidden = name !== "race"; $("goal").hidden = $("code").hidden = $("links").hidden = name !== "end";
  if (name !== "race") { pictures.clear(); pictures.add(picture); }
  $("more").open = false; $("aboutSolve").hidden = name === "race"; $("aboutRace").hidden = name !== "race";
  $("chip").textContent = "A quantum chip with 8 qubits";
  [...$("steps").children].forEach((b, i) => { if (i === step) b.setAttribute("aria-current", "step"); else b.removeAttribute("aria-current"); });
}
const PLAY = 4; // the step where the visitor plays

function clean(line = "Your turn. Tangle it.", why = HOW) {
  halt(); scene("solo", PLAY); rows = CLEAN; begin = target = null; path = [];
  picture.show(rows); picture.hands = true;
  number(null); say(line, why); offer("tangle", "watch");
  $("tangle").textContent = "Tangle it"; $("tangle").className = "main";
}

function hand(move) {
  if (running) return;
  rows = after(rows, move); path.push(move);
  picture.move(rows, move, 300);
  moved();
}
function moved() {
  number(path.length);
  if (begin) {
    if (isClean(rows)) return beaten();
    offer("solve", "undo"); $("undo").disabled = !path.length;
    return;
  }
  if (isClean(rows)) return clean("Clean again.");
  $("tangle").textContent = "Tangle more"; $("tangle").className = "";
  say("You tangled it. Can the AI untangle it?", "A clean chip has eight perfect rings.");
  offer("solve", "tangle", "undo"); $("undo").disabled = false;
}
function undo() {
  if (running || !path.length) return;
  const move = path.pop();
  rows = after(rows, move); picture.move(rows, move, 300);
  moved();
}

function randomMoves(n, before) {
  return Array.from({ length: n }, () => {
    let m;
    do m = layout.moves[Math.floor(Math.random() * layout.moves.length)]; while (m === before);
    return before = m;
  });
}
/** Takes the puzzle out of the address. */
function forget() { history.replaceState(null, "", location.pathname + location.search); }

async function tangle() {
  const mine = halt();
  if (begin || isClean(rows)) { rows = begin = target = null; rows = CLEAN; path = []; picture.show(rows); }
  picture.hands = false;
  const moves = randomMoves(TANGLE, path.at(-1));
  if (isClean(moves.reduce(after, rows))) return tangle();
  scene("solo", PLAY); forget();
  say("Tangling.", ""); offer();
  running = play(picture, rows, moves, moves.map(() => 24), (_, now) => { rows = now; number(path.push(moves[_ - 1])); });
  if (!(await running.over) || mine !== turn) return;
  running = null; picture.hands = true; moved();
}

async function solve() {
  const mine = halt(), puzzle = begin ?? rows, tangled = begin ? null : path.length, byHand = begin ? path.length : 0;
  running = { stop() {} };
  rows = puzzle; picture.hands = false; picture.move(rows, [0, 0], 0);
  number(null); offer(); say("The AI is thinking.", "It runs in this tab and sends nothing to a server. The whole AI is about as big as one photo.");
  let answer;
  try {
    answer = await ask(puzzle, (depth) => { if (mine === turn) number(depth, "moves looked ahead"); });
  } catch (e) {
    if (mine !== turn) return;
    running = null; number(null); say("The AI did not answer.", e.message); offer("solve", "tangle");
    return;
  }
  if (mine !== turn) return;
  const { moves } = answer;
  // The proof: only an answer that leaves a clean chip is shown.
  if (!proves(puzzle, moves, layout.pairs)) {
    running = null; number(null); say("This answer was wrong, so it is not shown."); offer("tangle");
    return;
  }
  number(0); say("The AI untangles it.", WHY);
  running = play(picture, puzzle, moves, gapsFor(moves.length), (i, now) => { rows = now; number(i); });
  if (!(await running.over) || mine !== turn) return;
  running = null; picture.win();
  const goal = Math.min(moves.length, target ?? Infinity); // a friend may have needed fewer
  target = goal; byAI = goal === moves.length;
  $("list").hidden = false;
  $("gates").textContent = [...moves].reverse().map(([a, b]) => `${a}->${b}`).join(" ");
  const link = `${location.origin}${location.pathname}#${toText(puzzle)}-${target}`;
  history.replaceState(null, "", link);
  const what = tangled === null ? `A ${SIZE} AI in my browser untangled this chip in ${plural(moves.length)}.`
    : `I tangled it with ${plural(tangled)}. A ${SIZE} AI in my browser untangled it in ${moves.length}.`;
  shared = `${what} Can you beat ${target}? ${link}`;
  say(what, byHand ? `You made ${plural(byHand)} by hand. ${WHY}` : WHY);
  begin = puzzle; path = [];
  $("send").textContent = "Send it to a friend"; $("try").textContent = `Try to beat ${target}`;
  $("tangle").textContent = "Tangle again"; $("tangle").className = "";
  offer("send", "try", "tangle", "watch");
}

/** The visitor starts from this puzzle and tries to need fewer than `to` moves. */
function challenge(puzzle, to, fromAI = false) {
  halt(); scene("solo", PLAY); byAI = fromAI; begin = rows = puzzle; target = to; path = [];
  picture.show(rows); picture.hands = true;
  number(0); offer("solve", "undo"); $("undo").disabled = true;
  say(to ? `Can you beat ${to}?` : "Can you untangle it?", "Tap a dot and then one that a line joins to it. That is one move. The aim is eight perfect rings.");
}
function beaten() {
  const n = path.length;
  picture.win(); picture.hands = false; picture.chosen = null;
  const link = `${location.origin}${location.pathname}#${toText(begin)}-${Math.min(n, target || n)}`;
  const what = `I untangled it by hand in ${plural(n)}.` + (target ? ` ${byAI ? "The AI needed" : "The number to beat was"} ${target}.` : "");
  shared = `${what} Can you beat ${Math.min(n, target || n)}? ${link}`;
  say(what, WHY);
  $("send").textContent = "Send it to a friend"; $("tangle").textContent = "Tangle a new one"; $("tangle").className = "";
  offer("send", "tangle", "watch");
}

async function copy(text, button, name) {
  try { await navigator.clipboard.writeText(text); button.textContent = "Copied"; }
  catch { button.textContent = "Copy did not work"; }
  setTimeout(() => { button.textContent = name; }, 1600);
}
async function send() {
  if (navigator.share && matchMedia("(pointer: coarse)").matches) {
    try { return await navigator.share({ text: shared }); } catch (e) { if (e.name === "AbortError") return; }
  }
  copy(shared, $("send"), "Send it to a friend");
}

function tap(q) {
  if (running || !picture.hands || q === null) return;
  const from = picture.chosen;
  if (from !== null && joined(layout.pairs, from, q)) { picture.chosen = null; hand([from, q]); }
  else picture.chosen = from === q ? null : q;
}
/** Where a qubit is on the screen now. */
export function where(q) { const box = picture.canvas.getBoundingClientRect(), [x, y] = picture.spot(q); return [box.left + x, box.top + y]; }
picture.canvas.onpointerdown = (e) => { const box = picture.canvas.getBoundingClientRect(); tap(picture.hit(e.clientX - box.left, e.clientY - box.top)); };
$("qubits").append(...picture.qubits.map((q) => Object.assign(document.createElement("button"), { type: "button", textContent: `Qubit ${q}`, onclick: () => tap(q), onfocus: (e) => { if (e.target.matches(":focus-visible")) picture.focus = q; }, onblur: () => { picture.focus = null; } })));

// ---------------------------------------------------------------- the race
const heats = puzzles.map((p) => [Math.random(), p]).sort(([a], [b]) => a - b).map(([, p]) => p);
let heat = 0;
const TRAINED = { "1.9 MB AI": "Trained with frugl on one processor core in about an hour", "IBM's Qiskit AI": "Trained by IBM on NVIDIA A100 GPUs" };
function lanes(puzzle) {
  return puzzle.sides.map(({ name, gates }) => {
    const board = document.createElement("div"), title = document.createElement("h2"), canvas = document.createElement("canvas");
    const count = document.createElement("div"), n = document.createElement("span"), unit = document.createElement("small");
    board.className = "board"; count.className = "count"; title.textContent = name; unit.textContent = "moves"; n.textContent = 0;
    canvas.setAttribute("role", "img"); canvas.setAttribute("aria-label", `The chip that ${name} untangles`);
    count.append(n, unit); board.append(title, canvas, count);
    if (TRAINED[name]) title.append(Object.assign(document.createElement("small"), { textContent: TRAINED[name] }));
    $("race").append(board);
    const p = new Picture(canvas, puzzle.pairs);
    p.hands = true; pictures.add(p);
    // The moves that untangle are the gates of the circuit from the last to the first.
    return { p, n, unit, name, moves: [...gates].reverse() };
  });
}
async function race(mine) {
  const puzzle = film ? puzzles[(film - 1) % puzzles.length] : heats[heat++ % heats.length];
  pictures.clear(); $("race").replaceChildren();
  $("chip").textContent = `Qubits joined as in IBM layout ${puzzle.layout}, puzzle ${puzzle.index + 1}`;
  puzzle.start = puzzle.matrix.map((r) => parseInt(r, 2));
  const sides = lanes(puzzle), wrong = sides.find((s) => !proves(puzzle.start, s.moves, puzzle.pairs));
  offer("next", "pause");
  if (wrong) return say(`The answer of ${wrong.name} is wrong, so this race is not shown.`);
  const made = "Both answers were made before. Chance picked this race out of 40.";
  if (film) say("The same tangle. The same speed.\nWho needs fewer moves?\nBoth answers were made before.");
  else say("The same tangle for two AIs. The same speed.", made, "Who needs fewer moves?");
  const [ours, theirs] = sides.map((s) => s.moves.length), shorter = Math.min(ours, theirs);
  let clean = 1500;
  const tangled = (ms) => {
    if ((clean -= ms) > 0) return;
    plays.delete(tangled);
    for (const { p } of sides) { p.hands = false; p.move(puzzle.start, [0, 0], 0); p.glide = 220; }
  };
  plays.add(tangled);
  const runs = sides.map((s) => {
    const run = play(s.p, puzzle.start, s.moves, s.moves.map((_, i) => raceGap(i, shorter)), (i) => { s.n.textContent = i; });
    run.over.then((all) => { if (all) { s.p.win(); s.unit.textContent = "moves. Untangled."; } });
    return run;
  });
  running = { stop() { plays.delete(tangled); runs.forEach((r) => r.stop()); } };
  await Promise.all(runs.map((r) => r.over));
  if (mine !== turn) return;
  running = null;
  if (film) {
    const [a, b] = [...sides].sort((x, y) => x.moves.length - y.moves.length);
    say((ours === theirs ? `A tie. Both need ${plural(ours)}.` : `Winner: ${a.name}. ${shorter} moves against ${b.moves.length}.`) + "\nFewer moves mean fewer errors.");
    return;
  }
  const lead = puzzles.map(({ sides: [a, b] }) => Math.sign(b.gates.length - a.gates.length)), count = (x) => lead.filter((l) => l === x).length;
  const how = ours < theirs ? "" : ours === theirs ? "A tie this time. " : "IBM's AI wins this one. ";
  say(`${how}The AI trained with frugl needs fewer moves in ${count(1)} of ${lead.length} races on four of IBM's 8-qubit layouts. The same in ${count(0)}, more in ${count(-1)}.`, made, `${ours} moves against ${theirs}`);
  $("next").textContent = "See how it is made"; offer("next", "again", "models");
  return 8000;
}

// ---------------------------------------------------------------- the story
// Each part shows one thing, plays it and gives the ms until the next part. The visitor can go on at any time.
const STEP = [0, 0, 0, 1, 2, 3]; // the button at the top that belongs to each part
const STORY = [
  async () => {
    say("ways to tangle the 8 qubits of a quantum chip", "Each strand of light is a qubit, the bit of a quantum computer.", WAYS.toLocaleString("en"));
    if (CALM) return picture.show(tale.first);
    picture.show(CLEAN);
    const text = $("big").textContent, show = (n) => bigger(n, text.length); // the size stays while the number grows
    show("1");
    running = play(picture, CLEAN, tale.tangle, tale.tangle.map((_, i) => (i ? 24 : 350)), (i) =>
      show(i === TANGLE ? text : BigInt(Math.round(Number(WAYS) ** (i / TANGLE))).toLocaleString("en")));
    await running.over;
    return 1900;
  },
  async () => {
    say("to look at them all, a million every second", "", "170,000 years");
    if (CALM) return picture.show(tale.first);
    running = play(picture, tale.first, tale.look, tale.look.map(() => 60), () => {});
    await running.over;
    return 1200;
  },
  async () => {
    say("Each move is a gate on the chip. Untangle it in few moves and you get fewer errors.", "Quantum programs contain many tangles like this.", "Every move adds errors");
    if (CALM) return picture.show(tale.rows);
    $("count").className = "hot";
    running = play(picture, tale.second, tale.lost, tale.lost.map(() => 420), (i) => number(i));
    await running.over;
    return 900;
  },
  async (mine) => {
    picture.show(tale.rows);
    say("It looks for a short way out.", "", "The AI is thinking");
    let answer;
    try { answer = await (tale.answer ??= ask(tale.rows)); } catch (e) {
      if (mine !== turn) return;
      tale.answer = null; clean("The AI did not answer.", e.message);
      return;
    }
    if (mine !== turn) return;
    const { moves, scored, seconds } = answer;
    if (!proves(tale.rows, moves, layout.pairs)) return say("This answer was wrong, so it is not shown.");
    number(0);
    say(`An AI looked at ${scored.toLocaleString("en")} of them and found a short way out. Live in your browser.`, "", `${Math.max(0.1, seconds).toFixed(1)} seconds`);
    running = play(picture, tale.rows, moves, gapsFor(moves.length).map((ms, i) => ms * 0.62 + (i ? 0 : 1300)), (i) => number(i));
    if (!(await running.over)) return;
    picture.win();
    say(`The AI is ${SIZE}, about as big as one photo. It learned from random tangles alone.`, "", `Untangled in ${plural(moves.length)}`);
    $("next").textContent = "Race IBM's Qiskit AI"; $("tangle").textContent = "Tangle it yourself"; $("tangle").className = ""; offer("next", "tangle");
    return 5000;
  },
  race,
  async () => {
    picture.show(CLEAN); picture.win();
    if (document.activeElement === $("next")) $("links").firstElementChild.focus({ preventScroll: true }); // the keyboard goes on from here
    offer();
    const lines = $("program").children;
    say(`If it has a goal and moves, train an AI that looks for a way. This one is ${lines.length || 42} lines of frugl.`, "", "Got a hard problem?");
    if (CALM) return;
    // The program lights up line by line and the panel follows, until the visitor scrolls it.
    let at = 0, follow = true;
    const box = $("program");
    box.scrollTop = 0;
    for (const l of lines) l.className = "off";
    box.onwheel = box.ontouchstart = box.onpointerdown = box.onkeydown = () => { follow = false; };
    const step = (ms) => {
      for (const to = Math.min(lines.length, (at += ms / 90)), l = lines; step.lit < to; step.lit++) l[step.lit].className = "";
      if (follow && step.lit) box.scrollTop = lines[step.lit - 1].offsetTop + 60 - box.clientHeight;
      if (step.lit >= lines.length) plays.delete(step);
    };
    step.lit = 0; plays.add(step);
    running = { stop() { plays.delete(step); for (const l of lines) l.className = ""; } };
  },
];
let part = 0, auto = true; // auto: the story goes on to the next step by itself
let tale = null;           // the tangle of the story and the answer of the AI
function newTale() {
  const [tangle, look, lost] = [TANGLE, 40, 6].map((n) => randomMoves(n));
  const first = tangle.reduce(after, CLEAN), second = look.reduce(after, first), rows = lost.reduce(after, second);
  tale = { tangle, look, lost, first, second, rows, answer: null };
  if (isClean(rows)) newTale();
}
async function tell(i) {
  const mine = halt();
  part = i; forget();
  if (!tale || i === 0) newTale();
  scene(i === 4 ? "race" : i === 5 ? "end" : "solo", STEP[i]);
  rows = CLEAN; begin = target = null; path = []; picture.hands = false; number(null); $("count").className = "";
  $("next").textContent = "Next"; offer("next", ...(CALM ? [] : ["pause"]));
  const hold = await STORY[i](mine);
  if (mine !== turn || !hold || CALM || (!auto && STEP[i] !== STEP[i + 1])) return;
  running = wait(hold);
  if (await running.over && mine === turn) tell(i + 1);
}
/** The visitor chose this part, so the story does not run away from it. */
function visit(i) { auto = false; tell(i); }

// ---------------------------------------------------------------- the start
async function program() {
  const reply = await fetch("model/circuits.frugl");
  if (!reply.ok) return;
  $("program").replaceChildren(...(await reply.text()).trimEnd().split("\n").map((text) => {
    const line = document.createElement("span"), at = text.indexOf("//"), code = at < 0 ? text : text.slice(0, at);
    for (const word of code.split(/\b(const|model|param|fn|let|return|train|data|batch|loss|optimizer|steps)\b(?=\s+[^\s=])/)) line.append(/^[a-z]+$/.test(word) ? Object.assign(document.createElement("b"), { textContent: word }) : word);
    if (at >= 0) line.append(Object.assign(document.createElement("i"), { textContent: text.slice(at) }));
    line.append("\n");
    return line;
  }));
}
function open() {
  const [, puzzle, to] = /^#([0-9a-f]{16})(?:-([1-9]\d?))?$/.exec(location.hash) ?? [], rows = puzzle && fromText(puzzle);
  if (rows && !isClean(rows)) challenge(rows, Number(to) || null); else if (location.hash === "#play") clean(); else tell(0);
}

$("tangle").onclick = tangle; $("solve").onclick = solve; $("undo").onclick = undo; $("send").onclick = send;
$("try").onclick = () => challenge(begin, target, byAI);
$("next").onclick = () => tell(part + 1); $("pause").onclick = () => pause(!paused);
$("watch").onclick = $("again").onclick = () => visit(4);
[...$("steps").children].forEach((b, i) => { b.onclick = () => (i === PLAY ? clean() : visit(STEP.indexOf(i))); });
$("copy").onclick = () => copy($("gates").textContent, $("copy"), "Copy the gates");
addEventListener("hashchange", open);

if (film) { document.body.classList.add("film"); scene("race"); race(halt()); }
else {
  open(); program();
  // The picture moves before the AI loads. The story has its answer ready when it needs it.
  setTimeout(() => { if (tale) (tale.answer ??= ask(tale.rows)).catch(() => {}); else if (!worker) start(); }, 700);
}
requestAnimationFrame(frame);

import { CLEAN, after, fromText, isClean, joined, proves, toText } from "./puzzle.js";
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
let last = null;
function frame(now) {
  const ms = last === null ? 0 : Math.min(now - last, film ? Infinity : 100); // a film keeps to the clock
  last = now;
  for (const p of plays) p(ms);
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
// Slow to begin, quick in the middle and slow for the last pieces.
function gapsFor(n) {
  const weight = Array.from({ length: n }, (_, i) => 1 + 1.6 * Math.exp(-i / 2) + 2.4 * Math.exp(-(n - 1 - i) / 1.4));
  const all = weight.reduce((a, b) => a + b, 0), time = Math.min(SHOW, n * 500);
  return weight.map((w) => w / all * time);
}

// ---------------------------------------------------------------- the AI
let worker = null, waiting = null;
function start() {
  worker = new Worker("worker.js", { type: "module" });
  // The next question starts it again after an error.
  const fail = (why) => { worker.terminate(); worker = null; waiting?.no(new Error(why)); waiting = null; };
  worker.onmessage = ({ data }) => {
    if (data.error) return fail(data.error);
    if (!waiting) return;
    if (data.depth) waiting.step(data.depth);
    if (data.moves && data.id === waiting.id) { waiting.ok(data); waiting = null; }
  };
  worker.onerror = () => fail("The AI did not load. Press Solve again.");
}
let asked = 0;
function ask(rows, step) {
  if (!worker) start();
  return new Promise((ok, no) => { waiting = { id: ++asked, ok, no, step }; worker.postMessage({ id: asked, rows }); });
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

const buttons = ["solve", "send", "again", "tangle", "try", "undo", "watch", "back"];
function say(line, why = "") { $("line").textContent = line; $("why").textContent = why; }
function offer(...names) { for (const name of buttons) $(name).hidden = !names.includes(name); }
function number(n, unit = n === 1 ? "move" : "moves") { $("count").textContent = n ?? ""; $("unit").textContent = n === null ? "" : unit; }
function halt() { turn++; running?.stop(); running = null; picture.chosen = null; return turn; }

function clean(line = "Your turn. Tangle it.", why = HOW) {
  halt(); rows = CLEAN; begin = target = null; path = [];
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

async function tangle() {
  const mine = halt();
  if (begin || isClean(rows)) { rows = begin = target = null; rows = CLEAN; path = []; picture.show(rows); }
  picture.hands = false;
  const moves = [];
  for (let i = 0, before = path.at(-1); i < TANGLE; i++) {
    let m;
    do m = layout.moves[Math.floor(Math.random() * layout.moves.length)]; while (m === before);
    moves.push(before = m);
  }
  if (isClean(moves.reduce(after, rows))) return tangle();
  history.replaceState(null, "", location.pathname + location.search);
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
  halt(); byAI = fromAI; begin = rows = puzzle; target = to; path = [];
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
function lanes(puzzle) {
  return puzzle.sides.map(({ name, gates }) => {
    const board = document.createElement("div"), title = document.createElement("h2"), canvas = document.createElement("canvas");
    const count = document.createElement("div"), n = document.createElement("span"), unit = document.createElement("small");
    board.className = "board"; count.className = "count"; title.textContent = name; unit.textContent = "moves"; n.textContent = 0;
    canvas.setAttribute("role", "img"); canvas.setAttribute("aria-label", `The chip that ${name} untangles`);
    count.append(n, unit); board.append(title, canvas, count);
    $("race").append(board);
    const p = new Picture(canvas, puzzle.pairs);
    p.hands = true; pictures.add(p);
    // The moves that untangle are the gates of the circuit from the last to the first.
    return { p, n, unit, name, moves: [...gates].reverse() };
  });
}
async function race() {
  const mine = halt(), puzzle = film ? puzzles[(film - 1) % puzzles.length] : heats[heat++ % heats.length];
  pictures.clear(); $("race").replaceChildren();
  $("solo").hidden = true; $("race").hidden = false; about(true);
  $("chip").textContent = `Qubits joined as in IBM layout ${puzzle.layout}, puzzle ${puzzle.index + 1}`;
  puzzle.start = puzzle.matrix.map((r) => parseInt(r, 2));
  const sides = lanes(puzzle), wrong = sides.find((s) => !proves(puzzle.start, s.moves, puzzle.pairs));
  offer("back");
  if (wrong) return say(`The answer of ${wrong.name} is wrong, so this race is not shown.`);
  say(`The same tangle. The same speed.\nWho needs fewer moves?${film ? "\nBoth answers were made before." : ""}`, "Both answers were made before. Chance picked this race out of 40. Press Solve on your own tangle and the AI runs in your browser.");
  const shorter = Math.min(...sides.map((s) => s.moves.length));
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
  const [a, b] = [...sides].sort((x, y) => x.moves.length - y.moves.length), few = a.moves.length, many = b.moves.length;
  say((few === many ? `A tie. Both need ${plural(few)}.` : `Winner: ${a.name}. ${few} moves against ${many}.`) + (film ? "\nFewer moves mean fewer errors." : ""), WHY);
  offer("again", "back");
}
function about(race) { $("more").open = false; $("aboutSolve").hidden = race; $("aboutRace").hidden = !race; }
/** From a race back to the chip of the visitor. */
function leave() {
  halt(); pictures.clear(); pictures.add(picture);
  $("race").hidden = true; $("solo").hidden = false; about(false);
  $("chip").textContent = "A quantum chip with 8 qubits";
}

// ---------------------------------------------------------------- the start
async function intro() {
  const { start, gates, pairs } = layout, moves = [...gates].reverse();
  clean();
  if (CALM || !proves(start, moves, pairs)) return;
  const mine = turn;
  picture.show(start); picture.hands = false;
  say("This quantum chip is in a tangle. Watch.", "Every strand of light is a qubit, the bit of a quantum computer.");
  offer("tangle"); $("tangle").className = "main";
  running = play(picture, start, moves, gapsFor(moves.length).map((ms) => ms * 0.55), () => {});
  if (!(await running.over) || mine !== turn) return;
  running = null; picture.win(); picture.hands = true;
  say("Eight clean rings. Now you tangle it.", HOW);
  offer("tangle", "watch");
}
function open() {
  leave();
  const [, puzzle, to] = /^#([0-9a-f]{16})(?:-([1-9]\d?))?$/.exec(location.hash) ?? [], rows = puzzle && fromText(puzzle);
  if (rows && !isClean(rows)) challenge(rows, Number(to) || null); else intro();
}

$("tangle").onclick = tangle; $("solve").onclick = solve; $("undo").onclick = undo; $("send").onclick = send;
$("try").onclick = () => challenge(begin, target, byAI);
$("watch").onclick = $("again").onclick = race; $("back").onclick = () => { leave(); clean(); };
$("copy").onclick = () => copy($("gates").textContent, $("copy"), "Copy the gates");
addEventListener("hashchange", open);

if (film) { document.body.classList.add("film"); race(); }
else { open(); setTimeout(() => worker ?? start(), 1500); } // the picture moves before the AI loads
requestAnimationFrame(frame);

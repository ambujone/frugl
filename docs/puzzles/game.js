import { answer, opponent } from "./ai.js";
import { read, same, unpack } from "./grids.js";

const $ = (id) => document.getElementById(id);
const COLOURS = ["black", "blue", "red", "green", "yellow", "grey", "pink", "orange", "light blue", "dark red"];
const EACH = 5, TRIES = 2;
const reply = await fetch("puzzles.json");
if (!reply.ok) throw new Error(`puzzles.json: HTTP status ${reply.status}`);
const puzzles = await reply.json(), ROUNDS = puzzles.length / EACH;

let round, at, scores, puzzle; // scores has { you, ai } for each puzzle: the try that was right, 0 for none and null before.
let grid, start, past, colour, filling, cell, tried, stroke = null;

const make = (tag, props = {}, ...inside) => { const e = Object.assign(document.createElement(tag), props); e.append(...inside); return e; };
const sizes = (e, g, most = Math.max(g.length, g[0].length)) => {
  for (const [name, n] of [["rows", g.length], ["columns", g[0].length], ["most", most]]) e.style.setProperty(`--${name}`, n);
  return e;
};
const words = (g) => `${g.length} rows, ${g[0].length} columns. ` + g.map((row) => row.map((c) => COLOURS[c]).join(", ")).join(". ") + ".";
const picture = (g, name, most) => {
  const e = sizes(make("div", { className: "grid" }, ...g.flat().map((c) => make("i", { className: `c${c}` }))), g, most);
  e.setAttribute("role", "img"); e.setAttribute("aria-label", `${name}: ${words(g)}`);
  return e;
};
const arrow = () => { const e = make("span", { className: "arrow", textContent: "➜" }); e.setAttribute("aria-hidden", "true"); return e; };
const THEM = opponent.name === "AI" ? "the AI" : "the practice opponent";
// A point of the opponent shows only after you are done with the puzzle.
const count = (who) => scores.filter((s) => s.you !== null && s[who]).length;

// A link such as #3 opens that round. Without one everybody gets the same round on the same day.
function open() {
  stroke = null;
  const asked = Number(location.hash.slice(1)), today = Math.floor(Date.now() / 864e5);
  round = asked >= 1 && asked <= ROUNDS && Number.isInteger(asked) ? asked - 1 : today % ROUNDS;
  scores = Array.from({ length: EACH }, () => ({ you: null, ai: null }));
  $("end").hidden = true; $("play").hidden = false;
  show(0);
}

function show(n) {
  const p = puzzles[round * EACH + n], mine = scores[n];
  const task = { id: p.id, train: p.train.map(([input, output]) => ({ input: read(input), output: read(output) })), input: read(p.input) };
  at = n; puzzle = { ...task, right: unpack(p.id, p.answer), part: 0, theirs: null };
  const now = puzzle;
  // The opponent starts at once and what it says stays hidden until you are done.
  answer(task, (part) => { now.part = part; if (now === puzzle && !$("result").hidden) result(); }).then(
    (theirs) => { now.theirs = theirs; mine.ai = theirs.tries.findIndex((g) => same(g, now.right)) + 1; },
    (error) => { console.warn(error); now.theirs = { tries: [] }; mine.ai = 0; },
  ).then(() => { if (scores.includes(mine)) { score(); if (now === puzzle && !$("result").hidden) result(); if (!$("end").hidden) end(); } });

  const grids = [...task.train.flatMap((t) => [t.input, t.output]), task.input], most = Math.max(...grids.flatMap((g) => [g.length, g[0].length]));
  $("examples").replaceChildren(...task.train.map((t, i) => make("div", { className: "pair" }, make("span", { className: "label", textContent: `Example ${i + 1} of ${task.train.length}` }), picture(t.input, `Example ${i + 1}, before`, most), arrow(), picture(t.output, `Example ${i + 1}, after`, most))));
  $("examples").scrollLeft = 0;
  $("question").replaceChildren(make("span", { className: "label", textContent: "Now this one" }), picture(task.input, "Your puzzle, before", most));

  // A copy of the puzzle is the start if that leaves less to paint than an empty grid.
  const right = puzzle.right, cells = right.flat(), first = task.input.flat();
  const copy = task.input.length === right.length && task.input[0].length === right[0].length && cells.filter((c, i) => c !== first[i]).length < cells.filter(Boolean).length;
  start = copy ? task.input : right.map((row) => row.map(() => 0));
  grid = start; past = []; tried = []; cell = [0, 0]; filling = false;

  const used = [...new Set(grids.flat(2))].sort((a, b) => a - b), all = (side) => task.train.flatMap((t) => t[side].flat());
  // The first colour is the one that the examples add most often.
  const added = (c) => (c ? all("output").filter((x) => x === c).length - all("input").filter((x) => x === c).length : -Infinity);
  $("palette").replaceChildren(...used.map((c) => {
    const b = make("button", { type: "button", className: `c${c}`, onclick: () => pick(c) });
    b.setAttribute("aria-label", COLOURS[c]); b.dataset.colour = c;
    return b;
  }));
  pick(used.reduce((a, b) => (added(b) > added(a) ? b : a)));
  $("fill").setAttribute("aria-pressed", "false");

  $("paint").setAttribute("aria-label", `Your answer, ${right.length} rows and ${right[0].length} columns`);
  sizes($("paint"), right).replaceChildren(...right.map((row, r) => {
    const line = make("div", { className: "row" }, ...row.map((_, c) => { const e = make("div", { tabIndex: -1 }); e.setAttribute("role", "gridcell"); e.dataset.at = `${r} ${c}`; return e; }));
    line.setAttribute("role", "row");
    return line;
  }));
  $("where").textContent = `Puzzle ${n + 1} of ${EACH}`;
  $("give").hidden = $("result").hidden = true; $("ask").hidden = false;
  say(""); draw(); score();
}

const cellAt = ([r, c]) => $("paint").children[r].children[c];
function draw() {
  grid.forEach((row, r) => row.forEach((c, k) => {
    const e = cellAt([r, k]);
    e.className = `c${c}`; e.tabIndex = r === cell[0] && k === cell[1] ? 0 : -1;
    e.setAttribute("aria-label", `Row ${r + 1}, column ${k + 1}, ${COLOURS[c]}`);
  }));
  $("undo").setAttribute("aria-disabled", String(!past.length)); $("again").setAttribute("aria-disabled", String(same(grid, start)));
}
function score() {
  $("score").replaceChildren("You ", make("b", { textContent: `${count("you")} : ${count("ai")}` }), ` ${opponent.name}`);
}
function say(text, kind = "") { $("say").textContent = text; $("say").className = `answer ${kind}`; }
function pick(c) {
  colour = c;
  for (const b of $("palette").children) b.setAttribute("aria-pressed", String(Number(b.dataset.colour) === c));
}

function set(next) { if (!same(next, grid)) { past.push(grid); grid = next; } draw(); }
const put = (g, r, c, x) => g.map((row, i) => (i === r ? row.map((old, k) => (k === c ? x : old)) : row));
// A cell that has the colour already turns black again.
const wanted = ([r, c]) => (grid[r][c] === colour ? 0 : colour);
function fill([r, c]) {
  const from = grid[r][c], next = grid.map((row) => [...row]), queue = [[r, c]], to = wanted([r, c]);
  if (from === to) return;
  for (const [a, b] of queue) if (next[a]?.[b] === from) { next[a][b] = to; queue.push([a + 1, b], [a - 1, b], [a, b + 1], [a, b - 1]); }
  set(next);
}
function paint(p) { say(""); if (filling) fill(p); else set(put(grid, ...p, wanted(p))); }

// One stroke of a finger or a mouse is one step to undo. A second finger does nothing.
const under = (event) => document.elementFromPoint(event.clientX, event.clientY)?.closest("#paint [data-at]")?.dataset.at.split(" ").map(Number);
$("paint").onpointerdown = (event) => {
  const p = under(event);
  if (!p || event.button || stroke) return;
  event.preventDefault();
  const before = grid;
  cell = p; stroke = { colour: filling ? null : wanted(p), pointer: event.pointerId, last: p };
  paint(p); stroke.saved = grid !== before; cellAt(p).focus({ preventScroll: true, focusVisible: false });
};
window.addEventListener("pointermove", (event) => {
  const p = stroke?.pointer === event.pointerId && under(event);
  if (!p || stroke.colour === null) return;
  // A fast finger skips cells, so paint the line from the last one.
  const [a, b] = stroke.last, steps = Math.max(Math.abs(p[0] - a), Math.abs(p[1] - b)) || 1;
  let next = grid;
  for (let i = 0; i <= steps; i++) next = put(next, Math.round(a + (p[0] - a) * i / steps), Math.round(b + (p[1] - b) * i / steps), stroke.colour);
  stroke.last = p;
  if (same(next, grid)) return;
  if (!stroke.saved) { past.push(grid); stroke.saved = true; }
  grid = next; draw();
});
for (const name of ["pointerup", "pointercancel"]) window.addEventListener(name, (event) => { if (stroke?.pointer === event.pointerId) stroke = null; });

function undo() { if (past.length) { grid = past.pop(); draw(); } }
$("undo").onclick = undo;
$("again").onclick = () => set(start);
const toggle = () => { filling = !filling; $("fill").setAttribute("aria-pressed", String(filling)); };
$("fill").onclick = toggle;

// A screen reader can click without a pointer.
$("paint").onclick = (event) => { if (!event.detail && event.target.dataset.at) { cell = event.target.dataset.at.split(" ").map(Number); paint(cell); } };
$("paint").onkeydown = (event) => {
  cell = event.target.dataset.at.split(" ").map(Number);
  const [r, c] = cell, to = { ArrowUp: [r - 1, c], ArrowDown: [r + 1, c], ArrowLeft: [r, c - 1], ArrowRight: [r, c + 1] }[event.key];
  if (to) { if (grid[to[0]]?.[to[1]] !== undefined) { cell = to; draw(); cellAt(cell).focus(); } } else if (event.key === " " || event.key === "Enter") { if (!event.repeat) paint(cell); } else return;
  event.preventDefault();
};
window.addEventListener("keydown", (event) => {
  if ($("play").hidden || $("ask").hidden) return;
  const key = event.key.toLowerCase();
  if ((event.ctrlKey || event.metaKey) && key === "z") { event.preventDefault(); return undo(); }
  if (event.ctrlKey || event.metaKey || event.altKey) return;
  if (key === "f") toggle();
  if (key === "u") undo();
  if (/^\d$/.test(key)) $("palette").children[(Number(key) + 9) % 10]?.click();
});

$("check").onclick = () => {
  if (same(grid, start)) return say("Paint your answer first.");
  if (tried.some((g) => same(g, grid))) return say("You had this answer already. Change it first.");
  tried.push(grid);
  if (same(grid, puzzle.right)) return finish(tried.length);
  if (tried.length === TRIES) return finish(0);
  say("Not right yet. You have one try left.", "no"); $("give").hidden = false;
};
$("give").onclick = () => finish(0);

function finish(n) {
  scores[at].you = n;
  score(); result();
  $("ask").hidden = true; $("result").hidden = false;
  scrollTo({ top: 0 });
  $("done").focus({ preventScroll: true });
}

function result() {
  const { right, theirs, part, train, input } = puzzle, { you, ai } = scores[at];
  const box = Math.max(...[right, input, ...train.flatMap((t) => [t.input, t.output]), ...(theirs?.tries ?? [])].flatMap((g) => [g.length, g[0].length]));
  const column = (name, g, said, ok) => make("div", {}, make("b", { textContent: name }), ...(g ? [picture(g, name, box)] : []), make("span", { textContent: said, className: ok === null ? "" : ok ? "right" : "wrong" }));
  const how = (n) => (n ? `✓ right on try ${n}` : "✗ wrong");
  $("three").replaceChildren(
    column("Right answer", right, "", null),
    column("You", you ? right : tried.at(-1), how(you), you > 0),
    ai === null ? column(opponent.name, null, `still at it, ${Math.round(part * 100)}%`, null)
      : column(opponent.name, ai ? right : theirs.tries[0], theirs.tries.length ? how(ai) : "✗ no answer", ai > 0),
  );
  const both = you ? (ai ? "You both get a point." : "You get a point.") : ai ? `${THEM[0].toUpperCase()}${THEM.slice(1)} gets a point.` : "Nobody gets a point.";
  $("verdict").textContent = ai === null ? (you ? "You get a point." : "You get no point.") : both;
  $("done").textContent = `${you ? "Right" : "Wrong"}. ${$("verdict").textContent}`;
  $("next").textContent = at + 1 < EACH ? "Next puzzle" : "See who wins";
}

$("next").onclick = () => {
  if (at + 1 < EACH) { show(at + 1); scrollTo({ top: 0 }); cellAt(cell).focus({ preventScroll: true, focusVisible: false }); return; }
  $("play").hidden = true; $("end").hidden = false; $("where").textContent = "";
  end(); scrollTo({ top: 0 }); $("won").focus({ preventScroll: true });
};

function end() {
  const you = count("you"), ai = count("ai"), open = scores.some((s) => s.ai === null);
  const squares = (who) => scores.map((s) => (s[who] === null ? "⬜" : ["⬛", "🟩", "🟨"][s[who]])).join("");
  $("won").textContent = open ? "The other side is still at it." : you > ai ? `You win ${you} to ${ai}.` : you < ai ? `You lose ${you} to ${ai}.` : `A draw, ${you} to ${ai}.`;
  $("share").textContent = `Five puzzles: me ${you} ${squares("you")} against ${THEM} ${ai} ${squares("ai")} ${location.origin}${location.pathname}#${round + 1}`;
  const said = (n) => (n === null ? "not done" : n ? `right on try ${n}` : "wrong");
  $("each").replaceChildren(...scores.map((s) => make("li", { textContent: `You ${said(s.you)}, ${THEM} ${said(s.ai)}` })));
  $("copy").disabled = open; $("copy").textContent = "Copy the result";
}
$("copy").onclick = async () => {
  try { await navigator.clipboard.writeText($("share").textContent); $("copy").textContent = "Copied"; } catch { getSelection().selectAllChildren($("share")); $("copy").textContent = "Selected, copy it now"; }
};
// Five rounds on, so that tomorrow's round is still new.
$("more").onclick = () => location.replace(`#${(round + EACH) % ROUNDS + 1}`);
$("who").textContent = opponent.note;
window.onhashchange = () => { open(); cellAt(cell).focus({ preventScroll: true, focusVisible: false }); };
open();

// Asks the model for an answer, one cell after the other. `frugl build arc.frugl --target web -o docs/puzzles/model`
// writes the model. It reads the signs of Looped mdlARC: the colours 0 to 9 and these four.
import { create } from "./model/arc.js";

const START = 10, LINE = 11, OUTPUT = 12, END = 13;
const LONGEST = 12; // No grid of the game is larger.

const flip = (g) => g.map((row) => [...row].reverse()), turn = (g) => g[0].map((_, c) => g.map((row) => row[c]));
// The model sees the puzzle in eight ways. The second of each pair turns its answer back.
const VIEWS = [
  [(g) => g, (g) => g],
  [turn, turn],
  [flip, flip],
  [(g) => [...g].reverse(), (g) => [...g].reverse()],
  [(g) => flip([...g].reverse()), (g) => flip([...g].reverse())],
  [(g) => flip(turn(g)), (g) => turn(flip(g))],
  [(g) => turn(flip(g)), (g) => flip(turn(g))],
  [(g) => flip(turn(flip(g))), (g) => flip(turn(flip(g)))],
];
const signs = (g, last) => g.flatMap((row, i) => [...row, i < g.length - 1 ? LINE : last]);

function solve(model, { train, input }, step) {
  const read = [START, ...train.flatMap((p) => [...signs(p.input, OUTPUT), ...signs(p.output, END)]), ...signs(input, OUTPUT)];
  const rows = [[]];
  for (;;) {
    if (read.length > model.context) throw new Error(`The puzzle has ${read.length} signs and the model reads ${model.context}.`);
    const row = rows[rows.length - 1], wide = rows.length > 1 ? rows[0].length : LONGEST;
    const full = row.length === wide, over = full || rows.length === 1 && row.length > 0;
    // Only signs that keep the answer a full rectangle.
    const allowed = [...(full ? [] : [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]), ...(over ? [END] : []), ...(over && rows.length < LONGEST ? [LINE] : [])];
    const scores = model.predict(read), next = allowed.reduce((a, b) => (scores[b] > scores[a] ? b : a));
    if (next === END) return rows;
    if (next === LINE) rows.push([]); else row.push(next);
    read.push(next);
    step(rows.length / LONGEST);
  }
}

const loading = create();
onmessage = async ({ data: task }) => {
  try {
    const model = await loading, began = performance.now(), votes = new Map();
    VIEWS.forEach(([there, back], i) => {
      const seen = { train: task.train.map((p) => ({ input: there(p.input), output: there(p.output) })), input: there(task.input) };
      const grid = back(solve(model, seen, (part) => postMessage({ progress: (i + part) / VIEWS.length }))), key = JSON.stringify(grid);
      votes.set(key, (votes.get(key) ?? 0) + 1);
    });
    // The two answers with the most votes. The first of all counts again if there is no second one.
    const best = [...votes].sort((a, b) => b[1] - a[1]).map(([key]) => JSON.parse(key));
    postMessage({ tries: [best[0], best[1] ?? best[0]], seconds: (performance.now() - began) / 1000 });
  } catch (error) {
    postMessage({ error: String(error.message ?? error) });
  }
};

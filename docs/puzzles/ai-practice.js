// A practice opponent of simple rules. It tries each rule on the examples and answers with the rules that fit.
import { same } from "./grids.js";

export const opponent = { name: "Practice opponent", note: "You play a practice opponent, the AI is still learning. The practice opponent is no AI. It follows a few simple rules and guesses if none fits." };

const flip = (g) => g.map((row) => [...row].reverse()), over = (g) => [...g].reverse(), turn = (g) => g[0].map((_, c) => g.map((row) => row[c]));
const beside = (...all) => all[0].map((_, r) => all.flatMap((g) => g[r])), below = (...all) => all.flat();
const big = (n) => (g) => g.flatMap((row) => Array(n).fill(row.flatMap((c) => Array(n).fill(c))));
const tiles = (down, across) => (g) => below(...Array(down).fill(beside(...Array(across).fill(g))));

// Everything except black falls down.
const fall = (g) => turn(turn(g).map((column) => {
  const stones = column.filter((c) => c);
  return [...Array(column.length - stones.length).fill(0), ...stones];
}));
// Cuts off the black edge.
function crop(g) {
  const rows = g.flatMap((row, r) => (row.some(Boolean) ? [r] : [])), columns = turn(g).flatMap((column, c) => (column.some(Boolean) ? [c] : []));
  if (!rows.length) return g;
  return g.slice(rows[0], rows.at(-1) + 1).map((row) => row.slice(columns[0], columns.at(-1) + 1));
}
// Black that does not reach the edge gets the colour.
const enclosed = (colour) => (g) => {
  const open = g.map((row) => row.map(() => false)), queue = [];
  const visit = (r, c) => { if (g[r]?.[c] === 0 && !open[r][c]) { open[r][c] = true; queue.push([r, c]); } };
  g.forEach((row, r) => row.forEach((_, c) => { if (!r || !c || r === g.length - 1 || c === row.length - 1) visit(r, c); }));
  for (const [r, c] of queue) { visit(r + 1, c); visit(r - 1, c); visit(r, c + 1); visit(r, c - 1); }
  return g.map((row, r) => row.map((x, c) => (x === 0 && !open[r][c] ? colour : x)));
};

const TURNS = [(g) => g, flip, over, (g) => flip(over(g)), turn, (g) => flip(turn(g)), (g) => turn(flip(g)), (g) => flip(turn(flip(g)))];
const CHANGES = [
  (g) => g, crop, big(2), big(3),
  ...[[1, 2], [2, 1], [2, 2], [1, 3], [3, 1], [3, 3]].map(([down, across]) => tiles(down, across)),
  (g) => beside(g, flip(g)), (g) => beside(flip(g), g), (g) => below(g, over(g)), (g) => below(over(g), g),
  (g) => below(beside(g, flip(g)), beside(over(g), flip(over(g)))),
  fall, (g) => over(fall(over(g))), (g) => turn(fall(turn(g))), (g) => turn(over(fall(over(turn(g))))),
  ...[1, 2, 3, 4, 5, 6, 7, 8, 9].map(enclosed),
];

// Which colour becomes which, if the examples agree on that.
function colours(pairs) {
  const map = Array.from({ length: 10 }, (_, c) => c), known = [];
  for (const [from, to] of pairs) {
    if (from.length !== to.length || from[0].length !== to[0].length) return null;
    for (const [r, row] of from.entries()) for (const [c, x] of row.entries()) {
      if (known[x] && map[x] !== to[r][c]) return null;
      known[x] = true; map[x] = to[r][c];
    }
  }
  return (g) => g.map((row) => row.map((x) => map[x]));
}

export async function answer({ train, input }, onProgress) {
  const began = performance.now(), found = [];
  const add = (grid) => { if (!found.some((g) => same(g, grid))) found.push(grid); };
  for (const change of CHANGES) for (const move of TURNS) {
    const rule = (g) => change(move(g)), recolour = colours(train.map((p) => [rule(p.input), p.output]));
    if (recolour) add(recolour(rule(input)));
  }
  // Without a rule that fits it can only guess.
  add(input); add(flip(input)); add(over(input)); add(train[0].output); add(train[1].output);
  onProgress(1);
  return { tries: found.slice(0, 2), seconds: (performance.now() - began) / 1000, live: true };
}

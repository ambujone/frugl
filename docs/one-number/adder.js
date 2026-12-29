// The AI of the page. It writes a sum one sign after the other: a digit, its carry, the next digit.
import { create } from "./model/add.js";

const ROWS = 128;   // sums that the program takes at once
const SIGNS = 12;   // signs of a sum: 3 + 3 digits, = and the 5 that it reads again
const EQUALS = 10;
export const WRITES = 6;

const model = await create();
export const params = model.params;

/** Puts the sums into the program. The ones come first. */
function ask(sums) {
  model.batch.signs.fill(0);
  sums.forEach(([a, b], i) => model.batch.signs.set(
    [a % 10, Math.floor(a / 10) % 10, Math.floor(a / 100), b % 10, Math.floor(b / 10) % 10, Math.floor(b / 100), EQUALS], SIGNS * i));
}
/** The sign with the highest score for each sum, which it then reads. */
function write(k, count) {
  const scores = model.predict(), wrote = [];
  for (let i = 0; i < count; i++) {
    const at = 10 * (WRITES * i + k);
    let best = 0;
    for (let d = 1; d < 10; d++) if (scores[at + d] > scores[at + best]) best = d;
    wrote.push(best);
    if (k + 1 < WRITES) model.batch.signs[SIGNS * i + 7 + k] = best;
  }
  return wrote;
}

/** What it writes for each sum: ones, carry, tens, carry, hundreds and the carry that comes down in front. */
export function add(sums) {
  const all = [];
  for (let s = 0; s < sums.length; s += ROWS) {
    const part = sums.slice(s, s + ROWS), signs = part.map(() => []);
    ask(part);
    for (let k = 0; k < WRITES; k++) write(k, part.length).forEach((d, i) => signs[i].push(d));
    all.push(...signs);
  }
  return all;
}
export const number = (w) => w[0] + 10 * w[2] + 100 * w[4] + 1000 * w[5];

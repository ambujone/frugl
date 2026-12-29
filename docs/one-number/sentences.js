// Plain sentences about how the AI adds, each with the answer that it predicts for a sum.
// The page says one only if it fits, see `story`.
const digit = (n, k) => Math.floor(n / 10 ** k) % 10;

/** The sum on paper. `carry(column, right)` gives the carry that goes into a column. */
function paper(a, b, carry) {
  let sum = 0, right = 0;
  for (let k = 0; k < 4; k++) {
    const t = digit(a, k) + digit(b, k) + (k ? carry(k, right) : 0);
    sum += t % 10 * 10 ** k;
    right = Math.floor(t / 10);
  }
  return sum;
}
const change = (n, digits, f) => { let out = 0; for (let k = 0; k < digits; k++) out += f(digit(n, k), k) * 10 ** k; return out; };
const each = (n, f) => Array.from({ length: n }, (_, i) => f(i)).flat();
const a = (d) => (d === 8 ? "an 8" : `a ${d}`);
const COLUMNS = ["ones", "tens", "hundreds", "thousands"];

export const SENTENCES = [
  ["It forgot how to carry.", (x, y) => paper(x, y, () => 0)],
  ["It always carries, even if there is nothing to carry.", (x, y) => paper(x, y, () => 1)],
  ...each(10, (p) => each(10, (q) => p === q ? [] : [[`It takes every ${p} for ${a(q)}.`, (x, y) => {
    const read = (n) => change(n, 3, (d) => (d === p ? q : d));
    return read(x) + read(y);
  }]])),
  ...[1, 2, 10, 100].flatMap((n) => [
    [`Every answer is ${n} too high.`, (x, y) => x + y + n],
    [`Every answer is ${n} too low.`, (x, y) => x + y - n]]),
  ["It writes 0 for every sum.", () => 0],
  ...each(9, (d) => [[`It writes only ${d + 1}s.`, () => 1111 * (d + 1)]]),
  ["It does not see the first number.", (x, y) => y],
  ["It does not see the second number.", (x) => x],
  ["It adds the first number twice.", (x) => 2 * x],
  ["It adds the second number twice.", (x, y) => 2 * y],
  ...each(3, (k) => [[`It does not see the ${COLUMNS[k]}.`, (x, y) => { const f = (n) => change(n, 3, (d, j) => (j === k ? 0 : d)); return f(x) + f(y); }]]),
  ...each(3, (k) => [
    [`It forgets the carry into the ${COLUMNS[k + 1]}.`, (x, y) => paper(x, y, (j, right) => (j === k + 1 ? 0 : right))],
    [`It always carries into the ${COLUMNS[k + 1]}.`, (x, y) => paper(x, y, (j, right) => (j === k + 1 ? 1 : right))]]),
  ...each(10, (p) => each(10, (q) => p === q ? [] : [[`It writes ${a(q)} where ${a(p)} belongs.`, (x, y) => change(x + y, 4, (d, k) => (d === p && k < 3 ? q : d))]])),
  ...each(3, (k) => each(10, (q) => [[`It always writes ${a(q)} in the ${COLUMNS[k]}.`, (x, y) => change(x + y, 4, (d, j) => (j === k ? q : d))]])),
].map(([say, predict]) => ({ say, predict }));

export const FITS = 0.9;   // the share of the sums that a sentence has to get right
const FEW = 10;            // a sentence that says something new about fewer sums is no story

/** The answers that a sentence predicts for a list of sums. They stay the same, so they are worked out once. */
const known = new Map();
function predicted(sentence, sums) {
  if (known.get(sentence)?.sums !== sums) known.set(sentence, { sums, says: sums.map(([x, y]) => sentence.predict(x, y)) });
  return known.get(sentence).says;
}
/** How well a sentence fits these answers: over all sums and over those where it does not say the right answer. */
export function fit(sentence, sums, answers) {
  const guess = predicted(sentence, sums);
  let all = 0, told = 0, new_ = 0;
  sums.forEach(([x, y], i) => {
    const says = guess[i], hit = says === answers[i], other = says !== x + y;
    all += hit; new_ += other; told += hit && other;
  });
  return { all, told, new: new_, share: new_ ? Math.min(all / sums.length, told / new_) : 0 };
}
/** The sentence that fits best, or null if none fits. */
export function story(sums, answers) {
  let best = null;
  for (const s of SENTENCES) {
    const f = fit(s, sums, answers);
    if (f.new >= FEW && f.share >= FITS && f.share > (best?.share ?? 0)) best = { ...f, say: s.say };
  }
  return best;
}

// The numbers of the AI that the page talks about, each by its table and where it stands in it.
// They belong to the AI in model/. Another training needs others: `node scripts/one-number.mjs` tests each of them.

/** The number that glows at first. A larger one makes the AI take each 2 for a larger digit. */
export const GLOW = {
  table: "sign", index: 46, digit: 2, from: -2.95, to: 3.7,
  reads: [[1, -2.45], [2, -0.46], [3, 1.4], [4, 3.3]],   // which digit it takes a 2 for, and at which value
};
/** The number that is broken in the dare. It stands in the row of the 0, which is also the sign for no carry. */
export const BROKEN = { table: "down", index: 2, value: 2.5 };
/** The sums that it does by itself. */
export const SHOW = [[2, 2], [26, 27], [172, 29], [2, 998]];
/** More single numbers that change what it does in a way that one sentence says. */
export const STRANGE = [
  { table: "column", index: 14, value: 1 },
  { table: "down", index: 8, value: 0 },
  { table: "sign", index: 132, value: 0 },
  { table: "column", index: 46, value: 1 },
  { table: "sign", index: 94, value: 2 },
  { table: "column", index: 30, value: -0.93 },
];

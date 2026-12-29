// The rules. A state is 8 rows of 8 bits. The highest bit of a row belongs to qubit 0.
export const CLEAN = [128, 64, 32, 16, 8, 4, 2, 1];
/** How many tangles there are: row i can be anything but the 2^i sums of the rows before it. */
export const WAYS = CLEAN.reduce((all, _, i) => all * BigInt(256 - 2 ** i), 1n);
export const isClean = (rows) => rows.every((x, r) => x === CLEAN[r]);
export const joined = (pairs, a, b) => pairs.some(([x, y]) => (x === a && y === b) || (x === b && y === a));

/** The rows after one move: qubit `from` is added onto qubit `onto`. */
export const after = (rows, [from, onto]) => rows.map((x, r) => (r === onto ? x ^ rows[from] : x));

/** Plays every move from the start. True if each one is between joined qubits and the last one leaves a clean chip. */
export const proves = (rows, moves, pairs) =>
  moves.every(([a, b]) => joined(pairs, a, b)) && isClean(moves.reduce(after, rows));

export const toText = (rows) => rows.map((x) => x.toString(16).padStart(2, "0")).join("");

/** The rows of a link, or null if the text is not a chip that moves can untangle. */
export function fromText(text) {
  if (!/^[0-9a-f]{16}$/.test(text)) return null;
  const rows = text.match(/../g).map((x) => parseInt(x, 16)), left = [...rows];
  for (const bit of CLEAN) {
    const p = left.findIndex((x) => x & bit);
    if (p < 0) return null;
    const [pivot] = left.splice(p, 1);
    left.forEach((x, i) => { if (x & bit) left[i] = x ^ pivot; });
  }
  return rows;
}

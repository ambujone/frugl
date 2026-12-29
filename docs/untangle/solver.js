// The search of examples/circuits/circuits.py for a page. The method is from FrugalCube, arXiv 2612.07292:
// a model trained on random walks scores the moves and a beam search keeps the best states at each depth.
//
// A state is the 8 rows of the matrix as two 32-bit numbers, row 0 in the highest byte of the first one.
const START = [0x80402010, 0x08040201];
const WIDTH = 1024, NEAR = 5, DEEP = 250, LAMBDA = 16, SCALE = 50; // as in circuits.py

const row = (hi, lo, r) => ((r < 4 ? hi : lo) >>> (24 - 8 * (r & 3))) & 255;
const pack = (rows, at) => (rows[at] << 24 | rows[at + 1] << 16 | rows[at + 2] << 8 | rows[at + 3]) >>> 0;

// The numbers under two 32-bit keys. A slot is empty while its value is -1.
class Keys {
  constructor(most) {
    const size = 2 ** Math.ceil(Math.log2(most * 2));
    this.mask = size - 1;
    this.hi = new Uint32Array(size); this.lo = new Uint32Array(size); this.value = new Int32Array(size).fill(-1);
  }
  slot(hi, lo) {
    let at = Math.imul(hi ^ Math.imul(lo, 0x9e3779b1), 0x85ebca6b);
    at = (at ^ at >>> 15) & this.mask;
    while (this.value[at] >= 0 && (this.hi[at] !== hi || this.lo[at] !== lo)) at = (at + 1) & this.mask;
    return at;
  }
  get(hi, lo) { return this.value[this.slot(hi, lo)]; }
  // True if the key is new.
  add(hi, lo, value) {
    const at = this.slot(hi, lo);
    if (this.value[at] >= 0) return false;
    this.hi[at] = hi; this.lo[at] = lo; this.value[at] = value;
    return true;
  }
}

/** `model` is what create() of the built model gives. `moves` are the pairs [from, onto] in the order of its scores. */
export function solver(model, moves) {
  const E = moves.length, B = model.batch.rows.length / 8;
  const from = moves.map(([c]) => c), onto = moves.map(([, t]) => t);
  const at = (r) => 24 - 8 * (r & 3);
  const nextHi = (hi, lo, m) => (onto[m] < 4 ? hi ^ row(hi, lo, from[m]) << at(onto[m]) : hi) >>> 0;
  const nextLo = (hi, lo, m) => (onto[m] < 4 ? lo : lo ^ row(hi, lo, from[m]) << at(onto[m])) >>> 0;

  // Every state within NEAR moves of the end, with 256 * its distance + the move that goes one step back.
  let ring = [START], all = [[...START, 0]];
  const seen = new Set([START.join()]);
  for (let d = 1; d <= NEAR; d++) {
    const wider = [];
    for (const [hi, lo] of ring) for (let m = 0; m < E; m++) {
      const h = nextHi(hi, lo, m), l = nextLo(hi, lo, m), name = `${h},${l}`;
      if (seen.has(name)) continue;
      seen.add(name); wider.push([h, l]); all.push([h, l, 256 * d + m]);
    }
    ring = wider;
  }
  const end = new Keys(all.length);
  for (const s of all) end.add(...s);
  const finish = (hi, lo) => {
    const path = [];
    for (let v; (v = end.get(hi, lo)) > 0;) { const m = v & 255; path.push(m); [hi, lo] = [nextHi(hi, lo, m), nextLo(hi, lo, m)]; }
    return path;
  };

  /** The moves that take these 8 rows to the end. `step` hears the depth of the search and how many states the model has scored. */
  return function solve(rows, step = () => {}) {
    let hi = Uint32Array.of(pack(rows, 0)), lo = Uint32Array.of(pack(rows, 4)), n = 1;
    if (end.get(hi[0], lo[0]) >= 0) return finish(hi[0], lo[0]).map((m) => moves[m]);
    const known = new Keys(WIDTH * DEEP), history = [];
    known.add(hi[0], lo[0], 0);
    let best = null, scored = 0;
    const order = new Float64Array(WIDTH * E);
    for (let depth = 1; (!best || best.length > depth) && depth < DEEP; depth++) {
      step(depth, scored += n);
      let count = 0;
      for (let first = 0; first < n; first += B) {
        const part = Math.min(B, n - first), read = model.batch.rows;
        for (let i = 0; i < part; i++) for (let r = 0; r < 8; r++) read[8 * i + r] = 256 * r + row(hi[first + i], lo[first + i], r);
        const y = model.predict();
        for (let i = 0; i < part; i++) {
          const o = i * (E + 1), p = first + i;
          let most = -Infinity, sum = 0;
          for (let m = 0; m < E; m++) if (y[o + m] > most) most = y[o + m];
          for (let m = 0; m < E; m++) sum += Math.exp(y[o + m] - most);
          const base = y[o + E] * SCALE + LAMBDA * (most + Math.log(sum));
          for (let m = 0; m < E; m++) {
            const v = end.get(nextHi(hi[p], lo[p], m), nextLo(hi[p], lo[p], m));
            if (v >= 0 && (!best || depth + (v >> 8) < best.length))
              best = { length: depth + (v >> 8), depth, parent: p, move: m, hi: nextHi(hi[p], lo[p], m), lo: nextLo(hi[p], lo[p], m) };
            // The score and the place of the move in one number, so that a plain sort of numbers does it.
            order[count++] = Math.round((base - LAMBDA * y[o + m]) * 4096) * 65536 + p * E + m;
          }
        }
      }
      const sorted = order.subarray(0, count).sort(), H = new Uint32Array(WIDTH), L = new Uint32Array(WIDTH), kept = new Uint16Array(WIDTH);
      n = 0;
      for (let i = 0; i < count && n < WIDTH; i++) {
        const child = ((sorted[i] % 65536) + 65536) % 65536, p = Math.floor(child / E), m = child % E;
        const h = nextHi(hi[p], lo[p], m), l = nextLo(hi[p], lo[p], m);
        if (known.add(h, l, 0)) { H[n] = h; L[n] = l; kept[n++] = child; }
      }
      history.push(kept); hi = H; lo = L;
    }
    if (!best) throw new Error("The search found no way back. Tangle it again.");
    const path = [best.move];
    let p = best.parent;
    for (let d = best.depth - 2; d >= 0; d--) { const child = history[d][p]; path.push(child % E); p = Math.floor(child / E); }
    return [...path.reverse(), ...finish(best.hi, best.lo)].map((m) => moves[m]);
  };
}

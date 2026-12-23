// The shape of the brain: where each of the 108,864 numbers of names.frugl has its dot. It runs as a worker of its own.
// A worker whose name is a number gets a brain with that many dots. They come in the order of their places.
// We made the shape with the formulas below. It is a picture and no data from a real brain.
// Every number has one dot, the dots lie evenly on the surface and no dot is hidden inside.
// Numbers that work together sit together, so that a finger takes out whole parts.
"use strict";
const NAMES = 108864, COUNT = +self.name || NAMES, DENSE = 11640 * COUNT / NAMES;
let seed = 7;
const rand = () => (seed = Math.imul(seed, 1664525) + 1013904223 >>> 0) / 2 ** 32, grid = Float32Array.from({ length: 32768 }, () => rand() * 2 - 1);
const mix = (a, b, t) => a + (b - a) * t, soft = (u) => u * u * (3 - 2 * u), bump = (x, w) => Math.exp(-((x / w) ** 2)), clamp = (x, a, b) => Math.max(a, Math.min(b, x));
function noise(x, y, z) {
  const i = Math.floor(x), j = Math.floor(y), k = Math.floor(z), u = soft(x - i), v = soft(y - j), w = soft(z - k);
  const g = (a, b, c) => grid[((i + a) & 31) << 10 | ((j + b) & 31) << 5 | (k + c) & 31];
  return mix(mix(mix(g(0, 0, 0), g(1, 0, 0), u), mix(g(0, 1, 0), g(1, 1, 0), u), v), mix(mix(g(0, 0, 1), g(1, 0, 1), u), mix(g(0, 1, 1), g(1, 1, 1), u), v), w);
}

// Each part is a ball with three sizes, right, up and front. shape moves a point of the ball to its place and gives the depth of its fold.
const BIG = {
  size: (x, y, z) => [0.79 - 0.07 * z, y < 0 ? 0.56 : 0.76, 1],
  middle: [0, 0, 0],
  // Two halves, the lobes at the sides and the winding folds where the noise goes through zero.
  shape(x0, y0, z0) {
    const side = Math.sign(x0) || 1, low = bump(y0 + 0.42, 0.3) * bump(z0 - 0.22, 0.45) * Math.abs(x0), [a, b] = this.size(x0, y0, z0);
    const x = x0 * a + side * 0.07 * low, y = y0 * b - 0.12 * low, z = z0, far = x + 4 * side;
    const wind = [0, 9, 18].map((o) => noise(far * 2.6 + o, y * 2.6 + o, z * 2.6) * 0.34), f = noise((far + wind[0]) * 5.4, (y + wind[1]) * 5.4, (z + wind[2]) * 4.6);
    const gap = bump(x0, 0.06) * clamp((y0 + 0.35) * 4, 0, 1), lobe = Math.abs(x0) > 0.35 ? bump(y0 + 0.2 + 0.34 * z0, 0.05) * clamp((0.85 - z0) * 5, 0, 1) * clamp((z0 + 0.5) * 4, 0, 1) : 0;
    const down = 1 - 0.055 * bump(f, 0.16) - 0.16 * gap - 0.07 * lobe;
    return [x * down, y * down, z * down, Math.max(bump(f, 0.13), gap, lobe)];
  },
};
const SMALL = {
  size: () => [0.5, 0.25, 0.34],
  middle: [0, -0.5, -0.58],
  shape(x0, y0, z0) {
    const wave = bump(Math.sin(y0 * 17 + noise(x0 * 2, y0 * 2, z0 * 2) * 1.5), 0.45), down = 1 - 0.05 * wave;
    return [x0 * 0.5 * down, -0.5 + y0 * 0.25 * down, -0.58 + z0 * 0.34 * down, Math.max(wave * 0.8, bump(x0, 0.08) * 0.8)];
  },
};
const STEM = { size: () => [0.14, 0.32, 0.14], middle: [0, -0.68, -0.26], shape: (x0, y0, z0) => [x0 * 0.14, -0.68 + y0 * 0.32, -0.26 + z0 * 0.14 - 0.1 * y0, 0.3] };
const inside = (part, x, y, z) => { const p = [x, y, z].map((v, i) => v - part.middle[i]), s = part.size(0, p[1], p[2]); return Math.hypot(p[0] / s[0], p[1] / s[1], p[2] / s[2]) < 0.93; };

// The place on a Hilbert curve: dots with close places are close to each other.
function curve(p) {
  const X = p.map((v) => clamp(Math.floor((v + 1.1) / 2.2 * 128), 0, 127));
  for (let q = 64; q > 1; q >>= 1) for (let i = 0; i < 3; i++) if (X[i] & q) X[0] ^= q - 1; else { const t = (X[0] ^ X[i]) & (q - 1); X[0] ^= t; X[i] ^= t; }
  X[1] ^= X[0]; X[2] ^= X[1];
  let t = 0, code = 0;
  for (let q = 64; q > 1; q >>= 1) if (X[2] & q) t ^= q - 1;
  for (let b = 6; b >= 0; b--) for (const v of X) code = code * 2 + (((v ^ t) >> b) & 1);
  return code;
}

function dots() {
  const all = [];
  for (const part of [BIG, SMALL, STEM]) {
    const most = part === BIG ? 0.8 : part === SMALL ? 0.17 : 0.045, n = Math.round(DENSE * 4 * Math.PI * most);
    for (let i = 0; i < n; i++) {
      const z0 = 1 - 2 * (i + 0.5) / n, turn = i * 2.399963, r = Math.sqrt(1 - z0 * z0), x0 = r * Math.cos(turn), y0 = r * Math.sin(turn), [a, b, c] = part.size(x0, y0, z0);
      // The ball has the same number of dots everywhere. Where it is pressed together some have to go.
      if (rand() * most > Math.hypot(b * c * x0, a * c * y0, a * b * z0)) continue;
      const [x, y, z, fold] = part.shape(x0, y0, z0);
      if ([BIG, SMALL, STEM].some((other) => other !== part && inside(other, x, y, z))) continue;
      const look = [x0 / a, y0 / b, z0 / c], l = Math.hypot(...look);
      all.push({ x, y, z, fold, look: look.map((v) => v / l), key: part === STEM ? 2 ** 22 - y : curve([x, y, z]) });
    }
  }
  if (all.length < COUNT) throw new Error("Too few dots: " + all.length);
  // A few too many are left. Every so many dots one goes.
  const extra = all.length - COUNT, every = all.length / extra;
  return all.filter((_, i) => Math.floor((i + 1) / every) === Math.floor(i / every)).sort((p, q) => p.key - q.key);
}

// The numbers in the order of their places, part by part.
function order() {
  const put = [], TABLE = { wte: 0, wpe: 4096, n1: 6144, qkv: 6272, out: 30848, n2: 39040, up: 39168, down: 71936, n3: 104704, head: 104768 }, times = (n, f) => { for (let i = 0; i < n; i++) f(i); };
  const signs = () => times(64, (v) => times(64, (j) => put.push(TABLE.wte + v * 64 + j, TABLE.head + v * 64 + j)));
  const looks = (l) => times(4, (h) => { times(48, (i) => times(64, (j) => put.push(TABLE.qkv + l * 12288 + ((i / 16 | 0) * 64 + h * 16 + i % 16) * 64 + j))); times(64, (i) => times(16, (j) => put.push(TABLE.out + l * 4096 + i * 64 + h * 16 + j))); });
  const cells = (l) => times(256, (k) => times(64, (j) => put.push(TABLE.up + l * 16384 + k * 64 + j, TABLE.down + l * 16384 + j * 256 + k)));
  cells(0); looks(0); signs(); looks(1); cells(1);
  // Last come the places in a line and at the tip of the stem the 320 numbers that everything goes through.
  times(2048, (i) => put.push(TABLE.wpe + i));
  times(128, (i) => put.push(TABLE.n1 + i)); times(128, (i) => put.push(TABLE.n2 + i)); times(64, (i) => put.push(TABLE.n3 + i));
  return put;
}

// at: x right, y up, z to the front and the depth of the fold. face: which way the dot looks.
const at = new Float32Array(COUNT * 4), face = new Float32Array(COUNT * 3), list = dots();
(COUNT === NAMES ? order() : list.map((_, i) => i)).forEach((i, k) => { const p = list[k]; at.set([p.x, p.y, p.z, p.fold], i * 4); face.set(p.look, i * 3); });
postMessage({ at, face }, [at.buffer, face.buffer]);

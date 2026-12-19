// The shape of the brain: where each of the 108,864 numbers of names.frugl has its dot.
// Numbers that work together sit together, so that a finger takes out whole parts. The shape is only a picture.
// Gives at (x right, y up, z to the front), face (which way the dot looks) and deep (how far it lies in a fold).
"use strict";
function* brainShape() {
  const COUNT = 108864, STEM = 2368, BACK = 9000;
  const at = new Float32Array(COUNT * 3), face = new Float32Array(COUNT * 3), deep = new Float32Array(COUNT);
  let seed = 7;
  const rand = () => (seed = Math.imul(seed, 1664525) + 1013904223 >>> 0) / 2 ** 32, grid = Float32Array.from({ length: 32768 }, () => rand() * 2 - 1);
  const noise = (x, y, z) => {
    const i = Math.floor(x), j = Math.floor(y), k = Math.floor(z), soft = (u) => u * u * (3 - 2 * u), u = soft(x - i), v = soft(y - j), w = soft(z - k);
    const g = (a, b, c) => grid[((i + a) & 31) << 10 | ((j + b) & 31) << 5 | (k + c) & 31], mix = (a, b, t) => a + (b - a) * t;
    return mix(mix(mix(g(0, 0, 0), g(1, 0, 0), u), mix(g(0, 1, 0), g(1, 1, 0), u), v), mix(mix(g(0, 0, 1), g(1, 0, 1), u), mix(g(0, 1, 1), g(1, 1, 1), u), v), w);
  };
  const bump = (x, w) => Math.exp(-((x / w) ** 2)), clamp = (x, a, b) => Math.max(a, Math.min(b, x));
  // The place on a Hilbert curve: dots with close places are close to each other.
  const curve = (p) => {
    const X = p.map((v) => clamp(Math.floor((v + 1.1) / 2.2 * 128), 0, 127));
    for (let q = 64; q > 1; q >>= 1) for (let i = 0; i < 3; i++) if (X[i] & q) X[0] ^= q - 1; else { const t = (X[0] ^ X[i]) & (q - 1); X[0] ^= t; X[i] ^= t; }
    X[1] ^= X[0]; X[2] ^= X[1];
    let t = 0, code = 0;
    for (let q = 64; q > 1; q >>= 1) if (X[2] & q) t ^= q - 1;
    for (let b = 6; b >= 0; b--) for (const v of X) code = code * 2 + (((v ^ t) >> b) & 1);
    return code;
  };
  const dots = [];
  for (let i = 0; i < COUNT; i++) {
    if (i % 3000 === 0) yield;
    const kind = i < STEM ? 2 : i < STEM + BACK ? 1 : 0, [from, n] = [[STEM + BACK, COUNT - STEM - BACK], [STEM, BACK], [0, STEM]][kind];
    const z0 = 1 - 2 * (i - from + 0.5) / n, turn = (i - from) * 2.399963 + (rand() - 0.5) * 0.02, r0 = Math.sqrt(1 - z0 * z0), x0 = r0 * Math.cos(turn), y0 = r0 * Math.sin(turn);
    let x, y, z, fold, look = [x0, y0, z0];
    if (kind === 0) {
      // The big part with its two halves, the lobes at the sides and the winding folds where the noise goes through zero.
      const side = Math.sign(x0) || 1, low = bump(y0 + 0.42, 0.3) * bump(z0 - 0.22, 0.45) * Math.abs(x0);
      x = x0 * (0.79 - 0.07 * z0) + side * 0.07 * low; y = y0 * (y0 < 0 ? 0.56 : 0.76) - 0.12 * low; z = z0;
      const a = x + 4 * side, wind = [0, 9, 18].map((o) => noise(a * 2.6 + o, y * 2.6 + o, z * 2.6) * 0.34), f = noise((a + wind[0]) * 5.4, (y + wind[1]) * 5.4, (z + wind[2]) * 4.6);
      const gap = bump(x0, 0.06) * clamp((y0 + 0.35) * 4, 0, 1), lobe = Math.abs(x0) > 0.35 ? bump(y0 + 0.2 + 0.34 * z0, 0.05) * clamp((0.85 - z0) * 5, 0, 1) * clamp((z0 + 0.5) * 4, 0, 1) : 0;
      const down = 1 - 0.055 * bump(f, 0.16) - 0.16 * gap - 0.07 * lobe;
      fold = Math.max(bump(f, 0.13), gap, lobe);
      x *= down; y *= down; z *= down;
      look = [x0 / 0.79, y0 / 0.7, z0];
    } else if (kind === 1) {
      // The small part below the back.
      const wave = bump(Math.sin(y0 * 17 + noise(x0 * 2, y0 * 2, z0 * 2) * 1.5), 0.45), down = 1 - 0.05 * wave;
      fold = Math.max(wave * 0.8, bump(x0, 0.08) * 0.8);
      x = x0 * 0.5 * down; y = -0.5 + y0 * 0.25 * down; z = -0.58 + z0 * 0.34 * down;
    } else {
      x = x0 * 0.13; y = -0.68 + y0 * 0.3; z = -0.26 + z0 * 0.13 - 0.1 * y0;
      fold = 0.3;
    }
    const l = Math.hypot(...look);
    dots.push({ x, y, z, fold, look: look.map((v) => v / l), key: kind === 2 ? 2 ** 22 - y : curve([x, y, z]) });
  }
  yield;
  dots.sort((p, q) => p.key - q.key);
  yield;

  // The parts in the order of their places, each as a list of numbers of the program.
  const put = [], TABLE = { wte: 0, wpe: 4096, n1: 6144, qkv: 6272, out: 30848, n2: 39040, up: 39168, down: 71936, n3: 104704, head: 104768 }, times = (n, f) => { for (let i = 0; i < n; i++) f(i); };
  const signs = () => times(64, (v) => times(64, (j) => put.push(TABLE.wte + v * 64 + j, TABLE.head + v * 64 + j)));
  const looks = (l) => times(4, (h) => { times(48, (i) => times(64, (j) => put.push(TABLE.qkv + l * 12288 + ((i / 16 | 0) * 64 + h * 16 + i % 16) * 64 + j))); times(64, (i) => times(16, (j) => put.push(TABLE.out + l * 4096 + i * 64 + h * 16 + j))); });
  const cells = (l) => times(256, (k) => times(64, (j) => put.push(TABLE.up + l * 16384 + k * 64 + j, TABLE.down + l * 16384 + j * 256 + k)));
  cells(0); looks(0); signs(); looks(1); cells(1);
  // The stem holds the 320 numbers that everything goes through and the places in a line.
  times(2048, (i) => put.push(TABLE.wpe + i));
  times(128, (i) => put.push(TABLE.n1 + i)); times(128, (i) => put.push(TABLE.n2 + i)); times(64, (i) => put.push(TABLE.n3 + i));
  put.forEach((i, k) => { const p = dots[k]; at.set([p.x, p.y, p.z], i * 3); face.set(p.look, i * 3); deep[i] = p.fold; });
  return { at, face, deep };
}

// Draws a chip as eight strands of light around one centre. The strand of a qubit is a circle while the qubit
// holds only itself. Every other qubit that is mixed into it bends it with a wave of its own.
import { CLEAN, isClean } from "./puzzle.js";

const COLOURS = [[255, 184, 92], [255, 128, 96], [255, 98, 142], [200, 116, 255], [132, 134, 255], [72, 172, 255], [54, 220, 208], [150, 226, 128]];
export const CALM = matchMedia("(prefers-reduced-motion: reduce)").matches; // no opening and no drift
const N = 8, TURN = 2 * Math.PI, POINTS = 256, HALF = 306; // the picture is 2 * HALF units wide
const INNER = 70, OUTER = 298;                             // no strand leaves this band, so the counter stays free
const radius = (i) => 88 + i * 24;
const angle = (i) => -Math.PI / 2 + i * TURN / N;
const paint = ([r, g, b], a) => `rgba(${r},${g},${b},${a})`;
const soft = (x) => (x > 6 ? x : Math.log1p(Math.exp(x)));

// Wave k at each point of a turn.
const SIN = Array.from({ length: N + 2 }, (_, k) => Float32Array.from({ length: POINTS }, (_, p) => Math.sin(k * p * TURN / POINTS)));
const COS = Array.from({ length: N + 2 }, (_, k) => Float32Array.from({ length: POINTS }, (_, p) => Math.cos(k * p * TURN / POINTS)));

// Neighbours on the chip come next to each other in the picture.
function order(pairs) {
  const found = [], visit = (q) => { if (!found.includes(q)) { found.push(q); near(q).forEach(visit); } };
  const near = (q) => pairs.filter((p) => p.includes(q)).map(([a, b]) => (a === q ? b : a)).sort((a, b) => a - b);
  [...CLEAN.keys()].sort((a, b) => near(a).length - near(b).length || a - b).forEach(visit);
  return found;
}

export class Picture {
  constructor(canvas, pairs) {
    this.canvas = canvas; this.pen = canvas.getContext("2d");
    this.chosen = null; this.focus = null; this.time = 0; // the qubit that is tapped and the one the keyboard is at
    this.hands = false; this.shown = 0; // the chip under the light shows while a hand plays
    this.chip(pairs); this.show(CLEAN);
  }
  chip(pairs) {
    this.pairs = pairs; this.qubits = order(pairs);
    this.place = this.qubits.map((_, q) => this.qubits.indexOf(q));
  }
  /** Jumps to these rows. */
  show(rows) {
    this.rows = rows; this.mix = rows.map((x) => Float32Array.from(CLEAN, (bit) => (x & bit ? 1 : 0)));
    this.sparks = []; this.flash = new Float32Array(N); this.won = null; this.beads = []; this.rest = false;
  }
  /** Glides to these rows after the move [from, onto]. `ms` is the time until the next move. */
  move(rows, [from, onto], ms) {
    this.rows = rows; this.glide = Math.min(120, Math.max(40, ms * 0.5)); this.won = null;
    if (ms > 50) { this.sparks.push({ from, onto, at: this.time, ms: Math.min(260, ms) }); this.flash[onto] = 1; }
  }
  win() { this.won = this.time; this.sparks = []; }

  /** Where a qubit is on the canvas in CSS pixels. */
  spot(q) { return this.beads[q].map((v) => v * this.canvas.clientWidth / (2 * HALF)); }

  /** The qubit under a point of the canvas in CSS pixels, or null. */
  hit(x, y) {
    let best = null, near = 34;
    this.beads.forEach((_, q) => { const [bx, by] = this.spot(q), d = Math.hypot(bx - x, by - y); if (d < near) { near = d; best = q; } });
    return best;
  }

  draw(ms) {
    const { canvas, pen } = this, size = Math.round(canvas.clientWidth * Math.min(devicePixelRatio, 2));
    if (!size) return;
    // A clean chip at rest stays as it is drawn and a tangle at rest drifts at 30 frames a second. That saves battery.
    if (this.drawn === this.rows && this.rest && canvas.width === size && this.chosen === null && this.focus === null && this.won === null && Math.abs(this.hands - this.shown) < 0.01) {
      this.late += ms;
      if (isClean(this.rows) || this.late < 30) return;
      ms = this.late;
    }
    this.late = 0; this.drawn = this.rows; this.rest = !this.sparks.length && this.chosen === null && this.focus === null;
    if (canvas.width !== size) canvas.width = canvas.height = size;
    this.time += ms;
    if (this.time - this.won > 4000) this.won = null; // its glow is gone
    const now = this.time, ease = 1 - Math.exp(-ms / (this.glide ?? 100)), since = this.won === null ? Infinity : now - this.won;
    const glow = Math.exp(-since / 500);
    pen.setTransform(size / (2 * HALF), 0, 0, size / (2 * HALF), 0, 0);
    pen.clearRect(0, 0, 2 * HALF, 2 * HALF);
    pen.lineJoin = pen.lineCap = "round";
    pen.globalCompositeOperation = "lighter";
    const y = new Float32Array(POINTS);
    for (let q = 0; q < N; q++) {
      const i = this.place[q], mix = this.mix[q];
      let others = 0;
      for (let c = 0; c < N; c++) { const way = (this.rows[q] & CLEAN[c] ? 1 : 0) - mix[c]; mix[c] += way * ease; if (Math.abs(way) > 0.004) this.rest = false; if (c !== q) others += mix[c]; }
      y.fill(radius(i) * mix[q] + (150 + 5 * i) * (1 - mix[q]));
      for (let c = 0; c < N; c++) {
        if (c === q || mix[c] < 0.002) continue;
        const k = this.place[c] + 2, turn = i * 0.9 + k * 2.4 + (CALM ? 0 : now * 0.0005) * (i % 2 ? 1 : -1), high = 38 * mix[c] / Math.sqrt(1 + others);
        const a = high * Math.cos(turn), b = high * Math.sin(turn), sin = SIN[k], cos = COS[k];
        for (let p = 0; p < POINTS; p++) y[p] += a * sin[p] + b * cos[p];
      }
      const line = new Path2D();
      for (let p = 0; p < POINTS; p++) {
        const r = OUTER - 6 * soft((OUTER - INNER - 6 * soft((y[p] - INNER) / 6)) / 6);
        const px = HALF + COS[1][p] * r, py = HALF + SIN[1][p] * r;
        if (p) line.lineTo(px, py); else line.moveTo(px, py);
        // Point p is at the angle p / POINTS of a turn and the bead of place i at i / N - 1 / 4 of it.
        if (p === (POINTS * (i / N + 0.75)) % POINTS) this.beads[q] = [px, py];
      }
      line.closePath();
      this.flash[q] *= Math.exp(-ms / 160);
      if (this.flash[q] > 0.01) this.rest = false;
      const light = Math.max(this.flash[q], glow);
      for (const [width, a] of [[13, 0.05 + 0.08 * light], [5.5, 0.16 + 0.2 * light], [1.9 + 1.1 * light, 0.95]]) {
        pen.strokeStyle = paint(COLOURS[i], a); pen.lineWidth = width; pen.stroke(line);
      }
      // Once around for the last piece.
      if (since < 1500) {
        const head = angle(i) + TURN * (1 - (1 - since / 1500) ** 3);
        for (let s = 0; s < 6; s++) {
          pen.strokeStyle = `rgba(255,255,255,${0.22 * (1 - since / 1500)})`; pen.lineWidth = 4;
          pen.beginPath(); pen.arc(HALF, HALF, radius(i), head - 0.16 * (s + 1), head); pen.stroke();
        }
      }
    }
    if (since < 900) {
      const s = since / 900;
      pen.strokeStyle = `rgba(255,255,255,${0.5 * (1 - s) ** 2})`; pen.lineWidth = 2 + 10 * (1 - s);
      pen.beginPath(); pen.arc(HALF, HALF, 60 + 240 * (1 - (1 - s) ** 3), 0, TURN); pen.stroke();
    }
    pen.globalCompositeOperation = "source-over";
    this.shown += ((this.hands ? 1 : 0) - this.shown) * (1 - Math.exp(-ms / 200));
    this.chipLines(now);
  }

  chipLines(now) {
    const { pen, beads, chosen, shown } = this, pixel = 2 * HALF / this.canvas.clientWidth;
    pen.globalAlpha = shown;
    for (const [a, b] of this.pairs) {
      const on = chosen === a || chosen === b;
      pen.strokeStyle = `rgba(255,255,255,${on ? 0.8 : 0.4})`; pen.lineWidth = Math.max(on ? 2.5 : 1.6, pixel);
      pen.beginPath(); pen.moveTo(...beads[a]); pen.lineTo(...beads[b]); pen.stroke();
    }
    pen.globalAlpha = 1;
    this.sparks = this.sparks.filter((s) => now - s.at < s.ms);
    for (const { from, onto, at, ms } of this.sparks) {
      const s = (now - at) / ms, e = s * s * (3 - 2 * s), [ax, ay] = beads[from], [bx, by] = beads[onto], tail = Math.max(0, e - 0.35);
      pen.strokeStyle = "#fff"; pen.lineWidth = 5;
      pen.beginPath(); pen.moveTo(ax + (bx - ax) * tail, ay + (by - ay) * tail); pen.lineTo(ax + (bx - ax) * e, ay + (by - ay) * e); pen.stroke();
      pen.fillStyle = `rgba(255,255,255,${1 - s})`;
      for (const [x, y] of [beads[from], beads[onto]]) { pen.beginPath(); pen.arc(x, y, 6, 0, TURN); pen.fill(); }
    }
    pen.globalAlpha = shown;
    if (shown > 0.01) beads.forEach(([x, y], q) => {
      const near = chosen !== null && this.pairs.some((p) => p.includes(q) && p.includes(chosen)), it = chosen === q;
      pen.fillStyle = it ? "#fff" : "#07080d"; pen.strokeStyle = paint(COLOURS[this.place[q]], 1); pen.lineWidth = 3;
      pen.beginPath(); pen.arc(x, y, (it ? 13 : 10.5) + (near ? 2 + 2 * Math.sin(now / 160) : 0), 0, TURN); pen.fill(); pen.stroke();
      if (q === this.focus) { pen.strokeStyle = "#fff"; pen.beginPath(); pen.arc(x, y, 19, 0, TURN); pen.stroke(); }
      if (!it) { pen.fillStyle = "#fff"; pen.beginPath(); pen.arc(x, y, 3.6, 0, TURN); pen.fill(); }
    });
    pen.globalAlpha = 1;
  }
}

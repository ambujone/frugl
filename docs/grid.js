// The models of examples/grid and examples/europe in the page. grid.html draws what they give.
const T = 38, F = 8, D = 21, K = 8, Q = 8;

function bytes(text) {
  return Uint8Array.from(atob(text), (c) => c.charCodeAt(0)).buffer;
}

function whole({ shape, size, x }) {
  const s = new Float32Array(bytes(size)), n = shape[shape.length - 1];
  return Float32Array.from(new Int8Array(bytes(x)), (v, i) => v * s[Math.floor(i / n)]);
}

const gelu = (x) => 0.5 * x * (1 + Math.tanh(Math.sqrt(2 / Math.PI) * (x + 0.044715 * x ** 3)));

function softmax(x) {
  const top = Math.max(...x), e = x.map((v) => Math.exp(v - top)), sum = e.reduce((a, b) => a + b, 0);
  return e.map((v) => v / sum);
}

// The part of the matrix `w` with the rows of `x` numbers that starts at `at`, times x.
function times(w, x, rows, at = 0) {
  const n = x.length, out = new Float64Array(rows);
  for (let r = 0; r < rows; r++) for (let i = 0; i < n; i++) out[r] += w[at + r * n + i] * x[i];
  return out;
}

export function load(file) {
  const m = Object.fromEntries(Object.entries(file.weights).map(([k, v]) => [k, whole(v)]));
  const H = m.mid_b.length;
  const mix = Array.from({ length: 24 }, (_, h) => softmax(Array.from(m.mix.subarray(h * K, h * K + K))));
  const grids = file.grids.map((g, op) => {
    const u16 = (x) => Array.from(new Uint16Array(bytes(x)), (v) => v * g.size);
    return { label: g.label, first: g.first, degree: file.degree, op, heat: new Int8Array(bytes(g.heat)), air: new Int8Array(bytes(g.air)),
      calendar: Array.from(new Int8Array(bytes(g.calendar)), (v) => v / 127),
      demand: u16(g.demand).map(Math.log), truth: u16(g.truth), operator: u16(g.operator) };
  });

  // The weather that the model reads for the hour i of the days of a grid. The day `d` is `more` degrees hotter.
  function weather(g, i, d, more) {
    const heat = (j) => g.heat[2 * j] / 40 + (Math.floor(j / 24) === d ? more * file.step[0] : 0);
    const mean = (n) => { let s = 0; for (let j = Math.max(0, i - n + 1); j <= i; j++) s += heat(j); return s / Math.min(n, i + 1); };
    const damp = g.heat[2 * i + 1] / 40 + (Math.floor(i / 24) === d ? more * file.step[1] : 0);
    return [heat(i), mean(24), mean(72), damp, ...Array.from(g.air.subarray(4 * i, 4 * i + 4), (v) => v / 25)];
  }

  // What weather, hour and calendar explain on the day s, and what the look back reads of it.
  function explained(g, s, d, more) {
    const day = g.calendar.slice(s * D, s * D + D), dayW = times(m.day_w, day, H), mean = [0, 0, 0], out = [];
    for (let h = 0; h < 24; h++) {
      const x = weather(g, s * 24 + h, d, more), w = times(m.wx_w, x, H, g.op * H * F);
      [0, 6, 1].forEach((f, i) => { mean[i] += x[f] / 24; });
      const a = w.map((v, i) => gelu(v + m.hour[h * H + i] + dayW[i] + m.place[g.op * H + i]));
      const b = times(m.mid_w, a, H).map((v, i) => a[i] + gelu(v + m.mid_b[i]));
      out.push(b.reduce((sum, v, i) => sum + v * m.out_w[g.op * H + i], 0));
    }
    return { day, out, look: times(m.look_w, [...day, ...mean], K * Q) };
  }

  // The 24 hours of the day d, in MW, from what was known the morning before.
  function forecast(g, d, more = 0) {
    const days = [];
    for (let s = d - 35; s <= d; s++) {
      const e = explained(g, s, d, more);
      e.rest = e.out.map((v, h) => g.demand[s * 24 + h] - v);
      days.push(e);
    }
    const now = days[35], carry = new Array(24).fill(0);
    for (let k = 0; k < K; k++) {
      const score = days.slice(0, 34).map((e, i) => {
        const ago = 35 - i;
        let s = m.lag[ago * K + k] - 0.05 * ago;
        for (let q = 0; q < Q; q++) s += now.look[k * Q + q] * e.look[k * Q + q];
        return s;
      });
      softmax(score).forEach((p, i) => days[i].rest.forEach((r, h) => { carry[h] += p * r * mix[h][k]; }));
    }
    const near = [...days[34].rest.slice(0, 5).map((r, h) => r - carry[h]),
      ...days[33].rest.map((r, h) => r - carry[h]), ...days[32].rest.map((r, h) => r - carry[h])];
    const byDay = times(m.fix_d, now.day, H);
    const fix = times(m.fix_w, near.map((v) => v * 10), H).map((v, i) => Math.tanh(v + byDay[i] + m.fix_n[g.op * H + i]));
    const last = times(m.near_w, near, 24), more2 = times(m.fix_o, fix, 24);
    return now.out.map((v, h) => Math.exp(v + carry[h] + last[h] + 0.1 * more2[h]));
  }

  return grids.map((g) => ({ ...g, day: T, forecast: (i, more) => forecast(g, T + i, more) }));
}

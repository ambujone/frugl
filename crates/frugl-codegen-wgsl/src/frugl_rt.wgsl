// Helpers of the kernels. A browser may compute as if there were no
// infinities, so the largest f32 stands for one, and its exp, log, pow and
// tanh may be many units off, so these are frugl's own.

@group(0) @binding(0) var<storage, read_write> mem: array<u32>;
@group(0) @binding(0) var<storage, read_write> mem4: array<vec4<f32>>;
// Where the buffers of the kernel start, in elements.
@group(0) @binding(1) var<uniform> at_: array<vec4<u32>, SLOTS>;

fn at(k: u32) -> i32 { return i32(at_[k / 4u][k % 4u]); }

fn frugl_exp(x: f32) -> f32 {
  let z = clamp(x, -104.0f, 89.0f);
  let k = i32(z * 1.442695f + 256.5f) - 256;
  let kf = f32(k);
  let r = (z - kf * 0.69314575f) - kf * 1.4286068e-6f;
  var q = 0.0001984127f;
  q = q * r + 0.0013888889f;
  q = q * r + 0.008333334f;
  q = q * r + 0.041666668f;
  q = q * r + 0.16666667f;
  q = q * r + 0.5f;
  q = 1.0f + (r + r * r * q);
  q = q * bitcast<f32>(u32(k / 2 + 127) << 23u);
  return q * bitcast<f32>(u32(k - k / 2 + 127) << 23u);
}

// x = m * 2^e with m near 1. log(m) is a series in (m - 1) / (m + 1), which
// keeps its digits where x is close to 1, as b2 of AdamW is.
fn frugl_log(x: f32) -> f32 {
  if (x <= 0.0f) { return -0x1.fffffep+127f; }
  let u = bitcast<u32>(x) - 0x3f3504f3u;
  let e = f32(bitcast<i32>(u) >> 23u);
  let m = bitcast<f32>((u & 0x7fffffu) + 0x3f3504f3u);
  let s = (m - 1.0f) / (m + 1.0f);
  let z = s * s;
  let p = z * (0.33333334f + z * (0.2f + z * (0.14285715f + z * 0.11111111f)));
  return e * 0.69314575f + (2.0f * s + (2.0f * s * p + e * 1.4286068e-6f));
}

fn frugl_pow(x: f32, y: f32) -> f32 {
  if (y == 0.0f) { return 1.0f; }
  if (x == 0.0f) { return select(0x1.fffffep+127f, 0.0f, y > 0.0f); }
  let r = frugl_exp(y * frugl_log(abs(x)));
  return select(r, -r, x < 0.0f && fract(y * 0.5f) != 0.0f);
}

fn frugl_tanh(x: f32) -> f32 {
  let c = min(abs(x), 10.0f);
  let z = c * c;
  let q = -0.3333333f + z * (0.1333325f + z * (-0.05394772f + z * (0.021682266f
    + z * (-0.008081051f + z * 0.002015633f))));
  let high = 1.0f - 2.0f / (frugl_exp(c + c) + 1.0f);
  return sign(x) * select(high, c + c * (z * q), c < 0.625f);
}

// An index that is out of range sets the first word of the memory, which
// fails the step, and reads element 0.
fn frugl_index(i: i32, bound: i32) -> i32 {
  if (i < 0 || i >= bound) {
    mem[0] = 1u;
    return 0;
  }
  return i;
}

fn mulhi(a: u32, b: u32) -> u32 {
  let low = (a & 0xffffu) * (b & 0xffffu);
  let mid = (a >> 16u) * (b & 0xffffu) + (low >> 16u);
  let mid2 = (a & 0xffffu) * (b >> 16u) + (mid & 0xffffu);
  return (a >> 16u) * (b >> 16u) + (mid >> 16u) + (mid2 >> 16u);
}

// As in frugl_rt.h: Philox2x32 with 10 rounds.
fn frugl_random(seed: u32, run: i32, step: i32, index: i32) -> i32 {
  var x0 = u32(index);
  var x1 = u32(step);
  var k = seed ^ (u32(run) * 0x85EBCA6Bu);
  for (var r = 0; r < 10; r++) {
    let low = x0 * 0xD256D193u;
    x0 = mulhi(x0, 0xD256D193u) ^ k ^ x1;
    x1 = low;
    k += 0x9E3779B9u;
  }
  return i32(x0 >> 8u);
}

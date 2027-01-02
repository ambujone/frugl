// Helpers of the kernels. A browser may compute as if there were no
// infinities, so the largest f32 stands for one, and its exp, log, pow, tanh,
// sin and cos may be many units off, so these are frugl's own.

// Each kernel brings `word` and `put`, which read and write a word of the memory.

// Where the buffers of the kernel start, in elements.
@group(0) @binding(1) var<uniform> at_: array<vec4<u32>, SLOTS>;

fn at(k: u32) -> i32 { return i32(at_[k / 4u][k % 4u]); }

// A result that is infinite or no number comes from the bits of the argument,
// since a browser may refuse one that it can compute ahead. A comparison with
// NaN may be anything, so the bits tell that too. This is best effort: WGSL
// lets a browser assume that neither NaN nor an infinity occurs.
fn frugl_nan(x: f32) -> bool { return (bitcast<u32>(x) & 0x7fffffffu) > 0x7f800000u; }

// As in frugl_rt.h: a number wins over NaN, and 0 is more than -0.
fn frugl_max(x: f32, y: f32) -> f32 {
  if (frugl_nan(x)) { return y; }
  if (frugl_nan(y)) { return x; }
  if (x == y) { return bitcast<f32>(bitcast<u32>(x) & bitcast<u32>(y)); }
  return max(x, y);
}

fn frugl_min(x: f32, y: f32) -> f32 {
  if (frugl_nan(x)) { return y; }
  if (frugl_nan(y)) { return x; }
  if (x == y) { return bitcast<f32>(bitcast<u32>(x) | bitcast<u32>(y)); }
  return min(x, y);
}

fn frugl_exp(x: f32) -> f32 {
  if (frugl_nan(x)) { return x; }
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
  let bits = bitcast<u32>(x);
  if ((bits & 0x7fffffffu) == 0u) { return bitcast<f32>(bits | 0xff800000u); }
  if (bits > 0x80000000u) { return bitcast<f32>(bits | 0x7fc00000u); }
  if (bits >= 0x7f800000u) { return x; }
  let u = bits - 0x3f3504f3u;
  let e = f32(bitcast<i32>(u) >> 23u);
  let m = bitcast<f32>((u & 0x7fffffu) + 0x3f3504f3u);
  let s = (m - 1.0f) / (m + 1.0f);
  let z = s * s;
  let p = z * (0.33333334f + z * (0.2f + z * (0.14285715f + z * 0.11111111f)));
  return e * 0.69314575f + (2.0f * s + (2.0f * s * p + e * 1.4286068e-6f));
}

// The powers 2, 1 and -1 are those of frugl_powf in frugl_rt.h.
fn frugl_pow(x: f32, y: f32) -> f32 {
  if (y == 2.0f) { return x * x; }
  if (y == 1.0f) { return x; }
  if (y == -1.0f) { return 1.0f / x; }
  if (y == 0.0f) { return 1.0f; }
  let bits = bitcast<u32>(x) & 0x7fffffffu;
  if (bits == 0u) { return bitcast<f32>(select(bits | 0x7f800000u, bits, y > 0.0f)); }
  if (x < 0.0f && fract(y) != 0.0f) { return bitcast<f32>(bits | 0x7fc00000u); }
  let r = frugl_exp(y * frugl_log(abs(x)));
  return select(r, -r, x < 0.0f && fract(y * 0.5f) != 0.0f);
}

fn frugl_tanh(x: f32) -> f32 {
  if (frugl_nan(x)) { return x; }
  let c = min(abs(x), 10.0f);
  let z = c * c;
  let q = -0.3333333f + z * (0.1333325f + z * (-0.05394772f + z * (0.021682266f
    + z * (-0.008081051f + z * 0.002015633f))));
  let high = 1.0f - 2.0f / (frugl_exp(c + c) + 1.0f);
  return sign(x) * select(high, c + c * (z * q), c < 0.625f);
}

// The sine of x + quarters * pi / 2. An angle of a rotary embedding can be a
// hundred thousand, where pi / 2 in a few floats leaves no digits. So a large
// x, which is m * 2^e, is multiplied by the bits of 2 / pi from the ones on
// that count: those before them only add whole turns. Of the product, 2 bits
// are the quarter of the turn and 62 the way from there to the next.
fn frugl_sin(x: f32, quarters: u32) -> f32 {
  let bits = bitcast<u32>(x) & 0x7fffffffu;
  if (bits >= 0x7f800000u) { return bitcast<f32>(bits | 0x7fc00000u); }
  var q = 0u;
  var r = abs(x);
  if (r > 0.7853981f) {
    var inverse = array<u32, 8>(0u, 0xa2f9836eu, 0x4e441529u, 0xfc2757d1u,
      0xf534ddc0u, 0xdb629599u, 0x3c439041u, 0xfe5163abu);
    let m = (bits & 0x7fffffu) | 0x800000u;
    let skip = (bits >> 23u) - 120u;
    let i = skip / 32u;
    let s = skip % 32u;
    let a = (inverse[i] << s) | ((inverse[i + 1u] >> 1u) >> (31u - s));
    let b = (inverse[i + 1u] << s) | ((inverse[i + 2u] >> 1u) >> (31u - s));
    let c = (inverse[i + 2u] << s) | ((inverse[i + 3u] >> 1u) >> (31u - s));
    var low = m * b + mulhi(m, c);
    var high = m * a + mulhi(m, b) + select(0u, 1u, low < m * b);
    q = (high + 0x20000000u) >> 30u;
    high -= q << 30u;
    let below = high >= 0x80000000u;
    if (below) {
      low = ~low + 1u;
      high = ~high + select(0u, 1u, low == 0u);
    }
    r = (f32(high) + f32(low) * 0x1p-32f) * 0x1p-30f * 1.5707964f;
    r = select(r, -r, below);
  }
  if (x < 0.0f) {
    q = 0u - q;
    r = -r;
  }
  q += quarters;
  let z = r * r;
  let odd = 1.0f + z * (-0.5f + z * (0.041666668f + z * (-0.0013888889f
    + z * (0.000024801588f - z * 2.755732e-7f))));
  let even = r + r * z * (-0.16666667f + z * (0.008333334f + z * (-0.0001984127f
    + z * 0.0000027557319f)));
  let y = select(even, odd, (q & 1u) == 1u);
  return select(y, -y, (q & 2u) == 2u);
}

// As in frugl_rt.h: NaN is 0 and a number that is too large is the nearest
// i32. The i32(x) of WGSL gives any number for NaN and at most 2^31 - 128.
fn frugl_int(x: f32) -> i32 {
  if (frugl_nan(x)) { return 0; }
  if (x >= 2147483648.0f) { return 2147483647; }
  return i32(x);
}

// An index that is out of range sets the first word of the memory, which
// fails the step, and reads element 0.
fn frugl_index(i: i32, bound: i32) -> i32 {
  if (i < 0 || i >= bound) {
    put(0, 1u);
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

// Element j of a tensor of a narrow type, from the word w that has it. A
// block of 32 values in q8 or q4 has one scale, a bf16.
fn frugl_bool(w: u32, j: i32) -> bool { return ((w >> (u32(j & 3) * 8u)) & 0xffu) != 0u; }

fn frugl_i8(w: u32, j: i32) -> i32 { return bitcast<i32>(w << (24u - u32(j & 3) * 8u)) >> 24u; }

fn frugl_q4(w: u32, j: i32) -> i32 {
  let k = u32(j & 3) * 8u + u32((j >> 4u) & 1) * 4u;
  return i32((w >> k) & 15u) - 8;
}

// The high bit of a code is the sign and the others pick one of 0, 1, 2, 3, 4,
// 6, 8 and 12.
fn frugl_fp4(w: u32, j: i32) -> i32 {
  let n = w >> (u32(j & 3) * 8u + u32((j >> 4u) & 1) * 4u);
  let v = i32((0xc8643210u >> ((n & 7u) * 4u)) & 15u);
  return select(v, -v, (n & 8u) != 0u);
}

fn frugl_bf16(w: u32, j: i32) -> f32 {
  return bitcast<f32>(((w >> (u32(j & 1) * 16u)) & 0xffffu) << 16u);
}

fn frugl_f16(w: u32, j: i32) -> f32 {
  let h = w >> (u32(j & 1) * 16u);
  let s = (h & 0x8000u) << 16u;
  let e = (h >> 10u) & 31u;
  let m = h & 0x3ffu;
  if (e == 0u) {
    let v = f32(m) * 0x1p-24f;
    return select(v, -v, s != 0u);
  }
  return bitcast<f32>(s | (select(e + 112u, 255u, e == 31u) << 23u) | (m << 13u));
}

// The bits of x in a narrow type, rounded to nearest even as in frugl_rt.h.
fn frugl_to_i8(x: f32) -> u32 {
  if (frugl_nan(x)) { return 0u; }
  return bitcast<u32>(i32(clamp(x, -128.0f, 127.0f))) & 0xffu;
}

fn frugl_to_bf16(x: f32) -> u32 {
  let u = bitcast<u32>(x);
  if (frugl_nan(x)) { return (u >> 16u) | 0x40u; }
  return (u + 0x7fffu + ((u >> 16u) & 1u)) >> 16u;
}

fn frugl_to_f16(x: f32) -> u32 {
  let u = bitcast<u32>(x);
  let s = (u >> 16u) & 0x8000u;
  let a = u & 0x7fffffffu;
  if (a > 0x7f800000u) { return s | 0x7e00u | ((a >> 13u) & 0x3ffu); }
  if (a >= 0x477ff000u) { return s | 0x7c00u; }
  if (a >= 0x38800000u) { return s | ((a - 0x38000000u + 0xfffu + ((a >> 13u) & 1u)) >> 13u); }
  if (a <= 0x33000000u) { return s; }
  let m = (a & 0x7fffffu) | 0x800000u;
  let n = 126u - (a >> 23u);
  let q = m >> n;
  let rest = m & ((1u << n) - 1u);
  let middle = 1u << (n - 1u);
  return s | select(q, q + 1u, rest > middle || (rest == middle && (q & 1u) == 1u));
}

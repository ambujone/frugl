"""Writes a .frugl program with the shapes and the loop of Inkling-2-Mini.

    python3 bench/inkling/stand_in.py > split.frugl              # looped experts apart
    python3 bench/inkling/stand_in.py --one-stack > stack.frugl  # one stack of 24 layers
    python3 bench/inkling/stand_in.py --tiny > tiny.frugl        # small, to run on a CPU

It is for `frugl plan` and has random weights. With the weights of a tiny model its
logits, loss and gradients are those of modeling_inkling2_loop.py of
huggingface/transformers (same-model.md). The layers follow that file, written anew.
"""

import argparse

p = argparse.ArgumentParser()
p.add_argument("--one-stack", action="store_true")
p.add_argument("--tiny", action="store_true")
p.add_argument("--rows", type=int, default=1)
p.add_argument("--tokens", type=int, default=512)
p.add_argument("--rank", type=int, default=8)
a = p.parse_args()

if a.tiny:
    sizes = "const V = 96;  const C = 24;  const NH = 6;  const HS = 8;  const NKV = 2;  const H = 16;  const E = 8;  const TOPK = 2;  const RG = 4;\nconst U = 90;  const X = 7;  const FLOOR = 4;"
    a.tokens = 16
else:
    sizes = "const V = 201024;  const C = 2304;  const NH = 24;  const HS = 128;  const NKV = 8;  const H = 1152;  const E = 128;  const TOPK = 8;  const RG = 64;\nconst U = 200058;  const X = 1024;  const FLOOR = 8192;"

if a.one_stack:
    experts = """  param gate_up_w: f32[L, E, 2*H, C] = normal(0.02);
  param down_w:    f32[L, E, C, H]   = normal(0.02);"""
    mixture = "  return mix(h, m.gate_up_w[l][idx], m.down_w[l][idx], w);"
else:
    experts = """  param outer_gate_up_w:  f32[12, E, 2*H, C] = normal(0.02);   // layers 0 to 5 and 18 to 23
  param outer_down_w:     f32[12, E, C, H]   = normal(0.02);
  param looped_gate_up_w: f32[12, E, 2*H, C] = normal(0.02);   // layers 6 to 17
  param looped_down_w:    f32[12, E, C, H]   = normal(0.02);"""
    mixture = """  var y = zeros(B, T, C);
  if l < 6 {
    y = mix(h, m.outer_gate_up_w[l][idx], m.outer_down_w[l][idx], w);
  } else if l < 18 {
    y = mix(h, m.looped_gate_up_w[l - 6][idx], m.looped_down_w[l - 6][idx], w);
  } else {
    y = mix(h, m.outer_gate_up_w[l - 12][idx], m.outer_down_w[l - 12][idx], w);
  }
  return y;"""

print(f"""// Shapes and loop of Inkling-2-Mini with random weights, for `frugl plan` only.
{sizes}
const L = 24;  const QC = NH * HS;  const KC = NKV * HS;  const G = NH / NKV;
const B = {a.rows};  const T = {a.tokens};  const REL = 16;
const RANK = {a.rank};

model StandIn {{
  param wte:        f32[V, C]        = normal(0.02);
  param embed_norm: f32[C]           = ones;
  param q_w:        f32[L, QC, C]    = normal(0.02);
  param k_w:        f32[L, KC, C]    = normal(0.02);
  param v_w:        f32[L, KC, C]    = normal(0.02);
  param o_w:        f32[L, C, QC]    = normal(0.02);
  param o_gate_w:   f32[L, QC, C]    = normal(0.02);
  param rel_w:      f32[L, NH*REL, C] = normal(0.02);
  param rel_bank:   f32[L, X, REL] = normal(0.02);
  param sink_w:     f32[L, NH, C]    = normal(0.02);
  param q_scale:    f32[L, NH, HS]   = ones;
  param rel_scale:  f32[L, NH, REL]  = ones;
  param k_conv:     f32[L, 4, KC]    = normal(0.02);
  param v_conv:     f32[L, 4, KC]    = normal(0.02);
  param k_dyn_w:    f32[4, NKV*4, C] = normal(0.02);          // the four global layers
  param v_dyn_w:    f32[4, NKV*4, C] = normal(0.02);
  param attn_conv:  f32[L, 4, C]     = normal(0.02);
  param mlp_conv:   f32[L, 4, C]     = normal(0.02);
  param q_in_norm:  f32[L, C]        = ones;
  param k_in_norm:  f32[4, C]        = ones;                  // the sliding layers share one norm
  param v_in_norm:  f32[4, C]        = ones;
  param mlp_norm:   f32[L, C]        = ones;
  param attn_ask:   f32[L, 3, C]     = normal(0.02);          // queries of the attention residuals
  param mlp_ask:    f32[L, 1, C]     = normal(0.02);
  param last_ask:   f32[1, C]        = normal(0.02);
  param pass_ask:   f32[12, 4, C]    = normal(0.02);          // queries across the passes
  param mix_down_w: f32[12, 4, RG, 2*C] = normal(0.02);       // the message gates of q, k, v and the MLP
  param mix_keep_w: f32[12, 4, C, RG]   = normal(0.02);
  param mix_gain_w: f32[12, 4, C, RG]   = normal(0.02);
  param router_w:   f32[L, E, C]     = normal(0.02);
  param router_b:   f32[L, E]        = zeros;
{experts}
  param norm_w:     f32[C]           = ones;
  param lm_head:    f32[U, C]        = normal(0.02);          // no rows for the padding of V
  param q_a: f32[L, RANK, C]  = normal(0.02);
  param q_b: f32[L, QC, RANK] = zeros;
  param k_a: f32[L, RANK, C]  = normal(0.02);
  param k_b: f32[L, KC, RANK] = zeros;
  param v_a: f32[L, RANK, C]  = normal(0.02);
  param v_b: f32[L, KC, RANK] = zeros;
  param o_a: f32[L, RANK, QC] = normal(0.02);
  param o_b: f32[L, C, RANK]  = zeros;
}}

fn rms[..N, D](x: f32[..N, D]) -> f32[..N, D] {{ return x * rsqrt(mean(x * x, -1, keep) + 1e-6); }}
fn sigmoid[..S](x: f32[..S]) -> f32[..S] {{ return 0.5 + 0.5 * tanh(0.5 * x); }}
fn softcap[..S](x: f32[..S], b: f32) -> f32[..S] {{ return tanh(x / b) * b; }}
fn clip[..N, D](x: f32[..N, D], most: f32) -> f32[..N, D] {{
  return x * min(most / (sqrt(sum(x * x, -1, keep)) + 1e-6), 1.0);
}}
fn lora[..N, I, K, O](x: f32[..N, I], a: f32[K, I], b: f32[O, K]) -> f32[..N, O] {{ return (x @ a.T) @ b.T; }}

// A causal convolution of width 4 for each channel, with its input added.
fn conv[D](x: f32[B, T, D], w: f32[4, D]) -> f32[B, T, D] {{
  return (x + x * w[3] + shift(x, 1, 1) * w[2] + shift(x, 2, 1) * w[1] + shift(x, 3, 1) * w[0]) * (1.0 / sqrt(5));
}}

// The same with a part of the weights that each token makes for each head.
fn conv_dyn(x: f32[B, T, KC], w: f32[4, KC], d: f32[B, T, NKV*4]) -> f32[B, T, KC] {{
  let d = d.reshape(B, T, NKV, 1, 4);
  let w = w.reshape(4, NKV, HS);
  let x0 = x.reshape(B, T, NKV, HS);
  let x1 = shift(x, 1, 1).reshape(B, T, NKV, HS);
  let x2 = shift(x, 2, 1).reshape(B, T, NKV, HS);
  let x3 = shift(x, 3, 1).reshape(B, T, NKV, HS);
  let y = x0 + x0 * (w[0] + d[:, :, :, :, 0]) + x1 * (w[1] + d[:, :, :, :, 1])
        + x2 * (w[2] + d[:, :, :, :, 2]) + x3 * (w[3] + d[:, :, :, :, 3]);
  return y.reshape(B, T, KC) * (1.0 / sqrt(9));
}}

// Learned queries read the states before this one. `s` holds them on axis 2.
fn ask[N, Q](s: f32[B, T, N, C], q: f32[Q, C]) -> f32[B, T, Q, C] {{
  let n = rms(s);
  let p = softmax((n @ q.T).permute(0, 1, 3, 2) * (1.0 / sqrt(C)), -1);
  return p @ n;
}}
fn with_state[N](s: f32[B, T, N, C], x: f32[B, T, C]) -> f32[B, T, N + 1, C] {{
  return concat(s, x.reshape(B, T, 1, C), axis = 2);
}}

// Mixes what the last pass says into the input `i` (q, k, v or the MLP) of looped layer `l`.
fn gated(m: StandIn, l: int, i: int, x: f32[B, T, C], msg: f32[B, T, 4, C]) -> f32[B, T, C] {{
  let y = msg[:, :, i];
  let d = concat(rms(x), rms(y), axis = -1) @ m.mix_down_w[l - 6][i].T;
  return (1.0 - tanh(d @ m.mix_keep_w[l - 6][i].T)) * x + tanh(d @ m.mix_gain_w[l - 6][i].T) * y;
}}

fn attention(m: StandIn, l: int, hq: f32[B, T, C], hk: f32[B, T, C], hv: f32[B, T, C]) -> f32[B, T, C] {{
  let q = hq @ m.q_w[l].T + lora(hq, m.q_a[l], m.q_b[l]);
  let k = hk @ m.k_w[l].T + lora(hk, m.k_a[l], m.k_b[l]);
  let v = hv @ m.v_w[l].T + lora(hv, m.v_a[l], m.v_b[l]);
  var kc = zeros(B, T, KC);
  var vc = zeros(B, T, KC);
  if (l + 1) % 6 == 0 {{
    kc = conv_dyn(k, m.k_conv[l], hk @ m.k_dyn_w[(l - 5) / 6].T);
    vc = conv_dyn(v, m.v_conv[l], hv @ m.v_dyn_w[(l - 5) / 6].T);
  }} else {{
    kc = conv(k, m.k_conv[l]);
    vc = conv(v, m.v_conv[l]);
  }}
  var q = clip(q.reshape(B, T, NH, HS) * m.q_scale[l], 22.627416997969522);
  var r = clip((hq @ m.rel_w[l].T).reshape(B, T, NH, REL) * m.rel_scale[l], 8.0);
  if (l + 1) % 6 == 0 and T > FLOOR {{
    // A global layer gets sharper from this position on.
    let sharp = 1.0 + 0.1 * log(max((arange(T) + 1.0) / FLOOR, 1.0)).reshape(T, 1, 1);
    q = q * sharp;
    r = r * sharp;
  }}
  let q = q.reshape(B, T, NKV, G, HS).permute(0, 2, 3, 1, 4);
  let k = clip(kc.reshape(B, T, NKV, HS), 22.627416997969522).reshape(B, T, NKV, 1, HS).permute(0, 2, 3, 1, 4);
  let v = rms(vc.reshape(B, T, NKV, HS)).reshape(B, T, NKV, 1, HS).permute(0, 2, 3, 1, 4);
  // The bias of each distance, zero from X on. Row q of `r` holds distance T-1-j at j.
  // Cutting the rows with one column more at another place turns that into key q - distance.
  let far = concat(m.rel_bank[l], zeros(1, REL), axis = 0)[min(T - 1 - arange(T), X + 0.0) as i32];
  let r = r @ far.T;
  let r = concat(r.permute(0, 2, 1, 3), zeros(B, NH, T, 1), axis = -1).reshape(B, NH, T * (T + 1));
  let bias = r[:, :, T - 1:T - 1 + T * T].reshape(B, NKV, G, T, T);
  let sink = (hq @ m.sink_w[l].T).permute(0, 2, 1).reshape(B, NKV, G, T, 1);
  var s = q @ k.T * (1.0 / sqrt(HS)) + bias;
  if (l + 1) % 6 == 0 {{ s = causal_mask(s); }} else {{ s = causal_mask(s, window = X); }}
  let p = softmax(concat(s, sink, axis = -1), -1)[:, :, :, :, 0:T];
  let y = (p @ v).permute(0, 3, 1, 2, 4).reshape(B, T, QC) * sigmoid(hq @ m.o_gate_w[l].T);
  return y @ m.o_w[l].T + lora(y, m.o_a[l], m.o_b[l]);
}}

fn mix(h: f32[B, T, C], gu: f32[B, T, TOPK, 2*H, C], d: f32[B, T, TOPK, C, H], w: f32[B, T, TOPK]) -> f32[B, T, C] {{
  let x = h.reshape(B, T, 1, 1, C) @ gu.T;
  let g = x[:, :, :, :, 0:H];
  let y = softcap(g, 4.0) * sigmoid(g) * softcap(x[:, :, :, :, H:2*H], 25.0);
  return sum((y @ d.T).reshape(B, T, TOPK, C) * w.reshape(B, T, TOPK, 1), 2);
}}

fn experts(m: StandIn, l: int, h: f32[B, T, C]) -> f32[B, T, C] {{
  // A sigmoid that keeps the small scores apart.
  let z = h @ m.router_w[l].T;
  let s = exp(min(z, 0.0)) / (1.0 + exp(-abs(z)));
  let idx = topk(s + m.router_b[l], TOPK).indices;
  // The scores of the picks without the bias.
  let w = sum((idx.reshape(B, T, TOPK, 1) as f32 == arange(E)) as f32 * s.reshape(B, T, 1, E), -1);
  let w = w / (sum(w, -1, keep) + 1e-20) * 8.0;
{mixture}
}}

// Six layers. `s` holds the states of the blocks with the input `x` as the last one and
// `prev` the states of the last pass, which only the looped layers of passes 2 and 3 read.
fn block[N](m: StandIn, x: f32[B, T, C], s: f32[B, T, N, C], prev: f32[B, T, 2, C], from: int, pass: int) -> f32[B, T, C] {{
  var x = x;
  for i in 0..6 {{
    let l = from + i;
    var hq = x;
    var hk = x;
    var hv = x;
    if i == 0 {{
      if l > 0 {{
        let r = ask(s, m.attn_ask[l]);
        hq = r[:, :, 0];
        hk = hq;
        hv = hq;
      }}
    }} else if i == 5 {{
      let r = ask(with_state(s, x), m.attn_ask[l]);
      hq = r[:, :, 0];
      hk = r[:, :, 1];
      hv = r[:, :, 2];
    }} else {{
      let r = ask(with_state(s, x), m.attn_ask[l]);
      hq = r[:, :, 0];
      hk = hq;
      hv = hq;
    }}
    var msg = zeros(B, T, 4, C);
    if pass > 0 {{
      msg = ask(prev, m.pass_ask[l - 6]);
      hq = gated(m, l, 0, hq, msg);
      hk = gated(m, l, 1, hk, msg);
      hv = gated(m, l, 2, hv, msg);
    }}
    hq = rms(hq) * m.q_in_norm[l];
    if i == 5 {{
      hk = rms(hk) * m.k_in_norm[(l - 5) / 6];
      hv = rms(hv) * m.v_in_norm[(l - 5) / 6];
    }} else {{
      hk = rms(hk) * m.q_in_norm[l];
      hv = rms(hv) * m.q_in_norm[l];
    }}
    let y = conv(attention(m, l, hq, hk, hv), m.attn_conv[l]);
    var h = y;
    if i > 0 {{ h = x + y; }}
    var u = ask(with_state(s, h), m.mlp_ask[l])[:, :, 0];
    if pass > 0 {{ u = gated(m, l, 3, u, msg); }}
    x = h + conv(experts(m, l, rms(u) * m.mlp_norm[l]), m.mlp_conv[l]);
  }}
  return x;
}}

fn forward(m: StandIn, idx: i32[B, T]) -> f32[B, T, U] {{
  let none = zeros(B, T, 2, C);
  let x0 = rms(m.wte[idx]) * m.embed_norm;
  let s0 = x0.reshape(B, T, 1, C);
  let x6 = block(m, x0, s0, none, 0, 0);
  let s6 = with_state(s0, x6);
  let a12 = block(m, x6, s6, none, 6, 0);
  let a18 = block(m, a12, with_state(s6, a12), none, 12, 0);
  let pa = concat(a12.reshape(B, T, 1, C), a18.reshape(B, T, 1, C), axis = 2);
  let b12 = block(m, x6, s6, pa, 6, 1);
  let b18 = block(m, b12, with_state(s6, b12), pa, 12, 1);
  let pb = concat(b12.reshape(B, T, 1, C), b18.reshape(B, T, 1, C), axis = 2);
  let c12 = block(m, x6, s6, pb, 6, 2);
  let s12 = with_state(s6, c12);
  let c18 = block(m, c12, s12, pb, 12, 2);
  let s18 = with_state(s12, c18);
  let x24 = block(m, c18, s18, none, 18, 0);
  let y = ask(with_state(s18, x24), m.last_ask)[:, :, 0];
  return softcap(rms(y) * m.norm_w @ m.lm_head.T, 30.0);
}}

train stand_in {{
  model     StandIn;
  data      train = tokens("train.bin", B, T);
  loss      mean(cross_entropy(forward(model, batch.idx), batch.tgt));
  optimizer AdamW(lr = 1e-3);
  freeze    wte, *_norm, *_w, *_scale, *_bank, *_conv, *_ask, *_b_, lm_head;
  store     q4 for frozen;
  steps     20;
  budget    none;
}}""".replace("*_b_, ", "router_b, "))

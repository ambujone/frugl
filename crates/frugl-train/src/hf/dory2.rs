//! The program of NVIDIA's Dory 2.0, `Dory2ForCausalLM`.
//!
//! Each of its layers is one residual sublayer: a gated delta product, full
//! attention without positions or an MLP that squares a ReLU. A gated delta
//! product is a Gated DeltaNet that writes `M` keys and values into its
//! state at each token. The state decays before the first and the query
//! reads it after the last. The program runs it as a Gated DeltaNet over `M`
//! steps for each token, with no decay on the steps after the first.
//!
//! The layers come in three blocks. The first and the last run once. The
//! middle block runs `K` times with the same params, so its weights are one
//! tensor that every loop reads. Each loop adds the output of the first
//! block back to its state and a gate blends its output into that state.
//! The sublayers of the middle and last blocks are conditioned on the loop:
//! a small MLP turns the loop's progress and the number of loops into a
//! vector, from which each sublayer computes a scale and a shift of its
//! normalized input, the gate of a low-rank adapter and a gate of its
//! output.
//!
//! LoRA names the linear layers as in the other families: q, k, v and o
//! adapt both the attention and the gated delta products, gate adapts the
//! gate of a gated delta product's output and up and down the MLPs.

use super::gemma3::{count, flag, positive};
use super::list;
use super::qwen3_5::delta_fns;
use super::usage;
use super::{HEAD_PARAM, on_layers, table};
use super::{LORA_FN, Lora, NewOptions, WeightFiles, adapted_block, comment};
use super::{grouped, lora_consts, not_quantized, refused, train_block};
use crate::json::Json;

const ARCH: &str = "Dory2ForCausalLM";

/// The `max_position_embeddings` of a config that has none.
pub(super) const POSITIONS: u64 = 262_144;

/// The `n_recurrent_loops` of a config that has none.
pub(super) const LOOPS: u64 = 4;

/// Whether `config` is a JSON object whose `architectures` is Dory 2.0's.
pub(super) fn is_dory2(config: &Json) -> bool {
    match config.get("architectures") {
        Some(Json::Arr(a)) => matches!(&a[..], [name] if name.as_str() == Some(ARCH)),
        _ => false,
    }
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Kind {
    Delta,
    Attention,
    Mlp,
}

/// What the program needs from a config.
#[derive(Debug)]
struct Config {
    vocab: u64,
    hidden: u64,
    heads: u64,
    kv_heads: u64,
    head: u64,
    mlp: u64,
    kinds: Vec<Kind>,
    /// The layers of the first block and of the middle block.
    first: usize,
    middle: usize,
    loops: u64,
    eps: f64,
    tied: bool,
    /// The key heads of a gated delta product and their channels.
    key: [u64; 2],
    /// Its value heads and theirs.
    value: [u64; 2],
    conv: u64,
    /// The keys and values it writes for each token.
    steps: u64,
    /// The channels of the loop's vector, the loops it was trained for at
    /// most and the rank of the adapters.
    cond: u64,
    most: u64,
    rank: u64,
}

pub(super) fn program(config: &Json, o: &NewOptions) -> Result<String, String> {
    Ok(write(&read(config)?, o))
}

/// Reads `j`. A field that is not there has the value of the 4B.
fn read(j: &Json) -> Result<Config, String> {
    let layers = count(j, "num_hidden_layers", 52)? as usize;
    let kinds = match j.get("layer_types") {
        None => return Err(refused("layer_types", "is missing")),
        Some(Json::Arr(types)) if types.len() == layers => types
            .iter()
            .map(|t| match t.as_str() {
                Some("linear_attention") => Ok(Kind::Delta),
                Some("full_attention") => Ok(Kind::Attention),
                Some("mlp") => Ok(Kind::Mlp),
                _ => Err(refused(
                    "layer_types",
                    "names a layer that is not linear_attention, full_attention or mlp",
                )),
            })
            .collect::<Result<Vec<_>, _>>()?,
        Some(_) => {
            return Err(refused(
                "layer_types",
                &format!("does not name the {layers} layers"),
            ));
        }
    };
    for k in [Kind::Delta, Kind::Attention, Kind::Mlp] {
        if !kinds.contains(&k) {
            return Err(refused("layer_types", "does not have each kind of layer"));
        }
    }
    let first = count(j, "n_input_layers", 14)? as usize;
    let middle = count(j, "n_recurrent_layers", 24)? as usize;
    let last = count(j, "n_output_layers", 14)? as usize;
    if first + middle + last != layers {
        return Err(format!(
            "`n_input_layers` {first}, `n_recurrent_layers` {middle} and `n_output_layers` \
             {last} do not add up to `num_hidden_layers` {layers}"
        ));
    }
    let (heads, kv_heads) = (
        count(j, "num_attention_heads", 24)?,
        count(j, "num_key_value_heads", 8)?,
    );
    let key = [
        count(j, "linear_num_key_heads", 8)?,
        count(j, "linear_key_head_dim", 64)?,
    ];
    let value = [
        count(j, "linear_num_value_heads", 96)?,
        count(j, "linear_value_head_dim", 32)?,
    ];
    for (name, n, by, d) in [
        (
            "num_attention_heads",
            heads,
            "num_key_value_heads",
            kv_heads,
        ),
        (
            "linear_num_value_heads",
            value[0],
            "linear_num_key_heads",
            key[0],
        ),
    ] {
        if !n.is_multiple_of(d) {
            return Err(format!("`{name}` {n} is not a multiple of `{by}` {d}"));
        }
    }
    if j.get("hidden_act")
        .is_some_and(|v| v.as_str() != Some("relu2"))
    {
        return Err(refused("hidden_act", "is not relu2"));
    }
    if !flag(j, "loop_input_mixing", true)? {
        return Err(refused("loop_input_mixing", "is false"));
    }
    if j.get("per_tensor_quantization")
        .is_some_and(|v| *v != Json::Null)
    {
        return Err(refused(
            "per_tensor_quantization",
            "is set: the weights are quantized",
        ));
    }
    not_quantized(j)?;
    let cond = count(j, "loop_conditioning_hidden_size", 256)?;
    if !cond.is_multiple_of(2) {
        return Err(refused("loop_conditioning_hidden_size", "is odd"));
    }
    Ok(Config {
        vocab: count(j, "vocab_size", 131_072)?,
        hidden: count(j, "hidden_size", 3072)?,
        heads,
        kv_heads,
        head: count(j, "head_dim", 128)?,
        mlp: count(j, "intermediate_size", 12_288)?,
        kinds,
        first,
        middle,
        loops: count(j, "n_recurrent_loops", LOOPS)?,
        eps: positive(j, "", "rms_norm_eps", 1e-5)?,
        tied: flag(j, "tie_word_embeddings", false)?,
        key,
        value,
        conv: count(j, "linear_conv_kernel_dim", 4)?,
        steps: count(j, "linear_num_householder", 3)?,
        cond,
        most: count(j, "loop_conditioning_max_loops", 4)?,
        rank: count(j, "loop_adapter_rank", 256)?,
    })
}

/// A linear layer with LoRA: its name, the program's number of them and its
/// sizes of input and output.
type Adapted = (&'static str, &'static str, &'static str, &'static str);

impl Config {
    fn layers(&self, kind: Kind) -> Vec<usize> {
        (0..self.kinds.len())
            .filter(|&l| self.kinds[l] == kind)
            .collect()
    }

    fn params(&self) -> u64 {
        let (v, c, h, d) = (self.vocab, self.hidden, self.mlp, self.cond);
        let (qc, kc) = (self.heads * self.head, self.kv_heads * self.head);
        let ([nk, hk], [nv, hv], m) = (self.key, self.value, self.steps);
        let (kd, vd) = (nk * hk, nv * hv);
        let delta = (kd + m * (kd + vd) + vd + m * nv + nv) * c
            + (m * (vd + kd) + kd) * self.conv
            + 2 * nv
            + vd
            + c * vd;
        let attention = 2 * qc * c + 2 * kc * c;
        let mlp = 2 * h * c;
        let n = |k| self.layers(k).len() as u64;
        let looped = (self.kinds.len() - self.first) as u64;
        let adapter = 3 * (c * d + c) + 2 * self.rank * c + self.rank * d + self.rank;
        let seam = c + 4 * (c * d + c) + c * c + 2 * c;
        let head = if self.tied { 0 } else { v * c };
        v * c
            + self.kinds.len() as u64 * c
            + n(Kind::Delta) * delta
            + n(Kind::Attention) * attention
            + n(Kind::Mlp) * mlp
            + looped * adapter
            + (2 * d * d + d * d + 2 * d)
            + seam
            + c
            + head
    }

    fn adapted(&self, lora: Option<&Lora>) -> Vec<(Adapted, u64)> {
        let Some(lora) = lora else {
            return Vec::new();
        };
        let (c, h) = (self.hidden, self.mlp);
        let (qc, kc) = (self.heads * self.head, self.kv_heads * self.head);
        let ([nk, hk], [nv, hv], m) = (self.key, self.value, self.steps);
        let (kd, vd) = (nk * hk, nv * hv);
        let n = |k| self.layers(k).len() as u64;
        let (ld, la, lm) = (n(Kind::Delta), n(Kind::Attention), n(Kind::Mlp));
        let all = [
            ("q", ("q", "LA", "C", "QC"), la * (c + qc)),
            ("k", ("k", "LA", "C", "KC"), la * (c + kc)),
            ("v", ("v", "LA", "C", "KC"), la * (c + kc)),
            ("o", ("o", "LA", "QC", "C"), la * (qc + c)),
            ("q", ("dq", "LD", "C", "KD"), ld * (c + kd)),
            ("k", ("dk", "LD", "C", "M * KD"), ld * (c + m * kd)),
            ("v", ("dv", "LD", "C", "M * VD"), ld * (c + m * vd)),
            ("o", ("out", "LD", "VD", "C"), ld * (vd + c)),
            ("gate", ("z", "LD", "C", "VD"), ld * (c + vd)),
            ("up", ("up", "LM", "C", "H"), lm * (c + h)),
            ("down", ("down", "LM", "H", "C"), lm * (h + c)),
        ];
        let adapted = all.into_iter().filter(|a| lora.adapts(a.0));
        adapted.map(|(_, layer, sizes)| (layer, sizes)).collect()
    }
}

fn write(c: &Config, o: &NewOptions) -> String {
    let ([nk, hk], [nv, hv]) = (c.key, c.value);
    let layers = c.kinds.len();
    let lora = o.lora.as_ref();
    let adapted = c.adapted(lora);
    let sizes = adapted.iter().map(|a| a.1).sum();
    let w = WeightFiles::new(o.sharded);
    let n = |k| c.layers(k).len();
    let lm_head = match c.tied {
        true => "an LM head tied to the embedding",
        false => "a separate LM head",
    };
    let mut s = comment(&format!(
        "A {ARCH} model, written by `frugl new` from the model's config.json: {layers} \
         layers, {} channels and {lm_head}. {} layers have a gated delta product with {} \
         steps for each token and {nv} value heads over {nk} key heads of {hk} channels, \
         {} have full attention without positions with {} query heads over {} key/value \
         heads of {} channels and {} have an MLP of {} channels that squares a ReLU. The \
         first {} layers run once, the next {} run K times with the same params and the \
         last {} run once. {} params.{}",
        c.hidden,
        n(Kind::Delta),
        c.steps,
        n(Kind::Attention),
        c.heads,
        c.kv_heads,
        c.head,
        n(Kind::Mlp),
        c.mlp,
        c.first,
        c.middle,
        layers - c.first - c.middle,
        grouped(c.params()),
        lora.map_or(String::new(), |l| l.adds(sizes)),
    ));
    s += "//\n";
    s += &comment(
        "K is the number of loops of the middle block. More loops compute more for each \
         token with the same params. The model was trained for 1 to KMAX loops.",
    );
    s += &usage(&o.file, &w, lora.is_some(), o.tune, "");
    s += &format!(
        "const V = {};  const C = {};  const L = {layers};  const H = {};\n\
         const K = {};  const KMAX = {};   // loops of the middle block, and the most it was trained for\n\
         const CD = {};  const CH = CD / 2;  const RK = {};   // the loop's vector, half of it, the rank of its adapters\n\
         const LA = {};  const NH = {};  const HS = {};  const NKV = {};  const G = NH / NKV;\n\
         const QC = NH * HS;  const KC = NKV * HS;\n\
         // Gated delta product: layers, key heads and their channels, value heads and theirs, steps.\n\
         const LD = {};  const NK = {nk};  const HK = {hk};  const NV = {nv};  const HV = {hv};  const M = {};\n\
         const GV = NV / NK;  const KD = NK * HK;  const VD = NV * HV;  const D = M * (VD + KD) + KD;\n\
         const W = {};   // tokens that the convolution reads\n\
         const LM = {};  const LC = {};   // MLPs, and the layers that are conditioned on the loop\n",
        c.vocab,
        c.hidden,
        c.mlp,
        c.loops,
        c.most,
        c.cond,
        c.rank,
        n(Kind::Attention),
        c.heads,
        c.head,
        c.kv_heads,
        n(Kind::Delta),
        c.steps,
        c.conv,
        n(Kind::Mlp),
        layers - c.first,
    );
    s += &format!("const B = {};  const T = {};\n", o.batch, o.context);
    if let Some(lora) = lora {
        s += &lora_consts(lora);
    }
    s += "\n";

    let of = |k| list(c.layers(k));
    let mut params = on_layers(
        table(
            "
wte         | f32[V, C]          | std   | model.embed_tokens.weight
norm_w      | f32[L, C]          | ones  | model.layers.{}.norm.weight
dq_w        | f32[LD, KD, C]     | std   | model.layers.{delta}.mixer.q_proj.weight
dk_w        | f32[LD, M * KD, C] | std   | model.layers.{delta}.mixer.k_proj.weight
dv_w        | f32[LD, M * VD, C] | std   | model.layers.{delta}.mixer.v_proj.weight
z_w         | f32[LD, VD, C]     | std   | model.layers.{delta}.mixer.z_proj.weight
beta_w      | f32[LD, M * NV, C] | std   | model.layers.{delta}.mixer.b_proj.weight
decay_w     | f32[LD, NV, C]     | std   | model.layers.{delta}.mixer.a_proj.weight
decay_bias  | f32[LD, NV]        | ones  | model.layers.{delta}.mixer.dt_bias
alog_w      | f32[LD, NV]        | zeros | model.layers.{delta}.mixer.A_log
conv_w      | f32[LD, D, 1, W]   | std   | model.layers.{delta}.mixer.conv1d.weight
gnorm_w     | f32[LD, VD]        | ones  | model.layers.{delta}.mixer.norm.weight
out_w       | f32[LD, C, VD]     | std   | model.layers.{delta}.mixer.out_proj.weight
q_w         | f32[LA, QC, C]     | std   | model.layers.{full}.mixer.q_proj.weight
k_w         | f32[LA, KC, C]     | std   | model.layers.{full}.mixer.k_proj.weight
v_w         | f32[LA, KC, C]     | std   | model.layers.{full}.mixer.v_proj.weight
o_w         | f32[LA, C, QC]     | std   | model.layers.{full}.mixer.o_proj.weight
up_w        | f32[LM, H, C]      | std   | model.layers.{mlp}.mixer.up_proj.weight
down_w      | f32[LM, C, H]      | std   | model.layers.{mlp}.mixer.down_proj.weight
scale_w     | f32[LC, C, CD]     | zeros | model.layers.{cond}.loop_conditioning.gamma_head.weight
scale_bias  | f32[LC, C]         | zeros | model.layers.{cond}.loop_conditioning.gamma_head.bias
shift_w     | f32[LC, C, CD]     | zeros | model.layers.{cond}.loop_conditioning.beta_head.weight
shift_bias  | f32[LC, C]         | zeros | model.layers.{cond}.loop_conditioning.beta_head.bias
cgate_w     | f32[LC, C, CD]     | zeros | model.layers.{cond}.loop_conditioning.gate_head.weight
cgate_bias  | f32[LC, C]         | zeros | model.layers.{cond}.loop_conditioning.gate_head.bias
adown_w     | f32[LC, RK, C]     | std   | model.layers.{cond}.loop_conditioning.down_proj.weight
aup_w       | f32[LC, C, RK]     | zeros | model.layers.{cond}.loop_conditioning.up_proj.weight
agate_w     | f32[LC, RK, CD]    | std   | model.layers.{cond}.loop_conditioning.adapter_gate.weight
agate_bias  | f32[LC, RK]        | zeros | model.layers.{cond}.loop_conditioning.adapter_gate.bias
cond1_w     | f32[CD, 2 * CD]    | std   | model.loop_conditioner.mlp.0.weight
cond1_bias  | f32[CD]            | zeros | model.loop_conditioner.mlp.0.bias
cond2_w     | f32[CD, CD]        | std   | model.loop_conditioner.mlp.2.weight
cond2_bias  | f32[CD]            | zeros | model.loop_conditioner.mlp.2.bias
entry_w     | f32[C]             | ones  | model.loop_seam.entry_norm.weight
escale_w    | f32[C, CD]         | zeros | model.loop_seam.entry_gamma.weight
escale_bias | f32[C]             | zeros | model.loop_seam.entry_gamma.bias
eshift_w    | f32[C, CD]         | zeros | model.loop_seam.entry_beta.weight
eshift_bias | f32[C]             | zeros | model.loop_seam.entry_beta.bias
mix_w       | f32[C, CD]         | zeros | model.loop_seam.input_mix.weight
mix_bias    | f32[C]             | zeros | model.loop_seam.input_mix.bias
exit_w      | f32[C, CD]         | zeros | model.loop_seam.exit_gate.weight
exit_bias   | f32[C]             | zeros | model.loop_seam.exit_gate.bias
su_w        | f32[C, C]          | std   | model.state_update.proj.weight
su_bias     | f32[C]             | zeros | model.state_update.proj.bias
alpha_bias  | f32[C]             | zeros | model.state_update.base_alpha_raw
normf_w     | f32[C]             | ones  | model.norm_f.weight
",
        ),
        &[
            ("delta", &of(Kind::Delta)),
            ("full", &of(Kind::Attention)),
            ("mlp", &of(Kind::Mlp)),
            ("cond", &list(c.first..layers)),
        ],
    );
    if !c.tied {
        params.extend(table(HEAD_PARAM));
    }
    let adapters: Vec<_> = adapted.iter().map(|a| a.0).collect();
    s += &adapted_block("Dory2", &params, &adapters);
    // Linear layer `t`, number `i`, on `x`.
    let linear = |t: &str, x: &str| {
        let lora = match adapters.iter().any(|a| a.0 == t) {
            true => format!(" + lora({x}, m.{t}_lora_a[i], m.{t}_lora_b[i])"),
            false => String::new(),
        };
        format!("{x} @ m.{t}_w[i].T{lora}")
    };
    if lora.is_some() {
        s += LORA_FN;
    }
    let copies = |x: &str| vec![x; c.steps as usize].join(", ");
    let zeros = (1..c.steps).map(|_| ", g * 0.0").collect::<String>();
    s += &format!(
        r#"
fn unit[..N, D](x: f32[..N, D]) -> f32[..N, D] {{
  return x * rsqrt(mean(x * x, -1, keep) + {eps:e});
}}

{delta_fns}// Gated delta product. Each value head keeps an HK x HV matrix. At each
// token it decays by exp(g), then takes M keys and values one after another
// as a Gated DeltaNet does, and the query reads it after the last. The M
// steps of the tokens are one time axis of T * M steps, of which only the
// first of each token decays. Value head h uses key head h / GV.
fn delta(m: Dory2, x: f32[B, T, C], i: int) -> f32[B, T, C] {{
  let c = silu(conv(concat({dv}, {dk}, {dq}, axis = -1), m.conv_w[i]));
  let v = c[:, :, :M * VD].reshape(B, T, M, NK, GV, HV).permute(0, 3, 4, 1, 2, 5).reshape(B, NK, GV, T * M, HV);
  let k = l2norm(c[:, :, M * VD:M * (VD + KD)].reshape(B, T, M, NK, 1, HK)).permute(0, 3, 4, 1, 2, 5).reshape(B, NK, 1, T * M, HK);
  let q = l2norm(c[:, :, M * (VD + KD):].reshape(B, T, 1, NK, 1, HK)).permute(0, 3, 4, 1, 2, 5) * (1.0 / sqrt(HK));
  let q = concat({q}, axis = 4).reshape(B, NK, 1, T * M, HK);
  let beta = sigmoid(x @ m.beta_w[i].T).reshape(B, T, M, NK, GV, 1).permute(0, 3, 4, 1, 2, 5).reshape(B, NK, GV, T * M, 1);
  let g = -exp(m.alog_w[i]) * softplus(x @ m.decay_w[i].T + m.decay_bias[i]);
  let g = g.reshape(B, T, 1, NK, GV).permute(0, 3, 4, 1, 2);
  let g = concat(g{zeros}, axis = 4).reshape(B, NK, GV, T * M);
  let w = k * beta;
  let y = decay_mul(q, w, decay_solve(k, w, v, g), g).reshape(B, NK, GV, T, M, HV)[:, :, :, :, M - 1:M, :];
  let y = y.reshape(B, NK, GV, T, HV).permute(0, 3, 1, 2, 4).reshape(B, T, NK, GV * HV);
  let y = unit(y * silu({z}).reshape(B, T, NK, GV * HV)).reshape(B, T, VD) * m.gnorm_w[i];
  return {out};
}}

// Full attention without positions. Query head h reads key/value head h / G.
fn attention(m: Dory2, x: f32[B, T, C], i: int) -> f32[B, T, C] {{
  let q = ({q_}).reshape(B, T, NKV, G, HS).permute(0, 2, 3, 1, 4);
  let k = ({k_}).reshape(B, T, NKV, 1, HS).permute(0, 2, 3, 1, 4);
  let v = ({v_}).reshape(B, T, NKV, 1, HS).permute(0, 2, 3, 1, 4);
  let p = softmax(causal_mask(q @ k.T * (1.0 / sqrt(HS))), -1);
  let y = (p @ v).permute(0, 3, 1, 2, 4).reshape(B, T, QC);
  return {o_};
}}

fn mlp(m: Dory2, x: f32[B, T, C], i: int) -> f32[B, T, C] {{
  let h = max({up}, 0.0);
  let y = h * h;
  return {down};
}}

// The mixer of a layer of `kind` 0, 1 or 2, number `i` of that kind.
fn mixer(m: Dory2, x: f32[B, T, C], kind: int, i: int) -> f32[B, T, C] {{
  var y = x;
  if kind == 0 {{
    y = delta(m, x, i);
  }} else if kind == 1 {{
    y = attention(m, x, i);
  }} else {{
    y = mlp(m, x, i);
  }}
  return y;
}}

// Layer l of the first block.
fn layer(m: Dory2, x: f32[B, T, C], l: int, kind: int, i: int) -> f32[B, T, C] {{
  return x + mixer(m, unit(x) * m.norm_w[l], kind, i);
}}

// Layer l, which is conditioned on the loop's vector `c` by its heads `j`.
fn looped(m: Dory2, x: f32[B, T, C], l: int, kind: int, i: int, j: int, c: f32[1, CD]) -> f32[B, T, C] {{
  let h = unit(x) * m.norm_w[l];
  let h = h * (1.0 + c @ m.scale_w[j].T + m.scale_bias[j]) + (c @ m.shift_w[j].T + m.shift_bias[j]);
  let h = h + (h @ m.adown_w[j].T * (c @ m.agate_w[j].T + m.agate_bias[j])) @ m.aup_w[j].T;
  return x + mixer(m, h, kind, i) * (1.0 + c @ m.cgate_w[j].T + m.cgate_bias[j]);
}}

fn forward(m: Dory2, idx: i32[B, T]) -> f32[B, T, V] {{
  // The vector of each loop and of the last block, from the loop's progress
  // and the number of loops, each as cosines and sines of 100 frequencies.
  let f = exp(arange(CH) * (-log(100.0) / CH)) * 100.0;
  let p = min(arange(K + 1).reshape(K + 1, 1) + 1.0, 1.0 * K) / K;
  let b = min(arange(1).reshape(1, 1) + K, 1.0 * KMAX) / KMAX + 0.0 * p;
  let e = concat(cos(p * f), sin(p * f), cos(b * f), sin(b * f), axis = -1);
  let cs = silu(e @ m.cond1_w.T + m.cond1_bias) @ m.cond2_w.T + m.cond2_bias;   // [K + 1, CD]
  var x = m.wte[idx];
"#,
        eps = c.eps,
        dq = linear("dq", "x"),
        dk = linear("dk", "x"),
        dv = linear("dv", "x"),
        z = linear("z", "x"),
        out = linear("out", "y"),
        q_ = linear("q", "x"),
        k_ = linear("k", "x"),
        v_ = linear("v", "x"),
        o_ = linear("o", "y"),
        up = linear("up", "x"),
        down = linear("down", "y"),
        delta_fns = delta_fns(c.conv),
        q = copies("q"),
    );
    let index = |l: usize| {
        let k = c.kinds[l];
        let i = c.kinds[..l].iter().filter(|&&x| x == k).count();
        let kind = match k {
            Kind::Delta => 0,
            Kind::Attention => 1,
            Kind::Mlp => 2,
        };
        (kind, i)
    };
    for l in 0..c.first {
        let (kind, i) = index(l);
        s += &format!("  x = layer(m, x, {l}, {kind}, {i});\n");
    }
    s += "  // Each loop starts from its state plus h. The loops after the first\n  \
          // normalize that, then scale, shift and add h by the loop's vector.\n  \
          let h = x;\n  \
          for t in 0..K {\n    \
          let c = cs[t:t + 1];\n    \
          let start = x + h;\n    \
          var y = start;\n    \
          if t > 0 {\n      \
          y = unit(start) * m.entry_w * (1.0 + c @ m.escale_w.T + m.escale_bias) + (c @ m.eshift_w.T + m.eshift_bias)\n        \
          + (c @ m.mix_w.T + m.mix_bias) * h;\n    \
          }\n";
    for l in c.first..c.first + c.middle {
        let (kind, i) = index(l);
        let j = l - c.first;
        s += &format!("    y = looped(m, y, {l}, {kind}, {i}, {j}, c);\n");
    }
    s += "    // The state moves towards the output by a learned rate and a gate,\n    \
          // which starts open on the first loop and closed on the others.\n    \
          let moved = x + sigmoid(start @ m.su_w.T + m.su_bias) * softplus(m.alpha_bias) * (y - x);\n    \
          var gate = c @ m.exit_w.T + m.exit_bias;\n    \
          if t == 0 {\n      \
          gate = 1.0 + gate;\n    \
          }\n    \
          x = x + gate * (moved - x);\n  \
          }\n  \
          let c = cs[K:K + 1];\n";
    for l in c.first + c.middle..layers {
        let (kind, i) = index(l);
        let j = l - c.first;
        s += &format!("  x = looped(m, x, {l}, {kind}, {i}, {j}, c);\n");
    }
    let head = match c.tied {
        true => "m.wte.T;               // tied LM head",
        false => "m.lm_head.T;",
    };
    s += &format!("  return (unit(x) * m.normf_w) @ {head}\n}}\n");
    let frozen = lora.map(|l| {
        let head = if c.tied { "" } else { ", lm_head" };
        (format!("wte, *_w, *_bias{head}"), l.weights)
    });
    s += &train_block("Dory2", w.weights, frozen, o.tune, ["", ""]);
    s
}

#[cfg(test)]
mod tests {
    use super::super::hf_program;
    use super::*;

    fn opts() -> NewOptions {
        NewOptions {
            batch: 1,
            context: 128,
            file: "model.frugl".into(),
            sharded: true,
            lora: None,
            tune: crate::Tune::Text,
        }
    }

    /// The fields of NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16's config.json
    /// that the program reads, with the defaults for the others.
    fn dory2_4b() -> String {
        let kinds = "M-M-M*-M-M-M*-M-M-M*-M-M-M*-M-M-M*-M-M-M-M*-M-M-M-M-";
        let types: Vec<&str> = (kinds.chars())
            .map(|k| match k {
                'M' => "\"linear_attention\"",
                '*' => "\"full_attention\"",
                _ => "\"mlp\"",
            })
            .collect();
        format!(
            r#"{{"architectures": ["Dory2ForCausalLM"], "model_type": "dory2",
                "hidden_act": "relu2", "layer_types": [{}]}}"#,
            types.join(", ")
        )
    }

    /// The count is that of the tensors in the model's files.
    #[test]
    fn the_4b_compiles_with_its_param_count() {
        let src = hf_program(dory2_4b().as_bytes(), &opts()).unwrap();
        assert!(src.contains("4,116,202,816 params"), "{src}");
        assert!(src.contains("const K = 4;  const KMAX = 4;"));
        assert!(src.contains("\"model.layers.{0,2,4,7,9,11,14,16,18,21,23,25,28,30,32,35,37,39,41,44,46,48,50}.mixer.q_proj.weight\""));
        let m = frugl_front::compile(&src)
            .unwrap_or_else(|e| panic!("{}", frugl_front::render_all(&e, "new.frugl", &src)));
        let n: usize = m.graph.params.iter().map(|p| p.ty.elems()).sum();
        assert_eq!(n, 4_116_202_816);
        let j = Json::parse(dory2_4b().as_bytes()).unwrap();
        assert_eq!(read(&j).unwrap().params(), 4_116_202_816);
    }

    /// A program with another number of loops gets a config with that number.
    #[test]
    fn the_config_has_the_loops_of_the_program() {
        let config = dory2_4b();
        let src = hf_program(config.as_bytes(), &opts()).unwrap();
        let of = |k: &str| {
            let src = src.replace("const K = 4;", &format!("const K = {k};"));
            super::super::hf_config_of(config.as_bytes(), &src)
        };
        assert_eq!(of("4"), Ok(None));
        let two = Json::parse(of("2").unwrap().unwrap().as_bytes()).unwrap();
        assert_eq!(read(&two).unwrap().loops, 2);
        assert_eq!(read(&two).unwrap().params(), 4_116_202_816);
        assert!(of("1 + 1").unwrap_err().contains("`const K = 2;`"));
        // A program that calls it something else would export the old number.
        let renamed = src.replace("const K = 4;", "const N = 2;");
        let e = super::super::hf_config_of(config.as_bytes(), &renamed).unwrap_err();
        assert!(e.contains("`const K = 2;`"), "{e}");
    }

    #[test]
    fn refusals_name_the_field() {
        for (edit, want) in [
            (r#""hidden_act": "silu""#, "`hidden_act`"),
            (r#""n_input_layers": 13"#, "`n_input_layers` 13"),
            (r#""loop_input_mixing": false"#, "`loop_input_mixing`"),
            (r#""linear_num_key_heads": 5"#, "`linear_num_value_heads`"),
            (r#""num_key_value_heads": 5"#, "`num_attention_heads`"),
            (r#""num_hidden_layers": 3"#, "`layer_types`"),
        ] {
            let text = match edit.starts_with(r#""hidden_act""#) {
                true => dory2_4b().replace(r#""hidden_act": "relu2""#, edit),
                false => dory2_4b().replacen('{', &format!("{{{edit}, "), 1),
            };
            let e = hf_program(text.as_bytes(), &opts()).unwrap_err();
            assert!(e.contains(want), "{edit}: {e}");
        }
    }
}

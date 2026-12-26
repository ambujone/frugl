//! The program of NVIDIA's Nemotron 3 Nano and Nemotron-Labs-Cascade 3,
//! `NemotronHForCausalLM`.
//!
//! Each of its layers is one residual sublayer: a Mamba-2, attention without
//! positions, an MLP that squares a ReLU or a mixture of such MLPs next to a
//! shared one that every token goes through. `hybrid_override_pattern` has a
//! letter for each layer. The program computes them as
//! `examples/nemotron/cascade-3.frugl` does.
//!
//! LoRA on q, k or v also adapts `in_proj` of the Mamba-2 layers, as it does
//! the convolutions of an LFM3. Their `out_proj` stays frozen, since PEFT
//! loads no adapter of this model that has it. up and down adapt the MLPs and
//! the shared experts.

use super::gemma3::{count, flag, positive};
use super::{LORA_FN, Lora, NewOptions, WeightFiles, adapted_block, comment, usage};
use super::{grouped, list, lora_consts, not_quantized, refused, train_block};
use crate::json::Json;

const ARCH: &str = "NemotronHForCausalLM";

/// The `max_position_embeddings` of a config that has none.
pub(super) const POSITIONS: u64 = 4096;

/// Whether `config` is a JSON object whose `architectures` is Nemotron-H's.
pub(super) fn is_nemotron_h(config: &Json) -> bool {
    match config.get("architectures") {
        Some(Json::Arr(a)) => matches!(&a[..], [name] if name.as_str() == Some(ARCH)),
        _ => false,
    }
}

/// Whether the model has a mixture of experts.
pub(super) fn has_experts(config: &Json) -> bool {
    read(config).is_ok_and(|c| c.moe.is_some())
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Kind {
    Mamba,
    Attention,
    Mlp,
    Moe,
}

/// The letter of each kind in `hybrid_override_pattern` and its name in
/// `layers_block_type`, which transformers 5 writes.
const KINDS: [(&str, &str, Kind); 4] = [
    ("M", "linear_attention", Kind::Mamba),
    ("*", "full_attention", Kind::Attention),
    ("-", "mlp", Kind::Mlp),
    ("E", "moe", Kind::Moe),
];

/// What the program needs from a config.
#[derive(Debug)]
struct Config {
    vocab: u64,
    hidden: u64,
    layers: Vec<Kind>,
    /// The heads of a Mamba-2, their channels and the groups that share an
    /// input and an output matrix.
    mamba: [u64; 3],
    state: u64,
    conv: u64,
    heads: u64,
    kv_heads: u64,
    head: u64,
    mlp: u64,
    moe: Option<Moe>,
    eps: f64,
}

#[derive(Debug)]
struct Moe {
    experts: u64,
    /// The experts that a token goes through.
    top: u64,
    /// The channels in each expert and in the shared one.
    mlp: u64,
    shared: u64,
    /// Whether the scores of the experts of a token are scaled to add up to 1.
    norm: bool,
    /// What the output of the experts is multiplied by.
    scale: f64,
}

pub(super) fn program(config: &Json, o: &NewOptions) -> Result<String, String> {
    let c = read(config)?;
    let lora = o.lora.as_ref().map(targets).transpose()?;
    Ok(write(&c, o, lora.as_ref()))
}

/// `lora` with the targets that the model has.
fn targets(lora: &Lora) -> Result<Lora, String> {
    let mut lora = lora.clone();
    lora.targets.retain(|t| *t != "gate");
    match lora.targets.is_empty() {
        true => Err("the MLPs of a Nemotron have no gate. Write `--lora-targets up,down`".into()),
        false => Ok(lora),
    }
}

/// The kinds of the layers of `j`.
fn layers(j: &Json) -> Result<Vec<Kind>, String> {
    let (field, names): (_, Vec<&str>) = match j.get("layers_block_type") {
        Some(Json::Arr(names)) => (
            "layers_block_type",
            names.iter().map(|n| n.as_str().unwrap_or("")).collect(),
        ),
        Some(_) => return Err(refused("layers_block_type", "is not a list")),
        None => {
            let field = "hybrid_override_pattern";
            let pattern = j.get(field).and_then(Json::as_str);
            let pattern = pattern.ok_or_else(|| refused(field, "is missing"))?;
            (field, pattern.split("").filter(|c| !c.is_empty()).collect())
        }
    };
    let kind = |name: &&str| {
        let of = KINDS.iter().find(|k| k.0 == *name || k.1 == *name);
        let of = of.ok_or_else(|| refused(field, &format!("has a layer {name:?}")))?;
        Ok(of.2)
    };
    let kinds = names.iter().map(kind).collect::<Result<Vec<_>, String>>()?;
    if count(j, "num_hidden_layers", kinds.len() as u64)? != kinds.len() as u64 {
        return Err(refused(field, "does not have `num_hidden_layers` layers"));
    }
    if !(kinds.contains(&Kind::Mamba) && kinds.contains(&Kind::Attention)) {
        return Err(refused(field, "does not have both Mamba-2 and attention"));
    }
    Ok(kinds)
}

/// Reads `j` as transformers' `NemotronHConfig` does, with its defaults.
fn read(j: &Json) -> Result<Config, String> {
    not_quantized(j)?;
    for (field, want) in [
        ("attention_bias", false),
        ("mlp_bias", false),
        ("use_bias", false),
        ("tie_word_embeddings", false),
        ("use_conv_bias", true),
    ] {
        if flag(j, field, want)? != want {
            return Err(refused(field, &format!("is {}", !want)));
        }
    }
    for (field, want) in [("mlp_hidden_act", "relu2"), ("mamba_hidden_act", "silu")] {
        if j.get(field).is_some_and(|v| v.as_str() != Some(want)) {
            return Err(refused(field, &format!("is not {want}")));
        }
    }
    let set = |field: &str| j.get(field).filter(|v| **v != Json::Null);
    for field in ["attention_dropout", "hidden_dropout"] {
        if set(field).is_some_and(|v| v.as_f64() != Some(0.0)) {
            return Err(refused(field, "is not 0"));
        }
    }
    for field in ["sliding_window", "moe_latent_size"] {
        if set(field).is_some() {
            return Err(refused(field, "is set"));
        }
    }
    // The step of a Mamba-2 is above 0 on its own. transformers writes no
    // upper limit as {"__float__": "Infinity"}.
    if let Some(limit) = set("time_step_limit") {
        let free = matches!(limit, Json::Arr(l) if matches!(&l[..], [low, high]
            if low.as_f64() == Some(0.0) && matches!(high, Json::Obj(_))));
        if !free {
            return Err(refused("time_step_limit", "limits the step of a Mamba-2"));
        }
    }
    for field in [
        "mamba_n_groups",
        "mamba_d_conv",
        "mamba_conv_bias",
        "mamba_dt_limit",
        "num_local_experts",
    ] {
        if j.get(field).is_some() {
            return Err(refused(
                field,
                "is another name of a field that frugl reads",
            ));
        }
    }
    let layers = layers(j)?;
    let mamba = [
        count(j, "mamba_num_heads", 128)?,
        count(j, "mamba_head_dim", 64)?,
        count(j, "n_groups", 8)?,
    ];
    let heads = count(j, "num_attention_heads", 32)?;
    // transformers takes null as one for each head and no field as 8.
    let null = matches!(j, Json::Obj(fields)
        if fields.iter().any(|(k, v)| k == "num_key_value_heads" && *v == Json::Null));
    let kv_heads = count(j, "num_key_value_heads", if null { heads } else { 8 })?;
    for (name, n, by, d) in [
        ("mamba_num_heads", mamba[0], "n_groups", mamba[2]),
        (
            "num_attention_heads",
            heads,
            "num_key_value_heads",
            kv_heads,
        ),
    ] {
        if !n.is_multiple_of(d) {
            return Err(format!("`{name}` {n} is not a multiple of `{by}` {d}"));
        }
    }
    let moe = match layers.contains(&Kind::Moe) {
        false => None,
        true => Some(Moe {
            experts: count(j, "n_routed_experts", 8)?,
            top: count(j, "num_experts_per_tok", 2)?,
            mlp: count(j, "moe_intermediate_size", 7688)?,
            shared: count(j, "moe_shared_expert_intermediate_size", 7688)?,
            norm: flag(j, "norm_topk_prob", true)?,
            scale: positive(j, "", "routed_scaling_factor", 1.0)?,
        }),
    };
    if let Some(m) = &moe {
        if count(j, "n_group", 1)? != 1 {
            return Err(refused("n_group", "is not 1"));
        }
        if m.top > m.experts {
            return Err(format!(
                "`num_experts_per_tok` {} is more than `n_routed_experts` {}",
                m.top, m.experts
            ));
        }
    }
    Ok(Config {
        vocab: count(j, "vocab_size", 131_072)?,
        hidden: count(j, "hidden_size", 4096)?,
        layers,
        mamba,
        state: count(j, "ssm_state_size", 128)?,
        conv: count(j, "conv_kernel", 4)?,
        heads,
        kv_heads,
        head: count(j, "head_dim", 128)?,
        mlp: count(j, "intermediate_size", 21_504)?,
        moe,
        eps: positive(j, "", "layer_norm_epsilon", 1e-5)?,
    })
}

/// A linear layer with LoRA: its name, the program's number of them and its
/// sizes of input and output.
type Adapted = (&'static str, &'static str, &'static str, &'static str);

impl Config {
    /// The layers of `kind`.
    fn of(&self, kind: Kind) -> Vec<usize> {
        let all = 0..self.layers.len();
        all.filter(|&l| self.layers[l] == kind).collect()
    }

    fn n(&self, kind: Kind) -> u64 {
        self.of(kind).len() as u64
    }

    /// The channels of a Mamba-2, of its convolution and of its `in_proj`.
    fn inner(&self) -> [u64; 3] {
        let [heads, channels, groups] = self.mamba;
        let i = heads * channels;
        let conv = i + 2 * groups * self.state;
        [i, conv, i + conv + heads]
    }

    /// The params as transformers counts them, without the biases of the
    /// routers.
    fn params(&self) -> u64 {
        let c = self.hidden;
        let [i, conv, all] = self.inner();
        let mamba = (all + i) * c + conv * (self.conv + 1) + 3 * self.mamba[0] + i;
        let attention = 2 * (self.heads + self.kv_heads) * self.head * c;
        let moe = self
            .moe
            .as_ref()
            .map_or(0, |m| m.experts * (2 * m.mlp * c + c) + 2 * m.shared * c);
        2 * self.vocab * c
            + (self.layers.len() as u64 + 1) * c
            + self.n(Kind::Mamba) * mamba
            + self.n(Kind::Attention) * attention
            + self.n(Kind::Mlp) * 2 * self.mlp * c
            + self.n(Kind::Moe) * moe
    }

    /// The linear layers that `lora` adapts and their inputs and outputs in
    /// all layers.
    fn adapted(&self, lora: &Lora) -> (Vec<Adapted>, u64) {
        let c = self.hidden;
        let (qc, kc) = (self.heads * self.head, self.kv_heads * self.head);
        let shared = self.moe.as_ref().map_or(0, |m| m.shared);
        let all: [(&[&str], Adapted, Kind, u64); 9] = [
            (
                &["q", "k", "v"],
                ("in", "LM", "C", "I + D + NM"),
                Kind::Mamba,
                self.inner()[2],
            ),
            (&["q"], ("q", "LA", "C", "NH * HS"), Kind::Attention, qc),
            (&["k"], ("k", "LA", "C", "NKV * HS"), Kind::Attention, kc),
            (&["v"], ("v", "LA", "C", "NKV * HS"), Kind::Attention, kc),
            (&["o"], ("o", "LA", "NH * HS", "C"), Kind::Attention, qc),
            (&["up"], ("up", "LF", "C", "H"), Kind::Mlp, self.mlp),
            (&["down"], ("down", "LF", "H", "C"), Kind::Mlp, self.mlp),
            (&["up"], ("shared_up", "LE", "C", "SH"), Kind::Moe, shared),
            (
                &["down"],
                ("shared_down", "LE", "SH", "C"),
                Kind::Moe,
                shared,
            ),
        ];
        let mine = (all.iter())
            .filter(|a| a.0.iter().any(|t| lora.adapts(t)))
            .filter(|a| self.n(a.2) > 0);
        let sizes = mine.clone().map(|a| self.n(a.2) * (c + a.3)).sum();
        (mine.map(|a| a.1).collect(), sizes)
    }
}

fn write(c: &Config, o: &NewOptions, lora: Option<&Lora>) -> String {
    let w = WeightFiles::new(o.sharded);
    let (adapters, sizes) = lora.map_or_else(Default::default, |l| c.adapted(l));
    let [heads, channels, groups] = c.mamba;
    let [mlps, moes] = [Kind::Mlp, Kind::Moe].map(|k| c.n(k));
    let mut parts = format!(
        "{} have a Mamba-2 of {heads} heads with {channels} channels and a state of {}, {} have \
         attention without positions with {} query heads over {} key/value heads of {} channels",
        c.n(Kind::Mamba),
        c.state,
        c.n(Kind::Attention),
        c.heads,
        c.kv_heads,
        c.head,
    );
    if mlps > 0 {
        parts += &format!(", {mlps} have an MLP of {} channels", c.mlp);
    }
    if let Some(m) = &c.moe {
        parts += &format!(
            ", {moes} have a mixture of {} experts of {} channels, of which a token goes through \
             {}, and a shared one of {}",
            m.experts, m.mlp, m.top, m.shared
        );
    }
    let mut s = comment(&format!(
        "A {ARCH} model, written by `frugl new` from the model's config.json: {} layers, {} \
         channels, RMSNorm before each layer and a separate LM head. Of the layers {parts}. The \
         MLPs square a ReLU. {} params.{}",
        c.layers.len(),
        c.hidden,
        grouped(c.params()),
        lora.map_or(String::new(), |l| l.adds(sizes)),
    ));
    s += &usage(&o.file, &w, lora.is_some(), o.tune, "");
    s += &format!(
        "const V = {};  const C = {};  const L = {};\n\
         // Mamba-2: layers, heads and their channels, groups, state, tokens that the convolution reads.\n\
         const LM = {};  const NM = {heads};  const P = {channels};  const I = NM * P;\n\
         const G = {groups};  const HG = NM / G;  const N = {};  const D = I + 2 * G * N;  const W = {};\n\
         // Attention: layers, query heads over key/value heads and their channels.\n\
         const LA = {};  const NH = {};  const NKV = {};  const QG = NH / NKV;  const HS = {};\n",
        c.vocab,
        c.hidden,
        c.layers.len(),
        c.n(Kind::Mamba),
        c.state,
        c.conv,
        c.n(Kind::Attention),
        c.heads,
        c.kv_heads,
        c.head,
    );
    if mlps > 0 {
        s += &format!(
            "const LF = {mlps};  const H = {};   // MLPs and the channels in each\n",
            c.mlp
        );
    }
    if let Some(m) = &c.moe {
        s += &format!(
            "// Mixtures: layers, experts, those that a token goes through, channels in each and in the shared one.\n\
             const LE = {moes};  const E = {};  const TOPK = {};  const EH = {};  const SH = {};  const SCALE = {:?};\n",
            m.experts, m.top, m.mlp, m.shared, m.scale
        );
    }
    s += &format!("const B = {};  const T = {};\n", o.batch, o.context);
    s += &lora.map_or(String::new(), lora_consts);
    s += "\n";
    s += &adapted_block("Nemotron", &params(c), &adapters);
    s += &functions(c, &adapters);
    if lora.is_some() {
        s += LORA_FN;
    }
    s += "\nfn forward(m: Nemotron, idx: i32[B, T]) -> f32[B, T, V] {\n  var x = m.wte[idx];\n";
    // One loop for each run of layers of the same kind, over their numbers.
    // `i` counts the layers of that kind.
    let mut l = 0;
    for run in c.layers.chunk_by(|a, b| a == b) {
        let i = match c.layers[..l].iter().filter(|&k| *k != run[0]).count() {
            0 => "l".to_string(),
            others => format!("l - {others}"),
        };
        let layer = match run[0] {
            Kind::Mamba => "mamba",
            Kind::Attention => "attention",
            Kind::Mlp => "mlp",
            Kind::Moe => "experts",
        };
        let end = l + run.len();
        s += &format!(
            "  for l in {l}..{end} {{ x = x + {layer}(m, rmsnorm(x, m.norm_w[l]), {i}); }}\n"
        );
        l = end;
    }
    s += "  return rmsnorm(x, m.normf_w) @ m.lm_head.T;\n}\n";
    let frozen = lora.map(|l| ("wte, *_w, *_bias, lm_head".to_string(), l.weights));
    s += &train_block("Nemotron", w.weights, frozen, o.tune, ["", ""]);
    s
}

/// Each param, its type, how it starts and its tensor in the files.
fn params(c: &Config) -> Vec<(&'static str, &'static str, &'static str, String)> {
    let std = "normal(0.02)";
    let [mamba, attention, mlp, moe] =
        [Kind::Mamba, Kind::Attention, Kind::Mlp, Kind::Moe].map(|k| {
            let layers = list(c.of(k));
            move |w: &str| format!("\"backbone.layers.{{{layers}}}.mixer.{w}\"")
        });
    let mut p = vec![
        (
            "wte",
            "f32[V, C]",
            std,
            "\"backbone.embeddings.weight\"".into(),
        ),
        (
            "norm_w",
            "f32[L, C]",
            "ones",
            "\"backbone.layers.{}.norm.weight\"".into(),
        ),
        (
            "in_w",
            "f32[LM, I + D + NM, C]",
            std,
            mamba("in_proj.weight"),
        ),
        ("conv_w", "f32[LM, D, 1, W]", std, mamba("conv1d.weight")),
        ("conv_bias", "f32[LM, D]", "zeros", mamba("conv1d.bias")),
        ("dt_bias", "f32[LM, NM]", "ones", mamba("dt_bias")),
        ("alog_w", "f32[LM, NM]", "zeros", mamba("A_log")),
        ("skip_w", "f32[LM, NM]", "ones", mamba("D")),
        ("gnorm_w", "f32[LM, I]", "ones", mamba("norm.weight")),
        ("out_w", "f32[LM, C, I]", std, mamba("out_proj.weight")),
        (
            "q_w",
            "f32[LA, NH * HS, C]",
            std,
            attention("q_proj.weight"),
        ),
        (
            "k_w",
            "f32[LA, NKV * HS, C]",
            std,
            attention("k_proj.weight"),
        ),
        (
            "v_w",
            "f32[LA, NKV * HS, C]",
            std,
            attention("v_proj.weight"),
        ),
        (
            "o_w",
            "f32[LA, C, NH * HS]",
            std,
            attention("o_proj.weight"),
        ),
    ];
    if c.n(Kind::Mlp) > 0 {
        p.extend([
            ("up_w", "f32[LF, H, C]", std, mlp("up_proj.weight")),
            ("down_w", "f32[LF, C, H]", std, mlp("down_proj.weight")),
        ]);
    }
    if c.moe.is_some() {
        let expert = |w: &str| moe(&format!("experts.{{}}.{w}_proj.weight"));
        let shared = |w: &str| moe(&format!("shared_experts.{w}_proj.weight"));
        p.extend([
            ("router_w", "f32[LE, E, C]", std, moe("gate.weight")),
            (
                "router_bias",
                "f32[LE, E]",
                "zeros",
                moe("gate.e_score_correction_bias"),
            ),
            ("expert_up_w", "f32[LE, E, EH, C]", std, expert("up")),
            ("expert_down_w", "f32[LE, E, C, EH]", std, expert("down")),
            ("shared_up_w", "f32[LE, SH, C]", std, shared("up")),
            ("shared_down_w", "f32[LE, C, SH]", std, shared("down")),
        ]);
    }
    p.push((
        "normf_w",
        "f32[C]",
        "ones",
        "\"backbone.norm_f.weight\"".into(),
    ));
    p.push(("lm_head", "f32[V, C]", std, "\"lm_head.weight\"".into()));
    p
}

/// The functions of the kinds of layers that the model has.
fn functions(c: &Config, adapters: &[Adapted]) -> String {
    // Linear layer `t`, number `i`, on `x`.
    let linear = |t: &str, x: &str| {
        let lora = match adapters.iter().any(|a| a.0 == t) {
            true => format!(" + lora({x}, m.{t}_lora_a[i], m.{t}_lora_b[i])"),
            false => String::new(),
        };
        format!("{x} @ m.{t}_w[i].T{lora}")
    };
    let mut s = format!(
        r#"
fn unit[..N, K](x: f32[..N, K]) -> f32[..N, K] {{
  return x * rsqrt(mean(x * x, -1, keep) + {eps:e});
}}

fn rmsnorm[..N, K](x: f32[..N, K], w: f32[K]) -> f32[..N, K] {{
  return unit(x) * w;
}}

fn sigmoid[..S](x: f32[..S]) -> f32[..S] {{
  return 0.5 + 0.5 * tanh(0.5 * x);             // without exp overflow
}}

fn silu[..S](x: f32[..S]) -> f32[..S] {{
  return x * sigmoid(x);
}}

fn softplus[..S](x: f32[..S]) -> f32[..S] {{
  return 0.5 * (x + abs(x)) + log(1.0 + exp(-abs(x)));  // slope 0.5 at 0
}}

fn relu2[..S](x: f32[..S]) -> f32[..S] {{
  return max(x, 0.0) * max(x, 0.0);
}}

// Mamba-2. Each head keeps an N x P matrix that decays by exp(dt * a) at each
// token, takes the token's b times its x and answers with its c. The heads of
// a group share b and c.
fn mamba(m: Nemotron, x: f32[B, T, C], i: int) -> f32[B, T, C] {{
  let h = {in_};
  let u = h[:, :, I:I + D];
  var xbc = u * m.conv_w[i][:, 0, W - 1] + m.conv_bias[i];
  for j in 1..W {{ xbc = xbc + shift(u, j, axis = 1) * m.conv_w[i][:, 0, W - 1 - j]; }}
  let xbc = silu(xbc);
  let xs = xbc[:, :, :I].reshape(B, T, G, HG, P).permute(0, 2, 3, 1, 4);
  let b = xbc[:, :, I:I + G * N].reshape(B, T, G, 1, N).permute(0, 2, 3, 1, 4);
  let c = xbc[:, :, I + G * N:].reshape(B, T, G, 1, N).permute(0, 2, 3, 1, 4);
  let dt = softplus(h[:, :, I + D:] + m.dt_bias[i]).reshape(B, T, G, HG).permute(0, 2, 3, 1);
  let a = -exp(m.alog_w[i]).reshape(G, HG, 1);
  let y = decay_mul(c, b * dt.reshape(B, G, HG, T, 1), xs, dt * a) + xs * m.skip_w[i].reshape(G, HG, 1, 1);
  let y = y.permute(0, 3, 1, 2, 4).reshape(B, T, I) * silu(h[:, :, :I]);
  let y = unit(y.reshape(B, T, G, I / G)).reshape(B, T, I) * m.gnorm_w[i];
  return y @ m.out_w[i].T;
}}

// Attention without positions: the Mamba-2 layers know the order. Query head h
// reads key/value head h / QG.
fn attention(m: Nemotron, x: f32[B, T, C], i: int) -> f32[B, T, C] {{
  let q = ({q}).reshape(B, T, NKV, QG, HS).permute(0, 2, 3, 1, 4);
  let k = ({k}).reshape(B, T, NKV, 1, HS).permute(0, 2, 3, 1, 4);
  let v = ({v}).reshape(B, T, NKV, 1, HS).permute(0, 2, 3, 1, 4);
  let p = softmax(causal_mask(q @ k.T * (1.0 / sqrt(HS))), -1);
  let y = (p @ v).permute(0, 3, 1, 2, 4).reshape(B, T, NH * HS);
  return {o};
}}
"#,
        eps = c.eps,
        in_ = linear("in", "x"),
        q = linear("q", "x"),
        k = linear("k", "x"),
        v = linear("v", "x"),
        o = linear("o", "y"),
    );
    if c.n(Kind::Mlp) > 0 {
        s += &format!(
            r#"
fn mlp(m: Nemotron, x: f32[B, T, C], i: int) -> f32[B, T, C] {{
  let y = relu2({});
  return {};
}}
"#,
            linear("up", "x"),
            linear("down", "y")
        );
    }
    if let Some(m) = &c.moe {
        let norm = match m.norm {
            true => "\n  let w = w / (sum(w, -1, keep) + 1e-20);         // norm_topk_prob",
            false => "",
        };
        s += &format!(
            r#"
// Mixture of experts. A sigmoid scores them, a bias that only steers the choice
// picks TOPK, and the shared expert reads every token.
fn experts(m: Nemotron, x: f32[B, T, C], i: int) -> f32[B, T, C] {{
  let s = x @ m.router_w[i].T;
  let p = exp(0.5 * (s - abs(s))) / (1.0 + exp(-abs(s)));   // exact for tiny scores too
  let idx = topk(p + m.router_bias[i], TOPK).indices;   // [B,T,TOPK]
  let w = sum(where(idx.reshape(B, T, TOPK, 1) == arange(E) as i32, p.reshape(B, T, 1, E), 0.0), -1);{norm}
  let y = relu2(x.reshape(B, T, 1, 1, C) @ m.expert_up_w[i][idx].T) @ m.expert_down_w[i][idx].T;
  let picked = sum(y.reshape(B, T, TOPK, C) * (w * SCALE).reshape(B, T, TOPK, 1), 2);
  let y = relu2({});
  return picked + {};
}}
"#,
            linear("shared_up", "x"),
            linear("shared_down", "y")
        );
    }
    s
}

#[cfg(test)]
mod tests {
    use super::super::{hf_is_mixture, hf_longest, hf_program};
    use super::*;

    /// The config.json of Nemotron-Labs-Cascade-3-30B-A3B without the fields
    /// that change nothing.
    const CASCADE: &str = r#"{"architectures": ["NemotronHForCausalLM"], "attention_bias": false,
      "attention_dropout": 0.0, "conv_kernel": 4, "head_dim": 128, "hidden_dropout": 0.0,
      "hidden_size": 2688, "hybrid_override_pattern":
      "MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME", "intermediate_size": 1856,
      "layer_norm_epsilon": 1e-05, "mamba_head_dim": 64, "mamba_hidden_act": "silu",
      "mamba_num_heads": 64, "max_position_embeddings": 1048576, "mlp_bias": false,
      "mlp_hidden_act": "relu2", "moe_intermediate_size": 1856,
      "moe_shared_expert_intermediate_size": 3712, "n_group": 1, "n_groups": 8,
      "n_routed_experts": 128, "n_shared_experts": 1, "norm_topk_prob": true,
      "num_attention_heads": 32, "num_experts_per_tok": 6, "num_hidden_layers": 52,
      "num_key_value_heads": 2, "routed_scaling_factor": 2.5, "sliding_window": null,
      "ssm_state_size": 128, "tie_word_embeddings": false, "topk_group": 1, "use_bias": false,
      "use_conv_bias": true, "vocab_size": 131072}"#;

    /// That of NVIDIA-Nemotron-3-Nano-4B-BF16.
    const NANO: &str = r#"{"architectures": ["NemotronHForCausalLM"], "head_dim": 128,
      "hidden_size": 3136, "hybrid_override_pattern":
      "M-M-M-MM-M-M*-M-M*-M-M-M*-M-M-MM*-MMM-M-M-", "intermediate_size": 12544,
      "mamba_head_dim": 80, "mamba_num_heads": 96, "max_position_embeddings": 262144,
      "num_attention_heads": 40, "num_hidden_layers": 42, "num_key_value_heads": 8}"#;

    fn program(config: &str, lora: Option<&str>) -> Result<String, String> {
        let o = NewOptions {
            batch: 1,
            context: 512,
            file: "model.frugl".into(),
            sharded: true,
            lora: lora.map(|t| Lora::new(16, Lora::targets(t).unwrap())),
            tune: crate::Tune::Text,
        };
        hf_program(config.as_bytes(), &o)
    }

    /// `CASCADE` with the field `edit`.
    fn with(edit: &str) -> String {
        let parse = |s: &str| match Json::parse(s.as_bytes()).unwrap() {
            Json::Obj(members) => members,
            _ => unreachable!(),
        };
        let edit = parse(&format!("{{{edit}}}"));
        let mut config = parse(CASCADE);
        config.retain(|m| m.0 != edit[0].0);
        config.extend(edit);
        Json::Obj(config).tojson()
    }

    /// The counts are those on the models' pages, which leave out the biases of
    /// the routers.
    #[test]
    fn the_models_compile_with_their_param_counts() {
        for (config, count, layer, mixture, longest) in [
            (
                CASCADE,
                "31,577,937,344",
                "for l in 5..6 { x = x + attention(m, rmsnorm(x, m.norm_w[l]), l - 5); }",
                true,
                1_048_576,
            ),
            (
                NANO,
                "3,973,556,832",
                "for l in 6..8 { x = x + mamba(m, rmsnorm(x, m.norm_w[l]), l - 3); }",
                false,
                262_144,
            ),
        ] {
            let src = program(config, Some("all")).unwrap();
            assert!(src.contains(layer), "{src}");
            let m = frugl_front::compile(&src)
                .unwrap_or_else(|e| panic!("{}", frugl_front::render_all(&e, "new.frugl", &src)));
            let elems = |lora: bool| -> u64 {
                let of = m.graph.params.iter();
                of.filter(|p| p.name.contains("_lora_") == lora && p.name != "router_bias")
                    .map(|p| p.ty.elems() as u64)
                    .sum()
            };
            assert_eq!(grouped(elems(false)), count);
            let note = src.replace("\n// ", " ");
            assert!(note.contains(&format!(" {count} params.")), "{note}");
            assert!(note.contains(&format!("adds {} params", grouped(elems(true)))));
            assert_eq!(hf_is_mixture(config.as_bytes()), mixture);
            assert_eq!(hf_longest(config.as_bytes()), Ok(Some(longest)));
        }
    }

    #[test]
    fn refusals_name_the_field() {
        for (edit, want) in [
            (r#""attention_bias": true"#, "`attention_bias` is true"),
            (r#""use_conv_bias": false"#, "`use_conv_bias` is false"),
            (
                r#""mlp_hidden_act": "silu""#,
                "`mlp_hidden_act` is not relu2",
            ),
            (r#""hidden_dropout": 0.1"#, "`hidden_dropout` is not 0"),
            (r#""moe_latent_size": 1024"#, "`moe_latent_size` is set"),
            (r#""sliding_window": 4096"#, "`sliding_window` is set"),
            (
                r#""time_step_limit": [0.0, 0.1]"#,
                "`time_step_limit` limits",
            ),
            (r#""mamba_d_conv": 2"#, "`mamba_d_conv` is another name"),
            (
                r#""num_local_experts": 4"#,
                "`num_local_experts` is another name",
            ),
            (r#""n_groups": 7"#, "`mamba_num_heads` 64 is not a multiple"),
            (r#""num_key_value_heads": 5"#, "`num_attention_heads` 32 is"),
            (r#""n_group": 2"#, "`n_group` is not 1"),
            (r#""num_experts_per_tok": 129"#, "`num_experts_per_tok` 129"),
            (r#""num_hidden_layers": 51"#, "`num_hidden_layers`"),
            (r#""hybrid_override_pattern": "MEX""#, "has a layer \"X\""),
            (r#""layers_block_type": ["moe"]"#, "`layers_block_type`"),
        ] {
            let e = program(&with(edit), None).unwrap_err();
            assert!(e.contains(want), "{edit}: {e}");
        }
        let e = program(CASCADE, Some("gate")).unwrap_err();
        assert!(e.contains("--lora-targets up,down"), "{e}");
        // As transformers 5 saves a config.
        let free = r#""time_step_limit": [0.0, {"__float__": "Infinity"}]"#;
        program(&with(free), None).unwrap();
        let null = program(&with(r#""num_key_value_heads": null"#), None).unwrap();
        assert!(null.contains("const NKV = 32;"));
    }
}

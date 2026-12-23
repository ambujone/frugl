//! The program of a Qwen 3.5 text model, `Qwen3_5ForCausalLM`, as
//! transformers' `modeling_qwen3_5.py` computes it. The models on the Hub
//! have it inside a `Qwen3_5ForConditionalGeneration`.
//!
//! Most layers have a Gated DeltaNet in place of attention: each head keeps
//! a matrix that decays at each token and takes the part of the token's
//! value that the matrix does not give for its key yet. `decay_solve` and
//! `decay_mul` compute it. The queries, keys and values go through a causal
//! convolution over a few tokens first, written with `shift`. Every fourth
//! layer has full attention as in Qwen3, with two changes: RoPE turns only
//! the first channels of a head, and a gate scales the output. RMSNorm
//! scales by `1 + w`, except the one of the Gated DeltaNet.
//!
//! The two kinds of layers have params of their own, stacked over the
//! layers of that kind.
//!
//! LoRA names the linear layers as in the other families. A Gated DeltaNet
//! computes q, k and v with one matrix, which LoRA on any of the three
//! adapts, and `o` is its output.
//!
//! `Qwen3_5MoeForCausalLM` has a mixture of experts with a shared expert in
//! place of each MLP, as [`super::moe_fns`] writes it. Its files hold the
//! experts of a layer in two tensors, `experts.gate_up_proj` and
//! `experts.down_proj`, which the program reads as they are. The experts
//! and the router stay frozen, so LoRA adapts only the attention and the
//! Gated DeltaNets.

use super::gemma3::{count, positive};
use super::usage;
use super::{EXPERT, LORA_FN, Lora, Moe, NewOptions, WeightFiles, adapted_block, comment};
use super::{grouped, lora_consts, moe_fns, not_quantized, refused, shared_params, train_block};
use crate::json::Json;

const ARCH: &str = "Qwen3_5ForCausalLM";
const MOE_ARCH: &str = "Qwen3_5MoeForCausalLM";

/// The `max_position_embeddings` of a config that has none.
pub(super) const POSITIONS: u64 = 32_768;

/// Whether `config` is a JSON object whose `architectures` is Qwen 3.5's,
/// with or without a mixture of experts.
pub(super) fn is_qwen3_5(config: &Json) -> bool {
    arch(config).is_some()
}

/// The architecture of `config` if it is Qwen 3.5's.
fn arch(config: &Json) -> Option<&'static str> {
    match config.get("architectures") {
        Some(Json::Arr(a)) => match &a[..] {
            [name] => [ARCH, MOE_ARCH]
                .into_iter()
                .find(|&n| name.as_str() == Some(n)),
            _ => None,
        },
        _ => None,
    }
}

/// Whether `config`, a Qwen 3.5's, has a mixture of experts.
pub(super) fn has_experts(config: &Json) -> bool {
    arch(config) == Some(MOE_ARCH)
}

/// A linear layer with LoRA: its name, the program's number of them and its
/// sizes of input and output.
type Adapted = (&'static str, &'static str, &'static str, &'static str);

/// What the program needs from a config.
#[derive(Debug)]
struct Config {
    arch: &'static str,
    vocab: u64,
    hidden: u64,
    heads: u64,
    kv_heads: u64,
    head: u64,
    /// Channels inside the MLP, or inside each expert of a mixture.
    mlp: u64,
    /// The mixture of experts that each layer has for an MLP, if any.
    moe: Option<Moe>,
    /// Whether each layer has full attention rather than a Gated DeltaNet.
    full: Vec<bool>,
    /// Channels of a head that RoPE turns.
    rotary: u64,
    theta: f64,
    eps: f64,
    tied: bool,
    /// The Gated DeltaNet's key heads and their channels.
    key: [u64; 2],
    /// Its value heads and their channels.
    value: [u64; 2],
    /// The tokens that its convolution reads.
    conv: u64,
    /// The function that gates its output: `silu`, or `sigmoid` where
    /// Qwen4's `output_gate_type` asks for it.
    gate: &'static str,
    /// The token that stands for a token of a picture, if the program reads
    /// pictures.
    image: Option<u64>,
}

pub(super) fn program(config: &Json, o: &NewOptions) -> Result<String, String> {
    let c = read(config)?;
    // The experts stay frozen: the gradient goes through the ones a token
    // picked, but none has an update.
    if let (Some(_), Some(lora)) = (c.moe, &o.lora)
        && let Some(t) = EXPERT.iter().find(|t| lora.adapts(t))
    {
        return Err(format!(
            "the model is {MOE_ARCH}: LoRA on `{t}` is not supported yet, since the experts of \
             a mixture of experts stay frozen. `--lora-targets q,k,v,o` adapts the attention \
             and the Gated DeltaNets"
        ));
    }
    Ok(write(&c, o))
}

/// The program of the text model `text` of `config` that reads pictures.
pub(super) fn image_program(config: &Json, text: &Json, o: &NewOptions) -> Result<String, String> {
    let mut c = read(text)?;
    if c.moe.is_some() {
        return Err(super::ONLY_QWEN3_5.into());
    }
    check_axes(text, c.rotary / 2)?;
    let token = count(config, "image_token_id", 248_056)?;
    if token >= c.vocab {
        return Err(refused("image_token_id", "is not a token"));
    }
    c.image = Some(token);
    Ok(write(&c, o))
}

/// Checks that the first of the `pairs` of channels that RoPE turns goes by
/// the time of a token, the second by its height, the third by its width and
/// so on. transformers does so if `mrope_section` is as long for each axis.
fn check_axes(text: &Json, pairs: u64) -> Result<(), String> {
    let rope = text.get("rope_parameters");
    let sections = match rope.and_then(|r| r.get("mrope_section")) {
        None => vec![Some(11.0), Some(11.0), Some(10.0)],
        Some(Json::Arr(a)) => a.iter().map(Json::as_f64).collect(),
        Some(_) => Vec::new(),
    };
    let [_, Some(height), Some(width)] = sections[..] else {
        return Err(refused("rope_parameters.mrope_section", "is not 3 numbers"));
    };
    let turned = |axis: u64| (axis..pairs).step_by(3).count() as f64;
    if height < turned(1) || width < turned(2) {
        return Err(refused(
            "rope_parameters.mrope_section",
            &format!("does not spread the {pairs} pairs of channels evenly"),
        ));
    }
    Ok(())
}

/// Reads `config` as transformers' `Qwen3_5TextConfig` or
/// `Qwen3_5MoeTextConfig` does, with its defaults for the fields that a
/// config leaves out.
fn read(j: &Json) -> Result<Config, String> {
    let arch = arch(j).unwrap_or(ARCH);
    let experts = arch == MOE_ARCH;
    let layers = count(j, "num_hidden_layers", if experts { 40 } else { 32 })?;
    let (heads, kv_heads) = (
        count(j, "num_attention_heads", 16)?,
        count(j, "num_key_value_heads", if experts { 2 } else { 4 })?,
    );
    let key = [
        count(j, "linear_num_key_heads", 16)?,
        count(j, "linear_key_head_dim", 128)?,
    ];
    let value = [
        count(j, "linear_num_value_heads", 32)?,
        count(j, "linear_value_head_dim", 128)?,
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
    let flag = |name: &str, default: bool| -> Result<bool, String> {
        match j.get(name) {
            None => Ok(default),
            Some(Json::Bool(b)) => Ok(*b),
            Some(_) => Err(format!("`{name}` is not true or false")),
        }
    };
    // transformers does not read `output_gate_type`. It is SiLU either way.
    for (name, names) in [
        ("hidden_act", ["silu", "swish"]),
        ("output_gate_type", ["silu", "swish"]),
    ] {
        if j.get(name)
            .is_some_and(|v| !v.as_str().is_some_and(|v| names.contains(&v)))
        {
            return Err(refused(name, "is not silu"));
        }
    }
    if flag("attention_bias", false)? {
        return Err(refused("attention_bias", "is true"));
    }
    if !flag("attn_output_gate", true)? {
        return Err(refused("attn_output_gate", "is false"));
    }
    if j.get("attention_dropout")
        .is_some_and(|p| p.as_f64() != Some(0.0))
    {
        return Err(refused("attention_dropout", "is not 0"));
    }
    match j.get("mlp_only_layers") {
        None => {}
        Some(Json::Arr(layers)) if layers.is_empty() => {}
        Some(_) => return Err(refused("mlp_only_layers", "is set")),
    }
    not_quantized(j)?;

    let full: Vec<bool> = match j.get("layer_types") {
        Some(Json::Arr(types)) => {
            if types.len() as u64 != layers {
                return Err(refused(
                    "layer_types",
                    &format!("does not name the {layers} layers"),
                ));
            }
            let kind = |t: &Json| match t.as_str() {
                Some("full_attention") => Ok(true),
                Some("linear_attention") => Ok(false),
                _ => Err(refused(
                    "layer_types",
                    "names a layer other than full_attention or linear_attention",
                )),
            };
            types.iter().map(kind).collect::<Result<_, _>>()?
        }
        Some(_) => return Err(refused("layer_types", "is not a list")),
        None => {
            let every = count(j, "full_attention_interval", 4)?;
            (1..=layers).map(|i| i % every == 0).collect()
        }
    };
    if !full.contains(&true) || !full.contains(&false) {
        return Err(refused("layer_types", "names only one kind of layer"));
    }

    let mut theta = positive(j, "", "rope_theta", 10_000.0)?;
    let mut part = positive(j, "", "partial_rotary_factor", 0.25)?;
    if let Some(rope) = j.get("rope_parameters") {
        // Text has the same position on each of the axes of `mrope_section`,
        // which then gives plain RoPE.
        match rope.get("rope_type").map(Json::as_str) {
            None | Some(Some("default")) => {}
            _ => return Err(refused("rope_parameters.rope_type", "is not default")),
        }
        theta = positive(rope, "rope_parameters.", "rope_theta", theta)?;
        part = positive(rope, "rope_parameters.", "partial_rotary_factor", part)?;
    }
    if j.get("rope_scaling").is_some() {
        return Err(refused("rope_scaling", "is set"));
    }
    let head = count(j, "head_dim", 256)?;
    let rotary = (head as f64 * part) as u64;
    if part > 1.0 || rotary == 0 || !rotary.is_multiple_of(2) {
        return Err(refused(
            "partial_rotary_factor",
            &format!("is {part}: RoPE turns pairs of a head's {head} channels"),
        ));
    }
    // The router of Qwen 3.5 always scales the probabilities of the
    // experts a token picked to add up to 1.
    let moe = match experts {
        true => {
            let (n, top) = (
                count(j, "num_experts", 256)?,
                count(j, "num_experts_per_tok", 8)?,
            );
            if top > n {
                return Err(format!(
                    "`num_experts_per_tok` {top} is more than `num_experts` {n}"
                ));
            }
            Some(Moe {
                experts: n,
                top,
                norm: true,
                shared: Some(count(j, "shared_expert_intermediate_size", 512)?),
                joined: true,
            })
        }
        false => None,
    };
    let mlp = match moe {
        Some(_) => count(j, "moe_intermediate_size", 512)?,
        None => count(j, "intermediate_size", 12_288)?,
    };
    Ok(Config {
        arch,
        vocab: count(j, "vocab_size", 248_320)?,
        hidden: count(j, "hidden_size", if experts { 2048 } else { 4096 })?,
        heads,
        kv_heads,
        head,
        mlp,
        moe,
        full,
        rotary,
        theta,
        eps: positive(j, "", "rms_norm_eps", 1e-6)?,
        tied: flag("tie_word_embeddings", false)?,
        key,
        value,
        conv: count(j, "linear_conv_kernel_dim", 4)?,
        gate: "silu",
        image: None,
    })
}

impl Config {
    fn params(&self) -> u64 {
        let (v, c) = (self.vocab, self.hidden);
        let (qc, kc) = (self.heads * self.head, self.kv_heads * self.head);
        let attention = 3 * qc * c + 2 * kc * c + 2 * self.head;
        let [k, hk] = self.key;
        let [n, hv] = self.value;
        let d = 2 * k * hk + n * hv;
        let delta = d * c + d * self.conv + 2 * n * hv * c + 2 * n * c + 2 * n + hv;
        let full = self.full.iter().filter(|&&f| f).count() as u64;
        let layers = self.full.len() as u64;
        let head = if self.tied { 0 } else { v * c };
        // Each expert is an MLP, the router has a row for each and the
        // shared expert has a gate with one row.
        let mlp = match self.moe {
            Some(m) => m.experts * (3 * self.mlp * c + c) + m.shared.map_or(0, |s| 3 * s * c + c),
            None => 3 * self.mlp * c,
        };
        let shared = 2 * c + mlp;
        v * c + layers * shared + full * attention + (layers - full) * delta + c + head
    }

    /// The linear layers that `lora` adapts, as [`adapted_block`] takes
    /// them, each with the inputs and outputs of all of them together.
    fn adapted(&self, lora: Option<&Lora>) -> Vec<(Adapted, u64)> {
        let Some(lora) = lora else {
            return Vec::new();
        };
        let (c, h) = (self.hidden, self.mlp);
        let (qc, kc) = (self.heads * self.head, self.kv_heads * self.head);
        let vc = self.value[0] * self.value[1];
        let d = 2 * self.key[0] * self.key[1] + vc;
        let l = self.full.len() as u64;
        let la = self.full.iter().filter(|&&f| f).count() as u64;
        let ld = l - la;
        let on = |names: &[&str]| names.iter().any(|t| lora.adapts(t));
        let all = [
            (on(&["q", "k", "v"]), ("qkv", "LD", "C", "D"), ld * (c + d)),
            (on(&["o"]), ("out", "LD", "NV * HV", "C"), ld * (vc + c)),
            (on(&["q"]), ("q", "LA", "C", "2 * QC"), la * (c + 2 * qc)),
            (on(&["k"]), ("k", "LA", "C", "KC"), la * (c + kc)),
            (on(&["v"]), ("v", "LA", "C", "KC"), la * (c + kc)),
            (on(&["o"]), ("o", "LA", "QC", "C"), la * (qc + c)),
            (on(&["gate"]), ("gate", "L", "C", "H"), l * (c + h)),
            (on(&["up"]), ("up", "L", "C", "H"), l * (c + h)),
            (on(&["down"]), ("down", "L", "H", "C"), l * (h + c)),
        ];
        let adapted = all.into_iter().filter(|a| a.0);
        adapted.map(|(_, layer, sizes)| (layer, sizes)).collect()
    }

    /// The runs of layers of one kind, each with whether they have full
    /// attention, the first layer, the one after the last and how many
    /// layers of the other kind come before.
    fn runs(&self) -> Vec<(bool, usize, usize, usize)> {
        let mut runs = Vec::new();
        let mut l = 0;
        while l < self.full.len() {
            let kind = self.full[l];
            let n = self.full[l..].iter().take_while(|&&f| f == kind).count();
            let others = self.full[..l].iter().filter(|&&f| f != kind).count();
            runs.push((kind, l, l + n, others));
            l += n;
        }
        runs
    }

    /// The layers with full attention, or the others, as a list of indices
    /// for a tensor's name.
    fn layers(&self, full: bool) -> String {
        let runs = self.runs().into_iter().filter(|r| r.0 == full);
        let list: Vec<String> = runs
            .map(|(_, a, b, _)| match b - a {
                1 => a.to_string(),
                _ => format!("{a}..{b}"),
            })
            .collect();
        list.join(",")
    }
}

fn write(c: &Config, o: &NewOptions) -> String {
    let ([k, hk], [n, hv]) = (c.key, c.value);
    let layers = c.full.len();
    let full = c.full.iter().filter(|&&f| f).count();
    let lm_head = match c.tied {
        true => "an LM head tied to the embedding",
        false => "a separate LM head",
    };
    let w = WeightFiles::new(o.sharded);
    let lora = o.lora.as_ref();
    let adapted = c.adapted(lora);
    let sizes = adapted.iter().map(|a| a.1).sum();
    let mlp = match c.moe {
        Some(m) => m.describe(),
        None => "SwiGLU".to_string(),
    };
    let mut s = comment(&format!(
        "A {} model, written by `frugl new` from the model's config.json: \
         {layers} layers, {} channels, {mlp}, RMSNorm that scales by 1 + w and \
         {lm_head}. {} layers have a Gated DeltaNet with {n} value heads over {k} \
         key heads of {hk} channels. {full} layers have full attention with {} \
         query heads over {} key/value heads of {} channels, query and key norms, \
         an output gate and RoPE with base {} on {} channels of each head. {} \
         params.{}",
        c.arch,
        c.hidden,
        layers - full,
        c.heads,
        c.kv_heads,
        c.head,
        c.theta,
        c.rotary,
        grouped(c.params()),
        lora.map_or(String::new(), |l| l.adds(sizes)),
    ));
    s += "//\n";
    s += &comment(
        "Each kind of layer has params of its own. A list in the braces of a tensor \
         name, such as `{0..3,4..7}`, gives the layers of that kind.",
    );
    s += &usage(&o.file, &w, lora.is_some(), o.tune, "");
    s += &format!(
        "const V = {};\n\
         const C = {};  const L = {layers};  const H = {};\n\
         // Full attention: layers, heads, key/value heads and group size.\n\
         const LA = {full};  const NH = {};  const HS = {};  const NKV = {};  const G = NH / NKV;\n\
         const QC = NH * HS;  const KC = NKV * HS;   // query and key/value channels\n\
         const R = {};   // pairs of channels that RoPE turns\n\
         const THETA = {:?};   // rope_theta\n\
         // Gated DeltaNet: layers, key heads and their channels, value heads and theirs.\n\
         const LD = {};  const NK = {k};  const HK = {hk};  const NV = {n};  const HV = {hv};\n\
         const GV = NV / NK;  const K = NK * HK;  const D = 2 * K + NV * HV;   // value heads of a key head, key channels, channels of the convolution\n\
         const W = {};   // tokens that the convolution reads\n\
         {}\
         const B = {};  const T = {};\n",
        c.vocab,
        c.hidden,
        c.mlp,
        c.heads,
        c.head,
        c.kv_heads,
        c.rotary / 2,
        c.theta,
        layers - full,
        c.conv,
        c.image.map_or(String::new(), |t| format!(
            "const IMAGE = {t};   // the token of a picture\n\
             const A = {};   // R / 3 rounded up: pairs that turn by the time of a token\n",
            (c.rotary / 2).div_ceil(3)
        )),
        o.batch,
        o.context
    );
    if let Some(m) = c.moe {
        s += &m.consts();
    }
    if let Some(lora) = lora {
        s += &lora_consts(lora);
    }
    s += "\n";

    let std = "normal(0.02)";
    let layer = |w: &str| format!("\"model.layers.{{}}.{w}\"");
    let (linear, attention) = (c.layers(false), c.layers(true));
    let delta = |w: &str| format!("\"model.layers.{{{linear}}}.linear_attn.{w}\"");
    let attn = |w: &str| format!("\"model.layers.{{{attention}}}.self_attn.{w}\"");
    let mut params: Vec<(&str, &str, &str, String)> = vec![
        (
            "wte",
            "f32[V, C]",
            std,
            "\"model.embed_tokens.weight\"".into(),
        ),
        (
            "attn_norm",
            "f32[L, C]",
            "zeros",
            layer("input_layernorm.weight"),
        ),
        (
            "mlp_norm",
            "f32[L, C]",
            "zeros",
            layer("post_attention_layernorm.weight"),
        ),
    ];
    match c.moe {
        // The experts of a layer are in two tensors, the first with the
        // gate projection of each expert above its up projection.
        Some(_) => {
            params.extend([
                ("router_w", "f32[L, E, C]", std, layer("mlp.gate.weight")),
                (
                    "gate_up_w",
                    "f32[L, E, 2 * H, C]",
                    std,
                    layer("mlp.experts.gate_up_proj"),
                ),
                (
                    "down_w",
                    "f32[L, E, C, H]",
                    std,
                    layer("mlp.experts.down_proj"),
                ),
            ]);
            params.extend(shared_params(&layer));
        }
        None => params.extend([
            ("gate_w", "f32[L, H, C]", std, layer("mlp.gate_proj.weight")),
            ("up_w", "f32[L, H, C]", std, layer("mlp.up_proj.weight")),
            ("down_w", "f32[L, C, H]", std, layer("mlp.down_proj.weight")),
        ]),
    }
    params.extend([
        ("qkv_w", "f32[LD, D, C]", std, delta("in_proj_qkv.weight")),
        ("conv", "f32[LD, D, 1, W]", std, delta("conv1d.weight")),
        ("z_w", "f32[LD, NV * HV, C]", std, delta("in_proj_z.weight")),
        ("beta_w", "f32[LD, NV, C]", std, delta("in_proj_b.weight")),
        ("decay_w", "f32[LD, NV, C]", std, delta("in_proj_a.weight")),
        ("decay_b", "f32[LD, NV]", "ones", delta("dt_bias")),
        ("decay_log", "f32[LD, NV]", "zeros", delta("A_log")),
        ("delta_norm", "f32[LD, HV]", "ones", delta("norm.weight")),
        (
            "out_w",
            "f32[LD, C, NV * HV]",
            std,
            delta("out_proj.weight"),
        ),
        ("q_w", "f32[LA, 2 * QC, C]", std, attn("q_proj.weight")),
        ("k_w", "f32[LA, KC, C]", std, attn("k_proj.weight")),
        ("v_w", "f32[LA, KC, C]", std, attn("v_proj.weight")),
        ("q_norm", "f32[LA, HS]", "zeros", attn("q_norm.weight")),
        ("k_norm", "f32[LA, HS]", "zeros", attn("k_norm.weight")),
        ("o_w", "f32[LA, C, QC]", std, attn("o_proj.weight")),
        ("norm_w", "f32[C]", "zeros", "\"model.norm.weight\"".into()),
    ]);
    if !c.tied {
        params.push(("lm_head", "f32[V, C]", std, "\"lm_head.weight\"".into()));
    }
    let adapters: Vec<_> = adapted.iter().map(|a| a.0).collect();
    s += &adapted_block("Qwen3_5", &params, &adapters);
    // Linear layer `t`, number `i`, on `x`.
    let linear = |t: &str, x: &str, i: &str| {
        let lora = match adapters.iter().any(|a| a.0 == t) {
            true => format!(" + lora({x}, m.{t}_lora_a[{i}], m.{t}_lora_b[{i}])"),
            false => String::new(),
        };
        format!("{x} @ m.{t}_w[{i}].T{lora}")
    };
    if lora.is_some() {
        s += LORA_FN;
    }
    if let Some(moe) = c.moe {
        s += &moe_fns("Qwen3_5", moe);
    }
    let mlp = match c.moe {
        Some(_) => "return x + experts(m, l, rmsnorm(x, m.mlp_norm[l]));".to_string(),
        None => format!(
            "let h = rmsnorm(x, m.mlp_norm[l]);\n  \
             let y = silu({}) * ({});\n  \
             let y = {};\n  \
             return x + y;",
            linear("gate", "h", "l"),
            linear("up", "h", "l"),
            linear("down", "y", "l")
        ),
    };

    // The convolution adds the channels of W tokens, the last one first.
    let conv: Vec<String> = (0..c.conv)
        .map(|by| match by {
            0 => "x * w[:, 0, W - 1]".into(),
            _ => format!("shift(x, {by}, axis = 1) * w[:, 0, W - 1 - {by}]"),
        })
        .collect();
    // Text has one position for each token. With pictures each token has a
    // time, a height and a width, which turn every third pair each.
    let (by, turn, wte, forward) = match c.image {
        None => (
            "pos",
            "f32[T, R]",
            "m.wte[idx]",
            "fn forward(m: Qwen3_5, idx: i32[B, T]) -> f32[B, T, V] {
  let angle = arange(T).reshape(T, 1) * exp(arange(R) * (-log(THETA) / R));   // [T, R]",
        ),
        Some(_) => (
            "at[i % 3]",
            "f32[B, 1, 1, T, R]",
            "where(idx.reshape(B, T, 1) == IMAGE, image, m.wte[idx])",
            "// `image` holds the vector of each token of a picture and `at` the time, the
// height and the width of every token.
fn forward(m: Qwen3_5, idx: i32[B, T], image: f32[B, T, C], at: f32[B, T, 3]) -> f32[B, T, V] {
  let angle = at.reshape(B, T, 1, 3) * exp(arange(3 * A).reshape(A, 3) * (-log(THETA) / R));
  let angle = angle.reshape(B, T, 3 * A)[:, :, :R].reshape(B, 1, 1, T, R);",
        ),
    };
    s += &format!(
        r#"
// RMSNorm without its weight.
fn unit[..N, D](x: f32[..N, D]) -> f32[..N, D] {{
  return x * rsqrt(mean(x * x, -1, keep) + {eps:e});
}}

// This RMSNorm scales by 1 + w, so a weight of 0 keeps the normalized value.
fn rmsnorm[..N, D](x: f32[..N, D], w: f32[D]) -> f32[..N, D] {{
  return unit(x) * (1.0 + w);
}}

fn l2norm[..N, D](x: f32[..N, D]) -> f32[..N, D] {{
  return x * rsqrt(sum(x * x, -1, keep) + 1e-6);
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

// A causal convolution over time, for each channel alone.
fn conv(x: f32[B, T, D], w: f32[D, 1, W]) -> f32[B, T, D] {{
  return {conv};
}}

// Gated DeltaNet. Each value head keeps an HK x HV matrix that is 0 before
// the first token. At each token it decays by exp(g), then takes the key
// times the part of the value that it does not give for that key yet,
// scaled by beta. The query then reads it. Value head h uses query and key
// head h / GV.
fn delta_net(m: Qwen3_5, x: f32[B, T, C], i: int) -> f32[B, T, C] {{
  let qkv = silu(conv({qkv}, m.conv[i]));
  let q = l2norm(qkv[:, :, :K].reshape(B, T, NK, 1, HK)).permute(0, 2, 3, 1, 4) * (1.0 / sqrt(HK));
  let k = l2norm(qkv[:, :, K:2 * K].reshape(B, T, NK, 1, HK)).permute(0, 2, 3, 1, 4);
  let v = qkv[:, :, 2 * K:].reshape(B, T, NK, GV, HV).permute(0, 2, 3, 1, 4);   // [B,NK,GV,T,HV]
  let g = -exp(m.decay_log[i]) * softplus(x @ m.decay_w[i].T + m.decay_b[i]);
  let g = g.reshape(B, T, NK, GV).permute(0, 2, 3, 1);                          // [B,NK,GV,T]
  let beta = sigmoid(x @ m.beta_w[i].T).reshape(B, T, NK, GV, 1).permute(0, 2, 3, 1, 4);
  let w = k * beta;
  let y = decay_mul(q, w, decay_solve(k, w, v, g), g).permute(0, 3, 1, 2, 4);
  let y = (unit(y) * m.delta_norm[i]).reshape(B, T, NV * HV);
  let y = y * {gate}(x @ m.z_w[i].T);
  return {out};
}}

// RoPE: the pair (x[i], x[i+R]) of a head turns by the angle
// {by} * THETA^(-i/R). The channels from 2R on stay.
fn rope[M](x: f32[B, NKV, M, T, HS], ct: {turn}, st: {turn}) -> f32[B, NKV, M, T, HS] {{
  return {rope};
}}

// Full attention. The first half of each query head is the query and the
// second half the gate of the output. Query head h reads key/value head
// h / G.
fn attention(m: Qwen3_5, x: f32[B, T, C], i: int, ct: {turn}, st: {turn}) -> f32[B, T, C] {{
  let qg = ({q}).reshape(B, T, NH, 2 * HS);
  let q = rmsnorm(qg[:, :, :, :HS], m.q_norm[i]).reshape(B, T, NKV, G, HS).permute(0, 2, 3, 1, 4);
  let k = rmsnorm(({k}).reshape(B, T, NKV, 1, HS), m.k_norm[i]).permute(0, 2, 3, 1, 4);
  let v = ({v}).reshape(B, T, NKV, 1, HS).permute(0, 2, 3, 1, 4);
  let p = softmax(causal_mask(rope(q, ct, st) @ rope(k, ct, st).T * (1.0 / sqrt(HS))), -1);   // [B,NKV,G,T,T]
  let y = (p @ v).permute(0, 3, 1, 2, 4).reshape(B, T, QC);
  let y = y * sigmoid(qg[:, :, :, HS:].reshape(B, T, QC));
  return {o};
}}

fn mlp(m: Qwen3_5, x: f32[B, T, C], l: int) -> f32[B, T, C] {{
  {mlp}
}}

// Layer l, whose Gated DeltaNet is number i.
fn linear_layer(m: Qwen3_5, x: f32[B, T, C], l: int, i: int) -> f32[B, T, C] {{
  return mlp(m, x + delta_net(m, rmsnorm(x, m.attn_norm[l]), i), l);
}}

// Layer l, whose full attention is number i.
fn full_layer(m: Qwen3_5, x: f32[B, T, C], l: int, i: int, ct: {turn}, st: {turn}) -> f32[B, T, C] {{
  return mlp(m, x + attention(m, rmsnorm(x, m.attn_norm[l]), i, ct, st), l);
}}

{forward}
  let ct = cos(angle);
  let st = sin(angle);
  var x = {wte};
"#,
        eps = c.eps,
        gate = c.gate,
        qkv = linear("qkv", "x", "i"),
        out = linear("out", "y", "i"),
        q = linear("q", "x", "i"),
        k = linear("k", "x", "i"),
        v = linear("v", "x", "i"),
        o = linear("o", "y", "i"),
        conv = conv.join("\n       + "),
        rope = match c.rotary == c.head {
            true => {
                "concat(x[:, :, :, :, :R] * ct - x[:, :, :, :, R:] * st,\n                x[:, :, :, :, R:] * ct + x[:, :, :, :, :R] * st, axis = -1)"
            }
            false => {
                "concat(x[:, :, :, :, :R] * ct - x[:, :, :, :, R:2 * R] * st,\n                x[:, :, :, :, R:2 * R] * ct + x[:, :, :, :, :R] * st,\n                x[:, :, :, :, 2 * R:], axis = -1)"
            }
        },
    );
    for (full, a, b, others) in c.runs() {
        let i = match others {
            0 => "l".to_string(),
            n => format!("l - {n}"),
        };
        s += &match full {
            true => format!("  for l in {a}..{b} {{ x = full_layer(m, x, l, {i}, ct, st); }}\n"),
            false => format!("  for l in {a}..{b} {{ x = linear_layer(m, x, l, {i}); }}\n"),
        };
    }
    let head = match c.tied {
        true => "m.wte.T;               // tied LM head",
        false => "m.lm_head.T;",
    };
    s += &format!("  return rmsnorm(x, m.norm_w) @ {head}\n}}\n");
    let frozen = lora.map(|l| {
        let names = "wte, *_norm, *_w, conv, decay_b, decay_log";
        let head = if c.tied { "" } else { ", lm_head" };
        (format!("{names}{head}"), l.weights)
    });
    s += &train_block("Qwen3_5", w.weights, frozen, o.tune, c.image.is_some());
    s
}

#[cfg(test)]
mod tests {
    use super::super::{Lora, hf_image_program, hf_longest, hf_lora_targets, hf_program};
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

    /// The config.json of a model with the sizes in `text`. What all the
    /// sizes of the family share is here.
    fn config(text: &str) -> String {
        format!(
            r#"{{"architectures": ["Qwen3_5ForConditionalGeneration"], "model_type": "qwen3_5",
                "vision_config": {{"model_type": "qwen3_5"}}, "text_config": {{{text},
                "attention_bias": false, "attention_dropout": 0.0, "attn_output_gate": true,
                "full_attention_interval": 4, "head_dim": 256, "hidden_act": "silu",
                "linear_conv_kernel_dim": 4, "linear_key_head_dim": 128,
                "linear_num_key_heads": 16, "linear_value_head_dim": 128,
                "max_position_embeddings": 262144, "mlp_only_layers": [],
                "model_type": "qwen3_5_text", "rms_norm_eps": 1e-06, "vocab_size": 248320,
                "rope_parameters": {{"mrope_interleaved": true, "mrope_section": [11, 11, 10],
                  "rope_type": "default", "rope_theta": 10000000,
                  "partial_rotary_factor": 0.25}}}}}}"#
        )
    }

    const QWEN3_5_0_8B: &str = r#""hidden_size": 1024, "intermediate_size": 3584,
        "num_hidden_layers": 24, "num_attention_heads": 8, "num_key_value_heads": 2,
        "linear_num_value_heads": 16, "tie_word_embeddings": true"#;

    const QWEN3_5_9B: &str = r#""hidden_size": 4096, "intermediate_size": 12288,
        "num_hidden_layers": 32, "num_attention_heads": 16, "num_key_value_heads": 4,
        "linear_num_value_heads": 32, "tie_word_embeddings": false"#;

    fn compile(src: &str) -> frugl_front::Module {
        frugl_front::compile(src)
            .unwrap_or_else(|e| panic!("{}", frugl_front::render_all(&e, "new.frugl", src)))
    }

    /// The count is that of the text tensors in the model's file.
    #[test]
    fn qwen3_5_0_8b_compiles_with_its_param_count() {
        let src = hf_program(config(QWEN3_5_0_8B).as_bytes(), &opts()).unwrap();
        assert!(
            src.contains("752,393,024\n") || src.contains("752,393,024 "),
            "{src}"
        );
        assert!(src.contains("\"model.layers.{0..3,4..7,8..11,12..15,16..19,20..23}.linear_attn."));
        assert!(src.contains("\"model.layers.{3,7,11,15,19,23}.self_attn.q_proj.weight\""));
        assert!(src.contains("  for l in 4..7 { x = linear_layer(m, x, l, l - 1); }\n"));
        assert!(src.contains("  for l in 7..8 { x = full_layer(m, x, l, l - 6, ct, st); }\n"));
        let m = compile(&src);
        let n: usize = m.graph.params.iter().map(|p| p.ty.elems()).sum();
        assert_eq!(n, 752_393_024);
        let longest = hf_longest(config(QWEN3_5_0_8B).as_bytes());
        assert_eq!(longest, Ok(Some(262_144)));
    }

    /// The 9B has an LM head of its own and two value heads to a key head.
    #[test]
    fn the_9b_compiles_with_its_param_count() {
        let src = hf_program(config(QWEN3_5_9B).as_bytes(), &opts()).unwrap();
        let m = compile(&src);
        let n: usize = m.graph.params.iter().map(|p| p.ty.elems()).sum();
        let c = Json::parse(config(QWEN3_5_9B).as_bytes()).unwrap();
        let c = read(c.get("text_config").unwrap()).unwrap();
        assert_eq!(n as u64, c.params());
        assert!(src.contains("\"lm_head.weight\""));
    }

    /// The fields of Qwen3.5-35B-A3B's config.json that the program reads.
    const QWEN3_5_35B_A3B: &str = r#"{"architectures": ["Qwen3_5MoeForConditionalGeneration"],
        "model_type": "qwen3_5_moe", "tie_word_embeddings": false, "text_config": {
        "attention_bias": false, "attention_dropout": 0.0, "attn_output_gate": true,
        "full_attention_interval": 4, "head_dim": 256, "hidden_act": "silu",
        "hidden_size": 2048, "linear_conv_kernel_dim": 4, "linear_key_head_dim": 128,
        "linear_num_key_heads": 16, "linear_num_value_heads": 32,
        "linear_value_head_dim": 128, "max_position_embeddings": 262144,
        "mlp_only_layers": [], "model_type": "qwen3_5_moe_text",
        "moe_intermediate_size": 512, "num_attention_heads": 16, "num_experts": 256,
        "num_experts_per_tok": 8, "num_hidden_layers": 40, "num_key_value_heads": 2,
        "rms_norm_eps": 1e-06, "shared_expert_intermediate_size": 512,
        "vocab_size": 248320, "rope_parameters": {"mrope_interleaved": true,
        "mrope_section": [11, 11, 10], "rope_type": "default", "rope_theta": 10000000,
        "partial_rotary_factor": 0.25}}}"#;

    /// The count is that of the text tensors in the model's files. The
    /// experts of a layer are read from two tensors.
    #[test]
    fn the_35b_a3b_has_experts_with_a_shared_one() {
        let src = hf_program(QWEN3_5_35B_A3B.as_bytes(), &opts()).unwrap();
        let header = src.replace("\n// ", " ");
        assert!(header.contains(
            "a mixture of 256 SwiGLU experts of which each token goes through 8 and a shared \
             expert"
        ));
        assert!(header.contains("34,660,610,688 params"), "{src}");
        assert!(src.contains("const E = 256;  const TOPK = 8;") && src.contains("const SH = 512;"));
        assert!(src.contains("\"model.layers.{}.mlp.experts.gate_up_proj\""));
        assert!(src.contains("return x + experts(m, l, rmsnorm(x, m.mlp_norm[l]));"));
        let m = compile(&src);
        let n: usize = m.graph.params.iter().map(|p| p.ty.elems()).sum();
        assert_eq!(n, 34_660_610_688);
        let shape = |name: &str| {
            let p = m.graph.params.iter().find(|p| p.name == name).unwrap();
            p.ty.shape.clone()
        };
        assert_eq!(shape("gate_up_w"), [40, 256, 1024, 2048]);
        assert_eq!(shape("down_w"), [40, 256, 2048, 512]);
        assert_eq!(shape("share_w"), [40, 1, 2048]);
        assert_eq!(hf_longest(QWEN3_5_35B_A3B.as_bytes()), Ok(Some(262_144)));

        // LoRA adapts the attention and the Gated DeltaNets. The experts
        // and the router stay frozen.
        assert_eq!(
            hf_lora_targets(QWEN3_5_35B_A3B.as_bytes()),
            ["q", "k", "v", "o"]
        );
        let with = |targets: &str| NewOptions {
            lora: Some(Lora::new(16, Lora::targets(targets).unwrap())),
            ..opts()
        };
        let src = hf_program(QWEN3_5_35B_A3B.as_bytes(), &with("q,k,v,o")).unwrap();
        assert!(src.contains("freeze    wte, *_norm, *_w, conv, decay_b, decay_log, lm_head;"));
        let e = hf_program(QWEN3_5_35B_A3B.as_bytes(), &with("q,up")).unwrap_err();
        assert!(
            e.starts_with("the model is Qwen3_5MoeForCausalLM: LoRA on `up`"),
            "{e}"
        );

        for (from, to, want) in [
            (
                r#""num_experts_per_tok": 8"#,
                r#""num_experts_per_tok": 257"#,
                "`num_experts_per_tok` 257 is more than `num_experts` 256",
            ),
            (
                r#""num_experts": 256"#,
                r#""num_experts": 0"#,
                "`num_experts`",
            ),
        ] {
            let e = hf_program(QWEN3_5_35B_A3B.replace(from, to).as_bytes(), &opts());
            assert!(e.as_ref().unwrap_err().contains(want), "{to}: {e:?}");
        }
        // frugl reads pictures only with the models without experts.
        let e = hf_image_program(QWEN3_5_35B_A3B.as_bytes(), &opts()).unwrap_err();
        assert!(e.starts_with("frugl reads pictures only"), "{e}");
    }

    /// Qwen4 gates the output of a Gated DeltaNet with a sigmoid where Qwen
    /// 3.5 has SiLU. Nothing else of the program changes.
    #[test]
    fn the_gate_of_a_gated_deltanet_may_be_a_sigmoid() {
        let j = Json::parse(QWEN3_5_35B_A3B.as_bytes()).unwrap();
        let mut c = read(j.get("text_config").unwrap()).unwrap();
        let silu = write(&c, &opts());
        let line = |f: &str| format!("  let y = y * {f}(x @ m.z_w[i].T);\n");
        assert!(silu.contains(&line("silu")));
        c.gate = "sigmoid";
        let sigmoid = write(&c, &opts());
        assert_eq!(sigmoid, silu.replace(&line("silu"), &line("sigmoid")));
        compile(&sigmoid);
    }

    /// With pictures the model has the same params and two more inputs.
    #[test]
    fn the_program_that_reads_pictures_compiles() {
        let text = config(QWEN3_5_0_8B);
        let src = hf_image_program(text.as_bytes(), &opts()).unwrap();
        assert!(src.contains("const IMAGE = 248056;"));
        let with = compile(&src).graph;
        let without = compile(&hf_program(text.as_bytes(), &opts()).unwrap()).graph;
        assert_eq!(with.params, without.params);
        let inputs: Vec<_> = (with.inputs.iter())
            .map(|i| (i.name.as_str(), &i.ty.shape[..]))
            .collect();
        let want: [(&str, &[usize]); 4] = [
            ("idx", &[1, 128]),
            ("tgt", &[1, 128]),
            ("image", &[1, 128, 1024]),
            ("at", &[1, 128, 3]),
        ];
        assert_eq!(inputs, want);
        for (from, to, want) in [
            (
                "[11, 11, 10]",
                "[16, 8, 8]",
                "`rope_parameters.mrope_section`",
            ),
            (
                "[11, 11, 10]",
                "[11, 11]",
                "`rope_parameters.mrope_section`",
            ),
            ("ForConditionalGeneration", "ForCausalLM", "reads pictures"),
        ] {
            let e = hf_image_program(text.replace(from, to).as_bytes(), &opts()).unwrap_err();
            assert!(e.contains(want), "{to}: {e}");
        }
    }

    #[test]
    fn refusals_name_the_field() {
        for (edit, want) in [
            (r#""hidden_act": "gelu""#, "`hidden_act`"),
            (r#""attention_bias": true"#, "`attention_bias`"),
            (r#""attention_dropout": 0.1"#, "`attention_dropout`"),
            (r#""attn_output_gate": false"#, "`attn_output_gate`"),
            (r#""output_gate_type": "tanh""#, "`output_gate_type`"),
            (r#""mlp_only_layers": [1]"#, "`mlp_only_layers`"),
            (r#""linear_num_key_heads": 5"#, "`linear_num_value_heads`"),
            (r#""num_key_value_heads": 3"#, "`num_attention_heads`"),
            (r#""layer_types": ["full_attention"]"#, "`layer_types`"),
            (r#""num_hidden_layers": 3"#, "`layer_types`"),
            (
                r#""rope_parameters": {"rope_type": "yarn"}"#,
                "`rope_parameters.rope_type`",
            ),
            (
                r#""partial_rotary_factor": 0.001"#,
                "`partial_rotary_factor`",
            ),
        ] {
            let text = format!(r#"{{"architectures": ["Qwen3_5ForCausalLM"], {edit}}}"#);
            let e = hf_program(text.as_bytes(), &opts()).unwrap_err();
            assert!(e.contains(want), "{edit}: {e}");
        }
    }

    /// LoRA on every linear layer adds an update to each that
    /// `frugl export --merge-lora` finds and freezes every param of the
    /// program without LoRA.
    #[test]
    fn lora_adapts_the_linear_layers() {
        let base = compile(&hf_program(config(QWEN3_5_0_8B).as_bytes(), &opts()).unwrap());
        let count = |m: &frugl_front::Module| -> usize {
            m.graph.params.iter().map(|p| p.ty.elems()).sum()
        };
        // qkv (1024 to 6144) and out (2048 to 1024) in 18 layers, q (1024
        // to 4096), k and v (1024 to 512) and o (2048 to 1024) in 6 and
        // gate, up and down (1024 and 3584) in 24.
        let (delta, full) = (18 * (7168 + 3072), 6 * (5120 + 2 * 1536 + 3072));
        for (targets, sizes, updates) in [
            ("all", delta + full + 24 * 3 * 4608, 18 * 2 + 6 * 4 + 24 * 3),
            ("q,v", 18 * 7168 + 6 * (5120 + 1536), 18 + 6 * 2),
        ] {
            let lora = Some(Lora::new(8, Lora::targets(targets).unwrap()));
            let o = NewOptions { lora, ..opts() };
            let src = hf_program(config(QWEN3_5_0_8B).as_bytes(), &o).unwrap();
            let m = compile(&src);
            assert_eq!(count(&m), count(&base) + 8 * sizes);
            // The header wraps between words.
            let header = src.replace("\n//", "");
            assert!(header.contains(&format!("adds {} params", grouped(8 * sizes as u64))));
            let names: Vec<&str> = base.graph.params.iter().map(|p| p.name.as_str()).collect();
            assert_eq!(m.train.as_ref().unwrap().frozen, names);
            assert_eq!(crate::lora::updates(&m.graph).unwrap().len(), updates);
        }
    }
}

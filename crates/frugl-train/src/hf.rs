//! `frugl new`: a training program for a Hugging Face model, written from
//! the model's `config.json`.
//!
//! The program is that of `tests/models/smollm2.frugl` with the sizes of the
//! config. It covers the Llama family as transformers computes it:
//! `LlamaForCausalLM`, `MistralForCausalLM`, `Qwen2ForCausalLM`, which
//! adds biases to the query, key and value projections, and
//! `Qwen3ForCausalLM`, which applies RMSNorm to each query and key head
//! before RoPE, `Qwen3MoeForCausalLM`, whose layers have a mixture of
//! experts for an MLP, and `Qwen2MoeForCausalLM`, whose mixtures also have a
//! shared expert that every token goes through. `NanbeigeForCausalLM` runs
//! its layers more than once with the same weights. [`granite`] has the
//! multipliers of `GraniteForCausalLM`, [`smollm3`] the layers without RoPE
//! of `SmolLM3ForCausalLM` and [`olmo2`] the layers of `Olmo2ForCausalLM`, whose
//! norms are at other places. Heads may be wider than the
//! hidden size over the heads, as a config's `head_dim` says. RoPE may be
//! scaled as Llama 3 scales it. [`kinds`] gives each kind of layer of
//! `Olmo3ForCausalLM` and `AionInstructForCausalLM` its own window and RoPE, also
//! with YaRN. A config that asks for anything else, such as another RoPE scaling, is
//! refused with the field that asks for it, so that a program never
//! computes a different model than transformers does. `Gemma3ForCausalLM`
//! has a program of its own, written by [`gemma3`], and so do
//! `Gemma4ForCausalLM`, written by [`gemma4`], and `Qwen3_5ForCausalLM`,
//! `Qwen3_5MoeForCausalLM` and `Qwen4MoeForCausalLM`, written by
//! [`qwen3_5`]. [`multimodal`] takes the
//! same text models out of a model that also reads pictures or sound, whatever its
//! class is called. [`muse_glimmer`] writes the program
//! of the text model in `MuseGlimmerForConditionalGeneration`, [`inkling2`] that
//! of the one in `Inkling2LoopForConditionalGeneration`, [`gpt2`] that
//! of a `GPT2LMHeadModel`, [`lfm3`] that of an `Lfm3ForCausalLM` and [`dory2`]
//! that of a `Dory2ForCausalLM`, whose middle block runs several times.
//! [`nemotron_h`] writes that of a `NemotronHForCausalLM`, which mixes Mamba-2
//! layers with attention, [`mixture`] that of a `MiniCPM5MoEForCausalLM`, whose
//! experts are those of DeepSeek-V3, and [`zaya`] that of a `ZayaForCausalLM`, which
//! convolves its queries and keys. Any program may add LoRA to the linear layers that
//! [`Lora`] picks. In a mixture of experts those are the layers of the
//! attention: the experts and the router stay frozen.
//! [`gguf`] writes a trained Llama, Qwen2.5, Qwen3, Qwen3 MoE, Qwen 3.5 or
//! Gemma 3 as a GGUF file for llama.cpp, Ollama and LM Studio and reads a
//! Qwen 3.5 from one.

use crate::Weights;
use crate::json::Json;
use crate::quantized::{self, Reads};

mod dory2;
mod gemma3;
mod gemma4;
mod gguf;
mod gpt2;
mod granite;
mod inkling2;
mod kinds;
mod lfm3;
mod mistral5;
mod mixture;
mod multimodal;
mod muse_glimmer;
mod nemotron_h;
mod olmo2;
mod qwen3_5;
mod qwen3_5_vision;
mod smollm3;
mod zaya;

use kinds::{Kinds, Yarn};

pub(crate) use gemma4::unread_key;
pub(crate) use gguf::{
    Added, InGguf, Rounded, Small, gguf_rows, known_gguf, layers, open_gguf, write_adapter,
    write_gguf,
};
pub use gguf::{Kept, gguf_files, gguf_in, import_gguf, keep_norms, kept, store_as_gguf};
pub(crate) use gpt2::full_names;
pub(crate) use mistral5::is_mistral5;
pub(crate) use multimodal::{keep_text, other_part, text_name, whole_name};
pub use qwen3_5_vision::Vision;

/// The choices of `frugl new` that the config does not make.
#[derive(Clone, Debug)]
pub struct NewOptions {
    /// Rows in a batch, the program's `B`.
    pub batch: usize,
    /// Tokens in a row, the program's `T`.
    pub context: usize,
    /// The file name the program is written to, for the commands that
    /// its header shows.
    pub file: String,
    /// Whether the weights come in several safetensors files with an
    /// index, `model.safetensors.index.json`, as larger models do.
    pub sharded: bool,
    /// LoRA to add, if any. The program then trains only the LoRA params.
    pub lora: Option<Lora>,
    /// What the program trains on.
    pub tune: Tune,
}

/// What a program that `frugl new` writes trains on.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Tune {
    /// Tokens of text, from `train.bin` and `val.bin`.
    Text,
    /// Conversations, from `train.jsonl` and `val.jsonl`. The loss counts
    /// only the replies.
    Chat,
    /// GRPO on the prompts of `train.jsonl` and `val.jsonl`: `reward.py`
    /// scores a group of `B` replies to each, and the loss weights each
    /// reply by how much better it did than its group.
    Grpo,
}

/// LoRA for `frugl new` to add: a low-rank update to some linear layers of
/// each layer, `w` becoming `w + alpha / rank * b @ a`. The model's own
/// params are frozen, so only `a` and `b` train.
#[derive(Clone, PartialEq, Debug)]
pub struct Lora {
    /// The rank of each update.
    pub rank: usize,
    /// LoRA's alpha: each update is scaled by `alpha / rank`.
    pub alpha: f64,
    /// The linear layers to adapt, among q, k, v, o, gate, up and down, in
    /// that order, as [`Lora::targets`] reads them, and [`GATE`] after
    /// them. Those of an adapter may have [`HEAD`] too.
    pub targets: Vec<&'static str>,
    /// How the program says that the model's own params, which are frozen,
    /// are stored, such as q4 for QLoRA. With `None` it does not say, and
    /// they are stored in f16 on CUDA and in bf16 elsewhere.
    pub weights: Option<Weights>,
}

/// The linear layers of a layer that LoRA can adapt: the name of each, as
/// in the weight `{name}_w`, and the program's sizes of its input and
/// output.
const LINEAR: [(&str, &str, &str); 7] = [
    ("q", "C", "QC"),
    ("k", "C", "KC"),
    ("v", "C", "KC"),
    ("o", "QC", "C"),
    ("gate", "C", "H"),
    ("up", "C", "H"),
    ("down", "H", "C"),
];

/// The LM head, which the LoRA of an adapter may adapt too, in a model of the
/// Llama family whose head is not its embedding.
pub(crate) const HEAD: &str = "lm_head";

/// The linear layer that gates the output of a Gated DeltaNet. LoRA adapts it
/// only where it is named.
pub(crate) const GATE: &str = "z";

/// The linear layers of [`LINEAR`] that an expert of a mixture has.
const EXPERT: [&str; 3] = ["gate", "up", "down"];

impl Lora {
    /// LoRA of rank `rank` on `targets`, with alpha twice the rank, which
    /// is that of examples/lora and what `frugl new --lora` uses unless
    /// `--lora-alpha` is given.
    pub fn new(rank: usize, targets: Vec<&'static str>) -> Lora {
        Lora {
            rank,
            alpha: 2.0 * rank as f64,
            targets,
            weights: None,
        }
    }

    /// The linear layers that `list` names: `all`, or names among q, k, v,
    /// o, gate, up, down and z separated by commas. `all` leaves out z, which
    /// only Qwen 3.5 and Qwen 4 have.
    pub fn targets(list: &str) -> Result<Vec<&'static str>, String> {
        let mut names = LINEAR.map(|l| l.0).to_vec();
        if list == "all" {
            return Ok(names);
        }
        names.push(GATE);
        let given: Vec<&str> = list.split(',').map(str::trim).collect();
        if let Some(bad) = given.iter().find(|t| !names.contains(t)) {
            return Err(format!(
                "no linear layer `{bad}`: LoRA adapts q, k, v, o, gate, up and down, or \
                 all of them, and z in Qwen 3.5 and Qwen 4"
            ));
        }
        Ok(names.into_iter().filter(|t| given.contains(t)).collect())
    }

    fn check(&self) -> Result<(), String> {
        if self.rank == 0 || self.targets.is_empty() {
            return Err("LoRA needs a rank of at least 1 and a linear layer to adapt".into());
        }
        if !(self.alpha.is_finite() && self.alpha > 0.0) {
            return Err("LoRA's alpha must be a number above 0".into());
        }
        Ok(())
    }

    fn adapts(&self, t: &str) -> bool {
        self.targets.contains(&t)
    }

    /// What the header comment says about the LoRA of a model with
    /// `layers` layers, the sizes C, QC, KC and H of [`LINEAR`], `vocab` rows
    /// in its head and `experts` MLPs in each layer.
    fn note(&self, layers: u64, [c, qc, kc, h]: [u64; 4], vocab: u64, experts: u64) -> String {
        let size = |name| match name {
            "C" => c,
            "QC" => qc,
            "KC" => kc,
            _ => h,
        };
        let adapted = LINEAR.iter().filter(|l| self.adapts(l.0));
        let each = |t| if EXPERT.contains(t) { experts } else { 1 };
        let sizes: u64 = adapted.map(|(t, i, o)| each(t) * (size(i) + size(o))).sum();
        let head = if self.adapts(HEAD) { c + vocab } else { 0 };
        self.adds(layers * sizes + head)
    }

    /// As [`Lora::note`] for a model whose adapted layers have `sizes`
    /// inputs and outputs in all.
    fn adds(&self, sizes: u64) -> String {
        self.trains(sizes)
            + " `frugl export --merge-lora` adds the updates to the weights, so the tuned model \
               loads without LoRA."
    }

    /// As [`Lora::adds`] for a model that frugl does not export.
    fn trains(&self, sizes: u64) -> String {
        let names = match &self.targets[..] {
            [one] => one.to_string(),
            [rest @ .., last] => format!("{} and {last}", rest.join(", ")),
            [] => unreachable!(),
        };
        format!(
            " Rank-{} LoRA on {names} adds {} params, which train while the \
             model's own params stay frozen.",
            self.rank,
            grouped(self.rank as u64 * sizes)
        )
    }
}

/// `layers`, in order, as a list of indices for a tensor's name, such as
/// `0,2..5`.
fn list(layers: impl IntoIterator<Item = usize>) -> String {
    let mut runs: Vec<(usize, usize)> = Vec::new();
    for l in layers {
        match runs.last_mut() {
            Some((_, end)) if *end == l => *end += 1,
            _ => runs.push((l, l + 1)),
        }
    }
    let runs = runs.iter().map(|&(a, b)| match b - a {
        1 => a.to_string(),
        _ => format!("{a}..{b}"),
    });
    runs.collect::<Vec<_>>().join(",")
}

/// The name in the `architectures` of `config`, if it is one name.
fn architecture(config: &Json) -> Option<&str> {
    match config.get("architectures")? {
        Json::Arr(names) if names.len() == 1 => names[0].as_str(),
        _ => None,
    }
}

/// Refuses a config whose field `name`, which is `n`, is not a multiple of its
/// field `by`, which is `d`.
fn multiple(name: &str, n: u64, by: &str, d: u64) -> Result<(), String> {
    match n.is_multiple_of(d) {
        true => Ok(()),
        false => Err(format!("`{name}` {n} is not a multiple of `{by}` {d}")),
    }
}

fn heads_fit(heads: u64, kv_heads: u64) -> Result<(), String> {
    multiple(
        "num_attention_heads",
        heads,
        "num_key_value_heads",
        kv_heads,
    )
}

/// The LM head in the comment of a program.
fn lm_head(tied: bool) -> &'static str {
    match tied {
        true => "an LM head tied to the embedding",
        false => "a separate LM head",
    }
}

/// The LM head at the end of `return x @ `.
fn head_term(tied: bool) -> &'static str {
    match tied {
        true => "m.wte.T;               // tied LM head",
        false => "m.lm_head.T;",
    }
}

/// Refuses heads of `n` channels if RoPE cannot turn all of them. `what` starts
/// the message.
fn pairs(what: &str, n: u64) -> Result<(), String> {
    match n.is_multiple_of(2) {
        true => Ok(()),
        false => Err(format!(
            "{what} {n}. RoPE turns pairs of channels, so it needs an even number"
        )),
    }
}

/// The linear layer `t` of layer `l` on `x`, with its LoRA update if `adapters`,
/// as [`adapted_block`] takes them, have it.
fn adapted_linear(adapters: &[Adapted], t: &str, x: &str, l: &str) -> String {
    let update = match adapters.iter().any(|a| a.0 == t) {
        true => format!(" + lora({x}, m.{t}_lora_a[{l}], m.{t}_lora_b[{l}])"),
        false => String::new(),
    };
    format!("{x} @ m.{t}_w[{l}].T{update}")
}

/// The LoRA update of the linear layer `t` of layer `l` on `x`, as a term
/// to add to `x @ m.{t}_w[l].T`, if `lora` adapts `t`.
fn lora_term(lora: Option<&Lora>, t: &str, x: &str) -> String {
    match lora {
        Some(lora) if lora.adapts(t) => format!(" + lora({x}, m.{t}_lora_a[l], m.{t}_lora_b[l])"),
        _ => String::new(),
    }
}

/// The linear layer `t` of layer `l` on `x`, with its LoRA update if
/// `lora` adapts it.
fn linear(lora: Option<&Lora>, t: &str, x: &str) -> String {
    format!("{x} @ m.{t}_w[l].T{}", lora_term(lora, t, x))
}

/// The constants of `lora` and the empty line after all constants.
fn lora_consts(lora: Option<&Lora>) -> String {
    let consts = lora.map(|l| {
        format!(
            "const RANK = {};  const ALPHA = {:?};   // LoRA: each update is scaled by ALPHA / RANK\n",
            l.rank, l.alpha
        )
    });
    consts.unwrap_or_default() + "\n"
}

const SIGMOID_FN: &str = "fn sigmoid[..S](x: f32[..S]) -> f32[..S] {
  return 0.5 + 0.5 * tanh(0.5 * x);             // without exp overflow
}

";

const SILU_FN: &str = "fn silu[..S](x: f32[..S]) -> f32[..S] {
  return x * sigmoid(x);
}

";

const SOFTPLUS_FN: &str = "fn softplus[..S](x: f32[..S]) -> f32[..S] {
  return 0.5 * (x + abs(x)) + log(1.0 + exp(-abs(x)));  // slope 0.5 at 0
}

";

/// The function that computes a LoRA update.
const LORA_FN: &str = r#"
// The LoRA update x @ (b @ a).T * ALPHA / RANK, computed without the full
// matrix. b starts at zero, so training starts from the model's weights.
fn lora[..N, I, K, O](x: f32[..N, I], a: f32[K, I], b: f32[O, K]) -> f32[..N, O] {
  return (x @ a.T) @ b.T * (ALPHA / RANK);
}
"#;

/// The function that computes the LoRA updates of the experts of a mixture.
const EXPERT_LORA_FN: &str = r#"
// As `lora` for the experts that each token picked, each with an a and b of
// its own.
fn expert_lora[N, I, K, O](x: f32[B, T, N, 1, I], a: f32[B, T, TOPK, K, I], b: f32[B, T, TOPK, O, K]) -> f32[B, T, TOPK, 1, O] {
  return (x @ a.T) @ b.T * (ALPHA / RANK);
}
"#;

/// The linear layer `t` of the experts that each token picked in layer `l`
/// on `x`, with their LoRA updates if `lora` adapts it.
fn expert_linear(lora: Option<&Lora>, t: &str, x: &str) -> String {
    let update = match lora {
        Some(lora) if lora.adapts(t) => {
            format!(" + expert_lora({x}, m.{t}_lora_a[l][idx], m.{t}_lora_b[l][idx])")
        }
        _ => String::new(),
    };
    format!("{x} @ m.{t}_w[l][idx].T{update}")
}

/// A param: its name, its type, its initializer and the tensor it reads.
type Param<'a> = (&'a str, &'a str, &'a str, String);

/// The params in the lines of `text`, each `name | type | initializer | tensor`,
/// where `std` is `normal(0.02)`. A tensor with `{}` in its name is one for each
/// layer.
fn table(text: &str) -> Vec<Param<'_>> {
    let rows = text.lines().filter(|l| !l.is_empty());
    rows.map(|row| {
        let cells: Vec<&str> = row.split('|').map(str::trim).collect();
        let [name, ty, init, tensor] = cells[..] else {
            panic!("a param has four cells, not `{row}`");
        };
        let init = if init == "std" { "normal(0.02)" } else { init };
        (name, ty, init, format!("\"{tensor}\""))
    })
    .collect()
}

/// `params` where a tensor with `{word}` in its name is one for each layer of
/// the list that `lists` has for the word.
fn on_layers<'a>(mut params: Vec<Param<'a>>, lists: &[(&str, &str)]) -> Vec<Param<'a>> {
    for (_, _, _, tensor) in &mut params {
        for (word, list) in lists {
            *tensor = tensor.replace(&format!("{{{word}}}"), &format!("{{{list}}}"));
        }
    }
    params
}

/// The model block of `m`: `params` and then the LoRA params of `lora`, which the
/// weights do not hold. A mixture of experts has those of an MLP for each
/// expert.
fn model_block(m: &str, params: &[Param], lora: Option<&Lora>, moe: bool) -> String {
    let of = |t| {
        if moe && EXPERT.contains(t) {
            "L, E"
        } else {
            "L"
        }
    };
    let adapted = (LINEAR.iter())
        .filter(|l| lora.is_some_and(|x| x.adapts(l.0)))
        .map(|(t, i, o)| (*t, of(t), *i, *o));
    let head = lora
        .filter(|l| l.adapts(HEAD))
        .map(|_| (HEAD, "", "C", "V"));
    adapted_block(m, params, &adapted.chain(head).collect::<Vec<_>>())
}

/// A linear layer that LoRA adapts: its name, the program's number of them,
/// empty for a layer that the model has once, and their sizes of input and
/// output.
type Adapted = (&'static str, &'static str, &'static str, &'static str);

/// As [`model_block`] with LoRA on the linear layers `adapted`.
fn adapted_block(m: &str, params: &[Param], adapted: &[Adapted]) -> String {
    let mut adapters = Vec::new();
    for (t, l, i, o) in adapted {
        let l = if l.is_empty() { "" } else { &format!("{l}, ") };
        adapters.push((
            format!("{t}_lora_a"),
            format!("f32[{l}RANK, {i}]"),
            "normal(0.02)",
        ));
        adapters.push((format!("{t}_lora_b"), format!("f32[{l}{o}, RANK]"), "zeros"));
    }
    let names = params.iter().map(|p| p.0.len());
    let wn = names
        .chain(adapters.iter().map(|a| a.0.len()))
        .max()
        .unwrap()
        + 1;
    let wt = params.iter().map(|p| p.1.len()).max().unwrap();
    let wi = params.iter().map(|p| p.2.len()).max().unwrap();
    let mut s = format!("model {m} {{\n");
    for (name, ty, init, from) in params {
        let name = format!("{name}:");
        s += &format!("  param {name:wn$} {ty:wt$} = {init:wi$} from {from};\n");
    }
    if !adapters.is_empty() {
        s += "  // LoRA: not in the weights, so these start from their init.\n";
        let wt = adapters.iter().map(|a| a.1.len()).max().unwrap();
        for (name, ty, init) in &adapters {
            let name = format!("{name}:");
            s += &format!("  param {name:wn$} {ty:wt$} = {init};\n");
        }
    }
    s += "}\n";
    s
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Arch {
    Llama,
    Mistral,
    Qwen2,
    Qwen3,
    Qwen3Moe,
    Qwen2Moe,
    Nanbeige,
    Granite,
    SmolLm3,
    Olmo2,
    Olmo3,
    Aion,
    MiniCpm5Moe,
}

impl Arch {
    const ALL: [(&str, &str, Arch); 14] = [
        ("LlamaForCausalLM", "Llama", Arch::Llama),
        ("MistralForCausalLM", "Mistral", Arch::Mistral),
        ("Qwen2ForCausalLM", "Qwen2", Arch::Qwen2),
        ("Qwen3ForCausalLM", "Qwen3", Arch::Qwen3),
        ("Qwen3MoeForCausalLM", "Qwen3Moe", Arch::Qwen3Moe),
        ("Qwen2MoeForCausalLM", "Qwen2Moe", Arch::Qwen2Moe),
        ("NanbeigeForCausalLM", "Nanbeige", Arch::Nanbeige),
        ("GraniteForCausalLM", "Granite", Arch::Granite),
        ("SmolLM3ForCausalLM", "SmolLM3", Arch::SmolLm3),
        ("Olmo2ForCausalLM", "Olmo2", Arch::Olmo2),
        ("Olmo3ForCausalLM", "Olmo3", Arch::Olmo3),
        ("AionInstructForCausalLM", "Aion", Arch::Aion),
        // Its page and transformers write it in two ways.
        ("MiniCPM5MoEForCausalLM", "MiniCpm5Moe", Arch::MiniCpm5Moe),
        ("MiniCPM5MoeForCausalLM", "MiniCpm5Moe", Arch::MiniCpm5Moe),
    ];

    fn hf_name(self) -> &'static str {
        Self::ALL.iter().find(|a| a.2 == self).unwrap().0
    }

    fn model_name(self) -> &'static str {
        Self::ALL.iter().find(|a| a.2 == self).unwrap().1
    }
}

/// What the program needs from a config.
#[derive(Debug)]
struct Config {
    arch: Arch,
    vocab: u64,
    hidden: u64,
    layers: u64,
    /// How many times a token goes through all layers and the last norm, with
    /// the same weights: `num_loops` of a Nanbeige.
    loops: u64,
    heads: u64,
    kv_heads: u64,
    /// Channels of a head: `head_dim`, or `hidden_size` over the heads.
    head: u64,
    /// Channels inside the MLP, or inside each expert of a mixture.
    mlp: u64,
    /// The mixture of experts that each layer has for an MLP, if any.
    moe: Option<Moe>,
    /// The mixture of experts of a model that builds it as DeepSeek does.
    mixture: Option<mixture::Mixture>,
    theta: f64,
    /// RoPE scaling with `rope_type` llama3, if the config asks for it.
    llama3: Option<Llama3Rope>,
    /// RoPE scaling with `rope_type` yarn, if the config asks for it.
    yarn: Option<Yarn>,
    /// The layers of a model of which some have a sliding window.
    kinds: Option<Kinds>,
    eps: f64,
    tied: bool,
    /// The tokens of its sliding window, if it has one.
    window: Option<u64>,
    /// Those of a Granite.
    multipliers: Option<granite::Multipliers>,
    /// Which layers of a SmolLM3 have no RoPE.
    no_rope: Option<u64>,
}

/// A mixture of experts as transformers' `Qwen3MoeSparseMoeBlock` computes
/// it: a router gives each token a probability for each expert, a softmax
/// of one logit each. The token goes through the `top` most likely
/// experts, and their outputs are added, each times its probability.
/// `Qwen2MoeSparseMoeBlock` adds a shared expert.
#[derive(Clone, Copy, PartialEq, Debug)]
struct Moe {
    /// Experts of a layer: `num_experts`.
    experts: u64,
    /// Experts that a token goes through: `num_experts_per_tok`.
    top: u64,
    /// Whether the probabilities of those experts are scaled to add up to
    /// 1: `norm_topk_prob`.
    norm: bool,
    /// The channels inside the shared expert, `shared_expert_intermediate_size`,
    /// if the mixture has one. Every token goes through it, and a gate of
    /// its own scales its output by a sigmoid.
    shared: Option<u64>,
    /// Whether the weights hold the experts of a layer in one tensor for
    /// the gate and up projections and one for the down projection, as
    /// those of Qwen 3.5 do, rather than one tensor for each expert.
    joined: bool,
}

/// The `sliding_window` and the `rope_theta` of an Aion config that gives none.
const AION_WINDOWS: (u64, f64) = (2048, 32_000.0);

/// The fields of a `rope_type` llama3 RoPE scaling. transformers'
/// `_compute_llama3_parameters` divides the frequency of a pair by
/// `factor` where its wavelength is above `old / low`, keeps it where the
/// wavelength is below `old / high` and blends the two between them.
#[derive(Clone, Copy, PartialEq, Debug)]
struct Llama3Rope {
    factor: f64,
    low: f64,
    high: f64,
    old: f64,
}

/// Checks what every program needs of `o`.
fn check_size(o: &NewOptions) -> Result<(), String> {
    if o.batch == 0 || o.context == 0 {
        return Err("the batch and the context need at least 1 token".into());
    }
    o.lora.as_ref().map_or(Ok(()), Lora::check)
}

/// The program for the model of `config`, the bytes of a `config.json`.
pub fn hf_program(config: &[u8], o: &NewOptions) -> Result<String, String> {
    check_size(o)?;
    let j = Json::parse(config)?;
    if let Some((arch, text)) = multimodal::text_model(&j)? {
        let note = comment(&format!(
            "The config.json is that of a {arch}, which also reads images. This \
             program is its text model. frugl skips the tensors of the other parts."
        ));
        let word = multimodal::unseen(&arch).map_or(String::new(), |w| comment(&w));
        let note = note + &word;
        return Ok(format!("{note}//\n{}", text_program(&text, o)?));
    }
    text_program(&j, o)
}

/// What to tell before the model of `config` runs if it is a multimodal one whose
/// class frugl's tests have not compared with its own code.
pub fn hf_unseen(config: &[u8]) -> Option<String> {
    let model = multimodal::text_model(&Json::parse(config).ok()?).ok()??;
    multimodal::unseen(&model.0)
}

const ONLY_QWEN3_5: &str =
    "frugl reads pictures only with the models of Qwen 3.5 for now, such as Qwen/Qwen3.5-0.8B";

/// As [`hf_program`] for the text model of a model that reads pictures. The
/// program takes the vectors of a picture in the place of the embeddings of
/// its image tokens, and the time, height and width of each token.
pub fn hf_image_program(config: &[u8], o: &NewOptions) -> Result<String, String> {
    check_size(o)?;
    let j = Json::parse(config)?;
    match multimodal::text_model(&j)? {
        // Another class around the same text model reads its pictures in its own way.
        Some((arch, text)) if arch.starts_with("Qwen") && qwen3_5::is_qwen3_5(&text) => {
            let note = comment(&format!(
                "The config.json is that of a {arch}. This program is its text model, \
                 which reads the vectors that the vision model gives for a picture."
            ));
            let program = qwen3_5::image_program(&j, &text, o)?;
            Ok(format!("{note}//\n{program}"))
        }
        _ => Err(ONLY_QWEN3_5.into()),
    }
}

/// The field of a config with the fields that differ in single layers, by the
/// number of the layer.
const PER_LAYER: &str = "per_layer_config";

/// A model family with a file of its own: whether a config is one of its, the
/// writer of its program, the longest context of a config that gives none and
/// whether its MLP is a mixture of experts. Those of Gemma 4 are next to an MLP.
type Family = (
    fn(&Json) -> bool,
    fn(&Json, &NewOptions) -> Result<String, String>,
    u64,
    fn(&Json) -> bool,
);

const FAMILIES: [Family; 11] = [
    (
        gemma4::is_gemma4,
        gemma4::program,
        gemma4::POSITIONS,
        |_| false,
    ),
    (
        gemma3::is_gemma3,
        gemma3::program,
        gemma3::POSITIONS,
        |_| false,
    ),
    (
        qwen3_5::is_qwen3_5,
        qwen3_5::program,
        qwen3_5::POSITIONS,
        qwen3_5::has_experts,
    ),
    (
        muse_glimmer::is_muse_glimmer,
        muse_glimmer::program,
        muse_glimmer::LONGEST,
        |_| false,
    ),
    (
        inkling2::is_inkling2,
        inkling2::program,
        inkling2::POSITIONS,
        |_| true,
    ),
    (gpt2::is_gpt2, gpt2::program, gpt2::POSITIONS, |_| false),
    (lfm3::is_lfm3, lfm3::program, lfm3::POSITIONS, |_| false),
    (dory2::is_dory2, dory2::program, dory2::POSITIONS, |_| false),
    (
        nemotron_h::is_nemotron_h,
        nemotron_h::program,
        nemotron_h::POSITIONS,
        nemotron_h::has_experts,
    ),
    (zaya::is_zaya, zaya::program, zaya::POSITIONS, |_| true),
    (
        mistral5::is_mistral5,
        mistral5::program,
        mistral5::POSITIONS,
        |_| true,
    ),
];

/// The family of `config`, or `None` for a model like Llama.
fn family(config: &Json) -> Option<&'static Family> {
    FAMILIES.iter().find(|f| f.0(config))
}

/// The program for the text model of `config`.
fn text_program(config: &Json, o: &NewOptions) -> Result<String, String> {
    if o.lora.as_ref().is_some_and(|l| l.adapts(GATE)) && !qwen3_5::is_qwen3_5(config) {
        return Err(
            "only Qwen 3.5 and Qwen 4 have the linear layer `z`. Leave it out of --lora-targets"
                .into(),
        );
    }
    let head = o.lora.as_ref().is_some_and(|l| l.adapts(HEAD));
    if head && !read(config).is_ok_and(|c| !c.tied) {
        return Err(
            "the adapter has LoRA on the LM head. frugl runs that only on a Llama, Mistral, \
             Granite, OLMo 2 or Qwen model up to Qwen3 whose head is not its embedding, such as \
             Qwen/Qwen3-8B. Train the adapter with lm_head left out of target_modules"
                .into(),
        );
    }
    let own = matches!(config.get(PER_LAYER), Some(Json::Obj(own)) if !own.is_empty());
    if own && !gemma4::is_gemma4(config) {
        return Err(refused(PER_LAYER, "gives some layers fields of their own"));
    }
    if let Some((_, program, ..)) = family(config) {
        return program(config, o);
    }
    let c = read(config)?;
    // A window as long as the context changes nothing: every query sees every
    // earlier key either way.
    if let Some(w) = c.window.filter(|&w| w < o.context as u64) {
        let why = format!("is {w}, shorter than the context of {} tokens", o.context);
        return Err(refused("sliding_window", &why));
    }
    match &c.mixture {
        Some(x) => mixture::program(&c, x, o),
        None => Ok(program(&c, o)),
    }
}

/// The longest context of the model of `config`, the bytes of a
/// `config.json`: its `max_position_embeddings`, or the sliding window of a
/// Llama-family model if that is shorter, since [`hf_program`] takes no
/// longer context there. Gemma 3 and Gemma 4 mask their window. Their
/// longest context and that of Qwen 3.5 and Qwen 4 have a default. That of
/// Muse Glimmer is the longest that was checked. `None` if the config gives
/// neither.
pub fn hf_longest(config: &[u8]) -> Result<Option<usize>, String> {
    let j = text_config(config)?;
    let (window, default) = match family(&j) {
        _ if muse_glimmer::is_muse_glimmer(&j) => (Some(muse_glimmer::LONGEST), None),
        Some(_) if mistral5::is_mistral5(&j) => (mistral5::longest(&j), None),
        Some((_, _, positions, _)) => (None, Some(*positions)),
        None => (read(&j)?.window, None),
    };
    let field = match (gpt2::is_gpt2(&j), j.get("model_max_length")) {
        (true, _) => "n_positions",
        (_, Some(_)) if inkling2::is_inkling2(&j) => "model_max_length",
        _ => "max_position_embeddings",
    };
    let positions = match j.get(field) {
        None => default,
        Some(n) => n.as_u64().filter(|&n| n > 0),
    };
    Ok([positions, window]
        .into_iter()
        .flatten()
        .min()
        .map(|n| n as usize))
}

/// The linear layers that LoRA adapts in the model of `config`, the bytes
/// of a `config.json`, when none are named: all of them, or those of the
/// attention in a mixture of experts, where an update for each expert takes
/// much more memory.
pub fn hf_lora_targets(config: &[u8]) -> Vec<&'static str> {
    if text_config(config).is_ok_and(|j| gpt2::is_gpt2(&j)) {
        return gpt2::TARGETS.to_vec();
    }
    let moe = hf_is_mixture(config);
    let all = LINEAR.iter().map(|l| l.0);
    all.filter(|t| !(moe && EXPERT.contains(t))).collect()
}

/// Whether the model of `config`, the bytes of a `config.json`, has a mixture
/// of experts for an MLP.
pub fn hf_is_mixture(config: &[u8]) -> bool {
    text_config(config).is_ok_and(|j| match family(&j) {
        Some((.., has_experts)) => has_experts(&j),
        None => read(&j).is_ok_and(|c| c.moe.is_some() || c.mixture.is_some()),
    })
}

/// The config of the model in `config`, the bytes of a `config.json`, or
/// that of its text model if it is multimodal.
fn text_config(config: &[u8]) -> Result<Json, String> {
    let j = Json::parse(config)?;
    Ok(multimodal::text_model(&j)?.map_or(j, |(_, text)| text))
}

/// The `config.json` that the text model in `config`, the bytes of a
/// multimodal model's, has on its own, or `None` for any other config and
/// for a text model that transformers has no class for, such as that of
/// Muse Glimmer. It goes with the weights that frugl writes, which are the
/// text model's.
pub fn hf_text_config(config: &[u8]) -> Result<Option<String>, String> {
    let text = multimodal::text_model(&Json::parse(config)?)?.map(|(_, text)| text);
    let alone = text.filter(|text| text.get("architectures").is_some());
    Ok(alone.map(|text| text.tojson() + "\n"))
}

/// `config`, the bytes of a `config.json`, for weights that are floats, or
/// `None` if it does not say that they are quantized.
pub fn hf_config_of_floats(config: &[u8]) -> Result<Option<String>, String> {
    let mut j = Json::parse(config)?;
    if !QUANTIZED.iter().any(|f| j.get(f).is_some()) {
        return Ok(None);
    }
    if let Json::Obj(members) = &mut j {
        members.retain(|m| !QUANTIZED.contains(&m.0.as_str()));
    }
    Ok(Some(j.tojson() + "\n"))
}

/// The `config.json` for the weights of the program `src`, which `frugl new`
/// wrote from `config`, if the program now runs the layers of a looped model
/// another number of times. `None` if `config` is right as it is.
pub fn hf_config_of(config: &[u8], src: &str) -> Result<Option<String>, String> {
    use frugl_front::{ExprKind, Item};
    let mut j = Json::parse(config)?;
    let nanbeige = architecture(&j) == Some("NanbeigeForCausalLM");
    let (name, field, default) = match (dory2::is_dory2(&j), nanbeige) {
        (true, _) => ("K", "n_recurrent_loops", Some(dory2::LOOPS)),
        (_, true) => ("LOOPS", "num_loops", None),
        _ => return Ok(None),
    };
    let set = j.get(field).and_then(Json::as_u64).or(default);
    let program = frugl_front::parse(src).map_err(|e| e.message)?;
    let value = program.items.into_iter().find_map(|i| match i {
        Item::Const(c) if c.name.name == name => Some(c.value.kind),
        _ => None,
    });
    let loops = match value {
        Some(ExprKind::Int(n)) => n as u64,
        // `frugl new` writes no constant for one loop of a Nanbeige.
        None if nanbeige && set == Some(1) => return Ok(None),
        _ => {
            return Err(format!(
                "write the number of loops in the program as one number, such as \
                 `const {name} = 2;`, since it goes into `{field}` of config.json"
            ));
        }
    };
    if set == Some(loops) {
        return Ok(None);
    }
    if let Json::Obj(members) = &mut j {
        members.retain(|m| m.0 != field);
        members.push((field.into(), Json::Num(loops.to_string())));
    }
    Ok(Some(j.tojson() + "\n"))
}

/// The positive whole number `v` of the config's field `name`. The limits are
/// far above any model, so that one which is only too large for a computer
/// is told so. The products of numbers within them fit in 64 bits.
fn count_of(name: &str, v: &Json) -> Result<u64, String> {
    let n = (v.as_u64().filter(|&n| n > 0))
        .ok_or_else(|| format!("`{name}` is not a positive whole number"))?;
    let most = match name {
        // None is part of a product.
        "sliding_window" | "image_token_id" | "log_scaling_n_floor" => u64::MAX,
        "indexer_budget" => 1 << 32,
        _ if name.starts_with("vocab_size") => 1 << 32,
        "n_inner" => 1 << 22,
        "n_embd" | "n_positions" => 1 << 20,
        "num_position_embeddings" | "ple_embed_dim" => 1 << 20,
        _ if name.contains("intermediate_size") => 1 << 22,
        _ if name.contains("_size") => 1 << 20,
        _ => 1 << 10,
    };
    if n > most {
        return Err(format!("`{name}` is {n} and frugl reads at most {most}"));
    }
    Ok(n)
}

/// Whether [`hf_program`] has a program for the architecture of `config`.
pub fn hf_knows(config: &[u8]) -> bool {
    let Ok(j) = Json::parse(config) else {
        return false;
    };
    // The text model of a model that also reads images is one of these.
    if !matches!(multimodal::text_model(&j), Ok(None))
        || gemma3::is_gemma3(&j)
        || gemma4::is_gemma4(&j)
        || qwen3_5::is_qwen3_5(&j)
        || muse_glimmer::is_muse_glimmer(&j)
        || dory2::is_dory2(&j)
        || nemotron_h::is_nemotron_h(&j)
        || zaya::is_zaya(&j)
        || mistral5::is_mistral5(&j)
    {
        return true;
    }
    let Some(Json::Arr(names)) = j.get("architectures") else {
        return false;
    };
    let mut known = Arch::ALL
        .iter()
        .map(|a| a.0)
        .chain(["GPT2LMHeadModel", "Lfm3ForCausalLM"]);
    known.any(|a| names.iter().any(|n| n.as_str() == Some(a)))
}

fn read(j: &Json) -> Result<Config, String> {
    if !matches!(j, Json::Obj(_)) {
        return Err("a config.json holds a JSON object".into());
    }
    let names = match j.get("architectures") {
        Some(Json::Arr(a)) => a.iter().filter_map(Json::as_str).collect::<Vec<_>>(),
        _ => Vec::new(),
    };
    let supported = "frugl new supports LlamaForCausalLM, MistralForCausalLM, Qwen2ForCausalLM, \
                     Qwen3ForCausalLM, Qwen3MoeForCausalLM, Qwen2MoeForCausalLM, \
                     NanbeigeForCausalLM, GraniteForCausalLM, SmolLM3ForCausalLM, Olmo2ForCausalLM, \
                     Olmo3ForCausalLM, AionInstructForCausalLM, MiniCPM5MoEForCausalLM, \
                     Lfm3ForCausalLM, Dory2ForCausalLM, NemotronHForCausalLM, ZayaForCausalLM, \
                     GPT2LMHeadModel, \
                     Gemma3ForCausalLM, Gemma4ForCausalLM, Qwen3_5ForCausalLM, \
                     Qwen3_5MoeForCausalLM, Qwen4MoeForCausalLM, \
                     MuseGlimmerForConditionalGeneration, Inkling2LoopForConditionalGeneration \
                     and any ForConditionalGeneration whose `language_model` is one of these";
    let arch = match names[..] {
        [] => return Err(format!("the config has no `architectures`. {supported}")),
        [name] => Arch::ALL
            .iter()
            .find(|a| a.0 == name)
            .map(|a| a.2)
            .ok_or_else(|| format!("`architectures` is {name}. {} {supported}", nearest(j)))?,
        _ => {
            return Err(format!(
                "`architectures` names {}, not one model. {supported}",
                names.join(", ")
            ));
        }
    };
    let count = |name: &str| -> Result<u64, String> {
        match j.get(name) {
            None => Err(format!("the config has no `{name}`")),
            Some(v) => count_of(name, v),
        }
    };
    let number = |obj: &Json, name: &str| -> Result<Option<f64>, String> {
        match obj.get(name) {
            None => Ok(None),
            Some(v) => v
                .as_f64()
                .filter(|x| x.is_finite())
                .map(Some)
                .ok_or_else(|| format!("`{name}` is not a number")),
        }
    };
    let flag = |name: &str| gemma3::flag(j, name, false);

    let (vocab, hidden, layers, heads) = (
        count("vocab_size")?,
        count("hidden_size")?,
        count("num_hidden_layers")?,
        count("num_attention_heads")?,
    );
    // Every layer of the mixture-of-experts models that the program
    // covers has experts, so none has an MLP of `intermediate_size`.
    let moe = match arch {
        Arch::Qwen3Moe | Arch::Qwen2Moe => {
            // transformers 5 saves the number of experts of a Qwen3Moe
            // under another name.
            let experts = match (j.get("num_experts"), j.get("num_local_experts")) {
                (None, Some(_)) => count("num_local_experts")?,
                _ => count("num_experts")?,
            };
            let top = count("num_experts_per_tok")?;
            if top > experts {
                return Err(format!(
                    "`num_experts_per_tok` {top} is more than `num_experts` {experts}"
                ));
            }
            if j.get("decoder_sparse_step").is_some() && count("decoder_sparse_step")? != 1 {
                return Err(refused("decoder_sparse_step", "is not 1"));
            }
            if matches!(j.get("mlp_only_layers"), Some(l) if *l != Json::Arr(Vec::new())) {
                return Err(refused("mlp_only_layers", "is not empty"));
            }
            let shared = match arch {
                Arch::Qwen2Moe => Some(count("shared_expert_intermediate_size")?),
                _ => None,
            };
            Some(Moe {
                experts,
                top,
                norm: flag("norm_topk_prob")?,
                shared,
                joined: false,
            })
        }
        _ => None,
    };
    let mixture = match arch {
        Arch::MiniCpm5Moe => Some(mixture::read(j, layers)?),
        _ => None,
    };
    let mlp = count(match moe {
        _ if mixture.is_some() => "moe_intermediate_size",
        Some(_) => "moe_intermediate_size",
        None => "intermediate_size",
    })?;
    // transformers gives each head a key/value head when the config does
    // not say otherwise.
    let kv_heads = match j.get("num_key_value_heads") {
        None if arch == Arch::SmolLm3 => smollm3::KV_HEADS,
        None if arch == Arch::MiniCpm5Moe => 2,
        None => heads,
        Some(_) => count("num_key_value_heads")?,
    };
    heads_fit(heads, kv_heads)?;
    // transformers takes `head_dim` when the config gives one, as Qwen3
    // does, and `hidden_size` over the heads otherwise.
    let head = match j.get("head_dim") {
        Some(_) => count("head_dim")?,
        None if arch == Arch::MiniCpm5Moe => 128,
        None => {
            multiple("hidden_size", hidden, "num_attention_heads", heads)?;
            hidden / heads
        }
    };
    if head % 2 != 0 {
        return Err(format!(
            "the heads have {head} channels. RoPE turns pairs of channels, so it needs an even number"
        ));
    }
    gemma3::only(j, "hidden_act", "silu")?;
    // RoPE over the whole head with base rope_theta, plain or scaled as
    // Llama 3 scales it. Newer configs give the base and the kind in
    // `rope_parameters`.
    let mut theta = number(j, "rope_theta")?;
    let usual = match arch {
        Arch::SmolLm3 => smollm3::THETA,
        Arch::MiniCpm5Moe => 5_000_000.0,
        _ => 10000.0,
    };
    let (mut kinds, mut own) = (None, None);
    if let Some((default, pattern)) = match arch {
        Arch::Olmo3 => Some((olmo2::WINDOWS, true)),
        Arch::Aion => Some((AION_WINDOWS, false)),
        _ => None,
    } {
        let (k, rope) = kinds::read(j, layers, default, pattern)?;
        (kinds, own) = (Some(k), Some(rope));
    }
    // The fields of Llama 3's scaling or of YaRN.
    let rope_kind = |field: &str, v: &Json, theta: Option<f64>| {
        let kind = v.get("rope_type").or_else(|| v.get("type"));
        // transformers takes the first context of the whole config over the one in `v`.
        let first = "original_max_position_embeddings";
        if let (Some(all), Some(own)) = (number(j, first)?, number(v, first)?)
            && all != own
        {
            return Err(refused(
                &format!("{field}.{first}"),
                &format!("is not `{first}`"),
            ));
        }
        if number(v, "partial_rotary_factor")?.is_some_and(|f| f != 1.0) {
            let at = format!("{field}.partial_rotary_factor");
            return Err(refused(&at, "is not 1"));
        }
        match kind.map(Json::as_str) {
            None | Some(Some("default")) => Ok((None, None)),
            Some(Some("llama3")) => llama3_rope(field, v).map(|r| (Some(r), None)),
            Some(Some("yarn")) => {
                let theta = theta.filter(|t| *t > 1.0).unwrap_or(usual);
                Yarn::read(field, v, head, theta).map(|y| (None, Some(y)))
            }
            Some(Some(k)) => Err(refused(&format!("{field}.rope_type"), &format!("is {k}"))),
            Some(None) => Err(refused(&format!("{field}.rope_type"), "is not a name")),
        }
    };
    let mut scaling = (None, None);
    if let Some(p) = own.as_ref().or(j.get("rope_parameters")) {
        let Json::Obj(members) = p else {
            return Err(refused("rope_parameters", "is not an object"));
        };
        if let Some((k, _)) = members.iter().find(|m| matches!(m.1, Json::Obj(_))) {
            return Err(refused(
                &format!("rope_parameters.{k}"),
                "gives RoPE for some layers",
            ));
        }
        theta = number(p, "rope_theta")?.or(theta);
        scaling = rope_kind("rope_parameters", p, theta)?;
    }
    // transformers takes `rope_scaling` over `rope_parameters` unless it
    // is null. Both must then give the same RoPE.
    let given = j.get("rope_scaling").filter(|_| kinds.is_none());
    if let Some(s) = given.filter(|s| **s != Json::Null) {
        let base = number(s, "rope_theta")?.or(number(j, "rope_theta")?);
        let given = rope_kind("rope_scaling", s, base)?;
        let same = given == scaling && base.unwrap_or(usual) == theta.unwrap_or(usual);
        if j.get("rope_parameters").is_some() && !same {
            return Err(refused("rope_scaling", "differs from `rope_parameters`"));
        }
        (theta, scaling) = (base, given);
    }
    if number(j, "partial_rotary_factor")?.is_some_and(|f| f != 1.0) {
        return Err(refused("partial_rotary_factor", "is not 1"));
    }
    let theta = theta.unwrap_or(usual);
    if theta <= 1.0 {
        return Err(refused("rope_theta", "is not above 1"));
    }
    if arch != Arch::Qwen2 && flag("attention_bias")? {
        return Err(refused("attention_bias", "is true"));
    }
    // Qwen2-MoE has biases on the query, key and value projections unless
    // `qkv_bias` says otherwise.
    if arch == Arch::Qwen2Moe && j.get("qkv_bias").is_some() && !flag("qkv_bias")? {
        return Err(refused("qkv_bias", "is false"));
    }
    gemma3::fixed(j, "mlp_bias", false)?;
    if number(j, "attention_dropout")?.is_some_and(|p| p != 0.0) {
        return Err(refused("attention_dropout", "is not 0"));
    }
    // MLX names the experts of a mixture in another way.
    let reads = match arch {
        Arch::Qwen3Moe | Arch::Qwen2Moe | Arch::MiniCpm5Moe => Reads::Floats,
        _ => Reads::FloatsAndMlx,
    };
    readable_weights(j, |v| quantized::known(reads, v))?;
    let sliding = match arch {
        Arch::Llama | Arch::Nanbeige | Arch::Granite | Arch::Olmo2 => false,
        // The program applies the window.
        Arch::Olmo3 | Arch::Aion => false,
        Arch::MiniCpm5Moe => false,
        Arch::Mistral => true,
        Arch::Qwen2 | Arch::Qwen3 | Arch::Qwen3Moe | Arch::Qwen2Moe | Arch::SmolLm3 => {
            let layer_types = match j.get("layer_types") {
                Some(Json::Arr(a)) => a.iter().any(|t| t.as_str() == Some("sliding_attention")),
                _ => false,
            };
            flag("use_sliding_window")? || layer_types
        }
    };
    let window = match j.get("sliding_window").filter(|_| sliding) {
        None => None,
        Some(w) => match w.as_u64() {
            None => return Err(refused("sliding_window", "is not a whole number")),
            w => w,
        },
    };
    let eps = number(j, "rms_norm_eps")?.unwrap_or(match arch {
        Arch::Olmo2 | Arch::Olmo3 => olmo2::EPS,
        _ => 1e-6,
    });
    if eps <= 0.0 {
        return Err(refused("rms_norm_eps", "is not above 0"));
    }
    let loops = match arch {
        Arch::Nanbeige => {
            // The model has one loop more than it has weights here.
            if matches!(j.get("loop_loss_weights"), Some(w) if *w != Json::Arr(Vec::new())) {
                return Err(refused("loop_loss_weights", "is not empty"));
            }
            gemma3::fixed(j, "skip_loop_final_norm", false)?;
            count("num_loops")?
        }
        _ => 1,
    };
    Ok(Config {
        arch,
        vocab,
        hidden,
        layers,
        loops,
        heads,
        kv_heads,
        head,
        mlp,
        moe,
        mixture,
        theta,
        llama3: scaling.0,
        yarn: scaling.1,
        kinds,
        eps,
        // transformers ties those of a SmolLM3 unless the config says not to.
        tied: match j.get("tie_word_embeddings") {
            None => matches!(arch, Arch::SmolLm3 | Arch::Aion),
            Some(_) => flag("tie_word_embeddings")?,
        },
        window,
        multipliers: match arch {
            Arch::Granite => Some(granite::read(j)?),
            _ => None,
        },
        no_rope: match arch {
            Arch::SmolLm3 => Some(smollm3::read(j, layers)?),
            _ => None,
        },
    })
}

/// The fields of the `rope_type` llama3 scaling in `v`, the object of the
/// config's `field`.
fn llama3_rope(field: &str, v: &Json) -> Result<Llama3Rope, String> {
    let get = |name: &str| {
        if v.get(name).is_none() {
            let why = format!("is llama3 without `{name}`");
            return Err(refused(&format!("{field}.rope_type"), &why));
        }
        gemma3::positive(v, &format!("{field}."), name, 0.0)
    };
    let r = Llama3Rope {
        factor: get("factor")?,
        low: get("low_freq_factor")?,
        high: get("high_freq_factor")?,
        old: get("original_max_position_embeddings")?,
    };
    if r.factor < 1.0 {
        return Err(refused(&format!("{field}.factor"), "is below 1"));
    }
    if r.high <= r.low {
        return Err(refused(
            &format!("{field}.high_freq_factor"),
            "is not above `low_freq_factor`",
        ));
    }
    Ok(r)
}

/// Refuses a config whose weights are quantized.
fn not_quantized(j: &Json) -> Result<(), String> {
    readable_weights(j, |_| false)
}

/// The fields of a config that say how its weights are quantized. MLX
/// names it `quantization`, and its older files have only that one.
const QUANTIZED: [&str; 2] = ["quantization_config", "quantization"];

/// Refuses a config whose weights are quantized in a way that `known` does
/// not take.
fn readable_weights(j: &Json, known: impl Fn(&Json) -> bool) -> Result<(), String> {
    for field in QUANTIZED {
        if let Some(v) = j.get(field).filter(|v| !known(v)) {
            let format = quantized::format_name(v).map_or(String::new(), |f| format!(" as {f}"));
            let e = refused(field, &format!("is set: the weights are quantized{format}"));
            return Err(format!(
                "{e}. Use the original model that it was made from. With --weights q4 or q8 \
                 frugl quantizes it for you"
            ));
        }
    }
    Ok(())
}

/// What sets the design of `config` apart and the nearest model that has a
/// program. The fields tell, since `config` is of a class that has none.
fn nearest(config: &Json) -> String {
    let text = config.get("text_config").unwrap_or(config);
    let has = |names: &[&str]| {
        // Granite 4.0 writes 0 experts.
        let set =
            |n: &&str| (text.get(n)).is_some_and(|v| *v != Json::Null && v.as_u64() != Some(0));
        names.iter().any(set)
    };
    // Granite 4.0 Micro has the fields of Mamba and no such layer.
    let attends = matches!(text.get("layer_types"), Some(Json::Arr(layers))
        if layers.iter().all(|l| l.as_str() == Some("attention")));
    let (design, model) = if has(&["num_experts", "num_local_experts", "n_routed_experts"]) {
        ("a mixture of experts", "google/gemma-4-26B-A4B-it")
    } else if !attends
        && has(&[
            "mamba_d_conv",
            "mamba_d_state",
            "state_size",
            "conv_L_cache",
            "linear_conv_kernel_dim",
        ])
    {
        ("layers that have no attention", "LiquidAI/LFM3-1.7B")
    } else if has(&["n_positions", "word_embed_proj_dim"]) {
        ("an embedding for each position", "openai-community/gpt2")
    } else if config.get("vision_config").is_some() {
        (
            "a text model that also reads images",
            "Qwen/Qwen3-VL-8B-Instruct",
        )
    } else {
        ("attention and an MLP in every layer", "Qwen/Qwen3-4B")
    };
    let model = match config.get("model_type").and_then(Json::as_str) {
        Some("granitemoehybrid") => "ibm-granite/granite-4.2-3b",
        _ => model,
    };
    let stored = (config.get("quantization_config"))
        .and_then(|q| q.get("quant_method")?.as_str())
        .map_or(String::new(), |m| format!(" and weights stored as {m}"));
    format!(
        "Its design is {design}{stored}, for which frugl has no program yet. The nearest model \
         that works is {model}."
    )
}

/// The error for a config whose `field` asks for what the program cannot
/// compute.
fn refused(field: &str, why: &str) -> String {
    format!("`{field}` {why}, which frugl new cannot write a program for")
}

impl Config {
    fn biases(&self) -> bool {
        matches!(self.arch, Arch::Qwen2 | Arch::Qwen2Moe)
    }

    /// Whether each query and key head goes through RMSNorm before RoPE.
    fn qk_norm(&self) -> bool {
        matches!(self.arch, Arch::Qwen3 | Arch::Qwen3Moe | Arch::Aion)
    }

    /// Whether the norms are after attention and the MLP, as in an OLMo 2.
    fn norms_after(&self) -> bool {
        matches!(self.arch, Arch::Olmo2 | Arch::Olmo3)
    }

    fn params(&self) -> u64 {
        let (v, c, h) = (self.vocab, self.hidden, self.mlp);
        let (qc, kc) = (self.heads * self.head, self.kv_heads * self.head);
        let bias = if self.biases() { qc + 2 * kc } else { 0 };
        let norms = match self.arch {
            _ if self.norms_after() => qc + kc,
            _ if self.qk_norm() => 2 * self.head,
            _ => 0,
        };
        // Each expert is an MLP, and the router has a row for each. A shared
        // expert has a gate with one row.
        let mlp = match self.moe {
            Some(m) => m.experts * (3 * h * c + c) + m.shared.map_or(0, |s| 3 * s * c + c),
            None => 3 * h * c,
        };
        let layer = 2 * c + 2 * qc * c + 2 * kc * c + mlp + bias + norms;
        let head = if self.tied { 0 } else { v * c };
        v * c + self.layers * layer + c + head
    }
}

/// `n` with commas between groups of three digits.
pub fn grouped(n: u64) -> String {
    let s = n.to_string();
    let mut out = String::new();
    for (i, d) in s.chars().enumerate() {
        if i > 0 && (s.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(d);
    }
    out
}

/// The lines of `text` as `//` comments, each at most 76 columns wide.
fn comment(text: &str) -> String {
    let mut out = String::new();
    let mut line = String::from("//");
    for word in text.split_whitespace() {
        if line.len() + 1 + word.len() > 76 && line != "//" {
            out += &line;
            out.push('\n');
            line = String::from("//");
        }
        line.push(' ');
        line += word;
    }
    out += &line;
    out.push('\n');
    out
}

/// The program `src` for a model that is a GGUF file in the program's directory:
/// its header asks for no download.
pub fn beside_gguf(src: &str) -> String {
    let at = src
        .find("// To fine-tune, download ")
        .or_else(|| src.find("// To train with GRPO, download "));
    let Some((head, rest)) = at.map(|at| src.split_at(at)) else {
        return src.to_string();
    };
    let end = rest.find("\n//\n").map_or(rest.len(), |i| i + 1);
    let (text, after) = rest.split_at(end);
    let text = text.lines().map(|l| l.trim_start_matches("//").trim());
    let text = text.collect::<Vec<_>>().join(" ");
    let (what, _) = text.split_once(", download ").unwrap_or((&text, ""));
    let todo = text
        .split_once("to this directory")
        .map_or("", |(_, todo)| todo);
    let todo = todo
        .trim_start_matches([' ', '.'])
        .trim_start_matches("and ");
    let todo = todo.replacen("Write ", "write ", 1);
    let todo = todo.replace(
        "the safetensors files of an index",
        "the GGUF file in this directory",
    );
    format!("{head}{}{after}", comment(&format!("{what}, {todo}")))
}

fn program(c: &Config, o: &NewOptions) -> String {
    let heads = if c.kv_heads == c.heads {
        format!("{} heads", c.heads)
    } else {
        format!(
            "{} query heads over {} key/value heads (grouped-query attention)",
            c.heads, c.kv_heads
        )
    };
    let biases = if c.biases() {
        "biases on the query, key and value projections"
    } else {
        "no biases"
    };
    let norms = match c.qk_norm() {
        _ if c.norms_after() => {
            " after attention and the MLP (also on the queries and the keys before RoPE)"
        }
        true => " (also on each query and key head before RoPE)",
        false => "",
    };
    let lm_head = lm_head(c.tied);
    let rope = match c.llama3 {
        None => format!("RoPE with base {}", c.theta),
        Some(r) => format!(
            "RoPE with base {} scaled as Llama 3 scales it (factor {})",
            c.theta, r.factor
        ),
    };
    let rope = match c.yarn {
        Some(y) => format!("{rope} scaled by YaRN (factor {})", y.factor),
        None => rope,
    };
    let rope = match &c.kinds {
        Some(k) => rope + &k.describe(),
        None => rope,
    };
    let rope = match c.no_rope {
        Some(n) => format!("{rope} except in every layer whose number divides by {n}"),
        None => rope,
    };
    let loops = match c.loops {
        1 => String::new(),
        n => format!(" that every token goes through {n} times"),
    };
    let mut w = WeightFiles::new(o.sharded);
    if c.moe.is_some() {
        w.names = "A name with `{}` stands for one tensor per layer, and one \
                   with two for one tensor per layer and expert.";
    }
    let lora = o.lora.as_ref();
    let sizes = [c.hidden, c.heads * c.head, c.kv_heads * c.head, c.mlp];
    let mlp = match c.moe {
        Some(m) => m.describe(),
        None => "SwiGLU".to_string(),
    };
    let scaled = match c.multipliers {
        Some(_) => ", the multipliers of the config",
        None => "",
    };
    let mut s = comment(&format!(
        "A {} model, written by `frugl new` from the model's config.json: \
         {} layers{loops}, {} channels, {heads}, RMSNorm{norms}, {mlp}, {rope}{scaled}, \
         {biases} and {lm_head}. {} params.{}",
        c.arch.hf_name(),
        c.layers,
        c.hidden,
        grouped(c.params()),
        lora.map_or(String::new(), |l| {
            l.note(c.layers, sizes, c.vocab, c.moe.map_or(1, |m| m.experts))
        }),
    ));
    s += &usage(
        &o.file,
        &w,
        lora.is_some(),
        o.tune,
        &format!(
            "frugl reads the weights from {} and a tokenizer.json with a \
             byte-level or SentencePiece BPE model. The loss covers all V rows \
             of the embedding, as in transformers. Rows past the tokenizer's \
             tokens are padding, which sampling never draws.",
            w.reads
        ),
    );

    let m = c.arch.model_name();
    let hs = if c.head * c.heads == c.hidden {
        "C / NH".to_string()
    } else {
        c.head.to_string()
    };
    s += &format!(
        "const V = {};\n\
         const C = {};  const L = {};  const NH = {};  const HS = {hs};  const R = HS / 2;\n\
         const NKV = {};  const G = NH / NKV;  const KC = NKV * HS;   // key/value heads, group size, key/value channels\n\
         const QC = NH * HS;   // query channels\n\
         const H = {};\n\
         const THETA = {:?};   // rope_theta\n",
        c.vocab, c.hidden, c.layers, c.heads, c.kv_heads, c.mlp, c.theta
    );
    if c.loops > 1 {
        s += &format!(
            "const LOOPS = {};   // num_loops: how many times a token goes through the layers\n",
            c.loops
        );
    }
    if let Some(m) = c.moe {
        s += &m.consts();
    }
    if let Some(r) = c.llama3 {
        s += &format!(
            "const FACTOR = {:?};  const LOW = {:?};  const HIGH = {:?};   \
             // rope_scaling: factor, low_freq_factor, high_freq_factor\n\
             const OLD = {:?};   // rope_scaling: original_max_position_embeddings\n",
            r.factor, r.low, r.high, r.old
        );
    }
    if let Some(y) = c.yarn {
        s += &y.consts();
    }
    if let Some(k) = &c.kinds {
        s += &k.consts();
    }
    if let Some(m) = c.multipliers {
        s += &m.consts();
    }
    if let Some(n) = c.no_rope {
        s += &format!("const NO_ROPE = {n};   // layers NO_ROPE, 2 NO_ROPE, ... have no RoPE\n");
    }
    s += &format!("const B = {};  const T = {};\n", o.batch, o.context);
    s += &lora_consts(lora);

    // The program starts from the model's weights, so the initializers
    // matter only without them. They are those of smollm2.frugl.
    let mut params = table(
        "
wte       | f32[V, C]     | std  | model.embed_tokens.weight
attn_norm | f32[L, C]     | ones | model.layers.{}.input_layernorm.weight
q_w       | f32[L, QC, C] | std  | model.layers.{}.self_attn.q_proj.weight
k_w       | f32[L, KC, C] | std  | model.layers.{}.self_attn.k_proj.weight
v_w       | f32[L, KC, C] | std  | model.layers.{}.self_attn.v_proj.weight
",
    );
    if c.biases() {
        params.extend(table(
            "
q_b | f32[L, QC] | zeros | model.layers.{}.self_attn.q_proj.bias
k_b | f32[L, KC] | zeros | model.layers.{}.self_attn.k_proj.bias
v_b | f32[L, KC] | zeros | model.layers.{}.self_attn.v_proj.bias
",
        ));
    }
    if c.qk_norm() {
        params.extend(table(
            "
q_norm | f32[L, HS] | ones | model.layers.{}.self_attn.q_norm.weight
k_norm | f32[L, HS] | ones | model.layers.{}.self_attn.k_norm.weight
",
        ));
    }
    params.extend(table(
        "
o_w      | f32[L, C, QC] | std  | model.layers.{}.self_attn.o_proj.weight
mlp_norm | f32[L, C]     | ones | model.layers.{}.post_attention_layernorm.weight
",
    ));
    // The weights of an expert are those of an MLP, one tensor for each layer
    // and expert.
    params.extend(match c.moe {
        Some(_) => table(
            "
router_w | f32[L, E, C]    | std | model.layers.{}.mlp.gate.weight
gate_w   | f32[L, E, H, C] | std | model.layers.{}.mlp.experts.{}.gate_proj.weight
up_w     | f32[L, E, H, C] | std | model.layers.{}.mlp.experts.{}.up_proj.weight
down_w   | f32[L, E, C, H] | std | model.layers.{}.mlp.experts.{}.down_proj.weight
",
        ),
        None => table(
            "
gate_w | f32[L, H, C] | std | model.layers.{}.mlp.gate_proj.weight
up_w   | f32[L, H, C] | std | model.layers.{}.mlp.up_proj.weight
down_w | f32[L, C, H] | std | model.layers.{}.mlp.down_proj.weight
",
        ),
    });
    if c.moe.is_some_and(|moe| moe.shared.is_some()) {
        params.extend(shared_params());
    }
    if c.norms_after() {
        params.retain(|p| !["attn_norm", "mlp_norm"].contains(&p.0));
        params.extend(table(olmo2::NORMS));
    }
    params.extend(table("norm_w | f32[C] | ones | model.norm.weight"));
    if !c.tied {
        params.extend(table(HEAD_PARAM));
    }
    s += &model_block(m, &params, lora, c.moe.is_some());

    s += &format!(
        "
fn rmsnorm[..N, D](x: f32[..N, D], w: f32[D]) -> f32[..N, D] {{
  return x * rsqrt(mean(x * x, -1, keep) + {:e}) * w;
}}
",
        c.eps
    );
    s += r#"
fn silu[..S](x: f32[..S]) -> f32[..S] {
  return x * (0.5 + 0.5 * tanh(0.5 * x));       // x * sigmoid(x), without exp overflow
}
"#;
    if c.moe.is_some_and(|m| m.shared.is_some()) {
        s += &format!("\n{}\n", SIGMOID_FN.trim_end());
    }
    if c.yarn.is_some() {
        s += Yarn::FREQ_FN;
    }
    let freq = match c.llama3 {
        None if c.yarn.is_some() => {
            s += r#"
// RoPE as in Hugging Face's Llama: the pair (x[i], x[i+R]) of a head turns
// by the angle pos * rope_freq()[i]."#;
            "rope_freq()"
        }
        None => {
            s += r#"
// RoPE as in Hugging Face's Llama: the pair (x[i], x[i+R]) of a head turns
// by the angle pos * THETA^(-i/R)."#;
            "exp(arange(R) * (-log(THETA) / R))"
        }
        Some(_) => {
            s += r#"
// The frequency of each pair of channels with Llama 3's RoPE scaling, as
// transformers' `_compute_llama3_parameters` computes it. A pair whose
// wavelength is above OLD / LOW turns FACTOR times slower. One whose
// wavelength is below OLD / HIGH keeps its frequency. Between them the two
// frequencies are blended.
fn rope_freq() -> f32[R] {
  let f = exp(arange(R) * (-log(THETA) / R));                 // THETA^(-i/R)
  let wavelen = 2.0 * pi / f;
  let smooth = (OLD / wavelen - LOW) / (HIGH - LOW);
  let mid = (1.0 - smooth) * f / FACTOR + smooth * f;
  return where(wavelen > OLD / LOW, f / FACTOR, where(wavelen < OLD / HIGH, f, mid));
}

// RoPE as in Hugging Face's Llama: the pair (x[i], x[i+R]) of a head turns
// by the angle pos * rope_freq()[i]."#;
            "rope_freq()"
        }
    };
    s += &attention_fns(
        match c.multipliers {
            Some(_) => "ATTENTION",
            None => "(1.0 / sqrt(HS))",
        },
        c.kinds.is_some(),
    );
    if lora.is_some() {
        s += LORA_FN;
    }
    if let Some(moe) = c.moe {
        if lora.is_some_and(|l| EXPERT.iter().any(|t| l.adapts(t))) {
            s += EXPERT_LORA_FN;
        }
        s += &moe_fns(m, moe, lora);
    }
    // The lines of a layer that compute q, k and v, and the arguments of
    // `attention`.
    let adapts = |t: &str| lora.is_some_and(|l| l.adapts(t));
    let mut attention = String::new();
    let qkv = if c.biases() {
        for t in ["q", "k", "v"] {
            attention += &format!(
                "    let {t} = h @ m.{t}_w[l].T + m.{t}_b[l]{};\n",
                lora_term(lora, t, "h")
            );
        }
        "q, k, v".to_string()
    } else if c.qk_norm() {
        attention += &qk_norm_lines(lora);
        format!("q, k, {}", linear(lora, "v", "h"))
    } else {
        let qkv = ["q", "k", "v"].map(|t| match adapts(t) {
            true => {
                attention += &format!("    let {t} = {};\n", linear(lora, t, "h"));
                t.to_string()
            }
            false => linear(lora, t, "h"),
        });
        qkv.join(", ")
    };
    let (angles, pick, turn) = match c.no_rope {
        Some(_) => (smollm3::ANGLES, smollm3::PICK, "c, s"),
        None if c.kinds.is_some() => (Kinds::ANGLES, "", "ct, st, window"),
        None => ("", "", "ct, st"),
    };
    let times = |op: &str, name: &str| c.multipliers.map_or(String::new(), |m| m.term(op, name));
    let residual = times("*", "RESIDUAL");
    attention += &match adapts("o") {
        true => format!(
            "    let a = attention({qkv}, {turn});\n    x = x + ({}){residual};",
            linear(lora, "o", "a")
        ),
        false => format!("    x = x + attention({qkv}, {turn}) @ m.o_w[l].T{residual};"),
    };
    let (gate, up) = (linear(lora, "gate", "h"), linear(lora, "up", "h"));
    let mlp = match EXPERT.iter().any(|t| adapts(t)) {
        _ if c.moe.is_some() => "    x = x + experts(m, l, h);".to_string(),
        true => format!(
            "    let g = silu({gate})\n          * ({up});\n    x = x + ({}){residual};",
            linear(lora, "down", "g")
        ),
        false => format!("    x = x + (silu({gate}) * ({up})) @ m.down_w[l].T{residual};"),
    };
    let scale = times("/", "LOGITS");
    let head = if c.tied {
        format!("m.wte.T{scale};               // tied LM head")
    } else {
        format!("m.lm_head.T{scale};")
    };
    let layers = match c.arch {
        _ if c.norms_after() => olmo2::layers(lora, turn),
        _ => format!(
            "  for l in 0..L {{
{pick}    let h = rmsnorm(x, m.attn_norm[l]);
{attention}
    let h = rmsnorm(x, m.mlp_norm[l]);
{mlp}
  }}
"
        ),
    };
    let layers = match &c.kinds {
        Some(k) => {
            let (layer, loops) = k.split(m, &layers);
            s += &layer;
            loops
        }
        None => layers,
    };
    let (layers, x) = match c.loops {
        1 => (layers, "rmsnorm(x, m.norm_w)"),
        _ => {
            let layers = layers.replace("\n  ", "\n    ");
            let norm = "    x = rmsnorm(x, m.norm_w);\n  }\n";
            (format!("  for loop in 0..LOOPS {{\n  {layers}{norm}"), "x")
        }
    };
    let logits = match adapts(HEAD) {
        true if scale.is_empty() => format!(
            "  let h = {x};\n  \
             return h @ m.lm_head.T + lora(h, m.lm_head_lora_a, m.lm_head_lora_b);"
        ),
        true => format!(
            "  let h = {x};\n  \
             return (h @ m.lm_head.T + lora(h, m.lm_head_lora_a, m.lm_head_lora_b)){scale};"
        ),
        false => format!("  return {x} @ {head}"),
    };
    let embedding = times("*", "EMBEDDING");
    let scaled = if c.yarn.is_some() { " * TURN" } else { "" };
    s += &format!(
        "
fn forward(m: {m}, idx: i32[B, T]) -> f32[B, T, V] {{
  let angle = arange(T).reshape(T, 1) * {freq};   // [T, R]
  let ct = cos(angle){scaled};
  let st = sin(angle){scaled};
{angles}  var x = m.wte[idx]{embedding};
{layers}{logits}
}}
"
    );
    let mut frozen = vec!["wte", "*_norm", "*_w"];
    if c.biases() {
        frozen.extend(["q_b", "k_b", "v_b"]);
    }
    if !c.tied {
        frozen.push("lm_head");
    }
    let frozen = lora.map(|l| (frozen.join(", "), l.weights));
    let lora = frozen.is_some();
    let train = train_block(m, w.weights, frozen, o.tune, ["", ""]);
    s += &match c.multipliers {
        // At 1e-3 the loss of granite-4.2-3b falls and then jumps up again.
        Some(_) if lora => {
            let usual = format!("lr = {}", lora_rate(o.tune));
            train.replacen(&usual, "lr = 2e-4", 1)
        }
        _ => train,
    };
    s
}

impl Moe {
    /// What the header comment says about the mixture.
    fn describe(&self) -> String {
        let shared = match self.shared {
            Some(_) => " and a shared expert",
            None => "",
        };
        format!(
            "a mixture of {} SwiGLU experts of which each token goes through {}{shared}",
            self.experts, self.top
        )
    }

    /// The constants of the mixture. H is that of the model.
    fn consts(&self) -> String {
        let mut s = format!(
            "const E = {};  const TOPK = {};   // experts of a layer and those a token goes through\n",
            self.experts, self.top
        );
        if let Some(shared) = self.shared {
            s += &format!("const SH = {shared};   // channels inside the shared expert\n");
        }
        s
    }
}

/// The params of the shared expert of a mixture: an MLP of SH channels, and
/// the gate that scales its output.
fn shared_params() -> Vec<Param<'static>> {
    table(
        "
shared_gate_w | f32[L, SH, C] | std | model.layers.{}.mlp.shared_expert.gate_proj.weight
shared_up_w   | f32[L, SH, C] | std | model.layers.{}.mlp.shared_expert.up_proj.weight
shared_down_w | f32[L, C, SH] | std | model.layers.{}.mlp.shared_expert.down_proj.weight
share_w       | f32[L, 1, C]  | std | model.layers.{}.mlp.shared_expert_gate.weight
",
    )
}

/// The LM head of a model that has its own.
const HEAD_PARAM: &str = "lm_head | f32[V, C] | std | lm_head.weight";

/// Ranks the experts of a mixture for each token.
const RANK_FN: &str = r#"
// How many experts are more likely for a token than each expert. Of two
// that are as likely, the first is taken as more likely. The TOPK experts
// that `torch.topk` picks are those of rank 0 to TOPK - 1, in that order.
fn rank(p: f32[B, T, E]) -> f32[B, T, E] {
  let mine = p.reshape(B, T, E, 1);
  let other = p.reshape(B, T, 1, E);
  let before = (arange(E).reshape(1, E) < arange(E).reshape(E, 1)) as f32;
  return sum(where(other > mine, 1.0, where(other == mine, before, 0.0)), -1);
}
"#;

/// The functions of a mixture of experts of the model `m`: `rank`, which
/// orders the experts of a token, and `experts`, a layer's MLP. The
/// program has `silu` and, with a shared expert, `sigmoid`. `lora` adapts
/// the experts that a token can pick and not the shared one, and only where
/// each has a tensor of its own.
fn moe_fns(m: &str, moe: Moe, lora: Option<&Lora>) -> String {
    let norm = match moe.norm {
        true => "\n  let w = w / sum(w, -1, keep);                       // norm_topk_prob",
        false => "",
    };
    let (shared_doc, shared) = match moe.shared {
        Some(_) => (
            "\n// The shared expert reads every token, and a gate scales its output by a\n\
             // sigmoid, as in transformers' Qwen2MoeSparseMoeBlock.",
            "\n  let s = (silu(h @ m.shared_gate_w[l].T) * (h @ m.shared_up_w[l].T)) @ m.shared_down_w[l].T;\n  \
             return sum(y * w.reshape(B, T, TOPK, 1), 2) + sigmoid(h @ m.share_w[l].T) * s;",
        ),
        None => ("", "\n  return sum(y * w.reshape(B, T, TOPK, 1), 2);"),
    };
    let (gate, g) = match moe.joined {
        true => (
            "m.gate_up_w[l][idx]",
            "let gu = x @ m.gate_up_w[l][idx].T;                   // [B,T,TOPK,1,2H]: gate, then up\n  \
             let g = silu(gu[:, :, :, :, :H]) * gu[:, :, :, :, H:];"
                .to_string(),
        ),
        false => (
            "m.gate_w[l][idx]",
            match lora.is_some_and(|l| l.adapts("gate") || l.adapts("up")) {
                true => format!(
                    "let g = silu({})\n        * ({});",
                    expert_linear(lora, "gate", "x"),
                    expert_linear(lora, "up", "x")
                ),
                false => "let g = silu(x @ m.gate_w[l][idx].T) * (x @ m.up_w[l][idx].T);   // [B,T,TOPK,1,H]".to_string(),
            },
        ),
    };
    let down = expert_linear(lora, "down", "g");
    format!(
        r#"{RANK_FN}
// The MLP of layer l, a mixture of experts as in transformers'
// Qwen3MoeSparseMoeBlock: the router gives each token a probability for
// each expert, the token goes through the TOPK most likely ones and their
// outputs are added, each times its probability. `{gate}` reads
// the weights of the experts a token picked where the model holds them.{shared_doc}
fn experts(m: {m}, l: int, h: f32[B, T, C]) -> f32[B, T, C] {{
  let p = softmax(h @ m.router_w[l].T, -1);            // [B,T,E]
  let picks = (rank(p).reshape(B, T, 1, E) == arange(TOPK).reshape(TOPK, 1)) as f32;   // [B,T,TOPK,E]
  let idx = sum(picks * arange(E), -1) as i32;         // [B,T,TOPK]: the expert of each rank
  let w = sum(picks * p.reshape(B, T, 1, E), -1);      // and its probability{norm}
  let x = h.reshape(B, T, 1, 1, C);
  {g}
  let y = ({down}).reshape(B, T, TOPK, C);{shared}
}}
"#
    )
}

/// The weights file that a program's `from` names and how its header
/// comment talks about it.
struct WeightFiles {
    /// The file the train block reads.
    weights: &'static str,
    /// Where the tensors are.
    tensors: &'static str,
    /// What to download.
    download: &'static str,
    /// What frugl reads.
    reads: &'static str,
    /// The tokenizer and where its chat template is, if that is another file.
    tokenizer: &'static str,
    template: &'static str,
    /// What a `{}` in a tensor's name stands for.
    names: &'static str,
}

impl WeightFiles {
    fn new(sharded: bool) -> WeightFiles {
        let names = "A name with `{}` stands for one tensor per layer.";
        let tokenizer = "tokenizer.json";
        let template = " and `tokenizer_config.json`, which holds the chat template,";
        match sharded {
            true => WeightFiles {
                weights: "model.safetensors.index.json",
                tensors: "safetensors files",
                download: "`model.safetensors.index.json`, the safetensors files it names",
                reads: "the safetensors files of an index",
                names,
                tokenizer,
                template,
            },
            false => WeightFiles {
                weights: "model.safetensors",
                tensors: "`model.safetensors`",
                download: "`model.safetensors`",
                reads: "one safetensors file",
                names,
                tokenizer,
                template,
            },
        }
    }

    /// The files of a model that Mistral publishes under its own names.
    fn mistral(sharded: bool) -> WeightFiles {
        let (weights, tensors, download) = match sharded {
            true => (
                "consolidated.safetensors.index.json",
                "safetensors files",
                "`consolidated.safetensors.index.json`, the safetensors files it names",
            ),
            false => (
                "consolidated.safetensors",
                "`consolidated.safetensors`",
                "`consolidated.safetensors`",
            ),
        };
        WeightFiles {
            weights,
            tensors,
            download,
            tokenizer: "tekken.json",
            template: "",
            ..WeightFiles::new(sharded)
        }
    }
}

/// The part of a program's header comment that says where its params come
/// from and how to plan, sample and fine-tune the program `file`, with
/// LoRA if `lora`, on what `tune` says. `note` ends the paragraph on
/// fine-tuning.
fn usage(file: &str, w: &WeightFiles, lora: bool, tune: Tune, note: &str) -> String {
    let mut s = String::from("//\n");
    s += &comment(&format!(
        "Each param names its tensor in the model's {} with `from`. {}",
        w.tensors, w.names
    ));
    s += "//\n";
    s += &comment(&format!(
        "Planning reads no weights. To see whether a {} fine-tune at batch \
         B x T fits in 12 GiB and what it takes:",
        if lora { "LoRA" } else { "full" }
    ));
    s += &format!("//\n//   frugl plan {file} --budget 12GiB\n//\n");
    s += &comment("And whether generating text, with a KV cache of T tokens, fits in 8 GiB:");
    s += &format!("//\n//   frugl plan {file} --sample --budget 8GiB\n//\n");
    let (tokenizer, template) = (w.tokenizer, w.template);
    let how = match tune {
        Tune::Grpo => format!(
            "To train with GRPO, download {}, `{tokenizer}`{template} from the \
             model's page to this directory. Write prompts to train.jsonl and \
             val.jsonl, one a line in the format of `frugl sample --prompts`, \
             with what reward.py needs to score a reply, such as the answer. \
             Each step draws B replies to each of `accumulate` prompts. \
             reward.py reads one JSON line for each group of replies, \
             {{\"task\": LINE, \"replies\": [...]}}, and writes one line \
             back, {{\"rewards\": [...]}}, a number for each reply. The loss \
             pushes up the replies that scored above their group and pushes \
             down the others. {note}",
            w.download
        ),
        Tune::Chat => format!(
            "To fine-tune, download {}, `{tokenizer}`{template} from the \
             model's page to this directory. Write conversations to \
             train.jsonl and val.jsonl, one a line in the format of OpenAI's \
             chat API. A batch holds one conversation a row, cut at T + 1 \
             tokens and padded. The loss counts only the replies and the token \
             that ends each, so the model learns to answer, not to ask. {note}",
            w.download
        ),
        Tune::Text => format!(
            "To fine-tune, download {} and `{tokenizer}` from the model's page \
         to this directory and write tokens of your own text to train.bin and \
         val.bin. {note}",
            w.download
        ),
    };
    s += &comment(&how);
    s += "//\n";
    if tune == Tune::Text {
        s += &format!("//   frugl encode my_text.txt --tokenizer {tokenizer} -o train.bin\n");
    }
    s += &format!("//   frugl train {file} --tokenizer {tokenizer} --save tuned.ck\n");
    s
}

/// The lines of a layer that normalize each query and key head, as Qwen3
/// and Gemma 3 do before RoPE, with the program's `rmsnorm`.
fn qk_norm_lines(lora: Option<&Lora>) -> String {
    format!(
        "    let q = rmsnorm(({}).reshape(B, T, NH, HS), m.q_norm[l]).reshape(B, T, QC);
    let k = rmsnorm(({}).reshape(B, T, NKV, HS), m.k_norm[l]).reshape(B, T, KC);
",
        linear(lora, "q", "h"),
        linear(lora, "k", "h")
    )
}

/// The end of the comment on RoPE, then `rope_lo` and `rope_hi`.
const ROPE_FNS: &str = r#" rope_lo and rope_hi are the rotated
// first and second halves. They are never joined: q . k is the sum of the
// dot products of the halves. M is the group axis: G for the queries and 1
// for the keys.
fn rope_lo[M](x: f32[B, NKV, M, T, HS], ct: f32[T, R], st: f32[T, R]) -> f32[B, NKV, M, T, R] {
  return x[:, :, :, :, 0:R] * ct - x[:, :, :, :, R:HS] * st;
}

fn rope_hi[M](x: f32[B, NKV, M, T, HS], ct: f32[T, R], st: f32[T, R]) -> f32[B, NKV, M, T, R] {
  return x[:, :, :, :, R:HS] * ct + x[:, :, :, :, 0:R] * st;
}
"#;

/// [`ROPE_FNS`], then `attention`, which scales the scores by `scale`. With
/// `window`, `attention` takes the keys of a sliding window as its last
/// argument.
fn attention_fns(scale: &str, window: bool) -> String {
    let (param, mask) = match window {
        true => (", window: int", ", window = window"),
        false => ("", ""),
    };
    format!(
        r#"{ROPE_FNS}
// Query head h reads key/value head h / G, as `repeat_kv` gives it in
// Hugging Face. The keys and values keep an axis of size 1 where the
// queries have their group. `@` broadcasts it.
fn attention(q: f32[B, T, QC], k: f32[B, T, KC], v: f32[B, T, KC], ct: f32[T, R], st: f32[T, R]{param}) -> f32[B, T, QC] {{
  let q = q.reshape(B, T, NKV, G, HS).permute(0, 2, 3, 1, 4);   // [B,NKV,G,T,HS]
  let k = k.reshape(B, T, NKV, 1, HS).permute(0, 2, 3, 1, 4);   // [B,NKV,1,T,HS]
  let v = v.reshape(B, T, NKV, 1, HS).permute(0, 2, 3, 1, 4);
  let s = rope_lo(q, ct, st) @ rope_lo(k, ct, st).T
        + rope_hi(q, ct, st) @ rope_hi(k, ct, st).T;
  let p = softmax(causal_mask(s * {scale}{mask}), -1);   // [B,NKV,G,T,T]
  return (p @ v).permute(0, 3, 1, 2, 4).reshape(B, T, QC);
}}
"#
    )
}

/// The learning rate that a LoRA starts with.
fn lora_rate(tune: Tune) -> &'static str {
    match tune {
        // Rewards are noisier than example answers: at 1e-3 the rewards of
        // examples/grpo rise and then fall to 0 on some seeds.
        Tune::Grpo => "3e-4",
        _ => "1e-3",
    }
}

/// The [`train_block`] `block`, made for weights in bf16, with the line that
/// stores those of `lora` and leaves the params that `exact` lists alone. It is
/// there without LoRA too, for the model that samples.
fn store_except(block: &str, lora: Option<&Lora>, exact: &str) -> String {
    let store = lora.and_then(|l| l.weights).unwrap_or_default().dtype();
    let store = format!(
        "  store     {store} for frozen except {exact};   {} these too much\n",
        frugl_front::EXCEPT_NOTE
    );
    block.replacen("  steps ", &(store + "  steps "), 1)
}

/// Whether the tensor `name` is in a part of a model that no program has. `names` are
/// those that the program reads.
pub(crate) fn left_out(name: &str, names: &std::collections::HashSet<String>) -> bool {
    let mistral = names.contains("tok_embeddings.weight");
    zaya::draft_head(name) || mistral && mistral5::left_out(name)
}

/// The optimizer and the train block of a program whose model `m` reads
/// its weights from `weights`. With LoRA, `frozen` names the model's own
/// params and how they are stored, if the program says so. It trains on
/// what `tune` says. `more` has what `tokens` and `forward` take for a model
/// that reads more than tokens.
pub(crate) fn train_block(
    m: &str,
    weights: &str,
    frozen: Option<(String, Option<Weights>)>,
    tune: Tune,
    more: [&str; 2],
) -> String {
    let optimizer = match frozen {
        None => "  optimizer AdamW(lr = 1e-5);\n".to_string(),
        Some((frozen, w)) => {
            let store = match w {
                None => String::new(),
                Some(w @ (Weights::F32 | Weights::Bf16 | Weights::F16 | Weights::Ternary)) => {
                    format!("  store     {} for frozen;\n", w.dtype())
                }
                Some(w @ (Weights::Q8 | Weights::Q4)) => {
                    let bits = if w == Weights::Q8 { 8 } else { 4 };
                    format!(
                        "{:39} // keep the frozen params in {bits} bits (QLoRA)\n",
                        format!("  store     {} for frozen;", w.dtype())
                    )
                }
            };
            let lr = lora_rate(tune);
            format!(
                "  optimizer AdamW(lr = {lr});           // LoRA takes a higher rate than a full fine-tune\n\
                 {:39} // train only the LoRA params\n{store}",
                format!("  freeze    {frozen};")
            )
        }
    };
    let [source, inputs] = more;
    let losses = format!("cross_entropy(forward(model, batch.idx{inputs}), batch.tgt)");
    let (ext, loss) = match tune {
        Tune::Text => ("bin", format!("mean({losses})")),
        Tune::Chat => (
            "jsonl",
            format!("sum({losses} * batch.mask) / sum(batch.mask)"),
        ),
        Tune::Grpo => (
            "jsonl",
            format!("sum({losses} * batch.adv) / sum(batch.mask)"),
        ),
    };
    let grpo = match tune {
        Tune::Grpo => {
            "  reward    \"python3 reward.py\";        // runs in this directory\n  \
             sample    group B, tokens T / 2, temperature 1.0;\n  \
             accumulate 4;                         // prompts in each step\n"
        }
        _ => "",
    };
    format!(
        r#"
optimizer AdamW(lr: f32, b1: f32 = 0.9, b2: f32 = 0.95, eps: f32 = 1e-8, wd: f32 = 0.0) {{
  state m = zeros;
  state v = zeros;
  step(p, g, t) {{
    m = b1 * m + (1.0 - b1) * g;
    v = b2 * v + (1.0 - b2) * g * g;
    let mh = m / (1.0 - b1 ** t);
    let vh = v / (1.0 - b2 ** t);
    p = p - lr * (mh / (sqrt(vh) + eps) + wd * p);
  }}
}}

train finetune {{
  model     {m} from "{weights}";
  data      train = tokens("train.{ext}", B, T{source}),
            val   = tokens("val.{ext}", B, T{source});
  loss      {loss};
{optimizer}{grpo}  steps     200;
  eval      every 50 on val batches 10;
  budget    none;
  // To fit a small budget, let the planner store activations in bf16 and
  // the optimizer state in int8. This changes the results a little.
  // allow     store bf16 for activations, store int8 for optimizer;
}}
"#
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    pub(super) fn opts() -> NewOptions {
        NewOptions {
            batch: 4,
            context: 128,
            file: "model.frugl".into(),
            sharded: false,
            lora: None,
            tune: Tune::Text,
        }
    }

    /// The fields of SmolLM2-135M's config.json that the program reads.
    const SMOLLM2_135M: &str = r#"{
      "architectures": ["LlamaForCausalLM"], "attention_bias": false,
      "hidden_act": "silu", "hidden_size": 576, "initializer_range": 0.041666666666666664,
      "intermediate_size": 1536, "num_attention_heads": 9,
      "num_hidden_layers": 30, "num_key_value_heads": 3, "rms_norm_eps": 1e-05,
      "rope_scaling": null, "rope_theta": 100000, "tie_word_embeddings": true,
      "vocab_size": 49152}"#;

    /// `SMOLLM2_135M` with `edit`, a JSON member, added or replacing the
    /// member of the same name.
    fn edited(edit: &str) -> String {
        let name = edit.split('"').nth(1).unwrap();
        let mut s = SMOLLM2_135M.to_string();
        if let Some(at) = s.find(&format!("\"{name}\"")) {
            let end = at + s[at..].find([',', '}']).unwrap();
            s.replace_range(at..end, edit);
        } else {
            s = s.replacen('{', &format!("{{{edit},"), 1);
        }
        s
    }

    pub(super) fn compile(src: &str) -> frugl_front::Module {
        frugl_front::compile(src)
            .unwrap_or_else(|e| panic!("{}", frugl_front::render_all(&e, "new.frugl", src)))
    }

    pub(super) fn param_count(m: &frugl_front::Module) -> u64 {
        m.graph.params.iter().map(|p| p.ty.elems() as u64).sum()
    }

    /// A broken config must not ask for a list of 2^40 layers or wrap the
    /// count of the params around.
    #[test]
    fn huge_sizes_are_refused() {
        let archs = [
            "LlamaForCausalLM",
            "Qwen2MoeForCausalLM",
            "Gemma3ForCausalLM",
            "Gemma4ForCausalLM",
            "Qwen3_5ForCausalLM",
            "Qwen3_5MoeForCausalLM",
            "MuseGlimmerForConditionalGeneration",
        ];
        let most = [
            ("vocab_size", 1u64 << 32),
            ("hidden_size", 1 << 20),
            ("intermediate_size", 1 << 22),
            ("moe_intermediate_size", 1 << 22),
            ("shared_expert_intermediate_size", 1 << 22),
            ("num_hidden_layers", 1 << 10),
            ("num_attention_heads", 1 << 10),
            ("num_key_value_heads", 1 << 10),
            ("num_experts", 1 << 10),
            ("head_dim", 1 << 10),
        ];
        let config = |arch: &str, huge: Option<&str>| {
            let fields = most.map(|(name, n)| {
                let n = if huge == Some(name) { 1 << 40 } else { n };
                format!("\"{name}\": {n}")
            });
            let fields = format!(
                r#"{}, "num_experts_per_tok": 1, "vocab_size_per_layer_input": 4294967296,
                   "rope_parameters": {{"rope_theta": 10000.0}}"#,
                fields.join(", ")
            );
            match arch.ends_with("ConditionalGeneration") {
                true => format!(r#"{{"architectures": ["{arch}"], "text_config": {{{fields}}}}}"#),
                false => format!(r#"{{"architectures": ["{arch}"], {fields}}}"#),
            }
        };
        let mut o = opts();
        o.lora = Some(Lora::new(8, vec!["q", "v"]));
        for arch in archs {
            // The largest sizes overflow nothing, whether the program can be
            // written or not.
            let _ = hf_program(config(arch, None).as_bytes(), &o);
            let e = hf_program(config(arch, Some("num_hidden_layers")).as_bytes(), &o).unwrap_err();
            assert_eq!(
                e, "`num_hidden_layers` is 1099511627776 and frugl reads at most 1024",
                "{arch}"
            );
        }
        for (name, _) in most {
            let e = hf_program(config("Qwen2MoeForCausalLM", Some(name)).as_bytes(), &o);
            // The experts have an MLP of `moe_intermediate_size`.
            assert_eq!(e.is_err(), name != "intermediate_size", "{name}: {e:?}");
        }
    }

    #[test]
    fn smollm2_135m_compiles_with_its_param_count() {
        let src = hf_program(SMOLLM2_135M.as_bytes(), &opts()).unwrap();
        assert!(src.contains("134,515,008 params"), "{src}");
        assert!(src.contains("const THETA = 100000.0;"));
        assert!(src.contains("+ 1e-5)"));
        let m = compile(&src);
        assert_eq!(param_count(&m), 134_515_008);
        assert!(m.train.is_some() && m.step.is_some());
    }

    /// The forward graph and step of a program as text, without the
    /// source spans, which depend on the comments.
    fn graphs(m: &frugl_front::Module) -> String {
        let step = &m.step.as_ref().unwrap().graph;
        let text = frugl_ir::text::print(&m.graph) + &frugl_ir::text::print(step);
        text.lines()
            .map(|l| l.split(", span=").next().unwrap())
            .collect::<Vec<_>>()
            .join("\n")
    }

    #[test]
    fn smollm2_135m_is_the_hand_written_example() {
        let hand = include_str!("../tests/models/smollm2.frugl");
        let src = hf_program(SMOLLM2_135M.as_bytes(), &opts()).unwrap();
        let (hand, new) = (compile(hand), compile(&src));
        assert_eq!(graphs(&hand), graphs(&new));
        let (a, b) = (hand.train.unwrap(), new.train.unwrap());
        assert_eq!(
            (&a.checkpoint, &a.tensors, &a.data),
            (&b.checkpoint, &b.tensors, &b.data)
        );
        assert_eq!((a.steps, a.budget, &a.allow), (b.steps, b.budget, &b.allow));
    }

    /// LoRA of `rank` with alpha twice the rank on the linear layers that
    /// `targets` names.
    fn lora(rank: usize, targets: &str) -> Option<Lora> {
        Some(Lora::new(rank, Lora::targets(targets).unwrap()))
    }

    /// examples/lora, with its LoRA params renamed, is the program that
    /// `frugl new --lora 8 --lora-targets q,v` writes for SmolLM2-135M.
    #[test]
    fn lora_example_is_the_new_program_with_lora() {
        let o = NewOptions {
            lora: lora(8, "q,v"),
            ..opts()
        };
        let new = compile(&hf_program(SMOLLM2_135M.as_bytes(), &o).unwrap());
        let mut hand = include_str!("../../../examples/lora/lora.frugl").to_string();
        for p in ["q_a", "q_b", "v_a", "v_b"] {
            hand = hand.replace(p, &p.replace('_', "_lora_"));
        }
        let hand = compile(&hand);
        assert_eq!(graphs(&hand), graphs(&new));
        let (a, b) = (hand.train.unwrap(), new.train.unwrap());
        assert_eq!(
            (&a.checkpoint, &a.tensors, &a.data, &a.frozen),
            (&b.checkpoint, &b.tensors, &b.data, &b.frozen)
        );
        assert_eq!((a.steps, a.budget, &a.allow), (b.steps, b.budget, &b.allow));
    }

    /// Only a Gated DeltaNet has the layer z, and `all` leaves it out.
    #[test]
    fn lora_on_z_needs_a_gated_deltanet() {
        assert!(!Lora::targets("all").unwrap().contains(&GATE));
        let o = NewOptions {
            lora: lora(16, "q,z"),
            ..opts()
        };
        let e = hf_program(QWEN3_0_6B.as_bytes(), &o).unwrap_err();
        assert!(e.contains("Leave it out of --lora-targets"), "{e}");
    }

    /// The LoRA that `--lora` adds to each family: a param `a` and `b` for
    /// each linear layer it adapts, an update of each of them in every
    /// layer that `frugl export --merge-lora` finds, and every param of
    /// the program without LoRA frozen.
    #[test]
    fn lora_adapts_the_linear_layers_it_names() {
        let qwen2 = edited(r#""architectures": ["Qwen2ForCausalLM"]"#);
        let untied = edited(r#""tie_word_embeddings": false"#);
        // Rank 16 on q, k, v and o (576 to 576 or 192) and gate, up and
        // down (576 to 1536) in 30 layers.
        let smollm2 = 30 * 16 * (2 * 1152 + 2 * 768 + 3 * 2112);
        // Qwen3-0.6B's queries have 2048 channels.
        let qwen3 = 28 * 16 * (2 * 3072 + 2 * 2048 + 3 * 4096);
        for (config, targets, added) in [
            (SMOLLM2_135M, "all", smollm2),
            (&qwen2, "all", smollm2),
            (&untied, "all", smollm2),
            (QWEN3_0_6B, "all", qwen3),
            (SMOLLM2_135M, "o,down", 30 * 16 * (1152 + 2112)),
            (QWEN3_0_6B, "k, up", 28 * 16 * (2048 + 4096)),
        ] {
            let base = compile(&hf_program(config.as_bytes(), &opts()).unwrap());
            let o = NewOptions {
                lora: lora(16, targets),
                ..opts()
            };
            let src = hf_program(config.as_bytes(), &o).unwrap();
            let m = compile(&src);
            assert_eq!(param_count(&m), param_count(&base) + added);
            let header = src.replace("\n// ", " ");
            assert!(
                header.contains(&format!("adds {} params", grouped(added))),
                "{header}"
            );
            let names: Vec<&str> = base.graph.params.iter().map(|p| p.name.as_str()).collect();
            assert_eq!(m.train.as_ref().unwrap().frozen, names);
            let targets = Lora::targets(targets).unwrap();
            let updates = crate::lora::updates(&m.graph).unwrap();
            let layers = base.graph.params[1].ty.shape[0];
            assert_eq!(updates.len(), targets.len() * layers);
            for u in &updates {
                let name = |p: crate::lora::Part| m.graph.params[p.param].name.as_str();
                let t = name(u.w).strip_suffix("_w").unwrap();
                assert!(targets.contains(&t), "{t}");
                assert_eq!(name(u.a), format!("{t}_lora_a"));
                assert_eq!(name(u.b), format!("{t}_lora_b"));
                assert_eq!(u.scale, 2.0);
            }
        }
    }

    #[test]
    fn lora_options_are_checked() {
        assert_eq!(Lora::targets("down, q,v").unwrap(), ["q", "v", "down"]);
        assert_eq!(Lora::targets("all").unwrap().len(), 7);
        let e = Lora::targets("q,mlp").unwrap_err();
        assert!(e.contains("no linear layer `mlp`"), "{e}");
        for (rank, alpha, err) in [
            (0, 16.0, "a rank of at least 1"),
            (8, 0.0, "alpha must be a number above 0"),
            (8, f64::NAN, "alpha must be a number above 0"),
        ] {
            let o = NewOptions {
                lora: Some(Lora {
                    rank,
                    alpha,
                    targets: vec!["q"],
                    weights: Default::default(),
                }),
                ..opts()
            };
            let e = hf_program(SMOLLM2_135M.as_bytes(), &o).unwrap_err();
            assert!(e.contains(err), "{e}");
        }
    }

    /// examples/chat is the program that `frugl new --chat` writes for
    /// SmolLM2-360M-Instruct with the LoRA of examples/lora: it trains on
    /// conversations with a loss that reads `batch.mask`.
    #[test]
    fn chat_example_is_lora_on_the_new_program() {
        let mut config = SMOLLM2_135M.to_string();
        for (a, b) in [
            ("\"hidden_size\": 576", "\"hidden_size\": 960"),
            ("\"intermediate_size\": 1536", "\"intermediate_size\": 2560"),
            ("\"num_attention_heads\": 9", "\"num_attention_heads\": 15"),
            ("\"num_hidden_layers\": 30", "\"num_hidden_layers\": 32"),
            ("\"num_key_value_heads\": 3", "\"num_key_value_heads\": 5"),
        ] {
            config = config.replace(a, b);
        }
        let o = NewOptions {
            tune: Tune::Chat,
            ..opts()
        };
        let new = compile(&hf_program(config.as_bytes(), &o).unwrap());
        let chat = compile(include_str!("../../../examples/chat/chat.frugl"));
        let names: Vec<&str> = new.graph.params.iter().map(|p| p.name.as_str()).collect();
        let (a, b) = (chat.train.as_ref().unwrap(), new.train.as_ref().unwrap());
        assert_eq!(a.frozen, names);
        assert_eq!(a.tensors, b.tensors);
        assert_eq!(param_count(&new), 361_821_120);
        // Rank 8 on q (960 to 960) and v (960 to 320) in 32 layers.
        let added = 32 * 8 * (960 + 960 + 960 + 320);
        assert_eq!(param_count(&chat), param_count(&new) + added);
        assert_eq!(a.data, b.data);
        let files: Vec<&str> = a.data.iter().map(|d| d.1.as_str()).collect();
        assert_eq!(files, ["train.jsonl", "val.jsonl"]);
        for m in [&chat, &new] {
            let inputs: Vec<&str> = m.graph.inputs.iter().map(|i| i.name.as_str()).collect();
            assert_eq!(inputs, ["idx", "tgt", crate::MASK]);
        }
    }

    /// `frugl new OWNER/NAME` asks PyTorch only for a model without a program.
    #[test]
    fn every_architecture_with_a_program_is_known() {
        for config in [
            include_str!("../tests/gemma3_multimodal_config.json"),
            include_str!("../tests/gemma4_config.json"),
            include_str!("../tests/muse_glimmer_config.json"),
            include_str!("../tests/qwen2_moe_config.json"),
            include_str!("../tests/qwen3_5_config.json"),
            include_str!("../tests/qwen3_5_images_config.json"),
            include_str!("../tests/qwen3_5_moe_config.json"),
            include_str!("../tests/qwen3_moe_config.json"),
            include_str!("../tests/qwen4_moe_config.json"),
            r#"{"architectures": ["Dory2ForCausalLM"]}"#,
            r#"{"architectures": ["Gemma3ForCausalLM"]}"#,
            r#"{"architectures": ["LlamaForCausalLM"]}"#,
            r#"{"architectures": ["GPT2LMHeadModel"], "model_type": "gpt2"}"#,
            r#"{"architectures": ["Lfm3ForCausalLM"], "model_type": "lfm3"}"#,
        ] {
            assert!(hf_knows(config.as_bytes()), "{config}");
        }
        for other in [r#"{"architectures": ["BertModel"]}"#, "{}", "not JSON"] {
            assert!(!hf_knows(other.as_bytes()), "{other}");
        }
    }

    /// examples/grpo is the program that `frugl new --grpo --lora 16` writes
    /// for SmolLM2-135M-Instruct, with 50 steps: it trains with GRPO on
    /// prompts, with a loss that reads `batch.adv`.
    #[test]
    fn grpo_example_is_the_new_program() {
        let o = NewOptions {
            batch: 8,
            lora: Some(Lora::new(16, Lora::targets("all").unwrap())),
            tune: Tune::Grpo,
            ..opts()
        };
        let src = hf_program(SMOLLM2_135M.as_bytes(), &o).unwrap();
        let example = include_str!("../../../examples/grpo/grpo.frugl");
        let optimizer = |s: &str| {
            s.lines()
                .find(|l| l.contains("AdamW(lr ="))
                .unwrap()
                .to_string()
        };
        assert_eq!(optimizer(example), optimizer(&src));
        let (new, grpo) = (compile(&src), compile(example));
        let (a, b) = (grpo.train.as_ref().unwrap(), new.train.as_ref().unwrap());
        assert_eq!(param_count(&grpo), param_count(&new));
        assert_eq!(
            (&a.frozen, &a.tensors, &a.data),
            (&b.frozen, &b.tensors, &b.data)
        );
        let files: Vec<&str> = a.data.iter().map(|d| d.1.as_str()).collect();
        assert_eq!(files, ["train.jsonl", "val.jsonl"]);
        let sample = frugl_front::Grpo {
            reward: "python3 reward.py".into(),
            agent: None,
            group: 8,
            tokens: 64,
            temperature: 1.0,
        };
        assert_eq!((&a.grpo, &b.grpo), (&Some(sample.clone()), &Some(sample)));
        assert_eq!((a.accumulate, b.accumulate), (4, 4));
        assert_eq!((a.steps, b.steps), (Some(50), Some(200)));
        for m in [&grpo, &new] {
            let inputs: Vec<&str> = m.graph.inputs.iter().map(|i| i.name.as_str()).collect();
            assert_eq!(inputs, ["idx", "tgt", crate::ADV, crate::MASK]);
        }
    }

    #[test]
    fn qwen2_has_biases_and_untied_models_an_lm_head() {
        let qwen = edited(r#""architectures": ["Qwen2ForCausalLM"]"#)
            .replace("1e-05", "1e-06")
            .replace("49152", "151936");
        let src = hf_program(qwen.as_bytes(), &opts()).unwrap();
        assert!(src.contains("self_attn.k_proj.bias") && src.contains("+ 1e-6)"));
        assert!(src.contains("const V = 151936;") && src.contains("padding, which sampling"));
        let m = compile(&src);
        // 3 biases of 576 + 2 * 192 values in each of 30 layers.
        let biases = 30 * (576 + 2 * 192);
        let with_biases = 134_515_008 - 49152 * 576 + 151936 * 576 + biases;
        assert_eq!(param_count(&m), with_biases);

        let untied = edited(r#""tie_word_embeddings": false"#);
        let src = hf_program(untied.as_bytes(), &opts()).unwrap();
        assert!(src.contains("\"lm_head.weight\"") && src.contains("a separate LM head"));
        assert_eq!(param_count(&compile(&src)), 134_515_008 + 49152 * 576);
    }

    /// The fields of Qwen3-0.6B's config.json that the program reads.
    const QWEN3_0_6B: &str = r#"{
      "architectures": ["Qwen3ForCausalLM"], "attention_bias": false,
      "attention_dropout": 0.0, "head_dim": 128, "hidden_act": "silu",
      "hidden_size": 1024, "intermediate_size": 3072, "max_position_embeddings": 40960,
      "max_window_layers": 28,
      "num_attention_heads": 16, "num_hidden_layers": 28, "num_key_value_heads": 8,
      "rms_norm_eps": 1e-06, "rope_scaling": null, "rope_theta": 1000000,
      "sliding_window": null, "tie_word_embeddings": true, "use_sliding_window": false,
      "vocab_size": 151936}"#;

    #[test]
    fn qwen3_normalizes_query_and_key_heads_of_head_dim() {
        let src = hf_program(QWEN3_0_6B.as_bytes(), &opts()).unwrap();
        // 16 heads of 128 channels read 1024 channels: the queries have
        // 2048 channels and the keys and values 1024.
        assert!(src.contains("596,049,920 params"), "{src}");
        assert!(src.contains("const HS = 128;") && src.contains("const QC = NH * HS;"));
        let header = src.replace("\n// ", " ");
        assert!(header.contains("RMSNorm (also on each query and key head before RoPE)"));
        assert!(src.contains("self_attn.q_norm.weight") && src.contains("self_attn.k_norm.weight"));
        assert!(!src.contains("q_proj.bias") && !src.contains("lm_head"));
        let m = compile(&src);
        assert_eq!(param_count(&m), 596_049_920);
        let shape = |name: &str| {
            let p = m.graph.params.iter().find(|p| p.name == name).unwrap();
            p.ty.shape.clone()
        };
        assert_eq!(shape("q_w"), [28, 2048, 1024]);
        assert_eq!(shape("o_w"), [28, 1024, 2048]);
        assert_eq!(shape("k_norm"), [28, 128]);
        // A head_dim of hidden_size over the heads writes the usual HS.
        let same = edited(r#""head_dim": 64"#);
        let src = hf_program(same.as_bytes(), &opts()).unwrap();
        assert!(src.contains("const HS = C / NH;"));
        assert_eq!(param_count(&compile(&src)), 134_515_008);
    }

    /// The fields of Qwen3-30B-A3B's config.json that the program reads.
    const QWEN3_30B_A3B: &str = r#"{
      "architectures": ["Qwen3MoeForCausalLM"], "attention_bias": false,
      "attention_dropout": 0.0, "decoder_sparse_step": 1, "head_dim": 128,
      "hidden_act": "silu", "hidden_size": 2048, "intermediate_size": 6144,
      "max_position_embeddings": 40960, "mlp_only_layers": [],
      "moe_intermediate_size": 768, "norm_topk_prob": true, "num_attention_heads": 32,
      "num_experts": 128, "num_experts_per_tok": 8, "num_hidden_layers": 48,
      "num_key_value_heads": 4, "rms_norm_eps": 1e-06, "rope_scaling": null,
      "rope_theta": 1000000.0, "sliding_window": null, "tie_word_embeddings": false,
      "use_sliding_window": false, "vocab_size": 151936}"#;

    #[test]
    fn qwen3_moe_has_a_mixture_of_experts_in_each_layer() {
        let src = hf_program(QWEN3_30B_A3B.as_bytes(), &opts()).unwrap();
        assert!(src.contains("30,532,122,624 params"), "{src}");
        let header = src.replace("\n// ", " ");
        assert!(
            header.contains("a mixture of 128 SwiGLU experts of which each token goes through 8")
        );
        assert!(src.contains("const E = 128;  const TOPK = 8;") && src.contains("const H = 768;"));
        assert!(src.contains("\"model.layers.{}.mlp.experts.{}.down_proj.weight\""));
        assert!(src.contains("\"model.layers.{}.mlp.gate.weight\""));
        assert!(src.contains("norm_topk_prob"));
        let m = compile(&src);
        assert_eq!(param_count(&m), 30_532_122_624);
        let shape = |name: &str| {
            let p = m.graph.params.iter().find(|p| p.name == name).unwrap();
            p.ty.shape.clone()
        };
        assert_eq!(shape("router_w"), [48, 128, 2048]);
        assert_eq!(shape("gate_w"), [48, 128, 768, 2048]);
        assert_eq!(shape("down_w"), [48, 128, 2048, 768]);

        // Without norm_topk_prob the probabilities of the experts a token
        // goes through are used as they are.
        let edit = |from: &str, to: &str| {
            assert!(QWEN3_30B_A3B.contains(from));
            QWEN3_30B_A3B.replace(from, to)
        };
        let plain = edit(r#""norm_topk_prob": true"#, r#""norm_topk_prob": false"#);
        let src = hf_program(plain.as_bytes(), &opts()).unwrap();
        assert!(!src.contains("norm_topk_prob") && !src.contains("sum(w, -1, keep)"));
        compile(&src);

        // What the program cannot follow is refused.
        for (from, to, err) in [
            (
                r#""decoder_sparse_step": 1"#,
                r#""decoder_sparse_step": 2"#,
                "`decoder_sparse_step` is not 1",
            ),
            (
                r#""mlp_only_layers": []"#,
                r#""mlp_only_layers": [0]"#,
                "`mlp_only_layers` is not empty",
            ),
            (
                r#""num_experts_per_tok": 8"#,
                r#""num_experts_per_tok": 129"#,
                "`num_experts_per_tok` 129 is more than `num_experts` 128",
            ),
            (
                r#""moe_intermediate_size": 768, "#,
                "",
                "the config has no `moe_intermediate_size`",
            ),
        ] {
            let e = hf_program(edit(from, to).as_bytes(), &opts()).unwrap_err();
            assert!(e.starts_with(err), "{e}");
        }
    }

    /// The fields of Qwen1.5-MoE-A2.7B's config.json that the program reads.
    const QWEN1_5_MOE_A2_7B: &str = r#"{
      "architectures": ["Qwen2MoeForCausalLM"], "attention_dropout": 0.0,
      "decoder_sparse_step": 1, "hidden_act": "silu", "hidden_size": 2048,
      "intermediate_size": 5632, "max_position_embeddings": 8192, "max_window_layers": 21,
      "moe_intermediate_size": 1408, "norm_topk_prob": false, "num_attention_heads": 16,
      "num_experts": 60, "num_experts_per_tok": 4, "num_hidden_layers": 24,
      "num_key_value_heads": 16, "rms_norm_eps": 1e-06, "rope_theta": 1000000.0,
      "shared_expert_intermediate_size": 5632, "sliding_window": 32768,
      "tie_word_embeddings": false, "use_sliding_window": false, "vocab_size": 151936}"#;

    #[test]
    fn qwen2_moe_has_a_shared_expert_in_each_layer() {
        let src = hf_program(QWEN1_5_MOE_A2_7B.as_bytes(), &opts()).unwrap();
        // The bf16 files of the model hold 28,631,568,384 bytes.
        assert!(src.contains("14,315,784,192 params"), "{src}");
        let header = src.replace("\n// ", " ");
        assert!(header.contains(
            "a mixture of 60 SwiGLU experts of which each token goes through 4 and a shared expert"
        ));
        assert!(src.contains("const SH = 5632;") && src.contains("self_attn.q_proj.bias"));
        assert!(src.contains("\"model.layers.{}.mlp.shared_expert_gate.weight\""));
        assert!(src.contains("sigmoid(h @ m.share_w[l].T) * s;"));
        assert!(!src.contains("norm_topk_prob"));
        let m = compile(&src);
        assert_eq!(param_count(&m), 14_315_784_192);
        let shape = |name: &str| {
            let p = m.graph.params.iter().find(|p| p.name == name).unwrap();
            p.ty.shape.clone()
        };
        assert_eq!(shape("shared_up_w"), [24, 5632, 2048]);
        assert_eq!(shape("shared_down_w"), [24, 2048, 5632]);
        assert_eq!(shape("share_w"), [24, 1, 2048]);

        let edit = |from: &str, to: &str| {
            assert!(QWEN1_5_MOE_A2_7B.contains(from));
            QWEN1_5_MOE_A2_7B.replace(from, to)
        };
        for (from, to, err) in [
            (
                r#""shared_expert_intermediate_size": 5632, "#,
                "",
                "the config has no `shared_expert_intermediate_size`",
            ),
            (
                r#""vocab_size""#,
                r#""qkv_bias": false, "vocab_size""#,
                "`qkv_bias` is false",
            ),
        ] {
            let e = hf_program(edit(from, to).as_bytes(), &opts()).unwrap_err();
            assert!(e.starts_with(err), "{e}");
        }
        // The shared expert is frozen with the other experts.
        let lora = NewOptions {
            lora: lora(8, "q,k,v,o"),
            ..opts()
        };
        let src = hf_program(QWEN1_5_MOE_A2_7B.as_bytes(), &lora).unwrap();
        assert!(src.contains("freeze    wte, *_norm, *_w, q_b, k_b, v_b, lm_head;"));
        assert_eq!(
            hf_lora_targets(QWEN1_5_MOE_A2_7B.as_bytes()),
            ["q", "k", "v", "o"]
        );
    }

    #[test]
    fn qwen3_moe_takes_lora_on_its_attention() {
        let with = |targets: &str| NewOptions {
            lora: lora(16, targets),
            ..opts()
        };
        let src = hf_program(QWEN3_30B_A3B.as_bytes(), &with("q,k,v,o")).unwrap();
        let header = src.replace("\n// ", " ");
        assert!(
            header.contains("Rank-16 LoRA on q, k, v and o adds 13,369,344 params"),
            "{src}"
        );
        assert!(src.contains("freeze    wte, *_norm, *_w, lm_head;"));
        assert!(src.contains("+ lora(a, m.o_lora_a[l], m.o_lora_b[l])"));
        assert!(src.contains("x = x + experts(m, l, h);"));
        let m = compile(&src);
        assert_eq!(param_count(&m), 30_532_122_624 + 13_369_344);
        // The router and the experts are frozen with the other weights.
        let frozen = &m.train.as_ref().unwrap().frozen;
        for name in ["router_w", "gate_w", "up_w", "down_w"] {
            assert!(frozen.iter().any(|f| f == name), "{name}");
        }

        // Without a list of layers the experts are left out.
        assert_eq!(
            hf_lora_targets(QWEN3_30B_A3B.as_bytes()),
            ["q", "k", "v", "o"]
        );
        assert_eq!(
            hf_lora_targets(SMOLLM2_135M.as_bytes()),
            Lora::targets("all").unwrap()
        );
    }

    #[test]
    fn the_config_that_transformers_5_saves_gives_the_same_program() {
        let saved = QWEN3_30B_A3B.replace("\"num_experts\"", "\"num_local_experts\"");
        assert_ne!(saved, QWEN3_30B_A3B);
        assert_eq!(
            hf_program(saved.as_bytes(), &opts()).unwrap(),
            hf_program(QWEN3_30B_A3B.as_bytes(), &opts()).unwrap()
        );
    }

    #[test]
    fn lora_adapts_each_expert_of_a_mixture() {
        let with = |targets: &str| NewOptions {
            lora: lora(4, targets),
            ..opts()
        };
        let src = hf_program(QWEN3_30B_A3B.as_bytes(), &with("all")).unwrap();
        // 48 layers of 128 experts with 3 matrices of 2048 and 768
        // channels, and the attention.
        let experts = 4 * 48 * 128 * 3 * (2048 + 768);
        assert!(
            src.replace("\n// ", " ")
                .contains("Rank-4 LoRA on q, k, v, o, gate, up and down adds 210,960,384 params"),
            "{src}"
        );
        let m = compile(&src);
        assert_eq!(param_count(&m), 30_532_122_624 + 13_369_344 / 4 + experts);
        // One update for each layer of the attention and one that holds
        // those of all experts for each of their matrices.
        let updates = crate::lora::updates(&m.graph).unwrap();
        assert_eq!(updates.len(), 48 * 7);
        assert_eq!(updates.iter().filter(|u| u.picked).count(), 48 * 3);
        assert!(
            m.train
                .as_ref()
                .unwrap()
                .frozen
                .iter()
                .all(|f| !f.contains("lora"))
        );

        // One matrix of the experts alone, and the experts next to a shared
        // expert, which stays as it is.
        for (config, layers) in [(QWEN3_30B_A3B, 48), (QWEN1_5_MOE_A2_7B, 24)] {
            for targets in ["gate", "up", "down", "gate,down", "gate,up,down"] {
                let m = compile(&hf_program(config.as_bytes(), &with(targets)).unwrap());
                let updates = crate::lora::updates(&m.graph).unwrap();
                assert_eq!(updates.len(), layers * targets.split(',').count());
                assert!(updates.iter().all(|u| u.picked));
            }
        }
    }

    #[test]
    fn defaults_are_those_of_transformers() {
        // Llama 2 configs leave out the key/value heads and rope_theta.
        let s = SMOLLM2_135M
            .replace(r#""num_key_value_heads": 3,"#, "")
            .replace(r#""rope_theta": 100000,"#, "")
            .replace(r#""tie_word_embeddings": true,"#, "");
        let src = hf_program(s.as_bytes(), &opts()).unwrap();
        assert!(src.contains("const NKV = 9;") && src.contains("const THETA = 10000.0;"));
        assert!(src.contains("\"lm_head.weight\""));
        // Newer configs keep the base in rope_parameters.
        let s = edited(r#""rope_parameters": {"rope_type": "default", "rope_theta": 500000.0}"#);
        let src = hf_program(s.as_bytes(), &opts()).unwrap();
        assert!(src.contains("const THETA = 500000.0;"));
    }

    #[test]
    fn a_window_as_long_as_the_context_changes_nothing() {
        let mistral = edited(r#""architectures": ["MistralForCausalLM"]"#);
        for (window, ok) in [
            ("null", true),
            ("128", true),
            ("4096", true),
            ("127", false),
        ] {
            let s = edited(&format!(r#""sliding_window": {window}"#));
            let s = s.replace("LlamaForCausalLM", "MistralForCausalLM");
            assert_eq!(hf_program(s.as_bytes(), &opts()).is_ok(), ok, "{window}");
        }
        assert!(hf_program(mistral.as_bytes(), &opts()).is_ok());
        // Qwen2 and Qwen3 use their window only with use_sliding_window.
        for arch in ["Qwen2ForCausalLM", "Qwen3ForCausalLM"] {
            let qwen = edited(r#""sliding_window": 64"#).replace("LlamaForCausalLM", arch);
            assert!(hf_program(qwen.as_bytes(), &opts()).is_ok());
            let on = qwen.replacen('{', r#"{"use_sliding_window": true,"#, 1);
            let e = hf_program(on.as_bytes(), &opts()).unwrap_err();
            assert!(
                e.contains("`sliding_window` is 64, shorter than the context of 128"),
                "{e}"
            );
        }
        let on = QWEN3_0_6B.replace(
            r#""use_sliding_window": false"#,
            r#""use_sliding_window": true"#,
        );
        let on = on.replace(r#""sliding_window": null"#, r#""sliding_window": 128"#);
        assert!(hf_program(on.as_bytes(), &opts()).is_ok());
        // One layer with a window is enough to need it.
        let types =
            r#""layer_types": ["full_attention", "sliding_attention"], "sliding_window": 64"#;
        let some = edited(types).replace("LlamaForCausalLM", "Qwen2ForCausalLM");
        assert!(hf_program(some.as_bytes(), &opts()).is_err());
        // The longest context is the shorter of the window and the
        // positions.
        assert_eq!(hf_longest(on.as_bytes()), Ok(Some(128)));
        assert_eq!(hf_longest(QWEN3_0_6B.as_bytes()), Ok(Some(40960)));
        let none = edited(r#""max_position_embeddings": null"#);
        assert_eq!(hf_longest(none.as_bytes()), Ok(None));
    }

    /// The RoPE scaling of Llama 3.2 1B's config.json.
    const LLAMA3: &str = r#"{"factor": 32.0, "high_freq_factor": 4.0, "low_freq_factor": 1.0,
        "original_max_position_embeddings": 8192, "rope_type": "llama3"}"#;

    /// A config with Llama 3.2 1B's heads and RoPE at toy size: one layer
    /// with two heads of 64 channels.
    fn llama3_toy(rope: &str) -> String {
        edited(&format!(r#""rope_scaling": {rope}"#))
            .replace(r#""hidden_size": 576"#, r#""hidden_size": 128"#)
            .replace(r#""num_attention_heads": 9"#, r#""num_attention_heads": 2"#)
            .replace(r#""num_key_value_heads": 3"#, r#""num_key_value_heads": 1"#)
            .replace(r#""num_hidden_layers": 30"#, r#""num_hidden_layers": 1"#)
            .replace(r#""intermediate_size": 1536"#, r#""intermediate_size": 64"#)
            .replace(r#""vocab_size": 49152"#, r#""vocab_size": 32"#)
            .replace(r#""rope_theta": 100000"#, r#""rope_theta": 500000.0"#)
    }

    /// The frequencies that the program's `rope_freq` computes.
    fn rope_freqs(src: &str) -> Vec<f64> {
        let o = NewOptions {
            batch: 1,
            context: 4,
            file: "model.frugl".into(),
            sharded: false,
            lora: None,
            tune: Tune::Text,
        };
        let m = compile(&hf_program(src.as_bytes(), &o).unwrap());
        let g = &m.graph;
        let mut env = frugl_interp::Env::<f32>::new(g, 0);
        for (i, input) in g.inputs.iter().enumerate() {
            let zeros = vec![0.0; input.ty.elems()];
            env.inputs[i] = Some(frugl_interp::Tensor::new(input.ty.shape.clone(), zeros));
        }
        let vals = frugl_interp::eval_nodes(g, &env).unwrap();
        let last = g
            .nodes
            .iter()
            .rposition(|n| n.origin.scope.ends_with("rope_freq"));
        vals[last.expect("no node of rope_freq")].to_f64()
    }

    #[test]
    fn llama3_rope_scaling_matches_transformers() {
        let src = hf_program(llama3_toy(LLAMA3).as_bytes(), &opts()).unwrap();
        assert!(src.contains("as Llama 3 scales it (factor 32)"), "{src}");
        assert!(src.contains("const FACTOR = 32.0;  const LOW = 1.0;  const HIGH = 4.0;"));
        assert!(src.contains("const OLD = 8192.0;"));
        let f = rope_freqs(&llama3_toy(LLAMA3));
        assert_eq!(f.len(), 32);
        // transformers 5.26 for Llama 3.2 1B: pairs 0 to 14 keep their
        // frequency, 15 to 17 are blended and 18 on are 32 times slower.
        for (i, want) in [
            (0, 1.0),
            (1, 0.663601279258728),
            (14, 0.0032114461064338684),
            (15, 0.0012905480107292533),
            (16, 0.000429556705057621),
            (17, 9.708286233944818e-05),
            (18, 1.9461638657958247e-05),
            (31, 9.418306490260875e-08),
        ] {
            assert!(
                (f[i] - want).abs() <= 2e-6 * want,
                "pair {i}: {} {want}",
                f[i]
            );
        }
        // Newer configs give the scaling in rope_parameters, which
        // rope_scaling may repeat.
        let both = llama3_toy(LLAMA3).replacen(
            '{',
            &format!(
                r#"{{"rope_parameters": {},"#,
                LLAMA3.replace('}', r#", "rope_theta": 500000.0}"#)
            ),
            1,
        );
        assert_eq!(rope_freqs(&both), f);
        // Llama 3.1 8B scales by 8 and its heads have 128 channels.
        let src = llama3_toy(&LLAMA3.replace("32.0", "8.0"))
            .replace(r#""hidden_size": 128"#, r#""hidden_size": 256"#);
        let f = rope_freqs(&src);
        for (i, want) in [
            (28, 0.0032114461064338684),
            (29, 0.0021665706299245358),
            (34, 0.0001785077911335975),
            (35, 9.556212171446532e-05),
            (63, 3.068925877869333e-07),
        ] {
            assert!(
                (f[i] - want).abs() <= 2e-6 * want,
                "pair {i}: {} {want}",
                f[i]
            );
        }
    }

    #[test]
    fn refusals_name_the_field() {
        for (edit, field) in [
            (
                r#""rope_scaling": {"type": "linear", "factor": 2.0}"#,
                "`rope_scaling.rope_type` is linear",
            ),
            (
                r#""rope_scaling": {"rope_type": "dynamic", "factor": 2.0}"#,
                "`rope_scaling.rope_type` is dynamic",
            ),
            (
                r#""rope_parameters": {"rope_type": "yarn"}"#,
                "`rope_parameters.rope_type` is yarn",
            ),
            (
                r#""rope_scaling": {"rope_type": "longrope"}"#,
                "`rope_scaling.rope_type` is longrope",
            ),
            (
                r#""rope_scaling": {"factor": 32.0, "rope_type": "llama3"}"#,
                "`rope_scaling.rope_type` is llama3 without `low_freq_factor`",
            ),
            (
                &format!(r#""rope_scaling": {}"#, LLAMA3.replace("4.0", "1.0")),
                "`rope_scaling.high_freq_factor` is not above `low_freq_factor`",
            ),
            (
                &format!(r#""rope_scaling": {}"#, LLAMA3.replace("32.0", "0.5")),
                "`rope_scaling.factor` is below 1",
            ),
            (
                &format!(r#""rope_scaling": {}"#, LLAMA3.replace("8192", "-1")),
                "`rope_scaling.original_max_position_embeddings` is not a number above 0",
            ),
            (
                &format!(
                    r#""rope_scaling": {}, "rope_parameters": {}"#,
                    LLAMA3,
                    LLAMA3.replace("32.0", "8.0")
                ),
                "`rope_scaling` differs from `rope_parameters`",
            ),
            (
                &format!(
                    r#""rope_scaling": {{"rope_type": "default"}}, "rope_parameters": {}"#,
                    LLAMA3
                ),
                "`rope_scaling` differs from `rope_parameters`",
            ),
            (
                r#""architectures": ["MixtralForCausalLM"]"#,
                "`architectures` is MixtralForCausalLM",
            ),
            (
                r#""architectures": ["GemmaForCausalLM"]"#,
                "`architectures` is GemmaForCausalLM",
            ),
            (r#""hidden_act": "gelu""#, "`hidden_act` is not silu"),
            (r#""attention_bias": true"#, "`attention_bias` is true"),
            (r#""mlp_bias": true"#, "`mlp_bias` is true"),
            (
                r#""head_dim": 0"#,
                "`head_dim` is not a positive whole number",
            ),
            (r#""head_dim": 63"#, "the heads have 63 channels"),
            (
                r#""architectures": ["Qwen3NextForCausalLM"]"#,
                "`architectures` is Qwen3NextForCausalLM",
            ),
            (
                r#""hidden_size": 577"#,
                "`hidden_size` 577 is not a multiple",
            ),
            (
                r#""partial_rotary_factor": 0.5"#,
                "`partial_rotary_factor` is not 1",
            ),
            (
                r#""attention_dropout": 0.1"#,
                "`attention_dropout` is not 0",
            ),
            (
                r#""quantization_config": {"bits": 4}"#,
                "Use the original model that it was made from. With --weights q4",
            ),
            (
                r#""quantization": {"group_size": 32, "bits": 4}"#,
                "`quantization` is set",
            ),
            (
                r#""num_key_value_heads": 2"#,
                "is not a multiple of `num_key_value_heads` 2",
            ),
            (
                r#""hidden_size": 0"#,
                "`hidden_size` is not a positive whole number",
            ),
        ] {
            let e = hf_program(edited(edit).as_bytes(), &opts()).unwrap_err();
            assert!(e.contains(field), "{edit}: {e}");
        }
        let e = hf_program(b"{}", &opts()).unwrap_err();
        assert!(e.contains("no `architectures`"), "{e}");
        let no_layers = SMOLLM2_135M.replace(r#""num_hidden_layers": 30,"#, "");
        let e = hf_program(no_layers.as_bytes(), &opts()).unwrap_err();
        assert!(e.contains("no `num_hidden_layers`"), "{e}");
        // Qwen3 has no biases unless attention_bias asks for them on all
        // four projections, which the program does not write.
        let bias = QWEN3_0_6B.replace(r#""attention_bias": false"#, r#""attention_bias": true"#);
        let e = hf_program(bias.as_bytes(), &opts()).unwrap_err();
        assert!(e.contains("`attention_bias` is true"), "{e}");
    }

    /// A class without a program gets the design that its config shows and a
    /// model near it, after the words that the app and the site read.
    #[test]
    fn an_unknown_class_names_its_design_and_the_nearest_model() {
        for (config, want) in [
            (
                r#""architectures": ["GptOssForCausalLM"], "num_local_experts": 32,
                "quantization_config": {"quant_method": "mxfp4"}"#,
                "`architectures` is GptOssForCausalLM. Its design is a mixture of experts and \
                 weights stored as mxfp4, for which frugl has no program yet. The nearest \
                 model that works is google/gemma-4-26B-A4B-it.",
            ),
            (
                r#""architectures": ["Mamba2ForCausalLM"], "state_size": 128"#,
                "layers that have no attention, for which frugl has no program yet. The \
                 nearest model that works is LiquidAI/LFM3-1.7B.",
            ),
            (
                r#""architectures": ["OPTForCausalLM"], "word_embed_proj_dim": 768"#,
                "an embedding for each position, for which frugl has no program yet. The \
                 nearest model that works is openai-community/gpt2.",
            ),
            (
                r#""architectures": ["Phi3ForCausalLM"], "num_experts": null"#,
                "attention and an MLP in every layer, for which frugl has no program yet. The \
                 nearest model that works is Qwen/Qwen3-4B.",
            ),
            (
                r#""architectures": ["GraniteMoeHybridForCausalLM"], "num_local_experts": 0,
                "model_type": "granitemoehybrid", "mamba_d_conv": 4, "layer_types": ["attention"]"#,
                "attention and an MLP in every layer, for which frugl has no program yet. The \
                 nearest model that works is ibm-granite/granite-4.2-3b.",
            ),
        ] {
            let e = hf_program(format!("{{{config}}}").as_bytes(), &opts()).unwrap_err();
            assert!(e.contains(want), "{e}");
        }
    }
}

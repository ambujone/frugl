//! The program of a Gemma 4 text model, `Gemma4ForCausalLM` or
//! `Gemma4UnifiedForCausalLM`, as transformers' `modeling_gemma4.py` and
//! `modeling_gemma4_unified.py` compute it. The models on the Hub have it
//! inside a `Gemma4ForConditionalGeneration` or a
//! `Gemma4UnifiedForConditionalGeneration`.
//!
//! It differs from Gemma 3 in these ways. RMSNorm scales by `w`, and the
//! values of attention go through one without a weight. The layers with
//! full attention have wider heads than those with a sliding window, and
//! RoPE turns only the first pairs of their channels. The last layers have
//! no keys and values of their own: each reads those of the last earlier
//! layer of its kind and their MLP may be twice as wide. Every layer
//! scales its output by a constant. In E2B and E4B it also takes an input of
//! its own, made from the tokens and the embedding. In the larger models the
//! layers with full attention have their own number of key/value heads and
//! one matrix gives their keys and values. In 26B-A4B each layer adds a
//! mixture of experts to its MLP. The logits go through a soft cap.
//!
//! Layers with different sizes have params of their own, stacked over the
//! layers with those sizes.

use super::gemma3::{count, flag, full_layers, positive};
use super::{
    LORA_FN, Lora, NewOptions, PER_LAYER, RANK_FN, WeightFiles, adapted_block, comment, count_of,
    grouped, lora_consts, lora_rate,
};
use super::{readable_weights, refused, train_block, usage};
use crate::json::Json;
use crate::quantized::{self, Reads};
use std::collections::HashSet;

const ARCHS: [&str; 2] = ["Gemma4ForCausalLM", "Gemma4UnifiedForCausalLM"];

/// The `max_position_embeddings` of a config that has none.
pub(super) const POSITIONS: u64 = 131_072;

/// Whether `config` is a JSON object whose `architectures` is Gemma 4's.
pub(super) fn is_gemma4(config: &Json) -> bool {
    arch(config).is_some()
}

fn arch(config: &Json) -> Option<&'static str> {
    match config.get("architectures") {
        Some(Json::Arr(a)) if a.len() == 1 => {
            ARCHS.into_iter().find(|arch| a[0].as_str() == Some(arch))
        }
        _ => None,
    }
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
    /// Key/value heads with a sliding window and with full attention.
    kv_heads: [u64; 2],
    /// Whether one matrix gives the keys and the values with full attention.
    joined: bool,
    /// Channels of a head with a sliding window and of one with full
    /// attention.
    head: [u64; 2],
    /// Channels of the MLP, and of that of the layers that share keys.
    mlp: [u64; 2],
    /// Channels of the input that each layer has of its own, 0 if it has
    /// none.
    side: u64,
    /// The experts of a layer, those that a token goes through and the
    /// channels inside one, if the model has any.
    experts: Option<[u64; 3]>,
    /// Whether each layer has full attention rather than a sliding window.
    full: Vec<bool>,
    /// The first layer that reads the keys and values of an earlier one.
    shared: usize,
    window: u64,
    /// The base of RoPE with a sliding window and with full attention.
    theta: [f64; 2],
    /// Pairs of channels that RoPE turns with full attention.
    turned: u64,
    cap: Option<f64>,
    eps: f64,
    tied: bool,
}

pub(super) fn program(config: &Json, o: &NewOptions) -> Result<String, String> {
    Ok(write(&read(config)?, o))
}

/// Reads `config` as transformers' `Gemma4TextConfig` does, with its
/// defaults for the fields that a config leaves out.
fn read(j: &Json) -> Result<Config, String> {
    let layers = count(j, "num_hidden_layers", 30)?;
    let full = match full_layers(j, layers, "sliding_attention")? {
        Some(full) => full,
        None => (1..=layers).map(|i| i % 6 == 0).collect(),
    };
    // transformers changes the last layer of such a config.
    if full.last() != Some(&true) {
        return Err(refused("layer_types", "does not end with full_attention"));
    }
    let heads = count(j, "num_attention_heads", 8)?;
    let joined = flag(j, "attention_k_eq_v", false)?;
    let local = ("num_key_value_heads", count(j, "num_key_value_heads", 4)?);
    let head = count(j, "head_dim", 256)?;
    let of_full = of_full_layers(j, &full, [head, local.1])?;
    let field = "num_global_key_value_heads";
    let global = match (of_full, j.get(field)) {
        (Some([_, n]), _) => (local.0, n),
        (None, Some(n)) if joined && *n != Json::Null => (field, count(j, field, 0)?),
        _ => local,
    };
    for (name, n) in [local, global] {
        if !heads.is_multiple_of(n) {
            return Err(format!(
                "`num_attention_heads` {heads} is not a multiple of `{name}` {n}"
            ));
        }
    }
    let head = match of_full {
        Some([n, _]) => [head, n],
        None => [head, count(j, "global_head_dim", 512)?],
    };
    for (name, n) in ["head_dim", "global_head_dim"].iter().zip(head) {
        if !n.is_multiple_of(2) {
            return Err(format!(
                "`{name}` is {n}. RoPE turns pairs of channels, so it needs an even number"
            ));
        }
    }
    if j.get("hidden_activation")
        .is_some_and(|a| a.as_str() != Some("gelu_pytorch_tanh"))
    {
        return Err(refused("hidden_activation", "is not gelu_pytorch_tanh"));
    }
    if flag(j, "attention_bias", false)? {
        return Err(refused("attention_bias", "is true"));
    }
    let experts = match flag(j, "enable_moe_block", false)? {
        false => None,
        true => {
            let fields = ["num_experts", "top_k_experts", "moe_intermediate_size"];
            if let Some(field) = fields.iter().find(|f| j.get(f).is_none()) {
                return Err(refused(field, "is missing"));
            }
            let [n, top, _] = [count(j, fields[0], 0)?, count(j, fields[1], 0)?, 0];
            if top > n {
                return Err(refused("top_k_experts", "is above `num_experts`"));
            }
            Some([n, top, count(j, fields[2], 0)?])
        }
    };
    // With `vision` only the tokens of an image see later ones.
    if j.get("use_bidirectional_attention")
        .is_some_and(|b| b.as_str() != Some("vision"))
    {
        return Err(refused("use_bidirectional_attention", "is set"));
    }
    if j.get("attention_dropout")
        .is_some_and(|p| p.as_f64() != Some(0.0))
    {
        return Err(refused("attention_dropout", "is not 0"));
    }
    // MLX names the experts of a mixture in another way.
    let reads = match flag(j, "enable_moe_block", false)? {
        true => Reads::Floats,
        false => Reads::FloatsAndMlx,
    };
    readable_weights(j, |v| quantized::known(reads, v))?;

    let vocab = count(j, "vocab_size", 262_144)?;
    let arch = arch(j).expect("is_gemma4 checks");
    let side = match j.get("hidden_size_per_layer_input").map(Json::as_u64) {
        Some(Some(0)) => 0,
        None if arch == ARCHS[1] => 0,
        _ => count(j, "hidden_size_per_layer_input", 256)?,
    };
    if side > 0 && count(j, "vocab_size_per_layer_input", 262_144)? != vocab {
        return Err(refused("vocab_size_per_layer_input", "is not `vocab_size`"));
    }

    let shared = match j.get("num_kv_shared_layers").map(Json::as_u64) {
        None => 0,
        Some(Some(n)) if n < layers => n,
        Some(_) => return Err(refused("num_kv_shared_layers", "is not below the layers")),
    };
    let shared = (layers - shared) as usize;
    for kind in [false, true] {
        if !full[..shared].contains(&kind) {
            return Err(refused(
                "layer_types",
                "gives a kind of layer no keys and values of its own",
            ));
        }
    }
    let mlp = count(j, "intermediate_size", 9216)?;
    let wide = flag(j, "use_double_wide_mlp", false)?;

    let mut theta = [10_000.0, 1_000_000.0];
    let mut part = 0.25;
    if let Some(p) = j.get("rope_parameters") {
        let kinds = [
            ("sliding_attention", "default"),
            ("full_attention", "proportional"),
        ];
        for ((name, kind), theta) in kinds.into_iter().zip(&mut theta) {
            let at = format!("rope_parameters.{name}");
            let Some(rope) = p.get(name) else {
                return Err(refused(&at, "is not set"));
            };
            if rope.get("rope_type").map(Json::as_str) != Some(Some(kind)) {
                let field = format!("{at}.rope_type");
                return Err(refused(&field, &format!("is not {kind}")));
            }
            if rope.get("factor").is_some_and(|f| f.as_f64() != Some(1.0)) {
                return Err(refused(&format!("{at}.factor"), "is not 1"));
            }
            *theta = positive(rope, &format!("{at}."), "rope_theta", *theta)?;
        }
        let rope = p.get("full_attention").expect("read above");
        let at = "rope_parameters.full_attention.";
        part = positive(rope, at, "partial_rotary_factor", 1.0)?;
    }
    let turned = (head[1] as f64 * part / 2.0) as u64;
    if part > 1.0 || turned == 0 {
        return Err(refused(
            "partial_rotary_factor",
            &format!(
                "is {part}: RoPE turns pairs of a head's {} channels",
                head[1]
            ),
        ));
    }
    Ok(Config {
        arch,
        vocab,
        hidden: count(j, "hidden_size", 2304)?,
        heads,
        kv_heads: [local.1, global.1],
        joined,
        head,
        mlp: [mlp, if wide { 2 * mlp } else { mlp }],
        side,
        experts,
        full,
        shared,
        window: count(j, "sliding_window", 512)?,
        theta,
        turned,
        cap: match j.get("final_logit_softcapping") {
            None => None,
            Some(_) => Some(positive(j, "", "final_logit_softcapping", 1.0)?),
        },
        eps: positive(j, "", "rms_norm_eps", 1e-6)?,
        tied: flag(j, "tie_word_embeddings", true)?,
    })
}

/// The channels of a head and the key/value heads of the layers with full
/// attention, if `j` gives them in [`PER_LAYER`]. transformers 5.27 saves them
/// there, by the number of the layer, and leaves out `global_head_dim` and
/// `num_global_key_value_heads`. `local` are those of the other layers.
fn of_full_layers(j: &Json, full: &[bool], local: [u64; 2]) -> Result<Option<[u64; 2]>, String> {
    let Some(Json::Obj(own)) = j.get(PER_LAYER) else {
        return Ok(None);
    };
    let mut sizes = vec![local; full.len()];
    for (layer, fields) in own {
        let at = format!("{PER_LAYER}.{layer}");
        let (Some(size), Json::Obj(fields)) = (
            layer.parse().ok().and_then(|i: usize| sizes.get_mut(i)),
            fields,
        ) else {
            return Err(refused(&at, "is not a layer of the model"));
        };
        for (field, n) in fields {
            let name = format!("{at}.{field}");
            match field.as_str() {
                "head_dim" => size[0] = count_of(&name, n)?,
                "num_key_value_heads" => size[1] = count_of(&name, n)?,
                _ => return Err(refused(&name, "is set")),
            }
        }
    }
    let of = |kind| (sizes.iter().zip(full)).filter_map(move |(s, f)| (*f == kind).then_some(*s));
    let global = of(true).next().unwrap_or(local);
    if of(true).any(|s| s != global) || of(false).any(|s| s != local) {
        let why = "gives layers of one kind heads of different sizes";
        return Err(refused(PER_LAYER, why));
    }
    Ok(Some(global))
}

/// A run of layers of one kind that the program writes one loop for.
struct Run {
    full: bool,
    /// The first layer and the one after the last.
    layers: [usize; 2],
    /// Whether they read the keys and values of an earlier layer.
    shared: bool,
    /// Whether later layers read the keys and values of this one layer.
    read: bool,
}

impl Config {
    /// How many layers there are of the sizes of each param: all, those
    /// with a sliding window and with full attention, then those of the two
    /// that have their own keys.
    fn counts(&self) -> [u64; 5] {
        let count = |kind, layers: &[bool]| layers.iter().filter(|&&f| f == kind).count() as u64;
        let own = &self.full[..self.shared];
        [
            self.full.len() as u64,
            count(false, &self.full),
            count(true, &self.full),
            count(false, own),
            count(true, own),
        ]
    }

    /// Whether the layers that share keys have an MLP of their own sizes.
    fn wide(&self) -> bool {
        self.mlp[0] != self.mlp[1] && self.shared < self.full.len()
    }

    /// The channels of the queries and of the keys, of the layers with a
    /// sliding window and of those with full attention.
    fn channels(&self) -> [[u64; 2]; 2] {
        [0, 1].map(|i| [self.heads, self.kv_heads[i]].map(|n| n * self.head[i]))
    }

    fn params(&self) -> u64 {
        let (v, c, p) = (self.vocab, self.hidden, self.side);
        let [l, local, full, own_local, own_full] = self.counts();
        let attention: u64 = [(local, own_local), (full, own_full)]
            .into_iter()
            .zip(self.channels())
            .zip(
                self.head
                    .into_iter()
                    .zip([2, if self.joined { 1 } else { 2 }]),
            )
            .map(|(((n, own), [qc, kc]), (hs, kv))| {
                n * (2 * qc * c + hs) + own * (kv * kc * c + hs)
            })
            .sum();
        let own = self.shared as u64;
        let mlp = 3 * c * (own * self.mlp[0] + (l - own) * self.mlp[1]);
        let side = match p {
            0 => 0,
            _ => v * l * p + l * p * c + p + l * (2 * p + 1) * c,
        };
        // The experts, then a router with two scales and three norms.
        let experts = match self.experts {
            None => 0,
            Some([n, _, h]) => l * (n * 3 * h * c + n * c + n + c + 3 * c),
        };
        let head = if self.tied { 0 } else { v * c };
        // Four norms and the scale of a layer.
        v * c + side + attention + mlp + experts + l * (4 * c + 1) + c + head
    }

    /// The linear layers that `lora` adapts, as [`adapted_block`] takes
    /// them, each with the inputs and outputs of all of them together.
    fn adapted(&self, lora: Option<&Lora>) -> Vec<(Adapted, u64)> {
        let Some(lora) = lora else {
            return Vec::new();
        };
        let c = self.hidden;
        let [l, local, full, own_local, own_full] = self.counts();
        let [[qc, kc], [fqc, fkc]] = self.channels();
        let [h, wh] = self.mlp;
        let (narrow, wide) = match self.wide() {
            true => (self.shared as u64, l - self.shared as u64),
            false => (l, 0),
        };
        let n = if wide > 0 { "LN" } else { "L" };
        let full_v = if self.joined { 0 } else { own_full };
        let all: [(&str, Adapted, u64); 14] = [
            ("q", ("q", "LS", "C", "QC"), local * (c + qc)),
            ("k", ("k", "KS", "C", "KC"), own_local * (c + kc)),
            ("v", ("v", "KS", "C", "KC"), own_local * (c + kc)),
            ("o", ("o", "LS", "QC", "C"), local * (qc + c)),
            ("q", ("full_q", "LF", "C", "FQC"), full * (c + fqc)),
            ("k", ("full_k", "KF", "C", "FKC"), own_full * (c + fkc)),
            ("v", ("full_v", "KF", "C", "FKC"), full_v * (c + fkc)),
            ("o", ("full_o", "LF", "FQC", "C"), full * (fqc + c)),
            ("gate", ("gate", n, "C", "H"), narrow * (c + h)),
            ("up", ("up", n, "C", "H"), narrow * (c + h)),
            ("down", ("down", n, "H", "C"), narrow * (h + c)),
            ("gate", ("wide_gate", "LW", "C", "WH"), wide * (c + wh)),
            ("up", ("wide_up", "LW", "C", "WH"), wide * (c + wh)),
            ("down", ("wide_down", "LW", "WH", "C"), wide * (wh + c)),
        ];
        let adapted = all.into_iter().filter(|a| lora.adapts(a.0) && a.2 > 0);
        adapted.map(|(_, layer, sizes)| (layer, sizes)).collect()
    }

    /// The layer whose keys and values the shared layers of a kind read.
    fn source(&self, full: bool) -> usize {
        let own = &self.full[..self.shared];
        own.iter().rposition(|&f| f == full).expect("read checks")
    }

    fn runs(&self) -> Vec<Run> {
        let shares = self.shared < self.full.len();
        let read = |l| shares && (l == self.source(false) || l == self.source(true));
        let kind = |l| (self.full[l], l >= self.shared, read(l));
        let mut runs = Vec::new();
        let mut l = 0;
        while l < self.full.len() {
            let (full, shared, read) = kind(l);
            let same = (l..self.full.len()).take_while(|&i| kind(i) == (full, shared, read));
            let end = if read { l + 1 } else { l + same.count() };
            runs.push(Run {
                full,
                layers: [l, end],
                shared,
                read,
            });
            l = end;
        }
        runs
    }

    /// The layers below `end` with full attention, or the others, as a list
    /// of indices for a tensor's name.
    fn layers(&self, full: bool, end: usize) -> String {
        super::list((0..end).filter(|&l| self.full[l] == full))
    }
}

/// Whether the tensor `name` holds keys or values of a layer that reads
/// those of an earlier layer. The files on the Hub still have them and
/// transformers ignores them. `names` are the tensors that the program
/// reads: the queries of such a layer but no keys. The tensors that pick the
/// tokens which the sparse attention of Qwen 4 reads are not read either if
/// the context of the program is so short that it reads every token.
pub(crate) fn unread_key(name: &str, names: &HashSet<String>) -> bool {
    let Some((layer, name)) = name.split_once(".self_attn.") else {
        return false;
    };
    let named = |name: &str| names.contains(&format!("{layer}.self_attn.{name}"));
    if name.starts_with("indexer.") {
        return named("q_proj.weight") && !named(name);
    }
    let keys = ["k_proj.weight", "v_proj.weight", "k_norm.weight"];
    keys.contains(&name) && named("q_proj.weight") && !keys.into_iter().any(named)
}

fn write(c: &Config, o: &NewOptions) -> String {
    let [l, local, full, own_local, own_full] = c.counts();
    let (shares, wide) = (c.shared < c.full.len(), c.wide());
    let lm_head = match c.tied {
        true => "an LM head tied to the embedding",
        false => "a separate LM head",
    };
    let w = WeightFiles::new(o.sharded);
    let lora = o.lora.as_ref();
    let adapted = c.adapted(lora);
    let sizes = adapted.iter().map(|a| a.1).sum();
    let sharing = match shares {
        true => format!(
            " The last {} layers read the keys and values of layers {} and {}{}.",
            c.full.len() - c.shared,
            c.source(false).min(c.source(true)),
            c.source(false).max(c.source(true)),
            if wide { " and have a wider MLP" } else { "" }
        ),
        false => String::new(),
    };
    let heads = |n: u64| format!("{n} key/value {}", if n == 1 { "head" } else { "heads" });
    let [kv, full_kv] = c.kv_heads;
    let full_heads = match (c.joined, full_kv == kv) {
        (false, true) => String::new(),
        (true, true) => " whose keys and values share a matrix".into(),
        _ => format!(" over {} that share a matrix", heads(full_kv)),
    };
    let side = match c.side {
        0 => String::new(),
        n => format!(" Each layer also takes {n} channels of its own for each token."),
    };
    let experts = match c.experts {
        None => String::new(),
        Some([n, top, _]) => format!(
            " Each layer adds a mixture of {n} experts, of which a token goes through {top}, \
             to its MLP."
        ),
    };
    let mut s = comment(&format!(
        "A {} model, written by `frugl new` from the model's config.json: \
         {l} layers, {} channels, {} query heads over {}, RMSNorm \
         with norms before and after attention and the MLP, query, key and value \
         norms, GeGLU and {lm_head}. {local} layers have a sliding window of {} \
         tokens, heads of {} channels and RoPE with base {}. {full} layers have \
         full attention, heads of {} channels{full_heads} and RoPE with base {} on {} of \
         them.{sharing}{side}{experts} {} params.{}",
        c.arch,
        c.hidden,
        c.heads,
        heads(kv),
        c.window,
        c.head[0],
        c.theta[0],
        c.head[1],
        c.theta[1],
        2 * c.turned,
        grouped(c.params()),
        lora.map_or(String::new(), |l| l.adds(sizes)),
    ));
    s += "//\n";
    s += &comment(
        "Layers of different sizes have params of their own. A list in the braces of \
         a tensor name, such as `{0..4,5..9}`, gives the layers that a param holds.",
    );
    s += &usage(&o.file, &w, lora.is_some(), o.tune, "");
    s += &format!(
        "const V = {};\n\
         const C = {};  const L = {l};  const H = {};\n\
         const NH = {};  const NKV = {};  const G = NH / NKV;   // query heads, key/value heads and group size\n\
         // Layers with a sliding window: how many, those with their own keys, head size.\n\
         const LS = {local};  const KS = {own_local};  const HS = {};  const R = HS / 2;\n\
         const QC = NH * HS;  const KC = NKV * HS;\n\
         const THETA = {:?};  const WINDOW = {};   // rope_theta, sliding_window\n\
         // Layers with full attention. RoPE turns the first FT pairs of a head.\n\
         const LF = {full};  const KF = {own_full};  const FHS = {};  const FR = FHS / 2;\n\
         const FKV = {full_kv};  const FG = NH / FKV;  const FQC = NH * FHS;  const FKC = FKV * FHS;\n\
         const FULL_THETA = {:?};  const FT = {};\n",
        c.vocab,
        c.hidden,
        c.mlp[0],
        c.heads,
        kv,
        c.head[0],
        c.theta[0],
        c.window,
        c.head[1],
        c.theta[1],
        c.turned,
    );
    if c.side > 0 {
        s += &format!(
            "const P = {};   // channels of the input that each layer has of its own\n",
            c.side
        );
    }
    if let Some([n, top, h]) = c.experts {
        s += &format!(
            "const E = {n};  const TOPK = {top};  const EH = {h};   // experts of a layer, those a token goes through and channels inside one\n"
        );
    }
    if wide {
        s += &format!(
            "const LN = {};  const LW = {};  const WH = {};   // layers with an MLP of H and of WH channels\n",
            c.shared,
            c.full.len() - c.shared,
            c.mlp[1]
        );
    }
    if let Some(cap) = c.cap {
        s += &format!("const CAP = {cap:?};   // final_logit_softcapping\n");
    }
    s += &format!("const B = {};  const T = {};\n", o.batch, o.context);
    if let Some(lora) = lora {
        s += &lora_consts(lora);
    }
    s += "\n";

    s += &adapted_block("Gemma4", &model(c), &adapters(&adapted));
    s += &functions(c, &adapters(&adapted));
    s += &forward(c);
    let side = if c.side > 0 { ", ple" } else { "" };
    let head = if c.tied { "" } else { ", lm_head" };
    let scales = match c.experts {
        Some(_) => "layer_scale, router_scale, expert_scale",
        None => "layer_scale",
    };
    let names = format!("wte{side}, *_norm, *_w, {scales}{head}");
    let frozen = lora.map(|l| (names, l.weights));
    let train = train_block("Gemma4", w.weights, frozen, o.tune, ["", ""]);
    s += &match lora {
        // At 1e-3 the loss of 12B falls and then rises again. E2B learns at
        // that rate. The line is between E4B, with 7.5 billion params, and 12B.
        Some(_) if c.params() > 10_000_000_000 => {
            let usual = format!("lr = {}", lora_rate(o.tune));
            train.replacen(&usual, "lr = 1e-4", 1)
        }
        Some(_) => train,
        // It is not a param in transformers either.
        None => {
            let steps = "  steps     200;\n";
            train.replacen(steps, &format!("  freeze    layer_scale;\n{steps}"), 1)
        }
    };
    s
}

fn adapters(adapted: &[(Adapted, u64)]) -> Vec<Adapted> {
    adapted.iter().map(|a| a.0).collect()
}

/// The params of the model: the name, the type, the initializer and the
/// tensor of each.
fn model(c: &Config) -> Vec<(&'static str, &'static str, &'static str, String)> {
    let std = "normal(0.02)";
    let whole = |w: &str| format!("\"model.{w}\"");
    let layer = |w: &str| format!("\"model.layers.{{}}.{w}\"");
    let mut params = vec![("wte", "f32[V, C]", std, whole("embed_tokens.weight"))];
    if c.side > 0 {
        params.extend([
            (
                "ple",
                "f32[V, L * P]",
                std,
                whole("embed_tokens_per_layer.weight"),
            ),
            (
                "ple_w",
                "f32[L * P, C]",
                std,
                whole("per_layer_model_projection.weight"),
            ),
            (
                "ple_norm",
                "f32[P]",
                "ones",
                whole("per_layer_projection_norm.weight"),
            ),
        ]);
    }
    params.push((
        "attn_norm",
        "f32[L, C]",
        "ones",
        layer("input_layernorm.weight"),
    ));
    for full in [false, true] {
        let names = match full {
            false => ATTENTION,
            true => FULL_ATTENTION,
        };
        let all = c.layers(full, c.full.len());
        let own = c.layers(full, c.shared);
        for ((name, ty), tensor) in names.into_iter().zip(ATTENTION_TENSORS) {
            if name == "full_v_w" && c.joined {
                continue;
            }
            let key = tensor.starts_with(['k', 'v']);
            let layers = if key { &own } else { &all };
            let init = if tensor.ends_with("norm") {
                "ones"
            } else {
                std
            };
            let from = format!("\"model.layers.{{{layers}}}.self_attn.{tensor}.weight\"");
            params.push((name, ty, init, from));
        }
    }
    params.push((
        "attn_out_norm",
        "f32[L, C]",
        "ones",
        layer("post_attention_layernorm.weight"),
    ));
    params.push((
        "mlp_norm",
        "f32[L, C]",
        "ones",
        layer("pre_feedforward_layernorm.weight"),
    ));
    let (n, shared) = (c.full.len(), c.shared);
    let mlps = match c.wide() {
        true => vec![
            (NARROW_MLP, format!("0..{shared}")),
            (WIDE_MLP, format!("{shared}..{n}")),
        ],
        false => vec![(MLP, String::new())],
    };
    for (names, layers) in mlps {
        for ((name, ty), tensor) in names.into_iter().zip(["gate_proj", "up_proj", "down_proj"]) {
            let from = format!("\"model.layers.{{{layers}}}.mlp.{tensor}.weight\"");
            params.push((name, ty, std, from));
        }
    }
    params.push((
        "mlp_out_norm",
        "f32[L, C]",
        "ones",
        layer("post_feedforward_layernorm.weight"),
    ));
    if c.side > 0 {
        params.extend([
            (
                "ple_gate_w",
                "f32[L, P, C]",
                std,
                layer("per_layer_input_gate.weight"),
            ),
            (
                "ple_out_w",
                "f32[L, C, P]",
                std,
                layer("per_layer_projection.weight"),
            ),
            (
                "ple_out_norm",
                "f32[L, C]",
                "ones",
                layer("post_per_layer_input_norm.weight"),
            ),
        ]);
    }
    if c.experts.is_some() {
        let norm = |w: &str| layer(&format!("{w}.weight"));
        params.extend([
            (
                "mlp_part_norm",
                "f32[L, C]",
                "ones",
                norm("post_feedforward_layernorm_1"),
            ),
            (
                "expert_norm",
                "f32[L, C]",
                "ones",
                norm("pre_feedforward_layernorm_2"),
            ),
            (
                "expert_out_norm",
                "f32[L, C]",
                "ones",
                norm("post_feedforward_layernorm_2"),
            ),
            ("router_scale", "f32[L, C]", "ones", layer("router.scale")),
            ("router_w", "f32[L, E, C]", std, norm("router.proj")),
            (
                "expert_scale",
                "f32[L, E]",
                "ones",
                layer("router.per_expert_scale"),
            ),
            (
                "expert_gate_up_w",
                "f32[L, E, 2 * EH, C]",
                std,
                layer("experts.gate_up_proj"),
            ),
            (
                "expert_down_w",
                "f32[L, E, C, EH]",
                std,
                layer("experts.down_proj"),
            ),
        ]);
    }
    params.extend([
        ("layer_scale", "f32[L, 1]", "ones", layer("layer_scalar")),
        ("norm_w", "f32[C]", "ones", whole("norm.weight")),
    ]);
    if !c.tied {
        params.push(("lm_head", "f32[V, C]", std, "\"lm_head.weight\"".into()));
    }
    params
}

/// The params of attention and their types, in the order of
/// [`ATTENTION_TENSORS`].
const ATTENTION: [(&str, &str); 6] = [
    ("q_w", "f32[LS, QC, C]"),
    ("k_w", "f32[KS, KC, C]"),
    ("v_w", "f32[KS, KC, C]"),
    ("q_norm", "f32[LS, HS]"),
    ("k_norm", "f32[KS, HS]"),
    ("o_w", "f32[LS, C, QC]"),
];
const FULL_ATTENTION: [(&str, &str); 6] = [
    ("full_q_w", "f32[LF, FQC, C]"),
    ("full_k_w", "f32[KF, FKC, C]"),
    ("full_v_w", "f32[KF, FKC, C]"),
    ("full_q_norm", "f32[LF, FHS]"),
    ("full_k_norm", "f32[KF, FHS]"),
    ("full_o_w", "f32[LF, C, FQC]"),
];
const ATTENTION_TENSORS: [&str; 6] = ["q_proj", "k_proj", "v_proj", "q_norm", "k_norm", "o_proj"];

/// The params of the MLP and their types: of all layers, or of those with
/// their own keys and of the others.
const MLP: [(&str, &str); 3] = [
    ("gate_w", "f32[L, H, C]"),
    ("up_w", "f32[L, H, C]"),
    ("down_w", "f32[L, C, H]"),
];
const NARROW_MLP: [(&str, &str); 3] = [
    ("gate_w", "f32[LN, H, C]"),
    ("up_w", "f32[LN, H, C]"),
    ("down_w", "f32[LN, C, H]"),
];
const WIDE_MLP: [(&str, &str); 3] = [
    ("wide_gate_w", "f32[LW, WH, C]"),
    ("wide_up_w", "f32[LW, WH, C]"),
    ("wide_down_w", "f32[LW, C, WH]"),
];

/// The functions that `forward` calls, with LoRA on the linear layers
/// `adapters`.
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
// RMSNorm without a weight, and with one that scales.
fn unit[..N, D](x: f32[..N, D]) -> f32[..N, D] {{
  return x * rsqrt(mean(x * x, -1, keep) + {:e});
}}

fn rmsnorm[..N, D](x: f32[..N, D], w: f32[D]) -> f32[..N, D] {{
  return unit(x) * w;
}}

// GELU with the tanh approximation, transformers' gelu_pytorch_tanh.
fn gelu[..S](x: f32[..S]) -> f32[..S] {{
  return 0.5 * x * (1.0 + tanh(sqrt(2.0 / pi) * (x + 0.044715 * x * x * x)));
}}

// RoPE: the pair (x[i], x[i+N]) of a head with D = 2N channels turns by the
// angle of cosine ct[i] and sine st[i].
fn rope[K, M, D, N](x: f32[B, K, M, T, D], ct: f32[T, N], st: f32[T, N]) -> f32[B, K, M, T, D] {{
  return concat(x[:, :, :, :, 0:N] * ct - x[:, :, :, :, N:D] * st,
                x[:, :, :, :, N:D] * ct + x[:, :, :, :, 0:N] * st, axis = -1);
}}

// A group of M query heads reads each of K key/value heads. The scores are
// not scaled: the norms of the queries and keys learn the scale.
fn attend[K, M, D](q: f32[B, K, M, T, D], k: f32[B, K, 1, T, D], v: f32[B, K, 1, T, D], window: int) -> f32[B, T, K, M, D] {{
  let p = softmax(causal_mask(q @ k.T, window = window), -1);   // [B,K,M,T,T]
  return (p @ v).permute(0, 3, 1, 2, 4);
}}
"#,
        c.eps
    );
    if !adapters.is_empty() {
        s += LORA_FN;
    }
    for (pre, title, hs, r, kv, g, window) in [
        ("", "a sliding window", "HS", "R", "NKV", "G", "WINDOW"),
        ("full_", "full attention", "FHS", "FR", "FKV", "FG", "T"),
    ] {
        let [q, k, v] = ["q", "k", "v"].map(|t| linear(&format!("{pre}{t}"), "h"));
        // One matrix may give both the keys and the values.
        let (h, k, v) = match c.joined && pre == "full_" {
            true => {
                s += &format!(
                    "
// What the keys and the values of layer i with full attention are made of.
fn full_kv(m: Gemma4, h: f32[B, T, C], i: int) -> f32[B, T, FKC] {{
  return {k};
}}
"
                );
                ("kv: f32[B, T, FKC]", "kv".to_string(), "kv".to_string())
            }
            false => ("h: f32[B, T, C]", k, v),
        };
        let qc = if pre.is_empty() { "QC" } else { "FQC" };
        let o = linear(&format!("{pre}o"), "a");
        s += &format!(
            r#"
// The turned keys, the values and the attention of the layers with
// {title}, from the normalized input h. i is the number among them.
fn {pre}keys(m: Gemma4, {h}, i: int, ct: f32[T, {r}], st: f32[T, {r}]) -> f32[B, {kv}, 1, T, {hs}] {{
  let k = rmsnorm(({k}).reshape(B, T, {kv}, 1, {hs}), m.{pre}k_norm[i]);
  return rope(k.permute(0, 2, 3, 1, 4), ct, st);
}}

fn {pre}values(m: Gemma4, {h}, i: int) -> f32[B, {kv}, 1, T, {hs}] {{
  return unit(({v}).reshape(B, T, {kv}, 1, {hs})).permute(0, 2, 3, 1, 4);
}}

fn {pre}attention(m: Gemma4, h: f32[B, T, C], i: int, k: f32[B, {kv}, 1, T, {hs}], v: f32[B, {kv}, 1, T, {hs}], ct: f32[T, {r}], st: f32[T, {r}]) -> f32[B, T, C] {{
  let q = rmsnorm(({q}).reshape(B, T, {kv}, {g}, {hs}), m.{pre}q_norm[i]);
  let a = attend(rope(q.permute(0, 2, 3, 1, 4), ct, st), k, v, {window}).reshape(B, T, {qc});
  return {o};
}}
"#
        );
    }
    if c.experts.is_some() {
        s += RANK_FN;
        s += r#"
// The mixture of experts of layer l. The router gives each token a
// probability for each expert, the token goes through the TOPK most likely
// ones and their outputs are added, each times its share and its scale.
// `m.expert_gate_up_w[l][idx]` reads the weights of those experts where the
// model holds them.
fn experts(m: Gemma4, x: f32[B, T, C], l: int) -> f32[B, T, C] {
  let p = softmax((unit(x) * m.router_scale[l] * (1.0 / sqrt(C))) @ m.router_w[l].T, -1);   // [B,T,E]
  let picks = (rank(p).reshape(B, T, 1, E) == arange(TOPK).reshape(TOPK, 1)) as f32;   // [B,T,TOPK,E]
  let idx = sum(picks * arange(E), -1) as i32;         // [B,T,TOPK]: the expert of each rank
  let w = sum(picks * p.reshape(B, T, 1, E), -1);      // and its probability
  let w = w / sum(w, -1, keep) * m.expert_scale[l][idx];
  let h = rmsnorm(x, m.expert_norm[l]).reshape(B, T, 1, 1, C);
  let gu = h @ m.expert_gate_up_w[l][idx].T;           // [B,T,TOPK,1,2EH]: gate, then up
  let g = gelu(gu[:, :, :, :, :EH]) * gu[:, :, :, :, EH:];
  let y = (g @ m.expert_down_w[l][idx].T).reshape(B, T, TOPK, C);
  return sum(y * w.reshape(B, T, TOPK, 1), 2);
}
"#;
    }
    let mlps: &[&str] = if c.wide() { &["", "wide_"] } else { &[""] };
    for pre in mlps {
        let [gate, up] = ["gate", "up"].map(|t| linear(&format!("{pre}{t}"), "h"));
        let down = linear(&format!("{pre}down"), "g");
        let out = match c.experts {
            None => down,
            Some(_) => format!(
                "rmsnorm({down}, m.mlp_part_norm[l])\n                 \
                 + rmsnorm(experts(m, x, l), m.expert_out_norm[l])"
            ),
        };
        s += &format!(
            r#"
fn {pre}mlp(m: Gemma4, x: f32[B, T, C], l: int, i: int) -> f32[B, T, C] {{
  let h = rmsnorm(x, m.mlp_norm[l]);
  let g = gelu({gate}) * ({up});
  return x + rmsnorm({out}, m.mlp_out_norm[l]);
}}
"#
        );
    }
    if c.side == 0 {
        return s;
    }
    s += r#"
// The input that each layer has of its own, from the token and from its
// scaled embedding x.
fn own_inputs(m: Gemma4, idx: i32[B, T], x: f32[B, T, C]) -> f32[B, T, L, P] {
  let token = (m.ple[idx] * sqrt(P)).reshape(B, T, L, P);
  let h = (x @ m.ple_w.T * (1.0 / sqrt(C))).reshape(B, T, L, P);
  return (rmsnorm(h, m.ple_norm) + token) * (1.0 / sqrt(2.0));
}

// The end of layer l: it takes its own input e[l], then scales.
fn finish(m: Gemma4, x: f32[B, T, C], e: f32[B, T, L, P], l: int) -> f32[B, T, C] {
  let h = gelu(x @ m.ple_gate_w[l].T) * e[:, :, l, :];
  return (x + rmsnorm(h @ m.ple_out_w[l].T, m.ple_out_norm[l])) * m.layer_scale[l];
}
"#;
    s
}

fn forward(c: &Config) -> String {
    let turned = "exp(arange(FT) * (-log(FULL_THETA) / FR))";
    let frequencies = match c.turned == c.head[1] / 2 {
        true => turned.to_string(),
        false => format!("concat({turned}, 0.0 * arange(FR - FT), axis = 0)"),
    };
    let mut s = format!(
        "
fn forward(m: Gemma4, idx: i32[B, T]) -> f32[B, T, V] {{
  let pos = arange(T).reshape(T, 1);
  let angle = pos * exp(arange(R) * (-log(THETA) / R));   // [T, R]
  let ct = cos(angle);  let st = sin(angle);
  let full_angle = pos * {frequencies};   // [T, FR]
  let full_ct = cos(full_angle);  let full_st = sin(full_angle);
  var x = m.wte[idx] * sqrt(C);                           // scaled as transformers scales it
"
    );
    if c.side > 0 {
        s += "  let e = own_inputs(m, idx, x);\n";
    }
    // One loop for each run of layers of one kind.
    for run in c.runs() {
        let [a, b] = run.layers;
        let pre = if run.full { "full_" } else { "" };
        let turn = format!("{pre}ct, {pre}st");
        let others = c.full[..a].iter().filter(|&&f| f != run.full).count();
        let number = |l: &str, before: usize| match before {
            0 => l.to_string(),
            n => format!("{l} - {n}"),
        };
        // A layer that later ones read stands alone.
        let (l, i) = match run.read {
            true => (a.to_string(), (a - others).to_string()),
            false => ("l".to_string(), number("l", others)),
        };
        let mlp = match run.shared && c.wide() {
            true => format!("wide_mlp(m, x, {l}, {})", number(&l, c.shared)),
            false => format!("mlp(m, x, {l}, {l})"),
        };
        let joined = c.joined && run.full && !run.shared;
        let from = if joined { "kv" } else { "h" };
        let (keys, values) = (
            format!("{pre}keys(m, {from}, {i}, {turn})"),
            format!("{pre}values(m, {from}, {i})"),
        );
        let kv = match run.shared || run.read {
            true => format!("{pre}k, {pre}v"),
            false => format!("{keys}, {values}"),
        };
        let mut lines = vec![format!("let h = rmsnorm(x, m.attn_norm[{l}]);")];
        if joined {
            lines.push(format!("let kv = full_kv(m, h, {i});"));
        }
        if run.read {
            lines.push(format!("let {pre}k = {keys};"));
            lines.push(format!("let {pre}v = {values};"));
        }
        lines.push(format!(
            "x = x + rmsnorm({pre}attention(m, h, {i}, {kv}, {turn}), m.attn_out_norm[{l}]);"
        ));
        lines.push(match c.side {
            0 => format!("x = {mlp} * m.layer_scale[{l}];"),
            _ => format!("x = finish(m, {mlp}, e, {l});"),
        });
        if run.read {
            s += &format!("  // Layer {a}, whose keys and values later layers read too.\n");
            lines.iter().for_each(|line| s += &format!("  {line}\n"));
        } else {
            s += &format!("  for l in {a}..{b} {{\n");
            lines.iter().for_each(|line| s += &format!("    {line}\n"));
            s += "  }\n";
        }
    }
    let head = if c.tied { "wte" } else { "lm_head" };
    let logits = format!("rmsnorm(x, m.norm_w) @ m.{head}.T");
    s += &match c.cap {
        None => format!("  return {logits};\n}}\n"),
        Some(_) => format!("  return CAP * tanh(({logits}) / CAP);\n}}\n"),
    };
    s
}

#[cfg(test)]
mod tests {
    use super::super::{hf_longest, hf_program};
    use super::*;

    fn opts() -> NewOptions {
        NewOptions {
            batch: 1,
            context: 128,
            file: "model.frugl".into(),
            sharded: false,
            lora: None,
            tune: crate::Tune::Text,
        }
    }

    /// The config.json of Gemma 4 E2B, without the fields of its tokens and
    /// of its other parts, with `edit` in place of `from` in it.
    fn config(from: &str, edit: &str) -> String {
        let local = r#""sliding_attention", "#.repeat(4) + r#""full_attention""#;
        let types = vec![local; 7].join(", ");
        let config = format!(
            r#"{{"architectures": ["Gemma4ForConditionalGeneration"], "model_type": "gemma4",
                "tie_word_embeddings": true, "text_config": {{"attention_bias": false,
                "attention_dropout": 0.0, "attention_k_eq_v": false, "enable_moe_block": false,
                "final_logit_softcapping": 30.0, "global_head_dim": 512, "head_dim": 256,
                "hidden_activation": "gelu_pytorch_tanh", "hidden_size": 1536,
                "hidden_size_per_layer_input": 256, "intermediate_size": 6144,
                "layer_types": [{types}], "max_position_embeddings": 131072,
                "model_type": "gemma4_text", "num_attention_heads": 8, "num_hidden_layers": 35,
                "num_key_value_heads": 1, "num_kv_shared_layers": 20, "rms_norm_eps": 1e-06,
                "rope_parameters": {{"full_attention": {{"partial_rotary_factor": 0.25,
                  "rope_theta": 1000000.0, "rope_type": "proportional"}},
                  "sliding_attention": {{"rope_theta": 10000.0, "rope_type": "default"}}}},
                "sliding_window": 512, "tie_word_embeddings": true,
                "use_bidirectional_attention": null, "use_double_wide_mlp": true,
                "vocab_size": 262144, "vocab_size_per_layer_input": 262144}}}}"#
        );
        assert!(config.contains(from), "{from}");
        config.replacen(from, edit, 1)
    }

    fn compile(src: &str) -> frugl_front::Module {
        frugl_front::compile(src)
            .unwrap_or_else(|e| panic!("{}", frugl_front::render_all(&e, "new.frugl", src)))
    }

    fn params(m: &frugl_front::Module) -> usize {
        m.graph.params.iter().map(|p| p.ty.elems()).sum()
    }

    /// The count is that of the text tensors in the model's file without
    /// the keys and values that no layer reads.
    #[test]
    fn e2b_compiles_with_its_param_count() {
        let e2b = config("", "");
        let src = hf_program(e2b.as_bytes(), &opts()).unwrap();
        let header = src.replace("\n//", "");
        assert!(header.contains("4,628,569,379 params"), "{header}");
        assert!(header.contains("20 layers read the keys and values of layers 13 and 14 and have"));
        assert!(src.contains("\"model.layers.{0..4,5..9,10..14}.self_attn.k_proj.weight\""));
        assert!(src.contains("\"model.layers.{4,9,14}.self_attn.v_proj.weight\""));
        assert!(src.contains("\"model.layers.{15..35}.mlp.gate_proj.weight\""));
        assert!(src.contains("  freeze    layer_scale;\n"));
        let m = compile(&src);
        assert_eq!(params(&m), 4_628_569_379);
        assert_eq!(hf_longest(e2b.as_bytes()), Ok(Some(131_072)));
    }

    /// E4B has one more layer with a sliding window before each with full
    /// attention, two key/value heads and the same MLP in every layer.
    #[test]
    fn e4b_compiles_with_its_param_count() {
        let mut e4b = config("", "");
        for (from, edit) in [
            (
                r#""sliding_attention", "full_attention""#,
                r#""sliding_attention", "sliding_attention", "full_attention""#,
            ),
            (r#""hidden_size": 1536"#, r#""hidden_size": 2560"#),
            (
                r#""intermediate_size": 6144"#,
                r#""intermediate_size": 10240"#,
            ),
            (r#""num_hidden_layers": 35"#, r#""num_hidden_layers": 42"#),
            (r#""num_key_value_heads": 1"#, r#""num_key_value_heads": 2"#),
            (
                r#""num_kv_shared_layers": 20"#,
                r#""num_kv_shared_layers": 18"#,
            ),
            (
                r#""use_double_wide_mlp": true"#,
                r#""use_double_wide_mlp": false"#,
            ),
        ] {
            assert!(e4b.contains(from), "{from}");
            e4b = e4b.replace(from, edit);
        }
        let src = hf_program(e4b.as_bytes(), &opts()).unwrap();
        let header = src.replace("\n//", "");
        assert!(header.contains("7,463,013,418 params"), "{header}");
        assert!(header.contains("18 layers read the keys and values of layers 22 and 23. Each"));
        assert!(
            src.contains("\"model.layers.{0..5,6..11,12..17,18..23}.self_attn.k_proj.weight\"")
        );
        assert!(src.contains("\"model.layers.{5,11,17,23}.self_attn.v_proj.weight\""));
        assert!(src.contains("\"model.layers.{}.mlp.gate_proj.weight\""));
        assert_eq!(params(&compile(&src)), 7_463_013_418);
    }

    /// Without `use_double_wide_mlp` every layer has the same MLP, and
    /// without `num_kv_shared_layers` every layer has its own keys.
    #[test]
    fn other_shapes_compile_with_their_param_count() {
        for (from, edit) in [
            (r#""use_double_wide_mlp": true"#, r#""num_key": 1"#),
            (r#""num_kv_shared_layers": 20"#, r#""num_key": 1"#),
            (r#""num_key_value_heads": 1"#, r#""num_key_value_heads": 2"#),
            (
                r#""partial_rotary_factor": 0.25"#,
                r#""partial_rotary_factor": 1.0"#,
            ),
            (r#""final_logit_softcapping": 30.0, "#, ""),
            (
                r#""attention_k_eq_v": false"#,
                r#""attention_k_eq_v": true"#,
            ),
            (r#"_layer_input": 256"#, r#"_layer_input": 0"#),
            (
                r#""enable_moe_block": false"#,
                r#""enable_moe_block": true, "num_experts": 8, "top_k_experts": 2, "moe_intermediate_size": 64"#,
            ),
        ] {
            let config = config(from, edit);
            let m = compile(&hf_program(config.as_bytes(), &opts()).unwrap());
            let c = Json::parse(config.as_bytes()).unwrap();
            let text = super::super::multimodal::text_model(&c).unwrap().unwrap().1;
            assert_eq!(params(&m) as u64, read(&text).unwrap().params(), "{edit}");
        }
    }

    #[test]
    fn refusals_name_the_field() {
        for (from, edit, want) in [
            ("gelu_pytorch_tanh", "silu", "`hidden_activation`"),
            (
                r#""attention_bias": false"#,
                r#""attention_bias": true"#,
                "`attention_bias`",
            ),
            (
                r#""attention_dropout": 0.0"#,
                r#""attention_dropout": 0.1"#,
                "`attention_dropout`",
            ),
            (
                r#""enable_moe_block": false"#,
                r#""enable_moe_block": true"#,
                "`num_experts`",
            ),
            (
                r#"_attention": null"#,
                r#"_attention": "all""#,
                "`use_bidirectional_attention`",
            ),
            (
                r#"_layer_input": 262144"#,
                r#"_layer_input": 64"#,
                "`vocab_size_per_layer_input`",
            ),
            (
                r#""num_hidden_layers": 35"#,
                r#""num_hidden_layers": 34"#,
                "`layer_types`",
            ),
            (
                r#""num_kv_shared_layers": 20"#,
                r#""num_kv_shared_layers": 35"#,
                "`num_kv_shared_layers`",
            ),
            (
                r#""num_kv_shared_layers": 20"#,
                r#""num_kv_shared_layers": 32"#,
                "`layer_types`",
            ),
            (
                r#""num_key_value_heads": 1"#,
                r#""num_key_value_heads": 3"#,
                "`num_attention_heads`",
            ),
            (
                r#""rope_type": "default""#,
                r#""rope_type": "linear""#,
                "sliding_attention.rope_type`",
            ),
            (
                r#""rope_type": "proportional""#,
                r#""rope_type": "default""#,
                "full_attention.rope_type`",
            ),
            (
                r#""partial_rotary_factor": 0.25"#,
                r#""partial_rotary_factor": 2.0"#,
                "`partial_rotary_factor`",
            ),
        ] {
            let e = hf_program(config(from, edit).as_bytes(), &opts()).unwrap_err();
            assert!(e.contains(want), "{edit}: {e}");
        }
    }

    /// LoRA on every linear layer adds an update to each that
    /// `frugl export --merge-lora` finds and freezes every param of the
    /// program without LoRA.
    #[test]
    fn lora_adapts_the_linear_layers() {
        let base = compile(&hf_program(config("", "").as_bytes(), &opts()).unwrap());
        // q and o (1536 and 2048, or 4096 with full attention) in 28 and 7
        // layers, k and v (1536 to 256 or 512) in 12 and 3 and gate, up and
        // down (1536 and 6144 or 12288) in 15 and 20.
        let q = 28 * 3584 + 7 * 5632;
        let v = 12 * 1792 + 3 * 2048;
        let mlp = 3 * (15 * 7680 + 20 * 13824);
        for (targets, sizes, updates) in [
            ("all", 2 * q + 2 * v + mlp, 2 * 35 + 2 * 15 + 3 * 35),
            ("q,v", q + v, 35 + 15),
        ] {
            let lora = Some(Lora::new(16, Lora::targets(targets).unwrap()));
            let o = NewOptions { lora, ..opts() };
            let src = hf_program(config("", "").as_bytes(), &o).unwrap();
            let m = compile(&src);
            assert_eq!(params(&m), params(&base) + 16 * sizes);
            let header = src.replace("\n//", "");
            assert!(header.contains(&format!("adds {} params", grouped(16 * sizes as u64))));
            let names: Vec<&str> = base.graph.params.iter().map(|p| p.name.as_str()).collect();
            assert_eq!(m.train.as_ref().unwrap().frozen, names);
            assert_eq!(crate::lora::updates(&m.graph).unwrap().len(), updates);
        }
    }

    /// The LoRA of 12B gets worse again at the rate that E2B learns at.
    #[test]
    fn the_lora_of_12b_starts_at_a_lower_rate() {
        let b12 = r#"{"architectures": ["Gemma4UnifiedForCausalLM"], "attention_k_eq_v": true,
            "final_logit_softcapping": 30.0, "hidden_size": 3840, "intermediate_size": 15360,
            "num_attention_heads": 16, "num_global_key_value_heads": 1, "num_hidden_layers": 48,
            "num_key_value_heads": 8, "sliding_window": 1024}"#;
        for (tune, small, large) in [
            (crate::Tune::Text, "1e-3", "1e-4"),
            (crate::Tune::Chat, "1e-3", "1e-4"),
            (crate::Tune::Grpo, "3e-4", "1e-4"),
        ] {
            let lora = Some(Lora::new(16, Lora::targets("all").unwrap()));
            let o = NewOptions {
                lora,
                tune,
                ..opts()
            };
            for (config, params, lr) in [
                (config("", ""), "4,628,569,379 params", small),
                (b12.to_string(), "11,907,350,320 params", large),
            ] {
                let src = hf_program(config.as_bytes(), &o).unwrap();
                let header = src.replace("\n//", "");
                assert!(header.contains(params), "{header}");
                assert!(src.contains(&format!("AdamW(lr = {lr});")), "{params}");
            }
        }
    }

    /// transformers 5.27 saves the sizes of the layers with full attention for
    /// each of them. The program is that of the config on the Hub.
    #[test]
    fn reads_the_sizes_that_a_saved_config_gives_for_each_layer() {
        let with = |types: &str, sizes: &str| {
            let config = format!(
                r#"{{"architectures": ["{types}"], "attention_k_eq_v": true, "head_dim": 256,
                "hidden_size": 3840, "intermediate_size": 15360, "num_attention_heads": 16,
                "num_hidden_layers": 12, "num_key_value_heads": 8, {sizes}}}"#
            );
            hf_program(config.as_bytes(), &opts())
        };
        let gemma = |sizes: &str| with(ARCHS[1], sizes);
        let hub = gemma(r#""global_head_dim": 128, "num_global_key_value_heads": 1"#).unwrap();
        let one = r#"{"head_dim": 128, "num_key_value_heads": 1}"#;
        let own = |a: &str, b: &str| format!(r#""per_layer_config": {{"05": {a}, "11": {b}}}"#);
        assert_eq!(gemma(&own(one, one)), Ok(hub));
        for (sizes, want) in [
            (own(one, "{}"), "heads of different sizes"),
            (
                own(one, r#"{"sliding_window": 4}"#),
                "11.sliding_window` is set",
            ),
            (
                own(one, one).replace("05", "04"),
                "heads of different sizes",
            ),
            (own(one, one).replace("11", "12"), "12` is not a layer"),
        ] {
            let e = gemma(&sizes).unwrap_err();
            assert!(e.contains("`per_layer_config") && e.contains(want), "{e}");
        }
        // No other family has such layers.
        let e = with("LlamaForCausalLM", &own(one, one)).unwrap_err();
        assert!(e.contains("`per_layer_config` gives some layers"), "{e}");
    }

    /// Only the keys and values of a layer with queries and no keys in the
    /// program are skipped.
    #[test]
    fn skips_only_the_keys_that_no_layer_reads() {
        let tensor = |n: &str| format!("model.layers.{n}.weight");
        let names = [
            "0.self_attn.q_proj",
            "0.self_attn.k_proj",
            "1.self_attn.q_proj",
        ];
        let names = names.map(tensor).into_iter().collect();
        for (name, skipped) in [
            ("1.self_attn.k_proj", true),
            ("1.self_attn.v_proj", true),
            ("1.self_attn.k_norm", true),
            ("1.self_attn.q_norm", false),
            ("1.mlp.k_proj", false),
            ("0.self_attn.v_proj", false),
            ("2.self_attn.k_proj", false),
        ] {
            assert_eq!(unread_key(&tensor(name), &names), skipped, "{name}");
        }
    }
}

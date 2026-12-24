//! The program of a GPT-2, `GPT2LMHeadModel`, as transformers'
//! `modeling_gpt2.py` computes it.
//!
//! It differs from Llama in these ways, each written into the program. Each
//! position has an embedding of its own, which is added to that of the token,
//! and nothing turns by RoPE. The norms are LayerNorm with a bias. The MLP is
//! two linear layers around GELU. One matrix gives the queries, the keys and
//! the values. The files hold the weights of the linear layers as `[in, out]`,
//! so the program multiplies by them without `.T`.

use super::gemma3::{count, flag, positive};
use super::{LORA_FN, Lora, NewOptions, WeightFiles, adapted_block, comment, grouped};
use super::{lora_consts, not_quantized, refused, train_block, usage};
use crate::json::Json;
use crate::safetensors::TensorInfo;
use std::collections::HashSet;

/// The longest context of a config without `n_positions`.
pub(super) const POSITIONS: u64 = 1024;

/// The targets of LoRA that the model has: all but the gate of an MLP.
pub(super) const TARGETS: [&str; 6] = ["q", "k", "v", "o", "up", "down"];

/// Whether `config` is the config of a GPT-2.
pub(super) fn is_gpt2(config: &Json) -> bool {
    config.get("model_type").and_then(Json::as_str) == Some("gpt2")
}

/// The name of the token embedding in [`program`].
const WTE: &str = "transformer.wte.weight";

/// Gives the tensors of a GPT-2 file the names that a program from
/// [`program`] reads, which is one if `names` holds that of its embedding. The
/// first files have no `transformer.` before them and some hold the causal
/// mask of each layer.
pub(crate) fn full_names(tensors: &mut Vec<TensorInfo>, names: &HashSet<String>) {
    if !names.contains(WTE) {
        return;
    }
    tensors.retain(|t| !t.name.ends_with(".attn.bias") && !t.name.ends_with(".attn.masked_bias"));
    if tensors.iter().any(|t| t.name == "wte.weight") {
        for t in tensors.iter_mut().filter(|t| t.name != "lm_head.weight") {
            t.name.insert_str(0, "transformer.");
        }
    }
}

/// What the program needs from a config.
struct Config {
    vocab: u64,
    positions: u64,
    hidden: u64,
    layers: u64,
    heads: u64,
    mlp: u64,
    eps: f64,
}

pub(super) fn program(config: &Json, o: &NewOptions) -> Result<String, String> {
    let c = read(config)?;
    if o.context as u64 > c.positions {
        return Err(format!(
            "a context of {} tokens is longer than `n_positions`, the {} positions that the \
             model has an embedding for",
            o.context, c.positions
        ));
    }
    let lora = o.lora.as_ref().map(targets).transpose()?;
    Ok(write(&c, o, lora.as_ref()))
}

/// Reads `config` as transformers' `GPT2Config` does, with its defaults for
/// the fields that a config leaves out.
fn read(j: &Json) -> Result<Config, String> {
    let (hidden, heads) = (count(j, "n_embd", 768)?, count(j, "n_head", 12)?);
    if !hidden.is_multiple_of(heads) {
        return Err(format!(
            "`n_embd` {hidden} is not a multiple of `n_head` {heads}"
        ));
    }
    let act = j.get("activation_function");
    if act.is_some_and(|a| a.as_str() != Some("gelu_new")) {
        return Err(refused("activation_function", "is not gelu_new"));
    }
    for (field, usual) in [
        ("scale_attn_weights", true),
        ("scale_attn_by_inverse_layer_idx", false),
        ("tie_word_embeddings", true),
        ("add_cross_attention", false),
    ] {
        if flag(j, field, usual)? != usual {
            return Err(refused(field, &format!("is not {usual}")));
        }
    }
    not_quantized(j)?;
    Ok(Config {
        vocab: count(j, "vocab_size", 50_257)?,
        positions: count(j, "n_positions", POSITIONS)?,
        hidden,
        layers: count(j, "n_layer", 12)?,
        heads,
        mlp: match j.get("n_inner") {
            None | Some(Json::Null) => 4 * hidden,
            Some(_) => count(j, "n_inner", 0)?,
        },
        eps: positive(j, "", "layer_norm_epsilon", 1e-5)?,
    })
}

/// `lora` with the targets that the model has.
fn targets(lora: &Lora) -> Result<Lora, String> {
    let some = |names: &[&str]| names.iter().filter(|t| lora.adapts(t)).count();
    if !matches!(some(&["q", "k", "v"]), 0 | 3) {
        return Err(
            "a GPT-2 computes q, k and v with one matrix, so LoRA adapts all three or none. \
             Write `--lora-targets q,k,v`"
                .into(),
        );
    }
    let targets: Vec<_> = TARGETS.into_iter().filter(|t| lora.adapts(t)).collect();
    if targets.is_empty() {
        return Err("the MLP of a GPT-2 has no gate. Write `--lora-targets up,down`".into());
    }
    Ok(Lora {
        targets,
        ..lora.clone()
    })
}

fn write(c: &Config, o: &NewOptions, lora: Option<&Lora>) -> String {
    let w = WeightFiles::new(o.sharded);
    // The linear layers: the target of LoRA that adapts each, its name in the
    // program and in the file and its sizes.
    let linears = [
        ("q", "qkv", "attn.c_attn", "C", "QKV"),
        ("o", "o", "attn.c_proj", "C", "C"),
        ("up", "up", "mlp.c_fc", "C", "H"),
        ("down", "down", "mlp.c_proj", "H", "C"),
    ];
    let adapts = |t: &str| lora.is_some_and(|l| l.adapts(t));
    let mine = linears.iter().filter(|a| adapts(a.0));
    let adapted: Vec<_> = mine.map(|a| (a.1, "L", a.3, a.4)).collect();
    let size = |name| match name {
        "C" => c.hidden,
        "QKV" => 3 * c.hidden,
        _ => c.mlp,
    };
    let sizes: u64 = adapted.iter().map(|a| size(a.2) + size(a.3)).sum();
    let layer: u64 = 4 * c.hidden
        + (linears.iter())
            .map(|a| (size(a.3) + 1) * size(a.4))
            .sum::<u64>();
    let params = (c.vocab + c.positions + 2) * c.hidden + c.layers * layer;
    let mut s = comment(&format!(
        "A GPT2LMHeadModel model, written by `frugl new` from the model's config.json: {} \
         layers, {} channels, {} heads, LayerNorm, an MLP with GELU, embeddings for {} \
         positions, biases on every linear layer and an LM head tied to the embedding. {} \
         params.{}",
        c.layers,
        c.hidden,
        c.heads,
        c.positions,
        grouped(params),
        lora.map_or(String::new(), |l| l.adds(c.layers * sizes)),
    ));
    s += &usage(&o.file, &w, lora.is_some(), o.tune, "");
    s += &format!(
        "const V = {};  const P = {};   // positions\n\
         const C = {};  const L = {};  const NH = {};  const HS = C / NH;\n\
         const QKV = 3 * C;\n\
         const H = {};\n\
         const B = {};  const T = {};\n",
        c.vocab, c.positions, c.hidden, c.layers, c.heads, c.mlp, o.batch, o.context
    );
    if let Some(lora) = lora {
        s += &lora_consts(lora);
    }
    s += "\n";

    let (std, all) = ("normal(0.02)", "\"transformer.");
    let mut params: Vec<(String, String, &str, String)> = vec![
        ("wte".into(), "f32[V, C]".into(), std, format!("\"{WTE}\"")),
        (
            "wpe".into(),
            "f32[P, C]".into(),
            std,
            format!("{all}wpe.weight\""),
        ),
    ];
    for (_, name, module, i, out) in linears {
        let from = |what: &str| format!("{all}h.{{}}.{module}.{what}\"");
        params.push((
            format!("{name}_w"),
            format!("f32[L, {i}, {out}]"),
            std,
            from("weight"),
        ));
        params.push((
            format!("{name}_b"),
            format!("f32[L, {out}]"),
            "zeros",
            from("bias"),
        ));
    }
    for (name, module, ty) in [
        ("ln1", "h.{}.ln_1", "f32[L, C]"),
        ("ln2", "h.{}.ln_2", "f32[L, C]"),
        ("ln_f", "ln_f", "f32[C]"),
    ] {
        let from = |what: &str| format!("{all}{module}.{what}\"");
        params.push((format!("{name}_w"), ty.into(), "ones", from("weight")));
        params.push((format!("{name}_b"), ty.into(), "zeros", from("bias")));
    }
    let params: Vec<(&str, &str, &str, String)> = (params.iter())
        .map(|p| (&p.0[..], &p.1[..], p.2, p.3.clone()))
        .collect();
    s += &adapted_block("GPT2", &params, &adapted);

    // Linear layer `t` of layer l on `x`.
    let linear = |t: &str, x: &str| {
        let update = match adapted.iter().any(|a| a.0 == t) {
            true => format!(" + lora({x}, m.{t}_lora_a[l], m.{t}_lora_b[l])"),
            false => String::new(),
        };
        format!("{x} @ m.{t}_w[l] + m.{t}_b[l]{update}")
    };
    s += &format!(
        r#"
fn layernorm[..N, D](x: f32[..N, D], w: f32[D], b: f32[D]) -> f32[..N, D] {{
  let d = x - mean(x, -1, keep);
  return d * rsqrt(mean(d * d, -1, keep) + {eps:e}) * w + b;
}}

// GELU as transformers' gelu_new approximates it.
fn gelu[..S](x: f32[..S]) -> f32[..S] {{
  return 0.5 * x * (1.0 + tanh(sqrt(2.0 / pi) * (x + 0.044715 * x * x * x)));
}}

fn attention(qkv: f32[B, T, QKV]) -> f32[B, T, C] {{
  let q = qkv[:, :, 0:C].reshape(B, T, NH, HS).permute(0, 2, 1, 3);   // [B,NH,T,HS]
  let k = qkv[:, :, C:2*C].reshape(B, T, NH, HS).permute(0, 2, 1, 3);
  let v = qkv[:, :, 2*C:QKV].reshape(B, T, NH, HS).permute(0, 2, 1, 3);
  let p = softmax(causal_mask(q @ k.T * (1.0 / sqrt(HS))), -1);       // [B,NH,T,T]
  return (p @ v).permute(0, 2, 1, 3).reshape(B, T, C);
}}
"#,
        eps = c.eps
    );
    if lora.is_some() {
        s += LORA_FN;
    }
    s += &format!(
        "
fn forward(m: GPT2, idx: i32[B, T]) -> f32[B, T, V] {{
  var x = m.wte[idx] + m.wpe[0:T];
  for l in 0..L {{
    let h = layernorm(x, m.ln1_w[l], m.ln1_b[l]);
    let a = attention({});
    x = x + ({});
    let h = layernorm(x, m.ln2_w[l], m.ln2_b[l]);
    let g = gelu({});
    x = x + ({});
  }}
  return layernorm(x, m.ln_f_w, m.ln_f_b) @ m.wte.T;   // tied LM head
}}
",
        linear("qkv", "h"),
        linear("o", "a"),
        linear("up", "h"),
        linear("down", "g"),
    );
    let frozen = "wte, wpe, *_w, qkv_b, o_b, up_b, down_b, ln1_b, ln2_b, ln_f_b";
    let frozen = lora.map(|l| (frozen.to_string(), l.weights));
    s += &train_block("GPT2", w.weights, frozen, o.tune, ["", ""]);
    s
}

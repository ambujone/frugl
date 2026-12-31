//! Tensors whose bytes are not their values one after another: weights that
//! others quantized and matrices that others cut apart. Both are read as the
//! f32 values that they stand for.
//!
//! In FP8, as Qwen publishes it, a matrix `NAME.weight` holds 8-bit floats
//! and `NAME.weight_scale_inv` one factor for each block of 128 by 128 of
//! them. In MLX's format, `NAME.weight` packs whole numbers of 2 to 8 bits
//! into 32-bit words. Each 64 of a row have a factor in `NAME.scales` and a
//! number to add in `NAME.biases`.
//!
//! NVFP4 has 4-bit floats, two in a byte with the first in the low bits. Each
//! 16 of a row have a factor in `NAME.weight_scale`, an 8-bit float, and the
//! tensor has one more. Its name and use depend on who wrote the file:
//! - ModelOpt multiplies by `NAME.weight_scale_2`.
//! - compressed-tensors divides by `NAME.weight_global_scale` and names the
//!   matrix `NAME.weight_packed`.
//! - Inkling 2 has it for each expert, `NAME_weight_amax` over
//!   `NAME_weight_outer_scale_denominator`.
//!
//! The first two also write FP8 with `NAME.weight_scale`, one factor for the
//! tensor or one for each row. In the MXFP8 of Inkling 2 each 32 values of a
//! row share a power of two, of which `NAME_weight_scale` holds the exponent
//! plus 127. MXFP4, as in the experts of Mistral 5 Nano, has the 4-bit floats of
//! NVFP4 with such a power for each 32. The products have the order and the rounding of the library that
//! wrote the file, so the values are the same bits:
//! <https://github.com/NVIDIA/Model-Optimizer/blob/main/modelopt/torch/quantization/qtensor/nvfp4_tensor.py>,
//! <https://github.com/vllm-project/compressed-tensors> and, for Inkling 2,
//! `Inkling2LoopDequantizeExperts` of transformers. The numbers themselves are
//! E2M1, E4M3 and E8M0 of the OCP Microscaling Formats specification.
//!
//! The files of `frugl download --weights q4` hold frugl's own blocks, see
//! [`crate::rounded`].
//!
//! Qwen 3.5 and Gemma 4 have the experts of a layer in two tensors. Many
//! files made from them hold three matrices for each expert, as Qwen3's do.

use crate::json::Json;
use crate::rounded;
use crate::safetensors::{Metadata, SafeTensors, TensorInfo, bf16_to_f32, check_readable};
use frugl_front::LOW;
use frugl_interp::{round_values, to_bf16};
use frugl_ir::{DType, QBLOCK};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::io::{Read, Seek};
use std::ops::Range;

/// The rows and columns of a block of FP8, and the values of a group of
/// MLX, that share a factor.
const BLOCK: usize = 128;
const GROUP: usize = 64;

/// The values of a row that share a factor in NVFP4 and in MXFP8 and MXFP4.
const NVFP4: usize = 16;
const MX: usize = 32;

/// How the bytes of a tensor stand for its values.
#[derive(Clone, PartialEq, Debug)]
pub(crate) enum Packed {
    Fp8 {
        scales: TensorInfo,
    },
    /// FP8 with one factor for each row or one for all.
    Fp8Rows {
        scales: TensorInfo,
    },
    Mxfp8 {
        scales: TensorInfo,
    },
    Mxfp4 {
        scales: TensorInfo,
    },
    Nvfp4 {
        scales: TensorInfo,
        whole: Whole,
    },
    Mlx {
        bits: usize,
        scales: TensorInfo,
        biases: TensorInfo,
    },
    /// The dtype of values that are larger by 1. MLX keeps the RMSNorm
    /// weights of Qwen 3.5 so, which scale by `1 + w`.
    PlusOne(String),
    /// Matrices of the same shape, one below the other.
    Stack(Vec<TensorInfo>),
    /// Blocks of q8 or q4 as [`crate::rounded`] writes them.
    Blocks(DType),
    /// A tensor of a GGUF file.
    Gguf(crate::hf::InGguf),
    /// A matrix without the [`low`] value of each block.
    Codes(TensorInfo),
    /// The [`low`] value of each block of a matrix.
    Low(TensorInfo),
}

/// The factor of a whole NVFP4 tensor.
#[derive(Clone, PartialEq, Debug)]
pub(crate) enum Whole {
    Times(TensorInfo),
    Over(TensorInfo),
    /// The largest value of each expert and what to divide it by.
    Largest(TensorInfo, TensorInfo),
}

/// The formats that a program can start from: FP8, NVFP4 and MXFP8, or MLX's
/// too.
#[derive(Copy, Clone, PartialEq)]
pub(crate) enum Reads {
    Floats,
    FloatsAndMlx,
}

/// Whether frugl reads the weights of `group`, one of the `config_groups` of
/// ModelOpt and compressed-tensors.
fn float_group(group: &Json) -> bool {
    let format = group.get("format").and_then(Json::as_str);
    let Some(w) = group.get("weights") else {
        return false;
    };
    let number = |name: &str| w.get(name).and_then(Json::as_u64);
    format.is_none_or(|f| ["nvfp4-pack-quantized", "float-quantized"].contains(&f))
        && w.get("type").and_then(Json::as_str) == Some("float")
        && matches!(
            (number("num_bits"), number("group_size")),
            (Some(4), Some(16)) | (Some(8), None)
        )
}

/// The `config_groups` of `v`.
fn groups(v: &Json) -> impl Iterator<Item = &Json> {
    let groups = match v.get("config_groups") {
        Some(Json::Obj(groups)) => &groups[..],
        _ => &[],
    };
    groups.iter().map(|g| &g.1)
}

/// Whether the weights are stored after a rotation, as SpinQuant and QuIP do.
/// The model undoes it with matrices that are not part of its weights.
fn transformed(v: &Json) -> bool {
    v.get("transform_config")
        .is_some_and(|t| groups(t).next().is_some())
}

/// The name that `v`, the field of a config that [`known`] refuses, gives the
/// format of its weights.
pub(crate) fn format_name(v: &Json) -> Option<&str> {
    if transformed(v) {
        return Some("compressed-tensors with a `transform_config`");
    }
    let odd = groups(v).find(|g| !float_group(g));
    let names = ["format", "quant_algo", "quant_method", "mode"];
    (odd.and_then(|g| g.get("format")?.as_str()))
        .or_else(|| names.iter().find_map(|n| v.get(n)?.as_str()))
}

/// Whether frugl reads the weights that `field` of a config describes as
/// `v`.
pub(crate) fn known(reads: Reads, v: &Json) -> bool {
    let is = |name: &str, want: &str| v.get(name).is_none_or(|x| x.as_str() == Some(want));
    let number = |v: &Json, name: &str| v.get(name).and_then(Json::as_u64);
    if let Some(method) = v.get("quant_method") {
        // Inkling 2 gives no groups.
        if matches!(method.as_str(), Some("modelopt" | "compressed-tensors")) {
            return !transformed(v)
                && groups(v).all(float_group)
                && (groups(v).next().is_some()
                    || v.get("quant_algo").and_then(Json::as_str) == Some("NVFP4"));
        }
        // MXFP8 has a factor for 32 values of a row.
        let mx = v.get("scale_fmt").and_then(Json::as_str) == Some("ue8m0");
        let size = if mx { [1, MX] } else { [BLOCK; 2] };
        let block = v.get("weight_block_size").is_none_or(|b| {
            matches!(b, Json::Arr(b) if b.iter().map(Json::as_u64).eq(size.map(|n| Some(n as u64))))
        });
        return is("quant_method", "fp8") && is("fmt", "e4m3") && block;
    }
    // Single layers may have more bits than the others.
    let group = |v: &Json| {
        number(v, "group_size") == Some(GROUP as u64)
            && number(v, "bits").is_some_and(|b| (2..=8).contains(&b))
            && v.get("mode").is_none_or(|m| m.as_str() == Some("affine"))
    };
    let Json::Obj(members) = v else { return false };
    let mut layers = members.iter().filter(|m| matches!(m.1, Json::Obj(_)));
    reads == Reads::FloatsAndMlx && group(v) && layers.all(|m| group(&m.1))
}

/// Joins the tensors of each quantized matrix into one of its shape, and
/// those of the experts of Qwen 3.5 and Gemma 4. The others stay as they are.
pub(crate) fn join(meta: &Metadata, tensors: &mut Vec<TensorInfo>) -> Result<(), String> {
    if let Some((_, name)) = meta.iter().find(|m| m.0 == rounded::KEY) {
        own_blocks(name, tensors)?;
    }
    join_weights(meta, tensors)?;
    join_parts(tensors);
    let stacks = [".linear_attn.", ".router.per_expert_scale"];
    if tensors
        .iter()
        .any(|t| stacks.iter().any(|s| t.name.contains(s)))
    {
        stack_experts(tensors);
        stack_index(tensors);
    }
    Ok(())
}

/// Gives the matrices of a file whose metadata says that frugl rounded them to
/// `name` their own shape.
fn own_blocks(name: &str, tensors: &mut [TensorInfo]) -> Result<(), String> {
    let dtype = match name {
        "q8" => DType::Q8,
        "q4" => DType::Q4,
        _ => {
            return Err(format!(
                "the matrices are in `{name}`, which this frugl does not read. Download the model \
                 again with `frugl download MODEL --weights q4`"
            ));
        }
    };
    let per = rounded::block_bytes(dtype);
    for t in tensors.iter_mut().filter(|t| t.dtype == "U8") {
        // The model may have had bytes of its own, which no program reads.
        let Some(last) = (t.shape.last_mut()).filter(|n| n.is_multiple_of(per)) else {
            continue;
        };
        *last = *last / per * QBLOCK;
        t.dtype = "F32".into();
        t.packed = Some(Box::new(Packed::Blocks(dtype)));
    }
    Ok(())
}

/// The ends of the names of matrices of a GGUF file that are one tensor of
/// Hugging Face's, before the number of each: its rows from the first on, or
/// what it has along its first axis.
pub(crate) const ROWS: &str = ".rows.";
pub(crate) const EACH: &str = ".each.";

/// Puts the matrices whose names end as [`ROWS`] and [`EACH`] say into one
/// tensor each. One that lacks a matrix stays.
fn join_parts(tensors: &mut Vec<TensorInfo>) {
    let mut whole: BTreeMap<(String, &str), BTreeMap<usize, TensorInfo>> = BTreeMap::new();
    for t in tensors.iter() {
        for end in [ROWS, EACH] {
            if matches!(t.packed.as_deref(), Some(Packed::Gguf(_)))
                && let Some((name, part)) = t.name.rsplit_once(end)
                && let Ok(part) = part.parse()
            {
                let parts = whole.entry((name.to_string(), end)).or_default();
                parts.insert(part, t.clone());
            }
        }
    }
    let mut used = HashSet::new();
    for ((name, end), parts) in whole {
        let n = parts.len();
        let shape = parts[parts.keys().next().expect("each has one")]
            .shape
            .clone();
        if !parts.keys().copied().eq(0..n) || parts.values().any(|p| p.shape != shape) {
            continue;
        }
        let [rows, cols] = shape[..] else { continue };
        used.extend(parts.values().map(|p| p.name.clone()));
        let parts: Vec<TensorInfo> = parts.into_values().collect();
        let mut t = parts[0].clone();
        t.name = name;
        t.shape = match end {
            ROWS => vec![n * rows, cols],
            _ => vec![n, rows, cols],
        };
        t.packed = Some(Box::new(Packed::Stack(parts)));
        tensors.push(t);
    }
    tensors.retain(|t| !used.contains(&t.name));
}

/// Puts the matrices of the experts of each layer into the two tensors that
/// Qwen 3.5 and Gemma 4 have for them: the gate projection of each expert
/// above its up projection, and the down projections. A layer that lacks one
/// stays.
fn stack_experts(tensors: &mut Vec<TensorInfo>) {
    const PROJ: [&str; 3] = ["gate_proj.weight", "up_proj.weight", "down_proj.weight"];
    // The place of each matrix by layer, expert and projection.
    let mut layers: BTreeMap<String, BTreeMap<usize, [Option<usize>; 3]>> = BTreeMap::new();
    for (at, t) in tensors.iter().enumerate() {
        if let Some((layer, rest)) = t.name.split_once(".experts.")
            && let Some((expert, name)) = rest.split_once('.')
            && let (Ok(expert), Some(k)) = (expert.parse(), PROJ.iter().position(|p| *p == name))
        {
            let experts = layers.entry(layer.to_string()).or_default();
            experts.entry(expert).or_default()[k] = Some(at);
        }
    }
    let (mut joined, mut used) = (Vec::new(), HashSet::new());
    for (layer, experts) in layers {
        let places: Option<Vec<[usize; 3]>> = (experts.iter().enumerate())
            .map(|(i, (&expert, &[g, u, d]))| (i == expert).then_some([g?, u?, d?]))
            .collect();
        let Some(places) = places else { continue };
        let stack = |name: &str, of: &[usize]| {
            let parts = places.iter().flat_map(|p| of.iter().map(|&k| p[k]));
            let parts: Vec<TensorInfo> = parts.map(|at| tensors[at].clone()).collect();
            let [rows, cols] = parts[0].shape[..] else {
                return None;
            };
            let same = |t: &TensorInfo| t.shape == [rows, cols] && check_readable(t).is_ok();
            if !parts.iter().all(same) {
                return None;
            }
            let mut t = parts[0].clone();
            t.name = format!("{layer}.experts.{name}");
            t.shape = vec![places.len(), of.len() * rows, cols];
            t.dtype = "F32".into();
            t.packed = Some(Box::new(Packed::Stack(parts)));
            Some(t)
        };
        if let (Some(a), Some(b)) = (stack("gate_up_proj", &[0, 1]), stack("down_proj", &[2])) {
            joined.extend([a, b]);
            used.extend(places.into_iter().flatten());
        }
    }
    let mut at = 0..;
    tensors.retain(|_| !used.contains(&at.next().unwrap()));
    tensors.extend(joined);
}

fn join_weights(meta: &Metadata, tensors: &mut Vec<TensorInfo>) -> Result<(), String> {
    let mlx = meta.iter().any(|m| m.0 == "format" && m.1 == "mlx");
    // The factors of FP8 and NVFP4, or those of MXFP4.
    let factors = |t: &TensorInfo| {
        t.dtype == "F8_E4M3" || t.dtype == "U8" && t.name.ends_with(".weight_scale")
    };
    if !mlx && !tensors.iter().any(factors) {
        return Ok(());
    }
    let mut part: HashMap<String, TensorInfo> = (tensors.iter())
        .filter(|t| {
            let ends = [
                ".weight_scale_inv",
                ".scales",
                ".biases",
                "weight_scale",
                "weight_scale_2",
                "weight_global_scale",
                "weight_amax",
                "weight_outer_scale_denominator",
            ];
            ends.iter().any(|e| t.name.ends_with(e))
        })
        .map(|t| (t.name.clone(), t.clone()))
        .collect();
    let (mut used, mut rounds) = (HashSet::new(), false);
    let mut take = |name: String| {
        let t = part.remove(&name)?;
        used.insert(name);
        Some(t)
    };
    let names: HashSet<String> = tensors.iter().map(|t| t.name.clone()).collect();
    for t in tensors.iter_mut() {
        let weight = t
            .name
            .strip_suffix("_packed")
            .unwrap_or(&t.name)
            .to_string();
        if matches!(&t.dtype[..], "U8" | "F8_E4M3")
            && weight.ends_with("weight")
            && let Some(scales) = take(format!("{weight}_scale"))
        {
            if t.name != weight && names.contains(&weight) {
                return Err(format!(
                    "the file holds both `{weight}` and `{}`. Use the original model that it was \
                     made from",
                    t.name
                ));
            }
            let whole = |end: &str| take(format!("{weight}{end}"));
            t.packed = Some(Box::new(floats(t, scales, whole)?));
            if t.dtype == "U8" {
                *t.shape.last_mut().unwrap() *= 2;
            }
            t.dtype = "F32".into();
            rounds = true;
            t.name = weight;
            continue;
        }
        let Some(name) = t.name.strip_suffix(".weight") else {
            continue;
        };
        let packed = match &t.dtype[..] {
            "F8_E4M3" => {
                let Some(scales) = take(format!("{name}.weight_scale_inv")) else {
                    continue;
                };
                check_readable(&scales)?;
                let blocks: Vec<usize> = t.shape.iter().map(|n| n.div_ceil(BLOCK)).collect();
                if t.shape.len() != 2 || scales.shape != blocks {
                    return Err(format!(
                        "`{}` is {:?} and has factors of shape {:?}, not one for each block of \
                         {BLOCK}x{BLOCK}. Use the original model that it was made from",
                        t.name, t.shape, scales.shape
                    ));
                }
                Packed::Fp8 { scales }
            }
            "U32" if mlx => {
                let parts = (
                    take(format!("{name}.scales")),
                    take(format!("{name}.biases")),
                );
                let (Some(scales), Some(biases)) = parts else {
                    continue;
                };
                check_readable(&scales)?;
                check_readable(&biases)?;
                let bits = match (&t.shape[..], &scales.shape[..]) {
                    ([rows, words], [r, groups]) if r == rows && *rows > 0 && *groups > 0 => {
                        let (bits, row) = (words * 32, groups * GROUP);
                        (bits.is_multiple_of(row)).then_some(bits / row)
                    }
                    _ => None,
                };
                let bits = bits.filter(|b| (2..=8).contains(b) && scales.shape == biases.shape);
                let Some(bits) = bits else {
                    return Err(format!(
                        "`{}` does not hold numbers of 2 to 8 bits in groups of {GROUP}. Use the \
                         original model that it was made from",
                        t.name
                    ));
                };
                t.shape = vec![scales.shape[0], scales.shape[1] * GROUP];
                Packed::Mlx {
                    bits,
                    scales,
                    biases,
                }
            }
            _ => continue,
        };
        t.dtype = "F32".into();
        t.packed = Some(Box::new(packed));
    }
    // Factors for the input of a layer and for keys and values, which frugl
    // does not round.
    let ends = [
        ".input_scale",
        ".input_global_scale",
        ".k_scale",
        ".v_scale",
    ];
    let input = |t: &TensorInfo| rounds && ends.iter().any(|e| t.name.ends_with(e));
    tensors.retain(|t| !used.contains(&t.name) && !input(t));
    if mlx {
        undo_qwen3_5(tensors);
    }
    Ok(())
}

/// How the bytes of `t` and its factors `scales` stand for values: NVFP4 or
/// MXFP4 if they are U8, and else FP8 or MXFP8. `take` gives the tensor whose name is
/// that of `t` with an end.
fn floats(
    t: &TensorInfo,
    scales: TensorInfo,
    mut take: impl FnMut(&str) -> Option<TensorInfo>,
) -> Result<Packed, String> {
    let halves = t.dtype == "U8";
    let bad = |what: &str| {
        Err(format!(
            "`{}` is {} {:?} and has {} factors of shape {:?}{what}. frugl reads NVFP4 with a \
             factor for each {NVFP4} values of a row and one for the tensor, MXFP8 and MXFP4 with \
             one for each {MX} and FP8 with one for each row or the tensor. Use the original model that \
             it was made from",
            t.name, t.dtype, t.shape, scales.dtype, scales.shape
        ))
    };
    let Some((&last, above)) = t.shape.split_last() else {
        return bad("");
    };
    if above.is_empty() || t.shape.contains(&0) {
        return bad("");
    }
    // Whether each `n` values of a row have a factor and no value is left.
    let blocks = |values: usize, n: usize| {
        let (groups, rows) = scales.shape.split_last().unwrap_or((&0, &[]));
        rows == above && values.is_multiple_of(n) && *groups == values / n
    };
    let one = |t: &TensorInfo| t.shape.iter().all(|&n| n == 1);
    if !halves {
        if scales.dtype == "U8" && blocks(last, MX) {
            return Ok(Packed::Mxfp8 { scales });
        }
        if check_readable(&scales).is_err()
            || !(one(&scales) || above == [scales.shape[0]] && scales.shape[1..] == [1])
        {
            return bad("");
        }
        return Ok(Packed::Fp8Rows { scales });
    }
    if scales.dtype == "U8" && blocks(2 * last, MX) {
        return Ok(Packed::Mxfp4 { scales });
    }
    if scales.dtype != "F8_E4M3" || !blocks(2 * last, NVFP4) {
        return bad("");
    }
    let whole = if let Some(by) = take("_scale_2").filter(one) {
        Whole::Times(by)
    } else if let Some(by) = take("_global_scale").filter(one) {
        Whole::Over(by)
    } else if let Some(largest) =
        take("_amax").filter(|a| above.len() == 2 && a.shape == above[..1])
        && let Some(by) = take("_outer_scale_denominator").filter(one)
    {
        check_readable(&largest)?;
        Whole::Largest(largest, by)
    } else {
        return bad(" but no factor for the tensor");
    };
    let (Whole::Times(by) | Whole::Over(by) | Whole::Largest(_, by)) = &whole;
    check_readable(by)?;
    Ok(Packed::Nvfp4 { scales, whole })
}

/// Undoes what MLX changes in the files of Qwen 3.5 to 3.8: it moves the
/// channels of the convolution to the end and adds 1 to the weights of each
/// RMSNorm. mlx-lm tells such files by the shape of the convolution too.
fn undo_qwen3_5(tensors: &mut [TensorInfo]) {
    let mut found = false;
    for t in tensors.iter_mut() {
        // Every channel has a filter of its own, so the values keep their order.
        if let [channels, n, 1] = t.shape[..]
            && n > 1
            && t.name.ends_with(".linear_attn.conv1d.weight")
        {
            t.shape = vec![channels, 1, n];
            found = true;
        }
    }
    let norms = [
        ".input_layernorm.weight",
        ".post_attention_layernorm.weight",
        ".self_attn.q_norm.weight",
        ".self_attn.k_norm.weight",
        "model.norm.weight",
    ];
    for t in tensors.iter_mut().filter(|_| found) {
        let readable = check_readable(t).is_ok() && t.packed.is_none();
        if readable && norms.iter().any(|n| t.name.ends_with(n)) {
            let dtype = std::mem::replace(&mut t.dtype, "F32".into());
            t.packed = Some(Box::new(Packed::PlusOne(dtype)));
        }
    }
}

/// Puts the matrices of the sparse attention of a Qwen 4 into the one that it has
/// for them. A GGUF file has the queries and the keys apart, so frugl reads it as
/// one matrix for each head of the queries and one for the keys.
fn stack_index(tensors: &mut Vec<TensorInfo>) {
    const NAME: &str = ".indexer.index_qk_proj.";
    let mut layers: BTreeMap<String, BTreeMap<usize, TensorInfo>> = BTreeMap::new();
    tensors.retain(|t| {
        let part = (t.name.split_once(NAME))
            .and_then(|(l, rest)| Some((l, rest.strip_suffix(".weight")?.parse().ok()?)));
        if let Some((layer, k)) = part {
            let parts = layers.entry(layer.to_string()).or_default();
            parts.insert(k, t.clone());
        }
        part.is_none()
    });
    for (layer, parts) in layers {
        let parts: Vec<TensorInfo> = parts.into_values().collect();
        let mut t = parts[0].clone();
        t.name = format!("{layer}{NAME}weight");
        t.shape[0] *= parts.len();
        t.packed = Some(Box::new(Packed::Stack(parts)));
        tensors.push(t);
    }
}

/// What to take away from the values of a block so that q4 holds the rest. If
/// they are on a grid of at most 16 levels, as those of a K block of 4 bits
/// are, their smallest becomes code -8 of that grid, and q4 holds each as it
/// is but for rounding its two numbers to bf16. If not, the grid has 16 levels.
pub(crate) fn low(x: &[f32; QBLOCK]) -> f32 {
    let (min, max) = (x.iter()).fold((f32::MAX, f32::MIN), |(a, b), &x| (a.min(x), b.max(x)));
    let size = max - min;
    let on = |n: &u8| {
        let step = size / f32::from(*n);
        // The values may have come through bf16.
        let off = |x: &f32| ((x - min) / step - ((x - min) / step).round()).abs();
        x.iter().all(|x| off(x) < 0.05)
    };
    let n = if size > 0.0 {
        (1..15).find(on).unwrap_or(15)
    } else {
        15
    };
    bf16_to_f32(to_bf16(min + 8.0 * (size / f32::from(n))))
}

/// The two tensors that stand for `t`: the matrix without its low values and
/// the low values, one for each block of a row.
pub(crate) fn split(t: &TensorInfo) -> (TensorInfo, TensorInfo) {
    let mut low = t.clone();
    low.name.push_str(LOW);
    low.dtype = "F32".into();
    if let Some(cols) = low.shape.last_mut() {
        *cols /= QBLOCK;
    }
    low.packed = Some(Box::new(Packed::Low(t.clone())));
    let mut codes = t.clone();
    codes.dtype = "F32".into();
    codes.packed = Some(Box::new(Packed::Codes(t.clone())));
    (codes, low)
}

/// The values of the rows `rows` of `t`, whose bytes are `packed`. A tensor
/// of one dimension is one row.
pub(crate) fn rows<R: Read + Seek>(
    st: &mut SafeTensors<R>,
    t: &TensorInfo,
    packed: &Packed,
    rows: Range<usize>,
) -> Result<Vec<f32>, String> {
    let cols = *t.shape.last().unwrap_or(&1);
    match packed {
        Packed::Codes(t) => {
            let mut x = st.read_range(t, rows.start * cols..rows.end * cols)?;
            for block in x.as_chunks_mut::<QBLOCK>().0 {
                let low = low(block);
                block.iter_mut().for_each(|x| *x -= low);
            }
            Ok(x)
        }
        Packed::Low(t) => {
            let cols = cols * QBLOCK;
            let x = st.read_range(t, rows.start * cols..rows.end * cols)?;
            Ok(x.as_chunks::<QBLOCK>().0.iter().map(low).collect())
        }
        Packed::Gguf(kept) => crate::hf::gguf_rows(st, t, kept, rows),
        Packed::PlusOne(dtype) => {
            let mut stored = t.clone();
            stored.dtype.clone_from(dtype);
            stored.packed = None;
            let values = st.read_range(&stored, rows.start * cols..rows.end * cols)?;
            Ok(values.into_iter().map(|x| x - 1.0).collect())
        }
        Packed::Stack(parts) => {
            let height = parts[0].shape[0];
            let mut out = Vec::with_capacity(rows.len() * cols);
            let mut from = rows.start;
            while from < rows.end {
                let (part, line) = (from / height, from % height);
                let to = rows.end.min((part + 1) * height);
                let place = line * cols..(line + to - from) * cols;
                out.extend(st.read_range(&parts[part], place)?);
                from = to;
            }
            Ok(out)
        }
        Packed::Blocks(dtype) => {
            let row = cols / QBLOCK * rounded::block_bytes(*dtype);
            let blocks = st.part(t, rows.start * row..rows.end * row)?;
            Ok(rounded::values(*dtype, &blocks))
        }
        Packed::Fp8 { scales } => {
            let per_row = scales.shape[1];
            let first = rows.start / BLOCK;
            let blocks = first * per_row..rows.end.div_ceil(BLOCK) * per_row;
            let scale = st.read_range(scales, blocks)?;
            let bytes = st.part(t, rows.start * cols..rows.end * cols)?;
            let values: [f32; 256] = std::array::from_fn(|b| fp8_to_f32(b as u8));
            let mut out = Vec::with_capacity(bytes.len());
            for (row, line) in rows.zip(bytes.chunks_exact(cols)) {
                let scale = &scale[(row / BLOCK - first) * per_row..][..per_row];
                for (block, s) in line.chunks(BLOCK).zip(scale) {
                    out.extend(block.iter().map(|&b| values[b as usize] * s));
                }
            }
            Ok(out)
        }
        Packed::Fp8Rows { scales } => {
            let one = scales.shape.iter().product::<usize>() == 1;
            let place = if one { 0..1 } else { rows.clone() };
            let scale = st.read_range(scales, place)?;
            let bytes = st.part(t, rows.start * cols..rows.end * cols)?;
            // compressed-tensors rounds to the dtype of the factors.
            let dtype = dtype_of(scales);
            let mut out = Vec::with_capacity(bytes.len());
            for (row, line) in bytes.chunks_exact(cols).enumerate() {
                let s = scale[if one { 0 } else { row }];
                let values = (0..=255).map(|b| fp8_to_f32(b) * s).collect();
                let values = round_values(dtype, values);
                out.extend(line.iter().map(|&b| values[b as usize]));
            }
            Ok(out)
        }
        Packed::Mxfp8 { scales } => {
            let per_row = cols / MX;
            let scale = st.part(scales, rows.start * per_row..rows.end * per_row)?;
            let bytes = st.part(t, rows.start * cols..rows.end * cols)?;
            let values: [f32; 256] = std::array::from_fn(|b| fp8_to_f32(b as u8));
            let mut out = Vec::with_capacity(bytes.len());
            for (block, &exp) in bytes.as_chunks::<MX>().0.iter().zip(&scale) {
                let s = power_of_two(exp);
                out.extend(block.iter().map(|&b| values[b as usize] * s));
            }
            Ok(out)
        }
        Packed::Mxfp4 { scales } => {
            let per_row = cols / MX;
            let scale = st.part(scales, rows.start * per_row..rows.end * per_row)?;
            // Above it a value of the block is not a finite f32.
            if let Some(exp) = scale.iter().find(|&&exp| exp > 252) {
                return Err(format!(
                    "`{}` has the factor {exp} and no MXFP4 weight needs one over 252. The file is \
                     damaged, so download it again",
                    scales.name
                ));
            }
            let bytes = st.part(t, rows.start * cols / 2..rows.end * cols / 2)?;
            let mut out = Vec::with_capacity(rows.len() * cols);
            for (block, &exp) in bytes.as_chunks::<{ MX / 2 }>().0.iter().zip(&scale) {
                let values = E2M1.map(|x| x * power_of_two(exp));
                out.extend(
                    block
                        .iter()
                        .flat_map(|&b| [b & 15, b >> 4].map(|n| values[n as usize])),
                );
            }
            Ok(out)
        }
        Packed::Nvfp4 { scales, whole } => {
            let per_row = cols / NVFP4;
            let scale = st.part(scales, rows.start * per_row..rows.end * per_row)?;
            let bytes = st.part(t, rows.start * cols / 2..rows.end * cols / 2)?;
            let (Whole::Times(by) | Whole::Over(by) | Whole::Largest(_, by)) = whole;
            let in_bf16 = by.dtype == "BF16";
            let by = st.read(by)?[0];
            let largest = match whole {
                Whole::Largest(largest, _) => st.read(largest)?,
                _ => Vec::new(),
            };
            // The rows of an expert.
            let height = t.shape[t.shape.len() - 2];
            let mut out = Vec::with_capacity(rows.len() * cols);
            for (at, (block, &s)) in bytes
                .as_chunks::<{ NVFP4 / 2 }>()
                .0
                .iter()
                .zip(&scale)
                .enumerate()
            {
                let s = fp8_to_f32(s);
                let values = match whole {
                    // ModelOpt reads the code of a negative zero as zero.
                    Whole::Times(_) => E2M1.map(|x| (x + 0.0) * (s * by)),
                    Whole::Over(_) => {
                        // The library divides in bf16 if both are bf16.
                        let s = if in_bf16 { round_bf16(s / by) } else { s / by };
                        E2M1.map(|x| round_bf16(x * s))
                    }
                    Whole::Largest(..) => {
                        let whole = largest[(rows.start + at / per_row) / height] / by;
                        E2M1.map(|x| x * s * whole)
                    }
                };
                out.extend(
                    (block.iter()).flat_map(|&b| [b & 15, b >> 4].map(|n| values[n as usize])),
                );
            }
            Ok(out)
        }
        Packed::Mlx {
            bits,
            scales,
            biases,
        } => {
            let groups = scales.shape[1];
            let place = rows.start * groups..rows.end * groups;
            let scale = st.read_range(scales, place.clone())?;
            let bias = st.read_range(biases, place)?;
            // A group takes whole bytes, the first number the lowest bits.
            let size = GROUP / 8 * bits;
            let bytes = st.part(t, rows.start * groups * size..rows.end * groups * size)?;
            let mut out = Vec::with_capacity(rows.len() * cols);
            for ((group, s), b) in bytes.chunks_exact(size).zip(&scale).zip(&bias) {
                for eight in group.chunks_exact(*bits) {
                    let word = eight.iter().rev().fold(0u64, |w, &b| w << 8 | u64::from(b));
                    let number = |k: usize| (word >> (k * bits)) & ((1 << bits) - 1);
                    out.extend((0..8).map(|k| s * number(k) as f32 + b));
                }
            }
            Ok(out)
        }
    }
}

/// The dtype of the values of `t`, which [`check_readable`] takes.
fn dtype_of(t: &TensorInfo) -> DType {
    match &t.dtype[..] {
        "BF16" => DType::BF16,
        "F16" => DType::F16,
        _ => DType::F32,
    }
}

fn round_bf16(x: f32) -> f32 {
    bf16_to_f32(to_bf16(x))
}

/// The 4-bit floats by their bits: a sign, 2 bits of exponent and 1 of
/// mantissa.
const E2M1: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

/// 2 to the power of `exp - 127`. 255 stands for no number.
fn power_of_two(exp: u8) -> f32 {
    match exp {
        0 => f32::from_bits(1 << 22),
        255 => f32::NAN,
        _ => f32::from_bits(u32::from(exp) << 23),
    }
}

/// The f32 of the 8-bit float with bits `b`: a sign, 4 bits of exponent and
/// 3 of mantissa. It has no infinity.
pub(crate) fn fp8_to_f32(b: u8) -> f32 {
    let (exp, man) = (i32::from(b >> 3 & 15), f32::from(b & 7));
    let size = match (exp, b & 7) {
        (15, 7) => f32::NAN,
        (0, _) => man / 512.0,
        _ => (8.0 + man) * 2f32.powi(exp - 10),
    };
    if b < 128 { size } else { -size }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs::File;

    /// A file with these tensors: name, dtype, shape and bytes.
    fn file(
        format: &str,
        tensors: &[(&str, &str, Vec<usize>, Vec<u8>)],
    ) -> Result<SafeTensors<File>, String> {
        let (mut head, mut data): (String, Vec<u8>) = (
            format!(r#"{{"__metadata__":{{"format":"{format}"}}"#),
            vec![],
        );
        for (name, dtype, shape, bytes) in tensors {
            let (from, to) = (data.len(), data.len() + bytes.len());
            head += &format!(
                r#","{name}":{{"dtype":"{dtype}","shape":{shape:?},"data_offsets":[{from},{to}]}}"#
            );
            data.extend(bytes);
        }
        head += "}";
        let mut all = (head.len() as u64).to_le_bytes().to_vec();
        all.extend(head.bytes());
        all.extend(data);
        let dir = frugl_codegen_c::new_temp_dir("test").unwrap();
        let path = dir.join("model.safetensors");
        std::fs::write(&path, &all).unwrap();
        let file = File::open(&path).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
        SafeTensors::new(file, all.len() as u64)
    }

    fn f32s(values: impl IntoIterator<Item = f32>) -> Vec<u8> {
        values.into_iter().flat_map(f32::to_le_bytes).collect()
    }

    /// The values of `name`, whose rows and pieces must give the same.
    fn values(st: &mut SafeTensors<File>, name: &str) -> (Vec<usize>, Vec<f32>) {
        let t = st.tensors.iter().find(|t| t.name == name).unwrap().clone();
        assert_eq!(t.dtype, "F32");
        let n = t.shape.iter().product();
        let all = st.read_range(&t, 0..n).unwrap();
        let mut pieces = Vec::new();
        let take = |p: crate::Piece| match p {
            crate::Piece::F32(x) => pieces.extend_from_slice(x),
            _ => panic!("not f32"),
        };
        st.read_pieces(&t, take).unwrap();
        assert_eq!(all, pieces);
        assert_eq!(
            st.read_range(&t, n / 3..n / 2 + 1).unwrap(),
            all[n / 3..n / 2 + 1]
        );
        // The tensor twice, as threads that read parts of a param do.
        let twice = [&all[..], &all].concat();
        let two = [t.clone(), t.clone()];
        for range in [0..2 * n, n / 3..n / 2 + 1, n - 1..n + 1, 2 * n - 1..2 * n] {
            assert_eq!(st.read_across(&two, range.clone()).unwrap(), twice[range]);
        }
        (t.shape, all)
    }

    #[test]
    fn reads_the_blocks_of_fp8() {
        assert_eq!(
            [1u8, 7, 8, 0x38, 0x7e, 0xb8].map(fp8_to_f32),
            [1.0 / 512.0, 7.0 / 512.0, 1.0 / 64.0, 1.0, 448.0, -1.0]
        );
        assert!(fp8_to_f32(0xff).is_nan());
        let (rows, cols) = (130, 200);
        let bytes: Vec<u8> = (0..rows * cols).map(|i| (i % 127) as u8).collect();
        let scales = [0.5, 2.0, 3.0, 0.25];
        let mut st = file(
            "pt",
            &[
                ("a.weight", "F8_E4M3", vec![rows, cols], bytes.clone()),
                ("a.weight_scale_inv", "F32", vec![2, 2], f32s(scales)),
            ],
        )
        .unwrap();
        assert_eq!(st.tensors.len(), 1);
        let want = (0..rows * cols).map(|i| {
            let (row, col) = (i / cols, i % cols);
            fp8_to_f32(bytes[i]) * scales[row / 128 * 2 + col / 128]
        });
        assert_eq!(
            values(&mut st, "a.weight"),
            (vec![rows, cols], want.collect())
        );

        let odd = [
            ("a.weight", "F8_E4M3", vec![rows, cols], bytes),
            ("a.weight_scale_inv", "F32", vec![1, 4], f32s(scales)),
        ];
        let e = file("pt", &odd).err().unwrap();
        assert!(e.contains("not one for each block of 128x128"), "{e}");
    }

    #[test]
    fn reads_the_groups_of_mlx() {
        let (rows, cols) = (3, 128);
        for bits in 2..=8 {
            let number = |i: usize| (i * 7 + i / 5) % (1 << bits);
            let mut bytes = vec![0u8; rows * cols * bits / 8];
            for at in 0..rows * cols * bits {
                let bit = number(at / bits) >> (at % bits) & 1;
                bytes[at / 8] |= (bit as u8) << (at % 8);
            }
            let (scale, bias) = (|g: usize| 0.5 + g as f32, |g: usize| -(g as f32));
            let shape = vec![rows, cols / GROUP];
            let mut st = file(
                "mlx",
                &[
                    ("a.weight", "U32", vec![rows, cols * bits / 32], bytes),
                    ("a.scales", "F32", shape.clone(), f32s((0..6).map(scale))),
                    ("a.biases", "F32", shape, f32s((0..6).map(bias))),
                ],
            )
            .unwrap();
            assert_eq!(st.tensors.len(), 1);
            let want = (0..rows * cols)
                .map(|i| scale(i / GROUP) * number(i) as f32 + bias(i / GROUP))
                .collect();
            assert_eq!(
                values(&mut st, "a.weight"),
                (vec![rows, cols], want),
                "{bits}"
            );
        }
    }

    /// Bytes that take every value, and the 4-bit floats in them.
    fn nibbles(values: usize) -> (Vec<u8>, impl Fn(usize) -> f32) {
        let bytes: Vec<u8> = (0..values / 2).map(|i| (i * 37 + 0x21) as u8).collect();
        let copy = bytes.clone();
        let sizes = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
        let at = move |i: usize| {
            let bits = if i.is_multiple_of(2) {
                copy[i / 2] & 15
            } else {
                copy[i / 2] >> 4
            };
            let size = sizes[usize::from(bits & 7)];
            if bits < 8 { size } else { -size }
        };
        (bytes, at)
    }

    #[test]
    fn reads_the_blocks_of_mxfp4() {
        let (rows, cols) = (5, 96);
        let (bytes, code) = nibbles(rows * cols);
        let scales: Vec<u8> = (0..15).map(|i| 120 + i).collect();
        let tensors = |blocks: Vec<usize>| {
            [
                ("a.weight", "U8", vec![rows, cols / 2], bytes.clone()),
                ("a.weight_scale", "U8", blocks, scales.clone()),
            ]
        };
        let mut st = file("pt", &tensors(vec![rows, 3])).unwrap();
        assert_eq!(st.tensors.len(), 1);
        let want = |i: usize| code(i) * 2f32.powi(i as i32 / 32 - 7);
        let (shape, got) = values(&mut st, "a.weight");
        assert_eq!(shape, [rows, cols]);
        assert_eq!(bits(got), bits((0..rows * cols).map(want).collect()));

        let mut damaged = tensors(vec![rows, 3]);
        damaged[1].3[4] = 255;
        let mut st = file("pt", &damaged).unwrap();
        let t = st.tensors[0].clone();
        let e = st.read_range(&t, 0..rows * cols).unwrap_err();
        assert!(e.contains("`a.weight_scale` has the factor 255"), "{e}");

        let e = file("pt", &tensors(vec![3, rows])).err().unwrap();
        assert!(e.contains("MXFP8 and MXFP4 with one for each 32"), "{e}");
    }

    fn bits(values: Vec<f32>) -> Vec<u32> {
        values.into_iter().map(f32::to_bits).collect()
    }

    /// The same matrix as ModelOpt and as compressed-tensors write it.
    #[test]
    fn reads_the_blocks_of_nvfp4() {
        let (rows, cols) = (5, 48);
        let (bytes, code) = nibbles(rows * cols);
        assert_eq!([code(0), code(1)], [0.5, 1.0]);
        let scales: Vec<u8> = (0..15).map(|i| 3 * i).collect();
        let scale = |i: usize| fp8_to_f32(scales[i / 16]);
        let packed = vec![rows, cols / 2];
        let blocks = ("a.weight_scale", "F8_E4M3", vec![rows, 3], scales.clone());
        let by = f32s([0.0137]);

        let mut st = file(
            "pt",
            &[
                ("a.weight", "U8", packed.clone(), bytes.clone()),
                blocks.clone(),
                ("a.weight_scale_2", "F32", vec![], by.clone()),
                ("a.input_scale", "F32", vec![], by.clone()),
                ("a.k_scale", "F32", vec![], by.clone()),
            ],
        )
        .unwrap();
        assert_eq!(st.tensors.len(), 1);
        let (shape, got) = values(&mut st, "a.weight");
        assert_eq!(shape, [rows, cols]);
        let want = (0..rows * cols).map(|i| (code(i) + 0.0) * (scale(i) * 0.0137));
        assert_eq!(bits(got), bits(want.collect()));

        let mut st = file(
            "pt",
            &[
                ("a.weight_packed", "U8", packed, bytes),
                blocks,
                ("a.weight_global_scale", "F32", vec![1], by.clone()),
                ("a.input_global_scale", "F32", vec![1], by),
            ],
        )
        .unwrap();
        assert_eq!(st.tensors.len(), 1);
        let (shape, got) = values(&mut st, "a.weight");
        assert_eq!(shape, [rows, cols]);
        let want = (0..rows * cols).map(|i| round_bf16(code(i) * (scale(i) / 0.0137)));
        assert_eq!(bits(got), bits(want.collect()));
    }

    /// Each expert has a factor of its own in NVFP4 and none in MXFP8.
    #[test]
    fn reads_the_experts_of_inkling_2() {
        let (experts, rows, cols) = (3, 2, 64);
        let n = experts * rows * cols;
        let (bytes, code) = nibbles(n);
        let scales: Vec<u8> = (0..24).map(|i| 0x31 + i).collect();
        let largest = [0.3, 0.7, 1.1];
        let mut st = file(
            "pt",
            &[
                ("e.w2_weight", "U8", vec![experts, rows, cols / 2], bytes),
                (
                    "e.w2_weight_scale",
                    "F8_E4M3",
                    vec![experts, rows, 4],
                    scales.clone(),
                ),
                ("e.w2_weight_amax", "F32", vec![experts], f32s(largest)),
                (
                    "e.w2_weight_outer_scale_denominator",
                    "F32",
                    vec![1],
                    f32s([2688.0]),
                ),
            ],
        )
        .unwrap();
        assert_eq!(st.tensors.len(), 1);
        let (shape, got) = values(&mut st, "e.w2_weight");
        assert_eq!(shape, [experts, rows, cols]);
        let whole = |i: usize| largest[i / (rows * cols)] / 2688.0;
        let want = (0..n).map(|i| code(i) * fp8_to_f32(scales[i / 16]) * whole(i));
        assert_eq!(bits(got), bits(want.collect()));

        let bytes: Vec<u8> = (0..n).map(|i| (i % 127) as u8).collect();
        let exps: Vec<u8> = vec![0, 1, 100, 126, 127, 128, 130, 140, 7, 8, 9, 10];
        let mut st = file(
            "pt",
            &[
                (
                    "e.w2_weight",
                    "F8_E4M3",
                    vec![experts, rows, cols],
                    bytes.clone(),
                ),
                (
                    "e.w2_weight_scale",
                    "U8",
                    vec![experts, rows, 2],
                    exps.clone(),
                ),
            ],
        )
        .unwrap();
        let want = (0..n).map(|i| {
            let by = 2f64.powi(i32::from(exps[i / 32]) - 127);
            (f64::from(fp8_to_f32(bytes[i])) * by) as f32
        });
        let got = values(&mut st, "e.w2_weight");
        assert_eq!(got, (vec![experts, rows, cols], want.collect()));
    }

    #[test]
    fn reads_fp8_with_a_factor_for_each_row_or_the_tensor() {
        let (rows, cols) = (3, 130);
        let bytes: Vec<u8> = (0..rows * cols).map(|i| (i % 127) as u8).collect();
        let bf16 = [0x3c13u16, 0x3b57, 0x3c7f];
        let of_rows = bf16.iter().flat_map(|b| b.to_le_bytes()).collect();
        for (dtype, shape, scales) in [
            ("F32", vec![], f32s([0.0137])),
            ("BF16", vec![rows, 1], of_rows),
        ] {
            let mut st = file(
                "pt",
                &[
                    ("a.weight", "F8_E4M3", vec![rows, cols], bytes.clone()),
                    ("a.weight_scale", dtype, shape, scales),
                ],
            )
            .unwrap();
            assert_eq!(st.tensors.len(), 1);
            let want = (0..rows * cols).map(|i| match dtype {
                "F32" => fp8_to_f32(bytes[i]) * 0.0137,
                _ => round_bf16(fp8_to_f32(bytes[i]) * bf16_to_f32(bf16[i / cols])),
            });
            assert_eq!(
                values(&mut st, "a.weight"),
                (vec![rows, cols], want.collect())
            );
        }
    }

    /// The values are what `decompress` of compressed-tensors 0.21 gives.
    #[test]
    fn rounds_to_the_dtype_of_the_factors() {
        let mut fp8 = file(
            "pt",
            &[
                (
                    "a.weight",
                    "F8_E4M3",
                    vec![1, 5],
                    vec![0x01, 0x39, 0x55, 0x7e, 0xb3],
                ),
                ("a.weight_scale", "F16", vec![1, 1], vec![0x13, 0x2c]),
            ],
        )
        .unwrap();
        let want = [
            0.00012433529,
            0.07159424,
            0.8276367,
            28.515625,
            -0.043762207,
        ];
        assert_eq!(values(&mut fp8, "a.weight").1, want);

        let codes = vec![0x21, 0x43, 0x65, 0x87, 0xa9, 0xcb, 0xed, 0x0f];
        let mut nvfp4 = file(
            "pt",
            &[
                ("a.weight_packed", "U8", vec![1, 8], codes),
                ("a.weight_scale", "F8_E4M3", vec![1, 1], vec![0x3b]),
                ("a.weight_global_scale", "BF16", vec![1], vec![0x91, 0x42]),
            ],
        )
        .unwrap();
        let want = [
            0.009460449,
            0.018920898,
            0.028320313,
            0.037841797,
            0.056640625,
            0.075683594,
            0.11328125,
        ];
        assert_eq!(values(&mut nvfp4, "a.weight").1[..7], want);
    }

    /// The files of an index may hold a matrix apart from its factors.
    #[test]
    fn reads_nvfp4_with_its_factors_in_other_files() {
        let dir = std::env::temp_dir().join(format!("frugl-nvfp4-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut map = Vec::new();
        for (k, name, dtype, shape, bytes) in [
            (1, "a.weight", "U8", "[2,8]", vec![0x21; 16]),
            (2, "a.weight_scale", "F8_E4M3", "[2,1]", vec![0x38, 0x40]),
            (3, "a.weight_scale_2", "F32", "[]", f32s([0.5])),
        ] {
            let head = format!(
                r#"{{"{name}":{{"dtype":"{dtype}","shape":{shape},"data_offsets":[0,{}]}}}}"#,
                bytes.len()
            );
            let mut all = (head.len() as u64).to_le_bytes().to_vec();
            all.extend(head.bytes());
            all.extend(bytes);
            std::fs::write(dir.join(format!("{k}.safetensors")), all).unwrap();
            map.push(format!(r#""{name}":"{k}.safetensors""#));
        }
        let index = dir.join("model.safetensors.index.json");
        std::fs::write(&index, format!(r#"{{"weight_map":{{{}}}}}"#, map.join(","))).unwrap();
        let mut st = SafeTensors::open_index(&index).unwrap();
        let [t] = &st.tensors.clone()[..] else {
            panic!("{:?}", st.tensors)
        };
        let want = [[0.25, 0.5].repeat(8), [0.5, 1.0].repeat(8)].concat();
        assert_eq!((&t.name[..], st.read(t).unwrap()), ("a.weight", want));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Factors that do not fit their tensor, which would be read past their
    /// end.
    #[test]
    fn refuses_factors_that_do_not_fit() {
        let whole = ("a.weight_scale_2", "F32", vec![], f32s([1.0]));
        for (dtype, shape, scales, scale_shape) in [
            ("U8", vec![2, 12], "F8_E4M3", vec![2, 1]),
            ("U8", vec![2, 12], "F8_E4M3", vec![2, 2]),
            ("U8", vec![2, 16], "F8_E4M3", vec![1, 4]),
            ("U8", vec![2, 16], "F8_E4M3", vec![4]),
            ("U8", vec![2, 16], "F8_E4M3", vec![]),
            ("U8", vec![2, 16], "U8", vec![2, 2]),
            ("U8", vec![32], "F8_E4M3", vec![4]),
            ("U8", vec![], "F8_E4M3", vec![]),
            ("U8", vec![2, 0], "F8_E4M3", vec![2, 0]),
            ("U8", vec![0, 1 << 62], "F8_E4M3", vec![0, 1 << 59]),
            ("F8_E4M3", vec![2, 40], "U8", vec![2, 1]),
            ("F8_E4M3", vec![2, 64], "U8", vec![1, 4]),
            ("F8_E4M3", vec![3, 4, 32], "U8", vec![3, 1]),
            ("F8_E4M3", vec![3, 4, 32], "F32", vec![3, 1]),
            ("F8_E4M3", vec![4, 32], "F32", vec![3, 1]),
            ("F8_E4M3", vec![4, 32], "F32", vec![4, 2]),
        ] {
            let n = |shape: &[usize]| shape.iter().product::<usize>();
            let each = if scales == "F32" { 4 } else { 1 };
            let tensors = [
                ("a.weight", dtype, shape.clone(), vec![0; n(&shape)]),
                (
                    "a.weight_scale",
                    scales,
                    scale_shape.clone(),
                    vec![0; each * n(&scale_shape)],
                ),
                whole.clone(),
                ("b.weight", "F8_E4M3", vec![1], vec![0]),
            ];
            let e = file("pt", &tensors).err().unwrap_or_default();
            let want = format!("`a.weight` is {dtype} {shape:?} and has {scales} factors of shape");
            assert!(
                e.contains(&want) && e.contains(&format!("{scale_shape:?}")),
                "{want}: {e}"
            );
        }

        let none = [
            ("a.weight", "U8", vec![2, 8], vec![0; 16]),
            ("a.weight_scale", "F8_E4M3", vec![2, 1], vec![0; 2]),
            // One for each expert of a tensor that has none.
            ("a.weight_amax", "F32", vec![2], f32s([1.0, 1.0])),
            (
                "a.weight_outer_scale_denominator",
                "F32",
                vec![1],
                f32s([1.0]),
            ),
        ];
        let e = file("pt", &none).err().unwrap();
        assert!(e.contains("no factor for the tensor"), "{e}");

        let two = [
            ("a.weight", "F32", vec![1], f32s([1.0])),
            ("a.weight_packed", "U8", vec![2, 8], vec![0; 16]),
            ("a.weight_scale", "F8_E4M3", vec![2, 1], vec![0; 2]),
            ("a.weight_global_scale", "F32", vec![1], f32s([1.0])),
        ];
        let e = file("pt", &two).err().unwrap();
        assert!(e.contains("both `a.weight` and `a.weight_packed`"), "{e}");

        // No bytes check the shape of a tensor without rows.
        let empty = [
            ("a.weight", "U32", vec![0, 1 << 60], vec![]),
            ("a.scales", "F32", vec![0, 1 << 59], vec![]),
            ("a.biases", "F32", vec![0, 1 << 59], vec![]),
        ];
        let e = file("mlx", &empty).err().unwrap();
        assert!(e.contains("does not hold numbers of 2 to 8 bits"), "{e}");
    }

    /// The norms are as they were in a file whose convolution is, too.
    #[test]
    fn undoes_what_mlx_changes_in_qwen3_5() {
        let conv = "l.0.linear_attn.conv1d.weight";
        for (shape, norm) in [(vec![2, 4, 1], [0.0, 1.0]), (vec![2, 1, 4], [1.0, 2.0])] {
            let mut st = file(
                "mlx",
                &[
                    (conv, "F32", shape, f32s((0..8).map(|i| i as f32))),
                    (
                        "l.0.input_layernorm.weight",
                        "F32",
                        vec![2],
                        f32s([1.0, 2.0]),
                    ),
                    ("l.0.linear_attn.norm.weight", "F32", vec![1], f32s([5.0])),
                ],
            )
            .unwrap();
            let want = (0..8).map(|i| i as f32).collect();
            assert_eq!(values(&mut st, conv), (vec![2, 1, 4], want));
            assert_eq!(values(&mut st, "l.0.input_layernorm.weight").1, norm);
            assert_eq!(values(&mut st, "l.0.linear_attn.norm.weight").1, [5.0]);
        }
    }

    #[test]
    fn stacks_the_experts_of_qwen3_5() {
        let names = |e: usize| {
            ["gate_proj", "up_proj", "down_proj"].map(|p| format!("l.0.mlp.experts.{e}.{p}.weight"))
        };
        // Tensor `k` of the file holds ten times `k` and the place.
        let part = |k: usize| f32s((0..6).map(|i| (10 * k + i) as f32));
        let all: Vec<String> = [1, 0].into_iter().flat_map(names).collect();
        let mut tensors = vec![("l.0.linear_attn.norm.weight", "F32", vec![1], f32s([5.0]))];
        for (k, name) in all.iter().enumerate() {
            let shape = if k % 3 == 2 { vec![3, 2] } else { vec![2, 3] };
            tensors.push((name, "F32", shape, part(k)));
        }
        let of = |ks: &[usize]| -> Vec<f32> {
            ks.iter()
                .flat_map(|k| (0..6).map(move |i| (10 * k + i) as f32))
                .collect()
        };
        let mut st = file("pt", &tensors).unwrap();
        assert_eq!(st.tensors.len(), 3);
        let up = values(&mut st, "l.0.mlp.experts.gate_up_proj");
        assert_eq!(up, (vec![2, 4, 3], of(&[3, 4, 0, 1])));
        let down = values(&mut st, "l.0.mlp.experts.down_proj");
        assert_eq!(down, (vec![2, 3, 2], of(&[5, 2])));

        // Qwen3 has no linear attention and reads each matrix by its name.
        tensors.remove(0);
        assert_eq!(file("pt", &tensors).unwrap().tensors.len(), 6);
    }

    #[test]
    fn stacks_the_experts_of_gemma_4() {
        let router = "l.0.router.per_expert_scale";
        let names: Vec<String> = (0..2)
            .flat_map(|e| {
                ["down_proj", "gate_proj", "up_proj"].map(|p| format!("l.0.experts.{e}.{p}.weight"))
            })
            .collect();
        let mut tensors = vec![(router, "F32", vec![2], f32s([1.0, 1.0]))];
        for (k, name) in names.iter().enumerate() {
            tensors.push((name, "F32", vec![1, 2], f32s([k as f32, 0.5])));
        }
        let mut st = file("pt", &tensors).unwrap();
        assert_eq!(st.tensors.len(), 3);
        let up = values(&mut st, "l.0.experts.gate_up_proj");
        let want = vec![1.0, 0.5, 2.0, 0.5, 4.0, 0.5, 5.0, 0.5];
        assert_eq!(up, (vec![2, 2, 2], want));
        let down = values(&mut st, "l.0.experts.down_proj");
        assert_eq!(down, (vec![2, 1, 2], vec![0.0, 0.5, 3.0, 0.5]));
    }

    #[test]
    fn names_the_format_that_it_does_not_read() {
        let four = r#""weights": {"num_bits": 4, "type": "float", "group_size": 16}"#;
        let eight = r#""weights": {"num_bits": 8, "type": "float", "group_size": null}"#;
        let ints = r#""format": "pack-quantized", "weights": {"num_bits": 8, "type": "int"}"#;
        for (config, odd) in [
            (
                r#""quant_method": "modelopt", "quant_algo": "NVFP4""#.to_string(),
                None,
            ),
            (
                r#""quant_method": "modelopt", "quant_algo": "INT4_AWQ""#.into(),
                Some("INT4_AWQ"),
            ),
            (
                format!(
                    r#""quant_method": "modelopt", "quant_algo": "MIXED_PRECISION",
                    "config_groups": {{"a": {{{four}}}, "b": {{{eight}}}}}"#
                ),
                None,
            ),
            (
                format!(
                    r#""quant_method": "compressed-tensors", "format": "mixed-precision",
                    "config_groups": {{"a": {{"format": "nvfp4-pack-quantized", {four}}},
                    "b": {{"format": "float-quantized", {eight}}}}}"#
                ),
                None,
            ),
            (
                format!(
                    r#""quant_method": "compressed-tensors", "format": "mixed-precision",
                    "config_groups": {{"a": {{{four}}}, "b": {{{ints}}}}}"#
                ),
                Some("pack-quantized"),
            ),
            (
                format!(
                    r#""quant_method": "compressed-tensors", "transform_config": {{}},
                    "config_groups": {{"a": {{{eight}}}}}"#
                ),
                None,
            ),
            // The matrices that turn the weights back are not among them.
            (
                format!(
                    r#""quant_method": "compressed-tensors", "transform_config":
                    {{"config_groups": {{"u": {{"type": "hadamard", "apply": []}}}}}},
                    "config_groups": {{"a": {{{eight}}}}}"#
                ),
                Some("compressed-tensors with a `transform_config`"),
            ),
            (
                r#""quant_method": "compressed-tensors""#.into(),
                Some("compressed-tensors"),
            ),
            (
                r#""group_size": 16, "bits": 4, "mode": "nvfp4""#.into(),
                Some("nvfp4"),
            ),
        ] {
            let v = Json::parse(format!("{{{config}}}").as_bytes()).unwrap();
            assert_eq!(known(Reads::Floats, &v), odd.is_none(), "{config}");
            if odd.is_some() {
                assert_eq!(format_name(&v), odd, "{config}");
            }
        }
    }

    #[test]
    fn knows_the_formats_that_it_reads() {
        for (config, fp8, both) in [
            (r#"{"quant_method": "fp8"}"#, true, true),
            (
                r#"{"quant_method": "fp8", "scale_fmt": "ue8m0", "weight_block_size": [1, 32]}"#,
                true,
                true,
            ),
            (
                r#"{"quant_method": "fp8", "weight_block_size": [1, 32]}"#,
                false,
                false,
            ),
            (
                r#"{"quant_method": "fp8", "fmt": "e4m3", "weight_block_size": [128, 128]}"#,
                true,
                true,
            ),
            (
                r#"{"quant_method": "fp8", "weight_block_size": [64, 64]}"#,
                false,
                false,
            ),
            (
                r#"{"quant_method": "awq", "bits": 4, "group_size": 128}"#,
                false,
                false,
            ),
            (
                r#"{"group_size": 64, "bits": 4, "mode": "affine", "a": {"group_size": 64, "bits": 8}}"#,
                false,
                true,
            ),
            (
                r#"{"group_size": 64, "bits": 4, "a": {"group_size": 32, "bits": 4}}"#,
                false,
                false,
            ),
            (
                r#"{"group_size": 32, "bits": 4, "mode": "mxfp4"}"#,
                false,
                false,
            ),
            (r#"{"bits": 4}"#, false, false),
        ] {
            let v = Json::parse(config.as_bytes()).unwrap();
            let got = [Reads::Floats, Reads::FloatsAndMlx].map(|r| known(r, &v));
            assert_eq!(got, [fp8, both], "{config}");
        }
    }
}

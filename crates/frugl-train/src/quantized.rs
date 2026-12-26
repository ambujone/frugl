//! Tensors whose bytes are not their values one after another: weights that
//! others quantized and matrices that others cut apart. Both are read as the
//! f32 values that they stand for.
//!
//! frugl reads two formats. In FP8, as Qwen publishes it, a matrix
//! `NAME.weight` holds 8-bit floats and `NAME.weight_scale_inv` one factor
//! for each block of 128 by 128 of them. In MLX's, `NAME.weight` packs whole
//! numbers of 2 to 8 bits into 32-bit words. Each 64 of a row have a factor
//! in `NAME.scales` and a number to add in `NAME.biases`.
//!
//! Qwen 3.5 has the experts of a layer in two tensors. Many files made from
//! it hold three matrices for each expert, as Qwen3's do.

use crate::json::Json;
use crate::safetensors::{Metadata, SafeTensors, TensorInfo, check_readable};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::io::{Read, Seek};
use std::ops::Range;

/// The rows and columns of a block of FP8, and the values of a group of
/// MLX, that share a factor.
const BLOCK: usize = 128;
const GROUP: usize = 64;

/// How the bytes of a tensor stand for its values.
#[derive(Clone, PartialEq, Debug)]
pub(crate) enum Packed {
    Fp8 {
        scales: TensorInfo,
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
}

/// The formats that a program can start from.
#[derive(Copy, Clone, PartialEq)]
pub(crate) enum Reads {
    Fp8,
    Fp8AndMlx,
}

/// Whether frugl reads the weights that `field` of a config describes as
/// `v`.
pub(crate) fn known(reads: Reads, v: &Json) -> bool {
    let is = |name: &str, want: &str| v.get(name).is_none_or(|x| x.as_str() == Some(want));
    let number = |v: &Json, name: &str| v.get(name).and_then(Json::as_u64);
    if v.get("quant_method").is_some() {
        let block = v.get("weight_block_size").is_none_or(|b| {
            matches!(b, Json::Arr(b) if b.len() == 2 && b.iter().all(|n| n.as_u64() == Some(BLOCK as u64)))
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
    reads == Reads::Fp8AndMlx && group(v) && layers.all(|m| group(&m.1))
}

/// Joins the tensors of each quantized matrix into one of its shape, and
/// those of the experts of Qwen 3.5. The others stay as they are.
pub(crate) fn join(meta: &Metadata, tensors: &mut Vec<TensorInfo>) -> Result<(), String> {
    join_weights(meta, tensors)?;
    if tensors.iter().any(|t| t.name.contains(".linear_attn.")) {
        stack_experts(tensors);
    }
    Ok(())
}

/// Puts the matrices of the experts of each layer into the two tensors that
/// Qwen 3.5 has for them: the gate projection of each expert above its up
/// projection, and the down projections. A layer that lacks one stays.
fn stack_experts(tensors: &mut Vec<TensorInfo>) {
    const PROJ: [&str; 3] = ["gate_proj.weight", "up_proj.weight", "down_proj.weight"];
    // The place of each matrix by layer, expert and projection.
    let mut layers: BTreeMap<String, BTreeMap<usize, [Option<usize>; 3]>> = BTreeMap::new();
    for (at, t) in tensors.iter().enumerate() {
        if let Some((layer, rest)) = t.name.split_once(".mlp.experts.")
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
            t.name = format!("{layer}.mlp.experts.{name}");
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
    if !mlx && !tensors.iter().any(|t| t.dtype == "F8_E4M3") {
        return Ok(());
    }
    let mut part: HashMap<String, TensorInfo> = (tensors.iter())
        .filter(|t| {
            let ends = [".weight_scale_inv", ".scales", ".biases"];
            ends.iter().any(|e| t.name.ends_with(e))
        })
        .map(|t| (t.name.clone(), t.clone()))
        .collect();
    let mut used = HashSet::new();
    let mut take = |name: String| {
        let t = part.remove(&name)?;
        used.insert(name);
        Some(t)
    };
    for t in tensors.iter_mut() {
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
                    ([rows, words], [r, groups]) if r == rows && *groups > 0 => {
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
    tensors.retain(|t| !used.contains(&t.name));
    if mlx {
        undo_qwen3_5(tensors);
    }
    Ok(())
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

/// The f32 of the 8-bit float with bits `b`: a sign, 4 bits of exponent and
/// 3 of mantissa. It has no infinity.
fn fp8_to_f32(b: u8) -> f32 {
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
    use std::io::Cursor;

    /// A file with these tensors: name, dtype, shape and bytes.
    fn file(
        format: &str,
        tensors: &[(&str, &str, Vec<usize>, Vec<u8>)],
    ) -> Result<SafeTensors<Cursor<Vec<u8>>>, String> {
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
        let len = all.len() as u64;
        SafeTensors::new(Cursor::new(all), len)
    }

    fn f32s(values: impl IntoIterator<Item = f32>) -> Vec<u8> {
        values.into_iter().flat_map(f32::to_le_bytes).collect()
    }

    /// The values of `name`, whose rows and pieces must give the same.
    fn values(st: &mut SafeTensors<Cursor<Vec<u8>>>, name: &str) -> (Vec<usize>, Vec<f32>) {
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
    fn knows_the_formats_that_it_reads() {
        for (config, fp8, both) in [
            (r#"{"quant_method": "fp8"}"#, true, true),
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
            let got = [Reads::Fp8, Reads::Fp8AndMlx].map(|r| known(r, &v));
            assert_eq!(got, [fp8, both], "{config}");
        }
    }
}

//! A GGUF file whose matrices hold three values: 0 and one size with either
//! sign. Its blocks become groups of MLX's 2 bits with one f16 scale for 128
//! values, so the file that frugl trains from is as small and holds the same
//! values.
//!
//! The matrices of PrismML's Ternary Bonsai stand for others: `W * D * H`
//! with a diagonal `D` of signs and a symmetric orthogonal `H`, the Hadamard
//! matrix in blocks along the diagonal. So `W * x` is that matrix times
//! `H * D * x`, and the rows of the embedding come back as `D * H * z`. The
//! file has the signs in its metadata. The program computes both products
//! with the params `signs_*` and `hadamard`.
//!
//! The layouts of the blocks are those of ggml, which has the MIT license:
//! Q2_0 of llama.cpp and PQ2_0 and PTQ1_0 of
//! <https://github.com/PrismML-Eng/llama.cpp>. The code is frugl's own.

use super::import::{Found, Head};
use super::*;
use crate::native::in_parallel;
use crate::safetensors::write_head;
use std::fs::File;
use std::io::Read;
use std::sync::Mutex;

/// The values of a group, which share a scale, and the bytes of their codes.
const GROUP: usize = 128;
const CODES: usize = GROUP / 4;

/// The codes of [`GROUP`] values of `kind` in `b`, 2 bits each from the lowest
/// on: 0 for the lowest value, 1 for 0 and 2 for the highest. Then the bits of
/// their f16 scale. `None` if they are not three values.
fn group(kind: Stored, b: &[u8]) -> Option<([u8; CODES], u16)> {
    let mut codes = [0; CODES];
    let half = |at: usize| u16::from_le_bytes([b[at], b[at + 1]]);
    let scale = match kind {
        // Two blocks of 64, whose scales are the same.
        Stored::Q2_0 => {
            codes[..16].copy_from_slice(&b[2..18]);
            codes[16..].copy_from_slice(&b[20..36]);
            (half(0) == half(18)).then_some(half(0))?
        }
        Stored::Pq2_0 => {
            codes.copy_from_slice(&b[2..]);
            half(0)
        }
        // A byte holds 5 digits to the base 3, or 4 in the last two bytes, as a
        // fraction of 256. The bytes are in runs of 16, 8 and 2, each with the
        // first digit of all its bytes before the second of all.
        _ => {
            let mut at = 0;
            for (run, digits) in [(0..16, 5), (16..24, 5), (24..26, 4)] {
                let mut rest = [0u8; 16];
                let rest = &mut rest[..run.len()];
                rest.copy_from_slice(&b[run]);
                for _ in 0..digits {
                    for r in rest.iter_mut() {
                        let three = u16::from(*r) * 3;
                        codes[at / 4] |= ((three >> 8) as u8) << (at % 4 * 2);
                        *r = three as u8;
                        at += 1;
                    }
                }
            }
            half(26)
        }
    };
    // 3 is not one of the values.
    let three = codes.iter().any(|c| c & c >> 1 & 0x55 != 0);
    (!three && f16_to_f32(scale) >= 0.0).then_some((codes, scale))
}

/// The basis that the matrices of a file are in.
pub(super) struct Basis {
    /// The rows of the Hadamard matrix.
    pub block: usize,
    /// The signs for each number of columns.
    signs: Vec<(usize, Vec<f32>)>,
    /// Whether the outputs of the Gated DeltaNets have their columns in the
    /// order of Hugging Face's file.
    grouped: bool,
}

impl Basis {
    /// The one that the metadata of `h` gives, if any.
    pub fn read(h: &Head) -> Result<Option<Basis>, String> {
        let key = |name: &str| format!("prism.hadamard.{name}");
        if !h.meta.contains_key(&key("version")) {
            return Ok(None);
        }
        for (name, known) in [
            ("transform", "normalized-sylvester-walsh-hadamard"),
            ("axis", "input-last-dimension"),
            ("sign_mode", "explicit"),
        ] {
            let name = key(name);
            let is = h.get(&name)?.as_str().unwrap_or_default();
            if is != known {
                return Err(format!("`{name}` is `{is}`, and frugl reads `{known}`"));
            }
        }
        let version = h.count(&key("version"))?;
        if !matches!(version, 1 | 2) {
            return Err(format!(
                "`{}` is {version}, and frugl reads 1 and 2",
                key("version")
            ));
        }
        let block = h.count(&key("block_size"))? as usize;
        if !block.is_power_of_two() || !(GROUP..=4096).contains(&block) {
            return Err(format!(
                "`{}` is {block}, not a power of two from 128 to 4096",
                key("block_size")
            ));
        }
        // Each matrix is in this basis, or none of them could be told apart.
        let list = |name: &str| -> Result<HashSet<&str>, String> {
            Ok((h.list(&key(name))?.iter())
                .filter_map(Json::as_str)
                .collect())
        };
        let (mut turned, back) = (list("weight_names")?, list("inverse_weight_names")?);
        turned.extend(&back);
        for (name, t) in &h.tensors {
            if t.kind.ternary() != turned.contains(&name[..]) {
                return Err(format!(
                    "`{name}` is {} and the names of the matrices in another basis {} it",
                    t.kind.name(),
                    if t.kind.ternary() { "lack" } else { "have" }
                ));
            }
        }
        if back != HashSet::from(["token_embd.weight"]) {
            let name = key("inverse_weight_names");
            return Err(format!("`{name}` is not `token_embd.weight` alone"));
        }
        let numbers = |name: &str| -> Result<Vec<f64>, String> {
            Ok((h.list(&key(name))?.iter())
                .filter_map(Json::as_f64)
                .collect())
        };
        let mut values = numbers("sign_values")?.into_iter().map(|x| x as f32);
        let signs: Vec<(usize, Vec<f32>)> = (numbers("sign_widths")?.into_iter())
            .map(|n| (n as usize, values.by_ref().take(n as usize).collect()))
            .collect();
        let whole = |(n, s): &(usize, Vec<f32>)| {
            s.len() == *n && n.is_multiple_of(block) && s.iter().all(|x| x.abs() == 1.0)
        };
        if values.next().is_some() || !signs.iter().all(whole) {
            let name = key("sign_values");
            return Err(format!(
                "`{name}` is not a sign for each column of `sign_widths`"
            ));
        }
        let grouped = h.meta.get(&key("gdn_v_grouped")) == Some(&Json::Bool(true));
        Ok(Some(Basis {
            block,
            signs,
            grouped,
        }))
    }

    /// The Hadamard matrix, whose rows have a length of 1.
    fn matrix(&self) -> Vec<f32> {
        let size = (1.0 / (self.block as f64).sqrt()) as f32;
        let sign = |i: usize, j: usize| match (i & j).count_ones() % 2 {
            0 => size,
            _ => -size,
        };
        (0..self.block)
            .flat_map(|i| (0..self.block).map(move |j| sign(i, j)))
            .collect()
    }
}

/// Writes the tensors `found` of the GGUF file `file` to `w`: the ternary ones
/// in groups of MLX and the others in f32, then the params of `basis`.
pub(super) fn write(
    w: &mut impl Write,
    mut file: &File,
    found: Vec<Found>,
    basis: Option<&Basis>,
) -> Result<(), String> {
    let io = |e: io::Error| io_message(&e);
    let mut heads: Vec<(String, Vec<usize>, &str)> = Vec::new();
    for t in &found {
        if !t.kind.ternary() {
            heads.push((t.name.clone(), t.shape.clone(), "F32"));
            continue;
        }
        let [rows, cols] = t.shape[..] else {
            return Err(format!("`{}` is ternary and not a matrix", t.name));
        };
        if !cols.is_multiple_of(GROUP) {
            return Err(format!(
                "`{}` has rows of {cols} values, which are not whole groups of {GROUP}",
                t.name
            ));
        }
        if t.change.cols.is_some() && !basis.is_some_and(|b| b.grouped) {
            return Err(format!(
                "`{}` has its columns in the order of llama.cpp, in which no group of {GROUP} \
                 stays one",
                t.name
            ));
        }
        let name = t.name.strip_suffix(".weight").unwrap_or(&t.name);
        heads.extend([
            (t.name.clone(), vec![rows, cols / 16], "U32"),
            (format!("{name}.scales"), vec![rows, cols / GROUP], "F16"),
            (format!("{name}.biases"), vec![rows, cols / GROUP], "F16"),
        ]);
    }
    if let Some(b) = basis {
        heads.push(("hadamard.matrix".into(), vec![b.block; 2], "F32"));
        heads.extend(
            (b.signs.iter()).map(|(n, _)| (format!("hadamard.signs_{n}"), vec![*n], "F32")),
        );
    }
    let size = GROUP.to_string();
    let meta = [("format", "mlx"), ("group_size", &size[..])];
    write_head(w, &meta, heads.iter().map(|h| (&h.0[..], &h.1[..], h.2))).map_err(io)?;
    let floats = |w: &mut dyn Write, x: &[f32]| {
        let bytes: Vec<u8> = x.iter().flat_map(|x| x.to_le_bytes()).collect();
        w.write_all(&bytes).map_err(io)
    };
    for t in found {
        let elems: usize = t.shape.iter().product();
        let mut bytes = vec![0; t.kind.bytes(elems)];
        file.seek(io::SeekFrom::Start(t.start)).map_err(io)?;
        file.read_exact(&mut bytes).map_err(io)?;
        if !t.kind.ternary() {
            floats(w, &t.change.undo(t.kind.values(&bytes)))?;
            continue;
        }
        let (rows, groups) = (t.shape[0], t.shape[1] / GROUP);
        let order = match &t.change.rows {
            Some(o) => o.inverse().0,
            None => (0..rows).collect(),
        };
        let mut codes = vec![0; rows * groups * CODES];
        let mut scales = vec![0u16; rows * groups];
        let (from, bad) = (t.kind.bytes(GROUP), Mutex::new(false));
        let out = (codes.chunks_mut(groups * CODES)).zip(scales.chunks_mut(groups));
        in_parallel(out.zip(order), |((codes, scales), row)| {
            let row = &bytes[row * groups * from..][..groups * from];
            let out = codes.chunks_mut(CODES).zip(scales);
            for ((codes, scale), b) in out.zip(row.chunks(from)) {
                match group(t.kind, b) {
                    Some((c, s)) => (codes.copy_from_slice(&c), *scale = s).1,
                    None => *bad.lock().unwrap() = true,
                }
            }
        });
        if bad.into_inner().unwrap() {
            return Err(format!(
                "`{}` is {} with more than three values in {GROUP} of a row. frugl reads those \
                 of a ternary model",
                t.name,
                t.kind.name()
            ));
        }
        w.write_all(&codes).map_err(io)?;
        // A code of 0 to 2 times the scale and then this is one of the values.
        for sign in [0, 0x8000] {
            let bytes: Vec<u8> = (scales.iter())
                .flat_map(|s| (s ^ sign).to_le_bytes())
                .collect();
            w.write_all(&bytes).map_err(io)?;
        }
    }
    if let Some(b) = basis {
        floats(w, &b.matrix())?;
        for (_, s) in &b.signs {
            floats(w, s)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::import::Info;
    use super::*;
    use crate::safetensors::SafeTensors;

    /// The blocks of `codes`, [`GROUP`] at a time, which share `scales`.
    fn blocks(kind: Stored, codes: &[u8], scales: &[u16]) -> Vec<u8> {
        let pack = |c: &[u8]| -> Vec<u8> {
            let byte = |c: &[u8]| (0..4).fold(0, |b, i| b | c[i] << (2 * i));
            c.chunks(4).map(byte).collect()
        };
        let mut out = Vec::new();
        for (c, scale) in codes.chunks(GROUP).zip(scales) {
            let scale = scale.to_le_bytes();
            match kind {
                Stored::Q2_0 => {
                    for half in c.chunks(GROUP / 2) {
                        out.extend(scale.into_iter().chain(pack(half)));
                    }
                }
                Stored::Pq2_0 => out.extend(scale.into_iter().chain(pack(c))),
                _ => {
                    for (at, run, digits) in [(0, 16usize, 5), (80, 8, 5), (120usize, 2, 4)] {
                        for i in 0..run {
                            let digit = |d: usize| match d < digits {
                                true => u32::from(c[at + d * run + i]),
                                false => 0,
                            };
                            let v = (0..5).fold(0, |v, d| 3 * v + digit(d));
                            // The least fraction of 256 that is not below v / 243.
                            out.push((v * 256).div_ceil(243) as u8);
                        }
                    }
                    out.extend(scale);
                }
            }
        }
        out
    }

    /// `n` numbers below `below` that follow no order.
    fn numbers(n: usize, below: u32) -> Vec<u32> {
        let mut seed = n as u32;
        let next = |_| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 16) % below
        };
        (0..n).map(next).collect()
    }

    /// The three layouts give the same file, whose values are those of the blocks
    /// with the rows in the order of Hugging Face.
    #[test]
    fn the_three_layouts_give_the_same_values() {
        let (rows, cols) = (8, 2 * GROUP);
        let codes: Vec<u8> = (numbers(rows * cols, 3).iter()).map(|&c| c as u8).collect();
        let scales: Vec<u16> = (numbers(rows * 2, 9000).iter())
            .map(|&s| s as u16 + 9000)
            .collect();
        let order = Order::heads(0, 2, 4, 2);
        let from = order.clone().unwrap().inverse().0;
        let want: Vec<f32> = (0..rows * cols)
            .map(|i| from[i / cols] * cols + i % cols)
            .map(|i| f32::from(i16::from(codes[i]) - 1) * f16_to_f32(scales[i / GROUP]))
            .collect();
        let dir = std::env::temp_dir().join(format!("frugl-ternary-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (gguf, path) = (dir.join("blocks"), dir.join("model.safetensors"));
        let import = |kind: Stored, blocks: &[u8]| -> Result<Vec<u8>, String> {
            std::fs::write(&gguf, [&[7; 5], blocks].concat()).unwrap();
            let found = Found {
                name: "a.weight".into(),
                shape: vec![rows, cols],
                change: Change {
                    rows: order.clone(),
                    ..Change::default()
                },
                kind,
                start: 5,
            };
            let mut out = Vec::new();
            write(&mut out, &File::open(&gguf).unwrap(), vec![found], None)?;
            Ok(out)
        };
        let mut files = Vec::new();
        for kind in [Stored::Q2_0, Stored::Pq2_0, Stored::Ptq1_0] {
            let b = blocks(kind, &codes, &scales);
            assert_eq!(b.len(), kind.bytes(rows * cols));
            files.push(import(kind, &b).unwrap());
        }
        assert!(files[0] == files[1] && files[0] == files[2]);
        std::fs::write(&path, &files[0]).unwrap();
        let mut st = SafeTensors::open(&path).unwrap();
        let t = st.get("a.weight").unwrap().clone();
        assert_eq!(t.shape, [rows, cols]);
        assert_eq!(st.read(&t).unwrap(), want);

        let mut b = blocks(Stored::Q2_0, &codes, &scales);
        b[2] |= 3;
        let e = import(Stored::Q2_0, &b).unwrap_err();
        assert!(
            e.contains("`a.weight` is Q2_0 with more than three values"),
            "{e}"
        );
        let mut b = blocks(Stored::Q2_0, &codes, &scales);
        b[18] ^= 1;
        assert!(import(Stored::Q2_0, &b).is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_basis_that_frugl_does_not_know_is_refused() {
        let signs = vec!["1"; 256].join(", ");
        let meta = format!(
            r#"{{"version": 1, "transform": "normalized-sylvester-walsh-hadamard",
                "axis": "input-last-dimension", "sign_mode": "explicit", "block_size": 128,
                "weight_names": ["a"], "inverse_weight_names": ["token_embd.weight"],
                "sign_widths": [256], "sign_values": [{signs}]}}"#
        );
        let read = |from: &str, to: &str| {
            assert!(meta.contains(from), "{from}");
            let Json::Obj(all) = Json::parse(meta.replacen(from, to, 1).as_bytes()).unwrap() else {
                panic!("no object");
            };
            let info = |kind| Info {
                shape: vec![1, 256],
                kind,
                start: 0,
            };
            let h = Head {
                meta: (all.into_iter())
                    .map(|(k, v)| (format!("prism.hadamard.{k}"), v))
                    .collect(),
                tensors: HashMap::from([
                    ("a".to_string(), info(Stored::Q2_0)),
                    ("token_embd.weight".to_string(), info(Stored::Q2_0)),
                    ("b".to_string(), info(Stored::F32)),
                ]),
            };
            Basis::read(&h).map(|b| b.unwrap())
        };
        let b = read("1", "1").unwrap();
        let h = b.matrix();
        for (i, j) in [(0, 0), (3, 3), (3, 5), (127, 1)] {
            let dot: f32 = (0..128).map(|k| h[i * 128 + k] * h[k * 128 + j]).sum();
            assert!((dot - f32::from(i == j)).abs() < 1e-6, "{i} {j}: {dot}");
        }
        for (from, to, want) in [
            ("\"version\": 1", "\"version\": 3", "version` is 3"),
            ("explicit", "seeded", "sign_mode` is `seeded`"),
            ("128", "96", "block_size` is 96, not a power of two"),
            ("[\"a\"]", "[]", "`a` is Q2_0 and the names"),
            ("[\"a\"]", "[\"a\", \"b\"]", "`b` is F32 and the names"),
            ("[256]", "[384]", "not a sign for each column"),
            ("[1, 1", "[1, 0", "not a sign for each column"),
        ] {
            let e = read(from, to).err().unwrap();
            assert!(e.contains(want), "{e}");
        }
    }
}

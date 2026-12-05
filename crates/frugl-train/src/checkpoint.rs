//! Checkpoints: trained params and optimizer state in a file.
//!
//! A checkpoint starts with a text header of one line per item, ended by a
//! line `end`:
//!
//! ```text
//! frugl checkpoint 1
//! step 200
//! vocab 30 10 32 97 98 ...
//! param wte f32 32 32
//! param wpe f32 16 32
//! ...
//! state m.wte f32 32 32
//! ...
//! end
//! ```
//!
//! `step` is the number of steps trained. `vocab` gives the number of
//! characters, then each character as a decimal Unicode code point, in
//! token order. A model trained on token files has no `vocab` line. Each
//! `param` and `state` line gives a tensor's name, its dtype (always `f32`)
//! and its shape, which is empty for a scalar. The params are the program's
//! root params and the states its optimizer state, in the order of the
//! training step. Right after the `end` line come the values of every
//! tensor in header order, each row-major, as raw little-endian f32.
//!
//! The file in a `model ... from "file"` clause holds the params a run
//! starts from. It is a frugl checkpoint, whose step and optimizer state are
//! not used, or a GPT-2 model file in the format of llm.c's
//! `train_gpt2.py`: a header of 256 little-endian `i32` holding the magic
//! number 20240326, the version (3 for f32 values, 5 for bf16), maxT, V, L,
//! NH, C and Vp, then the 16 GPT-2 tensors in llm.c's order, each
//! row-major. The program's root params must be those 16 tensors, in that
//! order and with the same shapes.

use crate::{Trainer, Vocab};
use frugl_interp::{Env, Float, Tensor, round_to};
use frugl_ir::{DType, Init, Persistent, TensorType};
use std::io::Read;
use std::path::Path;

/// Trained params and optimizer state, and the step and vocabulary they
/// belong to.
#[derive(Clone, PartialEq, Debug)]
pub struct Checkpoint {
    /// The number of steps trained.
    pub step: u64,
    /// The characters of the text data, or `None` for token files.
    pub vocab: Option<Vocab>,
    pub params: Vec<Saved>,
    pub states: Vec<Saved>,
}

/// One saved tensor.
#[derive(Clone, PartialEq, Debug)]
pub struct Saved {
    pub name: String,
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}

const MAGIC: &str = "frugl checkpoint 1";

/// The start of the files that a generated C model saves, which hold its
/// raw arena and are not checkpoints.
const C_MAGIC: &[u8] = b"FRUGLP01";
const C_SAVE: &str = "this file was saved by a generated C program (its --save or \
                      _save), and frugl reads only checkpoints written by `frugl train --save`";

impl Checkpoint {
    pub fn write(&self, path: &Path) -> Result<(), String> {
        let mut out = format!("{MAGIC}\nstep {}\n", self.step);
        if let Some(v) = &self.vocab {
            out += &format!("vocab {}", v.len());
            for c in &v.chars {
                out += &format!(" {}", *c as u32);
            }
            out.push('\n');
        }
        let kinds = [("param", &self.params), ("state", &self.states)];
        for (kind, list) in kinds {
            for s in list {
                out += &format!("{kind} {} f32", s.name);
                for d in &s.shape {
                    out += &format!(" {d}");
                }
                out.push('\n');
            }
        }
        out += "end\n";
        let mut bytes = out.into_bytes();
        for s in self.params.iter().chain(&self.states) {
            for v in &s.data {
                bytes.extend(v.to_le_bytes());
            }
        }
        std::fs::write(path, bytes).map_err(|e| format!("{}: {e}", path.display()))
    }

    pub fn read(path: &Path) -> Result<Checkpoint, String> {
        let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        Checkpoint::parse(&bytes).map_err(|e| format!("{}: {e}", path.display()))
    }

    fn parse(bytes: &[u8]) -> Result<Checkpoint, String> {
        if bytes.starts_with(C_MAGIC) {
            return Err(C_SAVE.into());
        }
        const END: &[u8] = b"\nend\n";
        let head = bytes
            .windows(END.len())
            .position(|w| w == END)
            .ok_or("not a frugl checkpoint")?;
        let header = std::str::from_utf8(&bytes[..head]).map_err(|_| "not a frugl checkpoint")?;
        let mut lines = header.lines();
        if lines.next() != Some(MAGIC) {
            return Err("not a frugl checkpoint".into());
        }
        let num = |s: &str| s.parse::<u64>().map_err(|_| format!("bad number `{s}`"));
        let mut ck = Checkpoint {
            step: 0,
            vocab: None,
            params: Vec::new(),
            states: Vec::new(),
        };
        let mut data = &bytes[head + END.len()..];
        for line in lines {
            let words: Vec<&str> = line.split(' ').collect();
            match words[..] {
                ["step", n] => ck.step = num(n)?,
                ["vocab", n, ref chars @ ..] => {
                    if num(n)? != chars.len() as u64 {
                        return Err("the vocabulary has the wrong length".into());
                    }
                    let chars = chars
                        .iter()
                        .map(|c| {
                            char::from_u32(num(c)? as u32)
                                .ok_or_else(|| format!("bad character {c}"))
                        })
                        .collect::<Result<_, _>>()?;
                    ck.vocab = Some(Vocab { chars });
                }
                [kind @ ("param" | "state"), name, "f32", ref dims @ ..] => {
                    let shape = dims
                        .iter()
                        .map(|d| num(d).map(|d| d as usize))
                        .collect::<Result<Vec<_>, _>>()?;
                    let n = shape.iter().product::<usize>() * 4;
                    if data.len() < n {
                        return Err("the file ends early".into());
                    }
                    let (mine, rest) = data.split_at(n);
                    data = rest;
                    let s = Saved {
                        name: name.to_string(),
                        shape,
                        data: mine
                            .chunks(4)
                            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                            .collect(),
                    };
                    match kind {
                        "param" => ck.params.push(s),
                        _ => ck.states.push(s),
                    }
                }
                _ => return Err(format!("bad header line `{line}`")),
            }
        }
        if !data.is_empty() {
            return Err(format!("{} bytes after the last tensor", data.len()));
        }
        Ok(ck)
    }
}

impl Trainer {
    /// The checkpoint of a training step environment after `step` steps.
    /// Optimizer state stored in int8 is saved as the f32 values it holds.
    pub fn checkpoint<F: Float>(&self, env: &Env<F>, step: u64) -> Result<Checkpoint, String> {
        let g = &self.step;
        let saved = |name: &str, dtype: DType, t: &Tensor<F>| {
            if dtype != DType::F32 {
                return Err(format!("`{name}` is {dtype}, checkpoints hold only f32"));
            }
            Ok(Saved {
                name: name.to_string(),
                shape: t.shape.clone(),
                data: t.data.iter().map(|v| v.to_f64() as f32).collect(),
            })
        };
        let mut params = Vec::new();
        for (p, t) in g.params.iter().zip(&env.params) {
            if let Some(t) = t {
                params.push(saved(&p.name, p.ty.dtype, t)?);
            }
        }
        let mut states = Vec::new();
        for (i, (s, t)) in g.states.iter().zip(&env.states).enumerate() {
            match self.stored.iter().find(|q| q.codes as usize == i) {
                Some(q) => {
                    let codes: Vec<i8> = t.data.iter().map(|v| v.to_f64() as i8).collect();
                    let scales = env.states[q.scales as usize].data.iter();
                    let scales: Vec<f32> = scales.map(|v| v.to_f64() as f32).collect();
                    states.push(Saved {
                        name: q.name.clone(),
                        shape: q.shape.clone(),
                        data: q.dequantize(&codes, &scales),
                    });
                }
                None if self.stored.iter().any(|q| q.scales as usize == i) => {}
                None => states.push(saved(&s.name, s.ty.dtype, t)?),
            }
        }
        Ok(Checkpoint {
            step,
            vocab: self.vocab.clone(),
            params,
            states,
        })
    }

    /// The training step environment with the params and optimizer state of
    /// `ck`. Every root param and state of the program must be in `ck` with
    /// the same shape, and `ck` must hold nothing else.
    pub fn restore<F: Float>(&self, ck: &Checkpoint) -> Result<Env<F>, String> {
        self.same_data(&ck.vocab)?;
        let env = self.env_from(&ck.params, Some(&ck.states))?;
        if ck.states.len() != self.step.states.len() - self.stored.len() {
            return Err("the checkpoint has params or state the program does not".into());
        }
        Ok(env)
    }

    /// Fails unless a checkpoint of a model trained on the data of `vocab`
    /// fits this program's data.
    fn same_data(&self, vocab: &Option<Vocab>) -> Result<(), String> {
        if *vocab == self.vocab {
            return Ok(());
        }
        let data = |v: &Option<Vocab>| {
            v.as_ref().map_or("token files".into(), |v| {
                format!("text of {} distinct characters", v.len())
            })
        };
        Err(format!(
            "the checkpoint was trained on {}, the data is {}: \
             train and sample on the same data",
            data(vocab),
            data(&self.vocab)
        ))
    }

    /// The training step environment with the root params of `params`,
    /// matched by name, and the optimizer state of `states` or, without
    /// them, the state's initial values. `params` must hold every root
    /// param with its shape and nothing else. State that the step stores in
    /// int8 is stored from its f32 values.
    pub(crate) fn env_from<F: Float>(
        &self,
        params: &[Saved],
        states: Option<&[Saved]>,
    ) -> Result<Env<F>, String> {
        let g = &self.step;
        // The scales of each int8 state, kept from storing its codes.
        let mut scales: Vec<Option<Vec<f32>>> = vec![None; self.stored.len()];
        let env = Env::<F>::try_from_fn(g, |p, ty, init| {
            let (kind, saved, name) = match (p, states) {
                (Persistent::Param(i), _) => ("param", params, &g.params[i as usize].name),
                (Persistent::State(i), Some(s)) => ("state", s, &g.states[i as usize].name),
                (Persistent::State(i), None) => {
                    return initial(&g.states[i as usize].name, ty, init);
                }
            };
            // The int8 state whose codes or scales this is.
            let stored = match p {
                Persistent::State(i) => self.stored.iter().enumerate().find_map(|(k, q)| {
                    (q.codes == i || q.scales == i).then_some((k, q.scales == i))
                }),
                Persistent::Param(_) => None,
            };
            if let Some((k, true)) = stored {
                let s = scales[k].take().expect("codes come before scales");
                return Ok(Tensor::new(ty.shape.clone(), floats(&s)));
            }
            let stored = stored.map(|x| x.0);
            let (name, shape) = match stored {
                Some(k) => (&self.stored[k].name, &self.stored[k].shape),
                None => (name, &ty.shape),
            };
            let s = saved
                .iter()
                .find(|s| s.name == *name)
                .ok_or_else(|| format!("the checkpoint has no {kind} `{name}`"))?;
            if s.shape != *shape {
                return Err(format!(
                    "{kind} `{name}` has shape {:?} in the checkpoint, {:?} in the program",
                    s.shape, shape
                ));
            }
            let data = match stored {
                Some(k) => {
                    let (codes, s) = self.stored[k].quantize(&s.data);
                    scales[k] = Some(s);
                    codes.iter().map(|&c| F::from_f64(c as f64)).collect()
                }
                None => floats(&s.data),
            };
            Ok(Tensor::new(ty.shape.clone(), data))
        })?;
        if params.len() != env.params.iter().flatten().count() {
            return Err("the checkpoint has params the program does not".into());
        }
        Ok(env)
    }

    /// Reads the params that a `model ... from "file"` clause names: a
    /// frugl checkpoint or an llm.c GPT-2 model file. The params of an
    /// llm.c file take the names of the program's params.
    pub fn load_from(&self, path: &Path) -> Result<Vec<Saved>, String> {
        let at = |e: String| format!("{}: {e}", path.display());
        let mut file = std::fs::File::open(path).map_err(|e| at(e.to_string()))?;
        let mut head = Vec::new();
        (&mut file)
            .take(4)
            .read_to_end(&mut head)
            .map_err(|e| at(e.to_string()))?;
        if head == LLMC_MAGIC.to_le_bytes() {
            let len = file.metadata().map_err(|e| at(e.to_string()))?.len();
            return self.read_llmc(&mut file, len).map_err(at);
        }
        if head.len() == 4 && C_MAGIC.starts_with(&head) {
            return Err(at(C_SAVE.into()));
        }
        if head.len() < 4 || !MAGIC.as_bytes().starts_with(&head) {
            return Err(at(
                "not a frugl checkpoint or an llm.c GPT-2 model file".into()
            ));
        }
        let ck = Checkpoint::read(path)?;
        self.same_data(&ck.vocab).map_err(at)?;
        Ok(ck.params)
    }

    /// Reads the params of an llm.c GPT-2 model file of `len` bytes from
    /// `file`, positioned after the magic number.
    fn read_llmc(&self, file: &mut std::fs::File, len: u64) -> Result<Vec<Saved>, String> {
        let io = |e: std::io::Error| e.to_string();
        let mut head = [0; LLMC_HEADER - 4];
        file.read_exact(&mut head).map_err(io)?;
        let word = |i: usize| i32::from_le_bytes(head[4 * (i - 1)..][..4].try_into().unwrap());
        let elem = match word(1) {
            3 => 4,
            5 => 2,
            v => {
                return Err(format!(
                    "llm.c model file version {v}, frugl reads versions 3 (f32) and 5 (bf16)"
                ));
            }
        };
        let mut dims = [0; 6];
        for (i, d) in dims.iter_mut().enumerate() {
            *d = usize::try_from(word(i + 2))
                .ok()
                .filter(|&d| d > 0)
                .ok_or("bad llm.c model header")?;
        }
        let [max_t, _, l, _, c, vp] = dims;
        let shapes: [Vec<usize>; 16] = [
            vec![vp, c],
            vec![max_t, c],
            vec![l, c],
            vec![l, c],
            vec![l, 3 * c, c],
            vec![l, 3 * c],
            vec![l, c, c],
            vec![l, c],
            vec![l, c],
            vec![l, c],
            vec![l, 4 * c, c],
            vec![l, 4 * c],
            vec![l, c, 4 * c],
            vec![l, c],
            vec![c],
            vec![c],
        ];
        self.same_data(&None)?;
        let params = &self.fwd.params;
        if params.len() != shapes.len() {
            return Err(format!(
                "the program has {} params, an llm.c GPT-2 model has {}",
                params.len(),
                shapes.len()
            ));
        }
        for ((p, shape), name) in params.iter().zip(&shapes).zip(LLMC_NAMES) {
            let want = TensorType::new(DType::F32, shape.clone());
            if p.ty != want {
                return Err(format!(
                    "llm.c's `{name}` is {want} for maxT {max_t}, L {l}, C {c} and Vp {vp}, \
                     the program's param `{}` is {}",
                    p.name, p.ty
                ));
            }
        }
        let values: usize = shapes.iter().map(|s| s.iter().product::<usize>()).sum();
        let want = (LLMC_HEADER + values * elem) as u64;
        if len != want {
            return Err(format!(
                "the header gives {values} values, {want} bytes with the header, \
                 but the file has {len} bytes"
            ));
        }
        let mut buf = vec![0; 1 << 16];
        let mut out = Vec::with_capacity(params.len());
        for (p, shape) in params.iter().zip(shapes) {
            let n = shape.iter().product::<usize>();
            let mut data = Vec::with_capacity(n);
            while data.len() < n {
                let k = ((n - data.len()) * elem).min(buf.len());
                file.read_exact(&mut buf[..k]).map_err(io)?;
                if elem == 4 {
                    data.extend(
                        buf[..k]
                            .as_chunks()
                            .0
                            .iter()
                            .map(|&b| f32::from_le_bytes(b)),
                    );
                } else {
                    data.extend(
                        buf[..k]
                            .as_chunks()
                            .0
                            .iter()
                            .map(|&b| f32::from_bits((u16::from_le_bytes(b) as u32) << 16)),
                    );
                }
            }
            out.push(Saved {
                name: p.name.clone(),
                shape,
                data,
            });
        }
        Ok(out)
    }
}

fn floats<F: Float>(v: &[f32]) -> Vec<F> {
    v.iter().map(|&x| F::from_f64(x as f64)).collect()
}

/// The magic number of an llm.c GPT-2 model file.
const LLMC_MAGIC: u32 = 20240326;

/// Bytes of the header of an llm.c model file.
const LLMC_HEADER: usize = 256 * 4;

/// llm.c's names of the GPT-2 tensors, in file order.
const LLMC_NAMES: [&str; 16] = [
    "wte", "wpe", "ln1w", "ln1b", "qkvw", "qkvb", "attprojw", "attprojb", "ln2w", "ln2b", "fcw",
    "fcb", "fcprojw", "fcprojb", "lnfw", "lnfb",
];

/// The initial value of optimizer state `name` in a run that starts from
/// given params. Such a run draws no random values.
fn initial<F: Float>(name: &str, ty: &TensorType, init: &Init) -> Result<Tensor<F>, String> {
    let n = ty.elems();
    let data = match init {
        Init::Zeros => vec![F::from_f64(0.0); n],
        Init::Ones => vec![F::from_f64(1.0); n],
        Init::Values(v) => v
            .iter()
            .map(|&x| round_to(ty.dtype, F::from_f64(x)))
            .collect(),
        Init::Normal { .. } => {
            return Err(format!(
                "state `{name}` starts with random values, so a run cannot start from given params"
            ));
        }
    };
    Ok(Tensor::new(ty.shape.clone(), data))
}

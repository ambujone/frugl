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

use crate::{Trainer, Vocab};
use frugl_interp::{Env, Float, Tensor};
use frugl_ir::DType;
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
        let states = g
            .states
            .iter()
            .zip(&env.states)
            .map(|(s, t)| saved(&s.name, s.ty.dtype, t))
            .collect::<Result<_, _>>()?;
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
        if ck.vocab != self.vocab {
            let data = |v: &Option<Vocab>| {
                v.as_ref().map_or("token files".into(), |v| {
                    format!("text of {} distinct characters", v.len())
                })
            };
            return Err(format!(
                "the checkpoint was trained on {}, the data is {}: \
                 train and sample on the same data",
                data(&ck.vocab),
                data(&self.vocab)
            ));
        }
        let g = &self.step;
        let mut env = Env::<F>::new(g, 0);
        let take = |kind: &str, saved: &[Saved], name: &str, t: &mut Tensor<F>| {
            let s = saved
                .iter()
                .find(|s| s.name == name)
                .ok_or_else(|| format!("the checkpoint has no {kind} `{name}`"))?;
            if s.shape != t.shape {
                return Err(format!(
                    "{kind} `{name}` has shape {:?} in the checkpoint, {:?} in the program",
                    s.shape, t.shape
                ));
            }
            *t = Tensor::new(
                s.shape.clone(),
                s.data.iter().map(|&v| F::from_f64(v as f64)).collect(),
            );
            Ok(())
        };
        let mut roots = 0;
        for (p, t) in g.params.iter().zip(&mut env.params) {
            if let Some(t) = t {
                take("param", &ck.params, &p.name, t)?;
                roots += 1;
            }
        }
        for (s, t) in g.states.iter().zip(&mut env.states) {
            take("state", &ck.states, &s.name, t)?;
        }
        if ck.params.len() != roots || ck.states.len() != g.states.len() {
            return Err("the checkpoint has params or state the program does not".into());
        }
        Ok(env)
    }
}

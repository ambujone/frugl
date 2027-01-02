//! Training steps of real frugl programs, the memory that they run in and
//! the right numbers.

use frugl_autodiff::{MICRO, StepOptions, Template, build_template_step_with};
use frugl_interp::{Env, Rng, Tensor, eval_graph};
use frugl_ir::{DType, Graph, Leaf, Op, Output, ParamSource, dropout};
use frugl_kernels::Step as Kernels;
use frugl_plan::{plan_for, update_in_place};
use frugl_sched::{BufferId, KernelProgram, Target, schedule_for};
use std::ops::Range;

/// Operations of one pass of a program that the kit makes smaller.
const WORK: u64 = 300_000;

/// The characters of `text` as numbers in the order of the alphabet.
fn tokens(text: &str) -> Vec<f32> {
    let mut letters: Vec<char> = text.chars().collect();
    letters.sort();
    letters.dedup();
    let number = |c| letters.binary_search(&c).expect("it is one of them") as f32;
    text.chars().map(number).collect()
}

/// The step of an optimizer: for single numbers, or for the types in `at`.
fn template<'a>(name: &'a str, graph: &'a Graph, at: &'a [Graph]) -> Template<'a> {
    match at {
        [] => Template::Each(graph),
        steps => Template::At { name, steps },
    }
}

/// A training step for a chip and where its buffers live.
pub struct Step {
    pub graph: Graph,
    pub program: KernelProgram,
    pub addr: Vec<u64>,
    /// Bytes of the memory that the step uses.
    pub bytes: usize,
    /// The values of the runtime scalars that the program sets.
    values: Vec<(String, f64)>,
    /// The scalar that counts the steps.
    count: Option<String>,
}

/// What a step reads: the inputs, then the scalars, in the order of the
/// graph.
pub struct Feed {
    inputs: Vec<Tensor<f32>>,
    scalars: Vec<f32>,
}

impl Feed {
    /// The same with `token` as the first element of input `i`.
    pub fn with(mut self, i: usize, token: f32) -> Feed {
        self.inputs[i].data[0] = token;
        self
    }
}

impl Step {
    /// The step of the program `src`, which gives the gradient of each param
    /// as an output too. With `small` its sizes shrink and its structure
    /// stays.
    pub fn new(src: &str, small: bool) -> Result<Step, String> {
        let m = match small {
            true => frugl_front::shrink(src, WORK, || true),
            false => frugl_front::compile(src).ok(),
        };
        let m = m.ok_or("frugl check names what is wrong with the program")?;
        let (Some(train), Some(opt)) = (&m.train, &m.step) else {
            return Err("write a `train` block: the kit tests training steps".into());
        };
        if !m.one_graph() {
            return Err(
                "the kit tests programs with one graph, without `update` and with one `step`"
                    .into(),
            );
        }
        let o = StepOptions {
            frozen: train.frozen.clone(),
            kept: train.kept.clone(),
            clip_grad_norm: train.clip_grad_norm,
            clips: train.clips.clone(),
            ..StepOptions::default()
        };
        let groups: Vec<_> = (opt.groups.iter())
            .map(|g| (&g.params[..], template(&g.optimizer, &g.graph, &g.at)))
            .collect();
        let each = template(&opt.optimizer, &opt.graph, &opt.at);
        let step = build_template_step_with(&m.graph, "loss", each, &groups, &o)
            .map_err(|e| e.to_string())?;
        let mut graph = step.graph;
        for (p, node) in step.grads {
            let name = format!("grad.{}", graph.params[p as usize].name);
            graph.outputs.push(Output { name, node });
        }
        let mut program = schedule_for(&graph, Target::Gpu).map_err(|e| e.to_string())?;
        update_in_place(&mut program);
        let layout = plan_for(&program, Target::Gpu).layout;
        let (addr, bytes) = layout.flat();
        Ok(Step {
            addr,
            bytes: bytes as usize,
            values: opt.values.clone(),
            count: opt.graph.scalars.first().map(|s| s.name.clone()),
            graph,
            program,
        })
    }

    /// The batch and the scalars of step `k`, which counts from 1: random
    /// numbers, or with `text` pieces of it, one token per character.
    pub fn feed(&self, seed: u64, k: u64, text: Option<&str>) -> Feed {
        let mut rng = Rng::new(seed ^ k << 32);
        let g = &self.graph;
        let tokens = text.map(tokens).unwrap_or_default();
        let start = (rng.normal().abs() * 1e6) as usize;
        let classes = g.nodes.iter().filter_map(|n| match n.op {
            Op::SoftmaxXent { classes } => Some(classes),
            _ => None,
        });
        let bound = classes.min().unwrap_or(2);
        let mut one = |d: DType| match d {
            DType::I32 => ((rng.normal().abs() * 1e6) as usize % bound) as f32,
            DType::Bool => (rng.normal() > 0.0) as u8 as f32,
            _ => rng.normal() as f32,
        };
        let inputs = g.inputs.iter().map(|i| {
            let elems = i.ty.elems();
            let v = match text {
                Some(_) => {
                    // The rows start far apart, and `tgt` one later than `idx`.
                    let long = i.ty.shape[1];
                    let next = (i.name == "tgt") as usize;
                    let at = |e: usize| start + e / long * 977 + e % long + next;
                    (0..elems).map(|e| tokens[at(e) % tokens.len()]).collect()
                }
                None => (0..elems).map(|_| one(i.ty.dtype)).collect(),
            };
            Tensor::new(i.ty.shape.clone(), v)
        });
        let scalar = |name: &str| match name {
            _ if Some(name) == self.count.as_deref() => k as f64,
            MICRO => 1.0,
            dropout::SEED => 7.0,
            _ => (self.values.iter().find(|v| v.0 == name)).map_or(0.0, |v| v.1),
        };
        Feed {
            inputs: inputs.collect(),
            scalars: g.scalars.iter().map(|s| scalar(&s.name) as f32).collect(),
        }
    }

    /// The interpreter with its params and states at their first values.
    pub fn interpreter(&self, seed: u64) -> Env<f32> {
        Env::new(&self.graph, seed)
    }

    /// The outputs of a step in the interpreter.
    pub fn interpret(&self, env: &mut Env<f32>, feed: &Feed) -> Result<Vec<Vec<f32>>, String> {
        let g = &self.graph;
        env.inputs = feed.inputs.iter().cloned().map(Some).collect();
        env.scalars = feed.scalars.iter().copied().map(Some).collect();
        let outs = eval_graph(g, env).map_err(|e| e.to_string())?;
        Ok(outs.into_iter().map(|t| t.data).collect())
    }

    /// A memory with the params and states of `env`.
    pub fn memory(&self, env: &Env<f32>) -> Memory {
        let g = &self.graph;
        let mut memory = Memory(vec![0; self.bytes.div_ceil(16)]);
        for (leaf, b) in self.persistent() {
            let t = env.get(g, leaf).expect("the interpreter has every param");
            let d = self.program.buffer(b).dtype;
            memory.put(self.addr[b.index()], d, &t.data);
        }
        memory
    }

    /// The params and states and the buffers that hold them.
    fn persistent(&self) -> impl Iterator<Item = (Leaf, BufferId)> {
        let g = &self.graph;
        let roots = (g.params.iter().enumerate())
            .filter(|(_, p)| matches!(p.source, ParamSource::Init(_)))
            .map(|(i, _)| Leaf::Param(i as u32));
        let leaves = roots.chain((0..g.states.len()).map(|i| Leaf::State(i as u32)));
        leaves.zip(self.program.persistent.iter().copied())
    }

    /// The name and the bytes of each param and state.
    pub fn leaves(&self) -> impl Iterator<Item = (&str, Range<usize>)> {
        self.persistent().map(|(leaf, b)| {
            let name = match leaf {
                Leaf::Param(i) => &self.graph.params[i as usize].name,
                Leaf::State(i) => &self.graph.states[i as usize].name,
                _ => unreachable!("only params and states persist"),
            };
            (&name[..], self.range(b))
        })
    }

    /// The bytes of the buffer `b`.
    fn range(&self, b: BufferId) -> Range<usize> {
        let at = self.addr[b.index()] as usize;
        at..at + self.program.buffer(b).bytes() as usize
    }

    /// Writes the batch and the scalars where the step reads them.
    pub fn give(&self, memory: &mut Memory, feed: &Feed) {
        let p = &self.program;
        for (b, t) in p.inputs.iter().zip(&feed.inputs) {
            memory.put(self.addr[b.index()], p.buffer(*b).dtype, &t.data);
        }
        for (b, v) in p.scalars.iter().zip(&feed.scalars) {
            memory.put(self.addr[b.index()], DType::F32, &[*v]);
        }
    }

    /// Writes over each buffer that kernel `k` stores and whose old values it
    /// does not need, so that a missing store shows: as an f32 the bytes are a
    /// NaN.
    pub fn spoil(&self, memory: &mut Memory, k: usize) {
        let kernel = &self.program.kernels[k];
        let reads: Vec<_> = (kernel.reads().into_iter())
            .map(|b| self.range(b))
            .collect();
        for b in kernel.writes() {
            let bytes = self.range(b);
            let mut spoiled = memory.clone();
            spoiled.bytes_mut()[bytes.clone()].fill(0xFF);
            let apart = |r: &Range<usize>| r.end <= bytes.start || bytes.end <= r.start;
            if reads.iter().all(apart) {
                *memory = spoiled;
            } else if self.program.buffer(b).dtype == DType::F32 {
                // A later pass can read what an earlier one stored.
                let after = |m: &Memory| {
                    let mut m = m.clone();
                    self.run(&mut m, k..k + 1);
                    m
                };
                if after(&spoiled).bytes() == after(memory).bytes() {
                    *memory = spoiled;
                }
            }
        }
    }

    /// The elements of the f32 buffer `b` that kernel `k` does not store.
    pub fn kept(&self, memory: &Memory, k: usize, b: BufferId) -> Vec<usize> {
        // No other element holds both numbers afterwards: every update of a
        // weight changes one so small and every function one near 1.
        let stays = |fill: u8| {
            let mut m = memory.clone();
            m.bytes_mut()[self.range(b)].fill(fill);
            self.run(&mut m, k..k + 1);
            let words = m.bytes()[self.range(b)].chunks(4);
            words.map(|w| w == [fill; 4]).collect::<Vec<_>>()
        };
        let both = stays(0x01).into_iter().zip(stays(0x3F)).enumerate();
        both.filter(|e| e.1 == (true, true)).map(|e| e.0).collect()
    }

    /// Runs the kernels `which` on `memory` with frugl's own kernels, which
    /// give the bits of the interpreter.
    pub fn run(&self, memory: &mut Memory, which: Range<usize>) {
        let mut p = self.program.clone();
        p.kernels = p.kernels[which].to_vec();
        p.inputs.clear();
        p.scalars.clear();
        let step = Kernels::new(&p, &self.addr, 1, None);
        // SAFETY: the memory has the size of the layout and starts at a
        // multiple of 16 bytes. The batch and the params are in it.
        let done = unsafe { step.run(memory.0.as_mut_ptr().cast(), &[], &[]) };
        done.expect("every index of the batch is in range");
    }
}

/// The memory of a step, from byte 0 of the chip on.
#[derive(Clone)]
pub struct Memory(Vec<u128>);

impl Memory {
    pub fn bytes(&self) -> &[u8] {
        // SAFETY: a u128 is 16 bytes without padding.
        unsafe { std::slice::from_raw_parts(self.0.as_ptr().cast(), 16 * self.0.len()) }
    }

    pub fn bytes_mut(&mut self) -> &mut [u8] {
        // SAFETY: as above, and all bits are a u128.
        unsafe { std::slice::from_raw_parts_mut(self.0.as_mut_ptr().cast(), 16 * self.0.len()) }
    }

    fn put(&mut self, at: u64, d: DType, values: &[f32]) {
        let mut bytes = Vec::new();
        for &v in values {
            match d {
                DType::F32 => bytes.extend(v.to_le_bytes()),
                DType::I32 => bytes.extend((v as i32).to_le_bytes()),
                DType::Bool => bytes.push((v != 0.0) as u8),
                _ => unreachable!("no step of the kit stores a leaf as {d}"),
            }
        }
        self.bytes_mut()[at as usize..][..bytes.len()].copy_from_slice(&bytes);
    }
}

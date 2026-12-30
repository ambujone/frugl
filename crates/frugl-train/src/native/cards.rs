//! A training step split by layers over two cards.
//!
//! [`Trainer::split_for`] cuts the step with [`frugl_autodiff::cut`] and
//! plans the graph of each card within the budget. It tries layers for the
//! cut until the cards compute again as little as they can.
//!
//! Each card is a device with its own arena and runs on its own thread. A
//! step calls [`Wire::pass`] where a value crosses: the thread that gives a
//! value leaves a copy and the one that takes it waits for it. No value
//! differs from that of one card, so neither does the run or its checkpoint,
//! unless [`Trainer::split_rounds`] says so.

use super::*;
use frugl_autodiff::{Cards, Held, cut, split_params};
use frugl_ir::{NodeId, Op};
use frugl_plan::{Allow, Fit, FitError, Planner};
use frugl_sched::KernelBody;
use std::collections::HashMap;
use std::ops::Range;
use std::sync::{Condvar, MutexGuard};

/// A training step split over two cards.
pub struct Split {
    /// The first layer on the second card.
    at: u16,
    /// The step of each card, as it was planned.
    steps: [Graph; 2],
    held: [Vec<Held>; 2],
    /// See [`Trainer::split_rounds`].
    rounds: bool,
}

/// What the second card of a split runs, and where the params and states of
/// the whole step are.
pub(super) struct Second {
    pub step: KernelProgram,
    pub fwd: KernelProgram,
    /// For each persistent tensor of the whole step, its parts in order. A
    /// tensor that both cards hold has two parts with all of it.
    spots: Vec<Vec<Spot>>,
}

/// Elements of a persistent tensor on a card.
#[derive(Clone)]
struct Spot {
    card: usize,
    /// The number of the tensor on that card.
    i: usize,
    elems: Range<usize>,
}

fn dtype_of(p: &KernelProgram, i: usize) -> DType {
    p.buffer(p.persistent[i]).dtype
}

impl Trainer {
    /// The first layer that the second card runs, if the step is split.
    pub fn split_at(&self) -> Option<u16> {
        self.split.as_ref().map(|s| s.at)
    }

    /// Whether a split rounds otherwise than one card, so that the last digits
    /// of its losses can differ. Which values are stored in bf16 or f16 depends
    /// on the plan of each card, and so does which matmuls add to the result of
    /// another one.
    pub fn split_rounds(&self) -> bool {
        self.split.as_ref().is_some_and(|s| s.rounds)
    }

    /// The layers of the step.
    pub fn layers(&self) -> u16 {
        let layers = self.step.nodes.iter().filter_map(|n| n.origin.layer);
        layers.max().map_or(0, |l| l + 1)
    }

    /// Splits the step by layers over two cards with `budget` bytes on each,
    /// for a run that writes no text. Call it in place of
    /// [`Trainer::fit_for`]. The run has the bits of one card, unless
    /// [`Trainer::split_rounds`] says so.
    pub fn split_for(&mut self, budget: Option<u64>, target: Target) -> Result<[Fit; 2], String> {
        self.write_no_text();
        let layers = self.layers();
        if layers < 2 {
            return Err(
                "a split over two GPUs needs a `for l in 0..L` loop with two layers or more".into(),
            );
        }
        let (mut low, mut high) = (1u16, layers);
        // The layers before which the step cannot be cut, and why not.
        let mut refused: Vec<(u16, String)> = Vec::new();
        let mut best: Option<(u16, [Fit; 2], [Vec<Held>; 2])> = None;
        // The smallest budget of the cuts that do not fit, and why.
        let mut failed: Option<(u64, String)> = None;
        // What a split costs: the work that is done twice, then memory.
        let cost = |fits: &[Fit; 2]| {
            let [a, b] = fits;
            (
                a.extra_flops() + b.extra_flops(),
                a.total_bytes().max(b.total_bytes()),
            )
        };
        let t = &*self;
        loop {
            let middle = low.midpoint(high);
            let open = (low..high).filter(|at| refused.iter().all(|(r, _)| r != at));
            let Some(at) = open.min_by_key(|at| at.abs_diff(middle)) else {
                break;
            };
            let Cards { graphs, held } = match cut(&t.step, at, None) {
                Ok(cards) => cards,
                Err(e) => {
                    refused.push((at, e));
                    continue;
                }
            };
            let fwds = t.fwd_on_cards(at, &held)?;
            let fits = std::thread::scope(|s| {
                let plan = |card: usize| {
                    let (step, fwd) = (&graphs[card], &fwds[card]);
                    s.spawn(move || t.plan_card(step, fwd, budget, target))
                };
                [plan(0), plan(1)].map(joined)
            });
            // What each card needs at least, if it does not fit.
            let mut least = [0; 2];
            for (card, fit) in fits.iter().enumerate() {
                match fit {
                    Err(FitError::TooBig { best, .. }) => least[card] = best.total_bytes(),
                    Err(e) => return Err(format!("split over two GPUs: {e}")),
                    Ok(_) => {}
                }
            }
            let card = usize::from(least[1] > least[0]);
            if let Err(e) = &fits[card]
                && failed.as_ref().is_none_or(|(b, _)| least[card] < *b)
            {
                let on = layers_on(card, at, layers);
                failed = Some((
                    least[card],
                    format!("split over two GPUs with {on} on GPU {card}: {e}"),
                ));
            }
            match fits {
                [Ok(a), Ok(b)] => {
                    if let Err(e) = meets([&a.program, &b.program]) {
                        refused.push((at, e));
                        continue;
                    }
                    let load = |f: &Fit| (f.extra_flops(), f.total_bytes());
                    let more = load(&a) > load(&b);
                    let fits = [a, b];
                    if best.as_ref().is_none_or(|b| cost(&fits) < cost(&b.1)) {
                        best = Some((at, fits, held));
                    }
                    match more {
                        true => high = at,
                        false => low = at + 1,
                    }
                }
                // The card that needs more gets fewer layers.
                _ if card == 0 => high = at,
                _ => low = at + 1,
            }
        }
        let why = || match (failed, refused.into_iter().next()) {
            (Some((_, e)), _) => e,
            (None, Some((_, e))) => format!("split over two GPUs: {e}"),
            (None, None) => "internal error: no layer to cut at".into(),
        };
        let (at, fits, held) = best.ok_or_else(why)?;
        let rounds = target.cuda()
            && (self.f16_matmuls
                // One GPU would round the large values of the forward pass.
                || *self.halved(Cow::Borrowed(&self.step), target, self.shape[1]) != self.step
                || fits.iter().any(|f| f.lowered.is_some())
                || matmuls(&[&self.step], target)?
                    != matmuls(&cut(&self.step, at, None)?.graphs.each_ref(), target)?);
        self.fitted = Some(target);
        let steps = [0, 1].map(|card| fits[card].graph.clone());
        self.split = Some(Split {
            at,
            steps,
            held,
            rounds,
        });
        Ok(fits)
    }

    /// The forward graph of each card, which gives only the loss.
    fn fwd_on_cards(&self, at: u16, held: &[Vec<Held>; 2]) -> Result<[Graph; 2], String> {
        let mut fwd = in_f32(&self.fwd);
        fwd.outputs.retain(|o| o.name != LOGITS);
        // The step has split its params and then stored the frozen ones.
        let fwd = split_params(&fwd);
        let fwd = frugl_plan::store_params(&fwd, |p| self.fwd.params[p].ty.dtype);
        let params = held.clone().map(|mut held| {
            held.retain(|h| matches!(h.of, Persistent::Param(_)));
            held
        });
        Ok(cut(&fwd, at, Some(&params))?.graphs)
    }

    /// Plans the `step` of a card that evaluates with `fwd`, with all its
    /// weights on the GPU, as [`Trainer::build_split`] runs it. The budget
    /// counts the evaluation, which runs in the memory of the step, and what
    /// CUDA matmuls take outside the arena, as [`Trainer::outside`] says.
    fn plan_card(
        &self,
        step: &Graph,
        fwd: &Graph,
        budget: Option<u64>,
        target: Target,
    ) -> Result<Fit, FitError> {
        let f16 = self.f16_matmuls;
        let wide = move |p: &KernelProgram, name| match target.cuda() {
            true => frugl_codegen_cuda::wide_bytes(p, widen(name, f16)),
            false => 0,
        };
        // Checkpoints are written from states in f32.
        let allow = Allow {
            optimizer: None,
            ..self.allow
        };
        // Only a step rounds the operands of its matmuls to f16.
        let on = match target.cuda() {
            true => Target::Cuda,
            false => target,
        };
        let whole = planned(fwd, on, &Default::default()).map_err(FitError::Schedule)?;
        let least = wide(&whole.0, FWD);
        let evaluation = in_room(whole, fwd, on, 0).map_err(FitError::Schedule)?;
        let others = evaluation.1.layout.transient_bytes;
        let mut planner = Planner::new(Cow::Borrowed(step), target)
            .counting(move |p| wide(p, STEP).max(least))
            .on_gpu();
        planner.beside(others, others);
        planner.fit_as_allowed(budget, allow)
    }

    /// Compiles the models of both cards into one library.
    pub(super) fn build_split(
        &self,
        split: &Split,
        opts: &COptions,
        device: Device,
        compiling: Compiling,
    ) -> Result<Compiled, String> {
        self.check_devices(device)?;
        let f16 = self.f16_matmuls;
        let fwds = self.fwd_on_cards(split.at, &split.held)?;
        let card = |card: usize| {
            let (step, plan) = planned(
                &split.steps[card],
                device.step_target(f16),
                &Default::default(),
            )?;
            let whole = planned(&fwds[card], device.target(), &Default::default())?;
            let room = plan.layout.transient_bytes;
            let (fwd, mut fwd_plan) = in_room(whole, &fwds[card], device.target(), room)?;
            share(&step, &plan.layout, &fwd, &mut fwd_plan.layout)?;
            let bytes = frugl_codegen_c::arena_bytes(&step, &plan.layout);
            let bytes = bytes.max(frugl_codegen_c::arena_bytes(&fwd, &fwd_plan.layout));
            Ok::<_, String>(((step, plan), (fwd, fwd_plan), bytes as usize))
        };
        let (first, second) = (card(0)?, card(1)?);
        meets([&first.0.0, &second.0.0])?;
        meets([&first.1.0, &second.1.0])?;
        let models = [
            (STEP, &first.0),
            (FWD, &first.1),
            (STEP_ON_SECOND, &second.0),
            (FWD_ON_SECOND, &second.1),
        ];
        let models = models.map(|(name, (p, plan))| (name, p, &plan.layout));
        let models = models.into_iter();
        let (mut lib, cached, gemm) = load(opts, device, f16, 1, &[], models, compiling)?;
        let copies = lib.take_copies();
        let step_arena_bytes = lib.arena_bytes(STEP)?;
        Ok(Compiled {
            step: first.0.0,
            short: Vec::new(),
            update: None,
            sums: Vec::new(),
            exchange: false,
            device_bytes: second.2,
            copies,
            second: Some(Second {
                step: second.0.0,
                fwd: second.1.0,
                spots: self.spots(split),
            }),
            fwd: first.1.0,
            kv: None,
            text: None,
            rows: None,
            live: Vec::new(),
            step_arena_bytes,
            arena_bytes: first.2,
            host_bytes: 0,
            disk_at: None,
            cached,
            gemm,
            device,
            lib,
        })
    }

    fn spots(&self, split: &Split) -> Vec<Vec<Spot>> {
        let spots = persistents(&self.step).map(|(x, ty, _)| {
            let on = |card: usize| {
                let i = split.held[card].iter().position(|h| h.of == x)?;
                let row = |rows: &Range<usize>| {
                    let row = ty.elems() / ty.shape[0];
                    rows.start * row..rows.end * row
                };
                let elems = split.held[card][i].rows.as_ref().map(row);
                let elems = elems.unwrap_or(0..ty.elems());
                Some(Spot { card, i, elems })
            };
            [on(0), on(1)].into_iter().flatten().collect()
        });
        spots.collect()
    }
}

/// The evaluation `whole` of the graph `g`, or the one with its logits in
/// pieces if `whole` needs more than `room` bytes of working memory and the
/// pieces need less.
fn in_room(whole: Planned, g: &Graph, target: Target, room: u64) -> Result<Planned, String> {
    let bytes = |p: &Planned| p.1.layout.transient_bytes;
    if bytes(&whole) > room
        && let Some((g, _)) = frugl_plan::pieces(g)
    {
        let cut = planned(&g, target, &Default::default())?;
        if bytes(&cut) < bytes(&whole) {
            return Ok(cut);
        }
    }
    Ok(whole)
}

/// The forward graph `g` with its params in f32, as it was before
/// [`frugl_plan::store_params`]. The casts that nothing reads now become
/// constants.
fn in_f32(g: &Graph) -> Graph {
    let mut g = g.clone();
    let mut read: Vec<NodeId> = Vec::with_capacity(g.nodes.len());
    for i in 0..g.nodes.len() {
        let mut node = g.nodes[i].clone();
        let from = node.args.first().map(|&a| g.node(a).op.clone());
        node.args.iter_mut().for_each(|a| *a = read[a.index()]);
        let cast = node.op == Op::Cast && matches!(from, Some(Op::Param(_)));
        read.push(if cast { node.args[0] } else { NodeId(i as u32) });
        if cast {
            (node.op, node.args) = (Op::Const(0.0), Vec::new());
        } else if let Op::Param(p) = node.op {
            g.params[p as usize].ty = g.params[p as usize].ty.with_dtype(DType::F32);
            node.ty = node.ty.with_dtype(DType::F32);
        }
        g.nodes[i] = node;
    }
    g
}

/// Such as `layers 24 to 47`, the layers of `card` in a step of `layers`
/// layers that is cut before layer `at`.
pub fn layers_on(card: usize, at: u16, layers: u16) -> String {
    let (first, last) = [(0, at - 1), (at, layers - 1)][card];
    match first == last {
        true => format!("layer {first}"),
        false => format!("layers {first} to {last}"),
    }
}

/// What decides how each matmul of `steps` rounds, in an order of its own.
fn matmuls(steps: &[&Graph], target: Target) -> Result<Vec<String>, String> {
    let mut all = Vec::new();
    for g in steps {
        let (p, ..) = frugl_plan::prepare(g, target).map_err(|e| e.to_string())?;
        for k in &p.kernels {
            if let KernelBody::Gemm(m) = &k.body {
                let size = (m.batch, m.m, m.n, m.k);
                let reads = (m.a.dtype, m.b.dtype, m.factors.is_some());
                all.push(format!("{} {size:?} {reads:?} {}", k.label, m.beta));
            }
        }
    }
    all.sort_unstable();
    Ok(all)
}

/// Fails unless the steps `p` of two cards give each other every value that
/// they take without both waiting.
fn meets(p: [&KernelProgram; 2]) -> Result<(), String> {
    let mut left = p.map(|p| {
        let crossings = p.crossings().into_iter();
        let with_bytes = crossings.map(|c| (c.id, c.takes, p.buffer(c.buf).bytes()));
        with_bytes.collect::<Vec<_>>().into_iter().peekable()
    });
    let mut given = HashMap::new();
    loop {
        let mut went = false;
        for card in &mut left {
            let next =
                |&(id, takes, bytes): &(usize, bool, u64)| !takes || given.get(&id) == Some(&bytes);
            if let Some((id, _, bytes)) = card.next_if(next) {
                given.insert(id, bytes);
                went = true;
            }
        }
        if !went {
            break;
        }
    }
    match left.iter_mut().all(|c| c.peek().is_none()) {
        true => Ok(()),
        false => Err("the layers before and after the cut wait for values of each other".into()),
    }
}

/// How two steps that run at once pass values to each other.
#[derive(Default)]
pub(super) struct Wire {
    passed: Mutex<Passed>,
    changed: Condvar,
}

#[derive(Default)]
struct Passed {
    /// The values that were given and not taken yet.
    values: HashMap<c_int, Vec<u8>>,
    /// True once a step has ended, which then gives no more values.
    ended: bool,
}

/// `frugl_cross` of `frugl_rt.h`.
#[repr(C)]
pub(super) struct Cross {
    pass: unsafe extern "C" fn(*mut c_void, c_int, c_int, *mut c_void, usize) -> c_int,
    with: *mut c_void,
}

impl Wire {
    /// What a generated step needs to pass values. It points to `self`.
    pub fn cross(&self) -> Cross {
        Cross {
            pass: Wire::pass,
            with: std::ptr::from_ref(self).cast_mut().cast(),
        }
    }

    fn passed(&self) -> MutexGuard<'_, Passed> {
        self.passed.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// # Safety
    ///
    /// `with` is a [`Wire`] and `data` has `bytes` bytes that the caller may
    /// write.
    unsafe extern "C" fn pass(
        with: *mut c_void,
        id: c_int,
        takes: c_int,
        data: *mut c_void,
        bytes: usize,
    ) -> c_int {
        // SAFETY: the caller says so.
        let (wire, data) = unsafe {
            (
                &*with.cast::<Wire>(),
                std::slice::from_raw_parts_mut(data.cast::<u8>(), bytes),
            )
        };
        if takes == 0 {
            wire.passed().values.insert(id, data.to_vec());
            wire.changed.notify_all();
            return 0;
        }
        let waits = |p: &mut Passed| !p.values.contains_key(&id) && !p.ended;
        let passed = wire.changed.wait_while(wire.passed(), waits);
        let value = passed.unwrap_or_else(|e| e.into_inner()).values.remove(&id);
        match value {
            Some(v) if v.len() == bytes => {
                data.copy_from_slice(&v);
                0
            }
            _ => 1,
        }
    }

    /// Runs the steps of two cards at once, the second on a thread of its
    /// own, and gives the loss of the second.
    fn run(
        &self,
        first: impl FnOnce() -> Result<f64, String>,
        second: impl FnOnce() -> Result<f64, String> + Send,
    ) -> Result<f64, String> {
        /// Tells the other step that this one has ended, also in a panic.
        struct Ends<'a>(&'a Wire);
        impl Drop for Ends<'_> {
            fn drop(&mut self) {
                self.0.passed().ended = true;
                self.0.changed.notify_all();
            }
        }
        *self.passed() = Passed::default();
        let (first, second) = std::thread::scope(|s| {
            let job = s.spawn(|| {
                let _ends = Ends(self);
                second()
            });
            let first = {
                let _ends = Ends(self);
                first()
            };
            (first, joined(job))
        });
        let second = second.map_err(|e| (e == failure(4).unwrap_err(), on_device(1, e)));
        match (first, second) {
            (Ok(_), Ok(loss)) => Ok(loss),
            // The other error is why this one ended.
            (Err(e), Ok(_) | Err((true, _))) => Err(on_device(0, e)),
            (_, Err((_, e))) => Err(e),
        }
    }
}

/// A [`Fill`] of a tensor of the whole step, with the elements that each
/// goes to.
pub(super) struct Fills<'a> {
    /// The values given so far.
    pub at: usize,
    to: Vec<(Range<usize>, Fill<'a>)>,
}

impl Store for Fills<'_> {
    fn dtype(&self) -> DType {
        self.to[0].1.dtype
    }

    fn put(&mut self, piece: Piece) {
        let given = self.at..self.at + piece.len();
        for (elems, f) in &mut self.to {
            let (from, to) = (elems.start.max(given.start), elems.end.min(given.end));
            if from < to {
                let piece = piece.split_at(to - given.start).0;
                f.put(piece.split_at(from - given.start).1);
            }
        }
        self.at = given.end;
    }

    fn put_part(&mut self, range: Range<usize>, read: &ReadRange) -> Result<(), String> {
        for (elems, f) in &mut self.to {
            // A card without any of them has nothing to store.
            let own = |k: usize| k.clamp(elems.start, elems.end) - elems.start;
            f.put_part(own(range.start)..own(range.end), &|r| {
                read(elems.start + r.start..elems.start + r.end)
            })?;
            self.at = self.at.max(elems.end);
        }
        Ok(())
    }
}

impl Fills<'_> {
    pub fn finish(self) -> Result<(), String> {
        self.to.into_iter().try_for_each(|(_, f)| f.finish())
    }
}

impl<'a> Native<'a> {
    /// Lets the models of both cards of a split pass values.
    pub(super) fn connect(&mut self) {
        let wire = Arc::new(Wire::default());
        let other = &mut self.others.0[0];
        for m in [&mut self.step, &mut self.fwd, &mut other.step] {
            m.wire = Some(Arc::clone(&wire));
        }
        if let Some(fwd) = &mut other.fwd {
            fwd.wire = Some(wire);
        }
    }

    /// Sets persistent tensor `i` of the step to `n` values, on the cards
    /// that hold it.
    pub(super) fn fill(&mut self, i: usize, n: usize) -> Result<Fills<'_>, String> {
        let c = self.c;
        let Some(second) = &c.second else {
            // Other devices copy the params of the first one from its arena.
            let leaves = match self.others.0.is_empty() {
                true => self.step.leaves(i),
                false => None,
            };
            let mut fill = self.step.fill(&c.step, i, n)?;
            fill.leaves = leaves;
            let to = vec![(0..n, fill)];
            return Ok(Fills { at: 0, to });
        };
        let mut to = Vec::new();
        let cards = [
            (&mut self.step, &c.step),
            (&mut self.others.0[0].step, &second.step),
        ];
        for (card, (m, p)) in cards.into_iter().enumerate() {
            if let Some(s) = second.spots[i].iter().find(|s| s.card == card) {
                to.push((s.elems.clone(), m.fill(p, s.i, s.elems.len())?));
            }
        }
        Ok(Fills { at: 0, to })
    }

    /// Sets persistent tensor `i` of the step to `vals`.
    pub(super) fn write(&mut self, i: usize, vals: &[f32]) -> Result<(), String> {
        let mut f = self.fill(i, vals.len())?;
        f.put(Piece::F32(vals));
        f.finish()
    }

    /// Runs batch `j` of step `k` on both cards of a split.
    pub(super) fn step_split(&mut self, k: u64, j: usize, inputs: &Inputs) -> Result<f64, String> {
        let (t, seed, other) = (self.t, self.seed, &mut self.others.0[0]);
        let wire = self.step.wire.clone().expect("a split is connected");
        let (step, tokens) = (&mut self.step, &mut self.tokens);
        wire.run(
            move || run_step(t, step, &mut [], tokens, seed, k, j, j as f64, inputs),
            move || {
                select(other.gpu)?;
                let (step, tokens) = (&mut other.step, &mut other.tokens);
                run_step(t, step, &mut [], tokens, seed, k, j, j as f64, inputs)
            },
        )
    }

    /// The loss of `batch`, with what is `beside` its tokens, with the forward
    /// models of both cards of a split.
    pub(super) fn eval_split(&mut self, batch: &Inputs, beside: &Beside) -> Result<f64, String> {
        let other = &mut self.others.0[0];
        let wire = self.fwd.wire.clone().expect("a split is connected");
        let (fwd, tokens) = (&mut self.fwd, &mut self.tokens);
        wire.run(
            move || tokens.run(fwd, batch, &[], beside),
            move || {
                select(other.gpu)?;
                let fwd = other.fwd.as_mut().expect("the second card evaluates");
                other.tokens.run(fwd, batch, &[], beside)
            },
        )
    }

    /// The values of the persistent tensors of the step, as
    /// [`Model::into_values`] gives them.
    pub(super) fn into_values(self) -> Vec<Vec<f32>> {
        let Native {
            c,
            step,
            short,
            fwd,
            mut others,
            ..
        } = self;
        drop((short, fwd));
        let Some(second) = &c.second else {
            drop(others);
            return step.into_values(&c.step);
        };
        let mut first = step.into_values(&c.step);
        let other = others.0.pop().expect("a split has a second card");
        let mut last =
            std::thread::scope(|s| joined(s.spawn(move || other.into_values(&second.step))));
        let mut take = |s: &Spot| std::mem::take(&mut [&mut first, &mut last][s.card][s.i]);
        let whole = second.spots.iter().map(|spots| {
            let mut v = take(&spots[0]);
            if let [_, s] = &spots[..]
                && s.elems.start > 0
            {
                v.extend(take(s));
            }
            v
        });
        whole.collect()
    }
}

impl Replica<'_> {
    /// Copies persistent tensor `i` of its step to the host memory. It runs
    /// on a thread of its own.
    fn fetch(&mut self, i: usize) -> Result<(), String> {
        select(self.gpu)?;
        self.step.persistent(i);
        Ok(())
    }

    /// The persistent tensors of its step `p`, on a thread of its own.
    fn into_values(self, p: &KernelProgram) -> Vec<Vec<f32>> {
        let _ = select(self.gpu);
        drop(self.fwd);
        self.step.into_values(p)
    }
}

impl Second {
    /// Whether one of the params `trains`, by their numbers in the whole step,
    /// is NaN or infinite. Each card reads its own.
    pub fn is_broken(&self, engine: &mut Native, trains: impl Iterator<Item = usize>) -> bool {
        let mut on: [Vec<usize>; 2] = Default::default();
        for s in trains.flat_map(|i| &self.spots[i]) {
            on[s.card].push(s.i);
        }
        let [first, second] = on;
        let Native {
            c, step, others, ..
        } = engine;
        let other = &mut others.0[0];
        let broken = move || {
            select(other.gpu)?;
            Ok(second.iter().any(|&i| !other.step.is_finite(&self.step, i)))
        };
        // The next step gives the error of a card that cannot be read.
        let broken: Result<bool, String> = std::thread::scope(|s| joined(s.spawn(broken)));
        broken.unwrap_or(false) || first.iter().any(|&i| !step.is_finite(&c.step, i))
    }

    /// Passes persistent tensor `i` of the whole step to `out` as f32, a
    /// piece at a time.
    pub fn pieces(&self, engine: &mut Native, i: usize, out: &mut PieceOut) -> Result<(), String> {
        let mut given = 0;
        for s in &self.spots[i] {
            if s.elems.start < given {
                continue;
            }
            given = s.elems.end;
            let (m, p) = match s.card {
                0 => (&mut engine.step, &engine.c.step),
                _ => {
                    // The first read copies it to the host memory, on a
                    // thread that runs on the second card.
                    let other = &mut engine.others.0[0];
                    std::thread::scope(|t| joined(t.spawn(|| other.fetch(s.i))))?;
                    (&mut other.step, &self.step)
                }
            };
            value_pieces(m.bytes(s.i), dtype_of(p, s.i), &mut *out)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Passes `v` as value `id` over `cross` and gives the status.
    fn pass(cross: &Cross, id: c_int, takes: bool, v: &mut [u8]) -> c_int {
        // SAFETY: `with` is the wire that made `cross`.
        unsafe { (cross.pass)(cross.with, id, takes.into(), v.as_mut_ptr().cast(), v.len()) }
    }

    /// A step that waits for a value of the other ends when that one fails,
    /// and the run gives the error of the step that failed first.
    #[test]
    fn a_failed_step_ends_the_other() {
        let wire = Wire::default();
        let waits = || {
            let mut v = [0; 4];
            let cross = wire.cross();
            assert_eq!(pass(&cross, 0, true, &mut v), 0);
            assert_eq!(v, [7; 4]);
            failure(4 * pass(&cross, 1, true, &mut v)).map(|()| 0.0)
        };
        let fails = || {
            assert_eq!(pass(&wire.cross(), 0, false, &mut [7; 4]), 0);
            failure(1).map(|()| 0.0)
        };
        let index = failure(1).unwrap_err();
        assert_eq!(wire.run(waits, fails), Err(on_device(1, index.clone())));
        assert_eq!(wire.run(fails, waits), Err(on_device(0, index)));
    }
}

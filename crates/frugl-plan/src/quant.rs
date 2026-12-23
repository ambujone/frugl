//! Optimizer state stored in int8, with one f32 scale per block of values.
//!
//! Each block keeps the largest magnitude of its values, the absmax, as its
//! scale. A value `x` with `r = |x| / scale` is stored as the code
//! `round(127 * r^(1/4))` with the sign of `x` and read back as
//! `scale * (code / 127)^4`. The fourth root gives small values more
//! codes than a linear map: the smallest code is 4*10^-9 of the scale.
//! A value at 10^-4 of the scale is off by at most 17%. Adam's second
//! moment needs this: it is a mean of squared gradients, which spans many
//! orders of magnitude within a block, and a linear map would round much of
//! it to zero. A value that is not zero never gets code 0, so where the second
//! moment rounds, it still divides by a value above zero.
//!
//! Codes are computed with ops of the Graph IR, so the interpreter and the
//! C backend give the same bits. [`Int8State::quantize`] and
//! [`Int8State::dequantize`] do the same in Rust for checkpoints. Storing
//! read values again gives the same codes and scales, so a checkpoint of
//! f32 values resumes an int8 run exactly.

use frugl_ir::{
    BinaryOp, DType, Graph, Init, Node, NodeId, Op, Origin, Persistent, Phase, ReduceOp, StateInfo,
    TensorType, UnaryOp,
};
use std::collections::HashMap;

/// The most values that share one scale.
pub const BLOCK: usize = 256;

/// An optimizer state of the program that the step stores in int8.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Int8State {
    /// The state's name and shape in the program.
    pub name: String,
    pub shape: Vec<usize>,
    /// Values per block: 256, or the largest number below that divides the
    /// state's size.
    pub block: usize,
    /// The step's states that hold the codes, `i8[blocks, block]`, and the
    /// scales, `f32[blocks]`.
    pub codes: u32,
    pub scales: u32,
}

impl Int8State {
    /// The codes and scales of the values `x`, as the step stores them.
    pub fn quantize(&self, x: &[f32]) -> (Vec<i8>, Vec<f32>) {
        let mut codes = Vec::with_capacity(x.len());
        let mut scales = Vec::with_capacity(x.len() / self.block);
        for b in x.chunks(self.block) {
            let s = b.iter().fold(f32::NEG_INFINITY, |m, v| m.max(v.abs()));
            for &v in b {
                let q = (v.abs() / s).sqrt().sqrt();
                let k = (q * 127.0 + 0.5).max(1.0);
                let k = k * if v < 0.0 { -1.0 } else { 1.0 };
                codes.push(if v != 0.0 { k as i8 } else { 0 });
            }
            scales.push(s);
        }
        (codes, scales)
    }

    /// The values that `codes` and `scales` hold.
    pub fn dequantize(&self, codes: &[i8], scales: &[f32]) -> Vec<f32> {
        codes
            .chunks(self.block)
            .zip(scales)
            .flat_map(|(b, &s)| {
                b.iter().map(move |&c| {
                    let c = c as f32;
                    (c * c / 16129.0) * (c * c.abs() / 16129.0) * s
                })
            })
            .collect()
    }
}

/// The block size of a state of `n` values, or `None` if no size from 2
/// to [`BLOCK`] divides it.
fn block(n: usize) -> Option<usize> {
    (2..=BLOCK.min(n)).rev().find(|b| n.is_multiple_of(*b))
}

/// Stores every f32 optimizer state that starts at zero and has the shape
/// of the param it belongs to in int8. Returns the new graph and those states.
///
/// The codes of a state take its place among the states and the scales
/// come after all states, so the other states keep their index. A step's
/// update of a param and its states is computed again as `[blocks, block]`
/// views of its values, right after the last of the original update
/// values. First the param's update, which reads the old codes. Then, for
/// each state, its new value is computed once for the scales, the absmax of
/// each block, and once for each of the three ops that read it in the
/// codes. Each copy is an elementwise op read once, so the scheduler fuses
/// it into its reader, and no f32 copy of a state is ever stored.
pub fn quantize(g: &Graph) -> (Graph, Vec<Int8State>) {
    let mut states = g.states.clone();
    let mut q: Vec<Option<usize>> = vec![None; g.states.len()];
    let mut stored = Vec::new();
    for (i, s) in g.states.iter().enumerate() {
        let n = s.ty.elems();
        let scales = format!("{}.scale", s.name);
        let Some(b) = block(n) else { continue };
        let of_param = s
            .param
            .is_some_and(|p| g.params[p as usize].ty.shape == s.ty.shape);
        if s.ty.dtype != DType::F32
            || s.init != Init::Zeros
            || !of_param
            || g.lookup(&scales).is_some()
        {
            continue;
        }
        states[i].ty = TensorType::new(DType::I8, [n / b, b]);
        states.push(StateInfo {
            name: scales,
            ty: TensorType::new(DType::F32, [n / b]),
            init: Init::Zeros,
            param: s.param,
        });
        q[i] = Some(stored.len());
        stored.push(Int8State {
            name: s.name.clone(),
            shape: s.ty.shape.clone(),
            block: b,
            codes: i as u32,
            scales: states.len() as u32 - 1,
        });
    }
    if stored.is_empty() {
        return (g.clone(), stored);
    }

    // Each param with stored states, its update and theirs, and the node
    // after which they are all computed again.
    let value = |t: Persistent| g.updates.iter().find(|u| u.target == t).map(|u| u.value);
    let mut groups: Vec<Group> = Vec::new();
    for s in &stored {
        let p = g.states[s.codes as usize].param.unwrap();
        let k = match groups.iter().position(|x| x.param == p) {
            Some(k) => k,
            None => {
                groups.push(Group {
                    param: p,
                    shape: [s.shape.iter().product::<usize>() / s.block, s.block],
                    whole: (g.updates.iter())
                        .filter(|u| match u.target {
                            Persistent::Param(q) => q == p,
                            Persistent::State(s) => {
                                let of = &g.states[s as usize];
                                q[s as usize].is_none()
                                    && of.param == Some(p)
                                    && of.ty.shape == g.params[p as usize].ty.shape
                            }
                        })
                        .map(|u| (u.target, u.value))
                        .collect(),
                    states: Vec::new(),
                    at: 0,
                });
                groups.len() - 1
            }
        };
        groups[k]
            .states
            .push((s.codes, value(Persistent::State(s.codes))));
    }
    for x in &mut groups {
        let states = x.states.iter().filter_map(|s| s.1);
        let last = states.chain(x.whole.iter().map(|u| u.1));
        x.at = last.map(|v| v.index()).max().unwrap_or(0);
    }

    // The new values of states that belong to no param.
    let mut kept = vec![false; g.nodes.len()];
    for u in &g.updates {
        if let Persistent::State(s) = u.target
            && g.states[s as usize].param.is_none()
        {
            kept[u.value.index()] = true;
        }
    }

    let mut b = Builder {
        g,
        uses: g.use_counts(),
        kept,
        stored: &stored,
        q: &q,
        // Each stored state adds about 140 nodes.
        nodes: Vec::with_capacity(g.nodes.len() + 160 * stored.len()),
        map: vec![None; g.nodes.len()],
        reshaped: vec![None; g.nodes.len()],
        updates: Vec::new(),
    };
    // Groups in the order they are computed, by node and then as listed.
    let mut order: Vec<&Group> = groups.iter().collect();
    order.sort_by_key(|x| x.at);
    let mut next = order.into_iter().peekable();
    for i in 0..g.nodes.len() {
        b.copy(i);
        while let Some(x) = next.next_if(|x| x.at == i) {
            b.group(x);
        }
    }

    let Builder {
        nodes,
        map,
        updates,
        ..
    } = b;
    let mut out = Graph {
        params: g.params.clone(),
        states,
        inputs: g.inputs.clone(),
        scalars: g.scalars.clone(),
        ..Graph::default()
    };
    let new = |t: Persistent| updates.iter().find(|u| u.0 == t).map(|u| u.1);
    let mut ups = Vec::new();
    for u in &g.updates {
        match new(u.target) {
            Some(v) => ups.push((u.target, v)),
            None => ups.push((u.target, map[u.value.index()].unwrap())),
        }
        if let Persistent::State(s) = u.target
            && let Some(k) = q[s as usize]
        {
            let t = Persistent::State(stored[k].scales);
            ups.extend(new(t).map(|v| (t, v)));
        }
    }
    let outs: Vec<(String, NodeId)> = g
        .outputs
        .iter()
        .map(|o| (o.name.clone(), map[o.node.index()].unwrap()))
        .collect();
    keep_needed(&mut out, nodes, &outs, &ups);
    (out, stored)
}

/// A param whose states are stored in int8.
struct Group {
    param: u32,
    /// The `[blocks, block]` shape its values are computed in.
    shape: [usize; 2],
    /// The new values of the param and of its states of its shape that are
    /// not stored in int8.
    whole: Vec<(Persistent, NodeId)>,
    /// Each stored state's index and update value.
    states: Vec<(u32, Option<NodeId>)>,
    /// The original node after which the group is computed.
    at: usize,
}

struct Builder<'g> {
    g: &'g Graph,
    uses: Vec<usize>,
    /// Nodes that a group reads as stored values instead of computing
    /// them again.
    kept: Vec<bool>,
    stored: &'g [Int8State],
    /// The stored state of each state, if any.
    q: &'g [Option<usize>],
    nodes: Vec<Node>,
    /// The new node of each node of `g`.
    map: Vec<Option<NodeId>>,
    /// The `[blocks, block]` view of each node of `g` read as a whole.
    reshaped: Vec<Option<NodeId>>,
    /// New values of params and states.
    updates: Vec<(Persistent, NodeId)>,
}

impl Builder<'_> {
    fn push(&mut self, op: Op, args: Vec<NodeId>, ty: TensorType, origin: &Origin) -> NodeId {
        self.nodes.push(Node {
            op,
            args,
            ty,
            origin: origin.clone(),
        });
        NodeId(self.nodes.len() as u32 - 1)
    }

    /// Copies node `i` of `g`. A stored state is read back to f32 in its
    /// own shape, which only nodes outside the groups would read.
    fn copy(&mut self, i: usize) {
        let n = &self.g.nodes[i];
        if let Op::State(s) = n.op
            && let Some(k) = self.q[s as usize]
        {
            let st = &self.stored[k];
            let shape = [st.shape.iter().product::<usize>() / st.block, st.block];
            let v = self.dequantize(k, shape, &n.origin);
            self.map[i] = Some(self.push(Op::Reshape, vec![v], n.ty.clone(), &n.origin));
            return;
        }
        let args = n
            .args
            .iter()
            .map(|a| self.map[a.index()].unwrap())
            .collect();
        self.map[i] = Some(self.push(n.op.clone(), args, n.ty.clone(), &n.origin));
    }

    /// The f32 values of stored state `k` as `shape`: the code `c` and the
    /// scale `s` give `(c * c / 16129) * (c * |c| / 16129) * s`. Each op is
    /// read once, so the chain fuses into its reader, and the code 127
    /// gives exactly the scale.
    fn dequantize(&mut self, k: usize, shape: [usize; 2], o: &Origin) -> NodeId {
        let st = &self.stored[k];
        let (codes, scales) = (st.codes, st.scales);
        let f = TensorType::new(DType::F32, shape);
        let c = self.push(Op::State(codes), vec![], f.with_dtype(DType::I8), o);
        let c = self.push(Op::Cast, vec![c], f.clone(), o);
        let sq = self.bin(BinaryOp::Mul, c, c);
        let k = self.konst(16129.0, &f, o);
        let sq = self.bin(BinaryOp::Div, sq, k);
        let a = self.un(UnaryOp::Abs, c);
        let ssq = self.bin(BinaryOp::Mul, c, a);
        let ssq = self.bin(BinaryOp::Div, ssq, k);
        let y = self.bin(BinaryOp::Mul, sq, ssq);
        let s = self.scales(scales, shape, o);
        self.bin(BinaryOp::Mul, y, s)
    }

    /// The scales of state `s`, `f32[blocks]`, broadcast to `shape`.
    fn scales(&mut self, s: u32, shape: [usize; 2], o: &Origin) -> NodeId {
        let v = self.push(
            Op::State(s),
            vec![],
            TensorType::new(DType::F32, [shape[0]]),
            o,
        );
        self.spread(v, shape, o)
    }

    /// `f32[blocks]` broadcast to `shape`.
    fn spread(&mut self, v: NodeId, shape: [usize; 2], o: &Origin) -> NodeId {
        let col = TensorType::new(DType::F32, [shape[0], 1]);
        let v = self.push(Op::Reshape, vec![v], col, o);
        let f = TensorType::new(DType::F32, shape);
        self.push(Op::Broadcast, vec![v], f, o)
    }

    fn konst(&mut self, c: f64, ty: &TensorType, o: &Origin) -> NodeId {
        self.push(Op::Const(c), vec![], ty.clone(), o)
    }

    fn un(&mut self, u: UnaryOp, x: NodeId) -> NodeId {
        let n = &self.nodes[x.index()];
        let (ty, o) = (n.ty.clone(), n.origin.clone());
        self.push(Op::Unary(u), vec![x], ty, &o)
    }

    fn bin(&mut self, b: BinaryOp, x: NodeId, y: NodeId) -> NodeId {
        let n = &self.nodes[x.index()];
        let mut ty = n.ty.clone();
        if b.is_comparison() {
            ty.dtype = DType::Bool;
        }
        let o = n.origin.clone();
        self.push(Op::Binary(b), vec![x, y], ty, &o)
    }

    /// Computes the update of the param and the stored states of `x`.
    fn group(&mut self, x: &Group) {
        // What bf16 rounds off is read from the new param and not from a copy
        // of the update in f32.
        let mut param = HashMap::new();
        for &(target, u) in &x.whole {
            let v = self.copy_rec(u.index(), x.shape, &mut param.clone());
            if let Persistent::Param(_) = target {
                param.insert(u.index(), v);
            }
            let n = &self.g.nodes[u.index()];
            let r = self.push(Op::Reshape, vec![v], n.ty.clone(), &n.origin);
            self.updates.push((target, r));
        }
        for &(s, u) in &x.states {
            let Some(u) = u else { continue };
            let o = self.g.nodes[u.index()].origin.clone();
            let st = &self.stored[self.q[s as usize].unwrap()];
            let (codes, scales) = (st.codes, st.scales);
            let f = TensorType::new(DType::F32, x.shape);
            let zero = self.konst(0.0, &f, &o);

            let v = self.copy_as(u.index(), x.shape);
            let a = self.un(UnaryOp::Abs, v);
            let max = Op::Reduce {
                op: ReduceOp::Max,
                axes: vec![1],
                keep: false,
            };
            let scale = TensorType::new(DType::F32, [x.shape[0]]);
            let scale = self.push(max, vec![a], scale, &o);

            let v = self.copy_as(u.index(), x.shape);
            let a = self.un(UnaryOp::Abs, v);
            let s = self.spread(scale, x.shape, &o);
            let r = self.bin(BinaryOp::Div, a, s);
            let r = self.un(UnaryOp::Sqrt, r);
            let r = self.un(UnaryOp::Sqrt, r);
            let k127 = self.konst(127.0, &f, &o);
            let k = self.bin(BinaryOp::Mul, r, k127);
            let half = self.konst(0.5, &f, &o);
            let k = self.bin(BinaryOp::Add, k, half);
            let one = self.konst(1.0, &f, &o);
            let k = self.bin(BinaryOp::Max, k, one);
            let v = self.copy_as(u.index(), x.shape);
            let neg = self.bin(BinaryOp::Lt, v, zero);
            let minus = self.konst(-1.0, &f, &o);
            let sign = self.push(Op::Where, vec![neg, minus, one], f.clone(), &o);
            let k = self.bin(BinaryOp::Mul, k, sign);
            let v = self.copy_as(u.index(), x.shape);
            let nz = self.bin(BinaryOp::Ne, v, zero);
            let k = self.push(Op::Where, vec![nz, k, zero], f.clone(), &o);
            let c = self.push(Op::Cast, vec![k], f.with_dtype(DType::I8), &o);
            self.updates.push((Persistent::State(codes), c));
            self.updates.push((Persistent::State(scales), scale));
        }
    }

    /// Node `i` of `g` computed again as `shape`. Its elementwise ops that
    /// belong to the update, or that only one node reads, are copied, so
    /// they fuse into the copy's reader. Stored states are read back from
    /// their codes. Other values are viewed as `shape`, the new value
    /// of a state that belongs to no param among them.
    fn copy_as(&mut self, i: usize, shape: [usize; 2]) -> NodeId {
        self.copy_rec(i, shape, &mut HashMap::new())
    }

    /// `made` holds the nodes of `g` copied so far, with their copies.
    fn copy_rec(
        &mut self,
        i: usize,
        shape: [usize; 2],
        made: &mut HashMap<usize, NodeId>,
    ) -> NodeId {
        if let Some(&v) = made.get(&i) {
            return v;
        }
        let n = &self.g.nodes[i];
        let ty = TensorType::new(n.ty.dtype, shape);
        let ew = matches!(n.op, Op::Unary(_) | Op::Binary(_) | Op::Where | Op::Cast);
        let v = match n.op {
            _ if ew && !self.kept[i] && (n.origin.phase == Phase::Update || self.uses[i] == 1) => {
                let args = n
                    .args
                    .iter()
                    .map(|a| self.copy_rec(a.index(), shape, made))
                    .collect();
                self.push(n.op.clone(), args, ty, &n.origin)
            }
            Op::Const(c) => self.konst(c, &ty, &n.origin),
            Op::Broadcast if self.g.ty(n.args[0]).rank() == 0 => {
                let a = self.map[n.args[0].index()].unwrap();
                self.push(Op::Broadcast, vec![a], ty, &n.origin)
            }
            Op::State(s) if self.q[s as usize].is_some() => {
                self.dequantize(self.q[s as usize].unwrap(), shape, &n.origin)
            }
            _ => match self.reshaped[i] {
                Some(v) => v,
                None => {
                    let a = self.map[i].unwrap();
                    let v = self.push(Op::Reshape, vec![a], ty, &n.origin);
                    self.reshaped[i] = Some(v);
                    v
                }
            },
        };
        made.insert(i, v);
        v
    }
}

/// Fills `out` with the nodes that its outputs and updates need, in order.
fn keep_needed(
    out: &mut Graph,
    nodes: Vec<Node>,
    outputs: &[(String, NodeId)],
    updates: &[(Persistent, NodeId)],
) {
    let mut live = vec![false; nodes.len()];
    let mut stack: Vec<usize> = outputs
        .iter()
        .map(|o| o.1.index())
        .chain(updates.iter().map(|u| u.1.index()))
        .collect();
    while let Some(i) = stack.pop() {
        if !std::mem::replace(&mut live[i], true) {
            stack.extend(nodes[i].args.iter().map(|a| a.index()));
        }
    }
    out.nodes.reserve(live.iter().filter(|&&l| l).count());
    let mut new = vec![None; nodes.len()];
    for (i, mut n) in nodes.into_iter().enumerate() {
        if !live[i] {
            continue;
        }
        for a in &mut n.args {
            *a = new[a.index()].expect("arguments come first");
        }
        out.nodes.push(n);
        new[i] = Some(NodeId(out.nodes.len() as u32 - 1));
    }
    for (name, v) in outputs {
        out.add_output(name, new[v.index()].unwrap());
    }
    for &(t, v) in updates {
        out.add_update(t, new[v.index()].unwrap());
    }
}

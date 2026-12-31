//! A graph that runs several independent rows of another graph at once.
//!
//! [`rows`] gives every input and state of a graph a leading axis of `R`
//! rows, and the same axis to every node that depends on one. Row `r` of
//! each value is what the graph computes from row `r` of the inputs and
//! states: the same ops on the same operands. Nodes that depend only on
//! params and constants stay as they are, so the rows share them. A weight
//! matmul keeps its rank-2 weight and gains a batch dim, which a backend
//! runs as one product for all the rows.
//!
//! [`crate::Kv::rows`] makes the prefill and step graphs of batched
//! sampling this way. Their `pos` becomes one position for each row, so
//! each row writes its own cache slot and masks its own keys, and rows can
//! be at different positions. Attention over the caches stops at the last
//! position of all rows, the input [`LAST`] that the caller sets.
//!
//! With `each` replies to a prompt, a prefill computes a row for each prompt
//! and not for each reply. The states have `each` rows for each row that is
//! computed, one after another, and each write goes to all of them. So the
//! replies share the work of their prompt and then go on alone, each in its
//! own cache.

use frugl_ir::{BinaryOp, DType, Graph, Node, NodeId, Op, Origin, ReduceOp, TensorType};

/// The input of a graph on rows that the caller sets to the last position
/// of all rows, the max of `pos`, if the graph masks attention over a
/// cache at `pos`. A GEMM stops at a limit that is an input on the host,
/// where cuBLAS needs it, and at one computed on the GPU only in a GEMV.
pub const LAST: &str = "last";

/// The rows that sample at once: `each` replies to each of `prompts`
/// prompts, the replies to one prompt one after another. A number of rows
/// is that many prompts with a reply to each.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub struct Replies {
    pub prompts: usize,
    pub each: usize,
}

impl Replies {
    /// The rows of all replies.
    pub fn rows(self) -> usize {
        self.prompts * self.each
    }
}

impl From<usize> for Replies {
    fn from(prompts: usize) -> Replies {
        Replies { prompts, each: 1 }
    }
}

/// `g` on `r` rows at once with `each` rows of every state for each of them
/// (see the module docs). Fails for a graph with an op that cannot run on
/// rows.
pub(crate) fn rows(g: &Graph, r: usize, each: usize) -> Result<Graph, String> {
    let mut b = Rows {
        r,
        each,
        out: Graph {
            params: g.params.clone(),
            ..Graph::default()
        },
        vals: Vec::with_capacity(g.nodes.len()),
        lasts: Vec::new(),
        written: Vec::new(),
    };
    for i in &g.inputs {
        b.out.add_input(&i.name, b.wide(&i.ty));
    }
    for s in &g.states {
        let ty = s.ty.with_shape([&[r * each], &s.ty.shape[..]].concat());
        b.out.add_state(&s.name, ty, s.init.clone(), s.param);
    }
    // The positions of masks of attention over a cache.
    let masked: Vec<NodeId> = (g.nodes.iter())
        .filter_map(|n| cache_mask(g, n).map(|m| m.0))
        .collect();
    for (i, n) in g.nodes.iter().enumerate() {
        let v = (b.node(g, n)).map_err(|e| format!("%{i} ({}) on rows: {e}", n.op.name()))?;
        b.vals.push(v);
        if v.1 && masked.contains(&NodeId(i as u32)) {
            let pos = matches!(n.op, Op::Input(k) if g.inputs[k as usize].name == "pos");
            b.last(NodeId(i as u32), pos, &n.origin)?;
        }
    }
    for o in &g.outputs {
        let v = b.lift(o.node, &Origin::default())?;
        b.out.add_output(&o.name, v);
    }
    for u in &g.updates {
        let v = match b.written.iter().find(|w| w.0 == u.value) {
            Some(&(_, all)) => all,
            None if each == 1 => b.lift(u.value, &Origin::default())?,
            None => return Err("a state is not written like a cache".into()),
        };
        b.out.add_update(u.target, v);
    }
    b.out.validate().map_err(|e| {
        let e: Vec<String> = e.iter().map(|e| e.to_string()).collect();
        format!("internal error: bad graph on rows: {}", e.join("; "))
    })?;
    Ok(b.out)
}

struct Rows {
    r: usize,
    /// The rows of a state for each row that the graph computes.
    each: usize,
    out: Graph,
    /// The new node of each node of the graph, and whether it has the row
    /// axis.
    vals: Vec<(NodeId, bool)>,
    /// For the position of one row of a mask of attention over a cache,
    /// the last position of all rows.
    lasts: Vec<(NodeId, NodeId)>,
    /// For each write to a cache of the graph with `each` above 1, the
    /// write to the rows of all replies.
    written: Vec<(NodeId, NodeId)>,
}

impl Rows {
    /// `ty` with the row axis.
    fn wide(&self, ty: &TensorType) -> TensorType {
        ty.with_shape([&[self.r], &ty.shape[..]].concat())
    }

    fn push(
        &mut self,
        op: Op,
        args: &[NodeId],
        ty: Option<TensorType>,
        o: &Origin,
    ) -> Result<NodeId, String> {
        self.out.push(op, args, ty, o.clone())
    }

    /// The new node of node `n` with the row axis: itself, or the same
    /// value for every row.
    fn lift(&mut self, n: NodeId, o: &Origin) -> Result<NodeId, String> {
        let (v, wide) = self.vals[n.index()];
        if wide {
            return Ok(v);
        }
        let node = self.out.node(v);
        let ty = Some(self.wide(&node.ty));
        // An iota or a constant is made anew, so that a reader still finds
        // one, as the scheduler looks for in the mask of attention over a
        // cache.
        match node.op {
            Op::Iota { axis } => self.push(Op::Iota { axis: axis + 1 }, &[], ty, o),
            Op::Const(c) => self.push(Op::Const(c), &[], ty, o),
            _ => self.push(Op::Broadcast, &[v], ty, o),
        }
    }

    /// Node `v`, which has the row axis, with `ones` axes of length 1
    /// after it.
    fn spread(&mut self, v: NodeId, ones: usize, o: &Origin) -> Result<NodeId, String> {
        if ones == 0 {
            return Ok(v);
        }
        let ty = self.out.ty(v);
        let shape = [&[self.r][..], &vec![1; ones], &ty.shape[1..]].concat();
        let ty = ty.with_shape(shape);
        self.push(Op::Reshape, &[v], Some(ty), o)
    }

    /// The new node of `n`, a node of `g`, and whether it has the row
    /// axis: it has one if any of its args does.
    fn node(&mut self, g: &Graph, n: &frugl_ir::Node) -> Result<(NodeId, bool), String> {
        let o = &n.origin;
        let arg = |b: &Self, k: usize| b.vals[n.args[k].index()];
        let wide_ty = self.wide(&n.ty);
        if matches!(n.op, Op::Input(_) | Op::State(_)) {
            return Ok((self.push(n.op.clone(), &[], None, o)?, true));
        }
        if !n.args.iter().any(|a| self.vals[a.index()].1) {
            let args: Vec<NodeId> = n.args.iter().map(|a| self.vals[a.index()].0).collect();
            let declared = n.op.is_declared().then(|| n.ty.clone());
            return Ok((self.push(n.op.clone(), &args, declared, o)?, false));
        }
        let lifted = |b: &mut Self| -> Result<Vec<NodeId>, String> {
            n.args.iter().map(|&a| b.lift(a, o)).collect()
        };
        let v = match &n.op {
            Op::Where => {
                let args = lifted(self)?;
                let v = self.push(Op::Where, &args, None, o)?;
                match cache_mask(g, n) {
                    Some((p, b)) if self.vals[p.index()].1 => {
                        self.mask_last(v, p, &b, args[2], o)?
                    }
                    _ => v,
                }
            }
            Op::DecayMul { .. } | Op::DecaySolve { .. } => {
                let args = lifted(self)?;
                self.push(n.op.clone(), &args, None, o)?
            }
            Op::Unary(_) | Op::Binary(_) | Op::Softmax | Op::CausalMask { .. } => {
                let args = lifted(self)?;
                self.push(n.op.clone(), &args, None, o)?
            }
            Op::Cast | Op::Reshape => {
                let args = lifted(self)?;
                self.push(n.op.clone(), &args, Some(wide_ty), o)?
            }
            Op::Broadcast => {
                let x = arg(self, 0).0;
                let x = self.spread(x, n.ty.rank() - g.ty(n.args[0]).rank(), o)?;
                self.push(Op::Broadcast, &[x], Some(wide_ty), o)?
            }
            Op::Permute(p) => {
                let p = [0].into_iter().chain(p.iter().map(|k| k + 1)).collect();
                self.push(Op::Permute(p), &[arg(self, 0).0], None, o)?
            }
            Op::Slice { start, end } => {
                let start = [&[0], &start[..]].concat();
                let end = [&[self.r], &end[..]].concat();
                self.push(Op::Slice { start, end }, &[arg(self, 0).0], None, o)?
            }
            Op::Concat { axis } => {
                let args = lifted(self)?;
                self.push(Op::Concat { axis: axis + 1 }, &args, None, o)?
            }
            Op::PutAlongAxis { axis } if self.each > 1 => {
                let Op::State(_) = g.node(n.args[0]).op else {
                    return Err("only a cache can take the writes of several replies".into());
                };
                let args = lifted(self)?;
                self.put_all(NodeId(self.vals.len() as u32), args, *axis, o)?
            }
            Op::PutAlongAxis { axis } => {
                let args = lifted(self)?;
                self.push(Op::PutAlongAxis { axis: axis + 1 }, &args, None, o)?
            }
            Op::Reduce { op, axes, keep } => {
                let op = Op::Reduce {
                    op: *op,
                    axes: axes.iter().map(|k| k + 1).collect(),
                    keep: *keep,
                };
                self.push(op, &[arg(self, 0).0], None, o)?
            }
            Op::MatMul { .. } | Op::MatMulAdd { .. } => {
                let batch = &n.ty.shape[..n.ty.rank() - 2];
                let mut args = Vec::new();
                for (k, &a) in n.args.iter().enumerate() {
                    let ((v, wide), ty) = (arg(self, k), g.ty(a));
                    if k == 2 {
                        // What the product is added to.
                        args.push(self.lift(a, o)?);
                        continue;
                    }
                    args.push(match (wide, ty.rank()) {
                        // A matrix that every row and batch shares.
                        (false, 2) => v,
                        (false, _) => self.lift(a, o)?,
                        (true, 2) if !batch.is_empty() => {
                            let v = self.spread(v, batch.len(), o)?;
                            let shape = [&[self.r], batch, &ty.shape[..]].concat();
                            self.push(Op::Broadcast, &[v], Some(ty.with_shape(shape)), o)?
                        }
                        (true, _) => v,
                    });
                }
                self.push(n.op.clone(), &args, None, o)?
            }
            Op::Gather { axis } => {
                let ((t, t_wide), (i, i_wide)) = (arg(self, 0), arg(self, 1));
                let q = g.ty(n.args[1]).rank();
                match (t_wide, i_wide) {
                    (true, false) => self.push(Op::Gather { axis: axis + 1 }, &[t, i], None, o)?,
                    // The row axis comes with the indices, after the
                    // table's axes before `axis`.
                    (false, _) => {
                        let v = self.push(n.op.clone(), &[t, i], None, o)?;
                        self.rows_first(v, *axis, o)?
                    }
                    (true, true) => self.gather_rows(t, i, *axis, q, o)?,
                }
            }
            _ => return Err("the op cannot run on rows".into()),
        };
        Ok((v, true))
    }

    /// The write `n` of the graph into axis `axis` of a cache: `args` are
    /// the cache with the rows of all replies and the positions and the
    /// values of the row of each prompt. Every reply to a prompt gets them.
    /// Gives what the graph reads, the cache of the first reply to each
    /// prompt, which is the same as that of the others.
    fn put_all(
        &mut self,
        n: NodeId,
        args: Vec<NodeId>,
        axis: usize,
        o: &Origin,
    ) -> Result<NodeId, String> {
        let mut all = vec![args[0]];
        for &x in &args[1..] {
            let x = self.spread(x, 1, o)?;
            let mut shape = self.out.ty(x).shape.clone();
            shape[..2].copy_from_slice(&[self.r, self.each]);
            let ty = self.out.ty(x).with_shape(shape.clone());
            let x = self.push(Op::Broadcast, &[x], Some(ty.clone()), o)?;
            let shape = [&[self.r * self.each], &shape[2..]].concat();
            all.push(self.push(Op::Reshape, &[x], Some(ty.with_shape(shape)), o)?);
        }
        let all = self.push(Op::PutAlongAxis { axis: axis + 1 }, &all, None, o)?;
        self.written.push((n, all));
        let ty = self.out.ty(all).clone();
        let shape = [&[self.r, self.each], &ty.shape[1..]].concat();
        let x = self.push(Op::Reshape, &[all], Some(ty.with_shape(shape.clone())), o)?;
        let mut end = shape.clone();
        end[1] = 1;
        let start = vec![0; end.len()];
        let x = self.push(Op::Slice { start, end }, &[x], None, o)?;
        let one = [&[self.r], &shape[2..]].concat();
        self.push(Op::Reshape, &[x], Some(ty.with_shape(one)), o)
    }

    /// `v`, the mask of attention over the cache of each row, which
    /// keeps the keys up to the row's own position `p` of the graph of
    /// one row, an i32 of one element broadcast as `b`, masked again with
    /// the same `fill` at the last position of all rows. That changes no
    /// value. It is the mask that the scheduler finds in a graph of one
    /// row, so attention on rows stops at the last position that any row
    /// filled instead of reading the whole cache of every row.
    fn mask_last(
        &mut self,
        v: NodeId,
        p: NodeId,
        b: &TensorType,
        fill: NodeId,
        o: &Origin,
    ) -> Result<NodeId, String> {
        // Each mask makes its own keys, so that none as large as the
        // scores stays in memory from one layer to the next.
        let bty = self.wide(b);
        let Some(&(_, last)) = self.lasts.iter().find(|l| l.0 == p) else {
            return Ok(v);
        };
        let last = self.push(Op::Broadcast, &[last], Some(bty.clone()), o)?;
        // One small iota of the keys, as a graph of one row has, and not
        // one as large as the scores.
        let t = TensorType::new(DType::I32, [bty.shape[bty.rank() - 1]]);
        let keys = self.push(Op::Iota { axis: 0 }, &[], Some(t), o)?;
        let keys = self.push(Op::Broadcast, &[keys], Some(bty.clone()), o)?;
        let keep = self.push(Op::Binary(BinaryOp::Le), &[keys, last], None, o)?;
        self.push(Op::Where, &[keep, v, fill], None, o)
    }

    /// Adds the last position of all rows for node `p` of the graph of one
    /// row, a position of one element, which the graph on rows has for
    /// each row: the input [`LAST`] if `p` is the input `pos`, else their
    /// max computed right after the positions, since a GEMM stops at a
    /// limit computed before it.
    fn last(&mut self, p: NodeId, pos: bool, o: &Origin) -> Result<(), String> {
        if pos {
            let one = self.out.ty(self.vals[p.index()].0).with_shape(vec![1]);
            let k = match self.out.inputs.iter().position(|i| i.name == LAST) {
                Some(k) => k as u32,
                None => self.out.add_input(LAST, one),
            };
            let last = self.push(Op::Input(k), &[], None, o)?;
            self.lasts.push((p, last));
            return Ok(());
        }
        let pv = self.vals[p.index()].0;
        let wide = self.out.ty(pv).clone();
        // Positions are exact in f32, as in `gather_rows`.
        let f = self.push(Op::Cast, &[pv], Some(wide.with_dtype(DType::F32)), o)?;
        let reduce = Op::Reduce {
            op: ReduceOp::Max,
            axes: vec![0],
            keep: false,
        };
        let last = self.push(reduce, &[f], None, o)?;
        let pty = self.out.ty(last).with_dtype(DType::I32);
        let last = self.push(Op::Cast, &[last], Some(pty), o)?;
        self.lasts.push((p, last));
        Ok(())
    }

    /// `v` with its axis `k`, the row axis, moved to the front.
    fn rows_first(&mut self, v: NodeId, k: usize, o: &Origin) -> Result<NodeId, String> {
        if k == 0 {
            return Ok(v);
        }
        let rank = self.out.ty(v).rank();
        let p = [k].into_iter().chain((0..rank).filter(|&j| j != k));
        self.push(Op::Permute(p.collect()), &[v], None, o)
    }

    /// A gather along `axis` in which each row of the table `t` takes its
    /// own row of the indices `i`, of rank `q` without the row axis. The
    /// rows fold into the gathered axis, where row `r` starts at
    /// `r * len`, and one gather reads them all.
    fn gather_rows(
        &mut self,
        t: NodeId,
        i: NodeId,
        axis: usize,
        q: usize,
        o: &Origin,
    ) -> Result<NodeId, String> {
        let (tty, ity) = (self.out.ty(t).clone(), self.out.ty(i).clone());
        let len = tty.shape[axis + 1];
        // Positions are added in f32, which must hold them exactly.
        if self.r * len > 1 << 24 {
            return Err("too many rows to gather from".into());
        }
        let rank = tty.rank();
        let p = [0, axis + 1].into_iter();
        let p: Vec<usize> = p.chain((1..rank).filter(|&j| j != axis + 1)).collect();
        let rest: Vec<usize> = p[2..].iter().map(|&j| tty.shape[j]).collect();
        let t = match axis {
            0 => t,
            _ => self.push(Op::Permute(p), &[t], None, o)?,
        };
        let flat = tty.with_shape([&[self.r * len], &rest[..]].concat());
        let t = self.push(Op::Reshape, &[t], Some(flat), o)?;
        let fty = ity.with_dtype(DType::F32);
        let row = self.push(Op::Iota { axis: 0 }, &[], Some(fty.clone()), o)?;
        let size = self.push(Op::Const(len as f64), &[], Some(fty.clone()), o)?;
        let base = self.push(Op::Binary(BinaryOp::Mul), &[row, size], None, o)?;
        let at = self.push(Op::Cast, &[i], Some(fty), o)?;
        let at = self.push(Op::Binary(BinaryOp::Add), &[base, at], None, o)?;
        let at = self.push(Op::Cast, &[at], Some(ity), o)?;
        // `[R, ..indices, ..table before axis, ..table after axis]`.
        let v = self.push(Op::Gather { axis: 0 }, &[t, at], None, o)?;
        if axis == 0 {
            return Ok(v);
        }
        let before = 1 + q..1 + q + axis;
        let p = [0].into_iter().chain(before.clone()).chain(1..1 + q);
        let p = p.chain(before.end..rank - 1 + q).collect();
        self.push(Op::Permute(p), &[v], None, o)
    }
}

/// The node `p`, an i32 of one element, and the type of its broadcast if
/// node `n` of `g` is `where(iota <= broadcast(p), x, fill)` over its last
/// axis, where the iota may be a broadcast of one along its own last axis:
/// the mask of attention over a KV cache filled up to position `p`, as
/// the scheduler finds it.
fn cache_mask(g: &Graph, n: &Node) -> Option<(NodeId, TensorType)> {
    let (Op::Where, &[c, ..]) = (&n.op, &n.args[..]) else {
        return None;
    };
    let c = g.node(c);
    let (Op::Binary(BinaryOp::Le), &[i, b]) = (&c.op, &c.args[..]) else {
        return None;
    };
    let last = n.ty.rank().checked_sub(1)?;
    let i = g.node(i);
    let iota = match i.op {
        Op::Broadcast => g.node(i.args[0]),
        _ => i,
    };
    let own = iota.ty.rank().checked_sub(1)?;
    let counts = iota.op == (Op::Iota { axis: own })
        && iota.ty.shape.last() == i.ty.shape.get(last)
        && i.ty.rank() == n.ty.rank();
    let b = g.node(b);
    if !counts || b.op != Op::Broadcast {
        return None;
    }
    let p = b.args[0];
    let pty = g.ty(p);
    (pty.dtype == DType::I32 && pty.elems() == 1).then(|| (p, b.ty.clone()))
}

//! Type rules for every op and whole-graph validation.

use crate::graph::{BinaryOp, Graph, Init, Leaf, NodeId, Op, ParamSource, Persistent};
use crate::types::{DType, TensorType};
use std::collections::HashSet;
use std::fmt;

/// A violated IR invariant. `node` is set when the problem is local to one
/// node.
#[derive(Clone, PartialEq, Debug)]
pub struct IrError {
    pub node: Option<NodeId>,
    pub message: String,
}

impl fmt::Display for IrError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.node {
            Some(n) => write!(f, "{n}: {}", self.message),
            None => f.write_str(&self.message),
        }
    }
}

impl std::error::Error for IrError {}

/// The type of the convolution of `x` with `w`.
fn conv2d(op: &Op, x: &TensorType, w: &TensorType, stride: usize) -> Result<TensorType, String> {
    float(op, x)?;
    let ([n, c, h, width], [o, wc, kh, kw]) = (&x.shape[..], &w.shape[..]) else {
        return Err(format!(
            "{} needs x [N, C, H, W] and w [O, C, KH, KW], got {x} and {w}",
            op.name()
        ));
    };
    if x.dtype != w.dtype || c != wc || kh > h || kw > width || stride == 0 {
        return Err(format!(
            "{} cannot apply the filter {w} to {x} with stride {stride}",
            op.name()
        ));
    }
    let places = |len: &usize, k: &usize| (len - k) / stride + 1;
    let (oh, ow) = (places(h, kh), places(width, kw));
    // Tensors within their limit can need more products than 64 bits count.
    let products = [*n, *o, oh, ow, *c, *kh, *kw]
        .iter()
        .try_fold(1u64, |all, &d| all.checked_mul(d as u64));
    if products.is_none_or(|all| all > 1 << 60) {
        return Err(format!(
            "{} of {x} with the filter {w} needs more than 2^60 multiply-adds",
            op.name()
        ));
    }
    Ok(x.with_shape(vec![*n, *o, oh, ow]))
}

fn float(op: &Op, t: &TensorType) -> Result<(), String> {
    if t.dtype.is_float() {
        Ok(())
    } else {
        Err(format!("{} needs a float operand, got {t}", op.name()))
    }
}

fn same(op: &Op, a: &TensorType, b: &TensorType) -> Result<(), String> {
    if a == b {
        Ok(())
    } else {
        Err(format!("{} operands differ: {a} vs {b}", op.name()))
    }
}

fn axis(op: &Op, axis: usize, rank: usize) -> Result<(), String> {
    if axis < rank {
        Ok(())
    } else {
        Err(format!(
            "{} axis {axis} out of range for rank {rank}",
            op.name()
        ))
    }
}

fn need<'a>(op: &Op, declared: Option<&'a TensorType>) -> Result<&'a TensorType, String> {
    declared.ok_or_else(|| format!("{} needs a declared result type", op.name()))
}

/// Computes the result type of a non-leaf op from its operand types.
///
/// For declared ops ([`Op::is_declared`]) `declared` must be given and is
/// checked against the operands. For other ops, a `declared` type must equal
/// the inferred one. This function is the single definition of the type rules
/// documented on [`Op`].
pub fn infer_type(
    op: &Op,
    args: &[&TensorType],
    declared: Option<&TensorType>,
) -> Result<TensorType, String> {
    for t in args.iter().copied().chain(declared) {
        t.check_size()?;
    }
    let variadic = matches!(op, Op::Concat { .. });
    if args.len() != op.arity() && !(variadic && args.len() > op.arity()) {
        return Err(format!(
            "{} takes {}{} operands, got {}",
            op.name(),
            if variadic { "at least " } else { "" },
            op.arity(),
            args.len()
        ));
    }
    if let Some(q) = args.iter().find(|a| a.dtype.is_quantized())
        && *op != Op::Cast
    {
        return Err(format!(
            "{} cannot read {q}: only a cast reads it",
            op.name()
        ));
    }
    let ty = match op {
        Op::Param(_) | Op::State(_) | Op::Input(_) | Op::Scalar(_) => {
            return Err(format!("{} is a leaf; use Graph::node_type", op.name()));
        }
        Op::Const(v) => {
            let t = need(op, declared)?;
            let ok = match t.dtype {
                DType::Bool => *v == 0.0 || *v == 1.0,
                DType::I32 => v.fract() == 0.0 && *v >= i32::MIN as f64 && *v <= i32::MAX as f64,
                DType::I8 => v.fract() == 0.0 && *v >= i8::MIN as f64 && *v <= i8::MAX as f64,
                _ => true,
            };
            if !ok {
                return Err(format!("const {v} is not representable in {}", t.dtype));
            }
            t.clone()
        }
        Op::Iota { axis: ax } => {
            let t = need(op, declared)?;
            if !matches!(t.dtype, DType::I32 | DType::F32) {
                return Err(format!("iota must be i32 or f32, got {}", t.dtype));
            }
            axis(op, *ax, t.rank())?;
            t.clone()
        }
        Op::Unary(_) => {
            float(op, args[0])?;
            args[0].clone()
        }
        Op::Binary(b) => {
            same(op, args[0], args[1])?;
            if b.is_comparison() {
                if args[0].dtype == DType::Bool {
                    return Err(format!("{} does not compare bool", op.name()));
                }
                args[0].with_dtype(DType::Bool)
            } else if args[0].dtype == DType::I32
                && matches!(b, BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul)
            {
                args[0].clone()
            } else {
                float(op, args[0])?;
                args[0].clone()
            }
        }
        Op::Where => {
            let (c, a, b) = (args[0], args[1], args[2]);
            same(op, a, b)?;
            if c.dtype != DType::Bool || c.shape != a.shape {
                return Err(format!(
                    "where condition must be bool{:?}, got {c}",
                    a.shape
                ));
            }
            a.clone()
        }
        Op::Cast => {
            let t = need(op, declared)?;
            if t.dtype.is_quantized() {
                return Err(format!("cast to {t}: only params are quantized"));
            }
            if t.shape != args[0].shape {
                return Err(format!("cast changes shape: {} to {t}", args[0]));
            }
            t.clone()
        }
        Op::Reshape => {
            let t = need(op, declared)?;
            if t.dtype != args[0].dtype || t.elems() != args[0].elems() {
                return Err(format!("cannot reshape {} to {t}", args[0]));
            }
            t.clone()
        }
        Op::Permute(perm) => {
            let x = args[0];
            let mut seen = vec![false; x.rank()];
            if perm.len() != x.rank()
                || perm
                    .iter()
                    .any(|&p| p >= x.rank() || std::mem::replace(&mut seen[p], true))
            {
                return Err(format!("{perm:?} is not a permutation of 0..{}", x.rank()));
            }
            x.with_shape(perm.iter().map(|&p| x.shape[p]).collect::<Vec<_>>())
        }
        Op::Broadcast => {
            let (x, t) = (args[0], need(op, declared)?);
            let r = t.rank();
            let ok = x.dtype == t.dtype
                && x.rank() <= r
                && x.shape.iter().enumerate().all(|(i, &d)| {
                    let o = t.shape[r - x.rank() + i];
                    d == 1 || d == o
                });
            if !ok {
                return Err(format!("cannot broadcast {x} to {t}"));
            }
            t.clone()
        }
        Op::Slice { start, end } => {
            let x = args[0];
            if start.len() != x.rank() || end.len() != x.rank() {
                return Err(format!("slice bounds must have rank {}", x.rank()));
            }
            for k in 0..x.rank() {
                if !(start[k] < end[k] && end[k] <= x.shape[k]) {
                    return Err(format!(
                        "slice axis {k}: {}..{} not within 0..{}",
                        start[k], end[k], x.shape[k]
                    ));
                }
            }
            x.with_shape(
                start
                    .iter()
                    .zip(end)
                    .map(|(s, e)| e - s)
                    .collect::<Vec<_>>(),
            )
        }
        Op::Pad { start } => {
            let (x, t) = (args[0], need(op, declared)?);
            let ok = x.dtype == t.dtype
                && start.len() == x.rank()
                && t.rank() == x.rank()
                && (0..x.rank()).all(|k| {
                    start[k]
                        .checked_add(x.shape[k])
                        .is_some_and(|end| end <= t.shape[k])
                });
            if !ok {
                return Err(format!("cannot pad {x} at {start:?} into {t}"));
            }
            t.clone()
        }
        Op::Concat { axis: ax } => {
            let x = args[0];
            axis(op, *ax, x.rank())?;
            let mut shape = x.shape.clone();
            for y in &args[1..] {
                let ok = y.dtype == x.dtype
                    && y.rank() == x.rank()
                    && (0..x.rank()).all(|k| k == *ax || y.shape[k] == x.shape[k]);
                if !ok {
                    return Err(format!("cannot concat {x} and {y} on axis {ax}"));
                }
                shape[*ax] = shape[*ax].checked_add(y.shape[*ax]).ok_or_else(|| {
                    format!("the sizes of the concat operands on axis {ax} add up to too much")
                })?;
            }
            x.with_shape(shape)
        }
        Op::Reduce { axes, keep, .. } => {
            let x = args[0];
            float(op, x)?;
            if axes.is_empty() || axes.windows(2).any(|w| w[0] >= w[1]) {
                return Err(format!(
                    "reduce axes {axes:?} must be non-empty and increasing"
                ));
            }
            axis(op, *axes.last().unwrap(), x.rank())?;
            let shape: Vec<usize> = (0..x.rank())
                .filter_map(|k| match (axes.contains(&k), keep) {
                    (false, _) => Some(x.shape[k]),
                    (true, true) => Some(1),
                    (true, false) => None,
                })
                .collect();
            x.with_shape(shape)
        }
        Op::MatMul { ta, tb } => {
            let (a, b) = (args[0], args[1]);
            float(op, a)?;
            if a.dtype != b.dtype || a.rank() < 2 || b.rank() < 2 {
                return Err(format!(
                    "matmul needs two float operands of rank >= 2, got {a} and {b}"
                ));
            }
            let (ra, rb) = (a.rank(), b.rank());
            let (m, ka) = if *ta {
                (a.shape[ra - 1], a.shape[ra - 2])
            } else {
                (a.shape[ra - 2], a.shape[ra - 1])
            };
            let (kb, n) = if *tb {
                (b.shape[rb - 1], b.shape[rb - 2])
            } else {
                (b.shape[rb - 2], b.shape[rb - 1])
            };
            if ka != kb {
                return Err(format!(
                    "matmul contracting dims differ: K={ka} in {a}, K={kb} in {b}"
                ));
            }
            let (ba, bb) = (&a.shape[..ra - 2], &b.shape[..rb - 2]);
            let batch = if ba == bb || bb.is_empty() {
                ba
            } else if ba.is_empty() {
                bb
            } else {
                return Err(format!("matmul batch dims differ: {ba:?} vs {bb:?}"));
            };
            let mut shape = batch.to_vec();
            shape.extend([m, n]);
            a.with_shape(shape)
        }
        Op::MatMulAdd { ta, tb } => {
            let (ta, tb, acc) = (*ta, *tb, args[2]);
            let product = infer_type(&Op::MatMul { ta, tb }, &args[..2], None)?;
            if *acc != product {
                return Err(format!(
                    "matmul_add accumulator {acc} does not match the product {product}"
                ));
            }
            product
        }
        Op::DecayMul { .. } | Op::DecaySolve { .. } => {
            let (a, b, x, g) = (args[0], args[1], args[2], args[3]);
            float(op, x)?;
            let r = x.rank();
            let ok = r >= 2
                && a.rank() == r
                && a.shape[..r - 1] == x.shape[..r - 1]
                && a == b
                && a.dtype == x.dtype
                && *g == x.with_shape(&x.shape[..r - 1]);
            if !ok {
                return Err(format!(
                    "{} needs a and b [..N, T, K], x [..N, T, V] and g [..N, T], got {a}, {b}, {x} and {g}",
                    op.name()
                ));
            }
            x.clone()
        }
        Op::Conv2d { stride } => conv2d(op, args[0], args[1], *stride)?,
        Op::Conv2dInputBwd { stride } | Op::Conv2dWeightBwd { stride } => {
            let t = need(op, declared)?;
            let (x, w) = match op {
                Op::Conv2dInputBwd { .. } => (t, args[1]),
                _ => (args[1], t),
            };
            let y = conv2d(op, x, w, *stride)?;
            if *args[0] != y {
                return Err(format!("{} needs dy {y}, got {}", op.name(), args[0]));
            }
            t.clone()
        }
        Op::Gather { axis: ax } => {
            let (table, idx) = (args[0], args[1]);
            axis(op, *ax, table.rank())?;
            if idx.dtype != DType::I32 {
                return Err(format!("gather indices must be i32, got {idx}"));
            }
            table.with_shape(take_shape(&table.shape, &idx.shape, *ax))
        }
        Op::ScatterAdd { axis: ax, acc } => {
            let (src, idx, t) = (args[0], args[1], need(op, declared)?);
            if *acc && args[2] != t {
                return Err(format!(
                    "scatter_add accumulator {} does not match the table {t}",
                    args[2]
                ));
            }
            axis(op, *ax, t.rank())?;
            float(op, src)?;
            if idx.dtype != DType::I32 {
                return Err(format!("scatter_add indices must be i32, got {idx}"));
            }
            if src.dtype != t.dtype || src.shape != take_shape(&t.shape, &idx.shape, *ax) {
                return Err(format!(
                    "scatter_add source {src} does not match table {t} and indices {idx}"
                ));
            }
            t.clone()
        }
        Op::PutAlongAxis { axis: ax } => {
            let (arr, idx, values) = (args[0], args[1], args[2]);
            axis(op, *ax, arr.rank())?;
            if idx.dtype != DType::I32 || idx.shape != values.shape {
                return Err(format!(
                    "put_along_axis indices {idx} must be i32 of the shape of the values {values}"
                ));
            }
            let along = |s: &[usize]| [&s[..*ax], &s[(ax + 1).min(s.len())..]].concat();
            let fits = values.rank() == arr.rank()
                && along(&values.shape) == along(&arr.shape)
                && (values.dtype == arr.dtype || values.dtype.is_float() && arr.dtype.is_float());
            if !fits {
                return Err(format!(
                    "put_along_axis values {values} do not fit the array {arr}"
                ));
            }
            arr.clone()
        }
        Op::Softmax => {
            float(op, args[0])?;
            if args[0].rank() == 0 {
                return Err("softmax needs rank >= 1".into());
            }
            args[0].clone()
        }
        Op::SoftmaxBwd => {
            same(op, args[0], args[1])?;
            float(op, args[0])?;
            if args[0].rank() == 0 {
                return Err("softmax_bwd needs rank >= 1".into());
            }
            args[0].clone()
        }
        Op::CausalMask { window, .. } => {
            let x = args[0];
            let r = x.rank();
            if r < 2 || x.shape[r - 1] != x.shape[r - 2] {
                return Err(format!("causal_mask needs [.., T, T], got {x}"));
            }
            if *window == Some(0) {
                return Err("causal_mask needs a window of at least 1".into());
            }
            x.clone()
        }
        Op::SoftmaxXent { classes } | Op::SoftmaxXentBwd { classes } => {
            let (logits, tgt) = (args[0], args[1]);
            float(op, logits)?;
            let r = logits.rank();
            if r == 0 || tgt.dtype != DType::I32 || tgt.shape != logits.shape[..r - 1] {
                return Err(format!(
                    "{} needs logits [..N, V] and i32 targets [..N], got {logits} and {tgt}",
                    op.name()
                ));
            }
            if *classes == 0 || *classes > logits.shape[r - 1] {
                return Err(format!(
                    "classes = {classes} must be in 1..={}",
                    logits.shape[r - 1]
                ));
            }
            let row = logits.with_shape(&logits.shape[..r - 1]);
            if matches!(op, Op::SoftmaxXent { .. }) {
                row
            } else {
                if *args[2] != row {
                    return Err(format!(
                        "softmax_xent_bwd dloss must be {row}, got {}",
                        args[2]
                    ));
                }
                logits.clone()
            }
        }
        Op::Dropout { p, .. } => {
            let x = args[0];
            float(op, x)?;
            for (what, a) in [("step", args[1]), ("run seed", args[2])] {
                if *a != TensorType::scalar(DType::F32) {
                    return Err(format!("dropout {what} must be f32[], got {a}"));
                }
            }
            if !(0.0..1.0).contains(p) {
                return Err(format!("dropout p = {p} must be at least 0 and below 1"));
            }
            if x.elems() as u64 > 1 << 32 {
                return Err(format!("dropout takes at most 2^32 elements, got {x}"));
            }
            x.clone()
        }
        Op::Random { .. } => {
            for (what, a) in [("step", args[0]), ("run seed", args[1])] {
                if *a != TensorType::scalar(DType::F32) {
                    return Err(format!("random {what} must be f32[], got {a}"));
                }
            }
            let t = need(op, declared)?;
            if t.dtype != DType::F32 {
                return Err(format!("random must be f32, got {}", t.dtype));
            }
            if t.elems() as u64 > 1 << 32 {
                return Err(format!("random takes at most 2^32 elements, got {t}"));
            }
            t.clone()
        }
        Op::StopGradient => args[0].clone(),
    };
    ty.check_size()?;
    if let Some(d) = declared
        && *d != ty
    {
        return Err(format!("declared type {d} but {} gives {ty}", op.name()));
    }
    Ok(ty)
}

/// Result shape of NumPy `take(table, idx, axis)`.
pub fn take_shape(table: &[usize], idx: &[usize], axis: usize) -> Vec<usize> {
    let mut s = table[..axis].to_vec();
    s.extend_from_slice(idx);
    s.extend_from_slice(&table[axis + 1..]);
    s
}

impl Graph {
    /// Result type of `op` applied to existing nodes, including leaves.
    pub fn node_type(
        &self,
        op: &Op,
        args: &[NodeId],
        declared: Option<&TensorType>,
    ) -> Result<TensorType, String> {
        if let Some(leaf) = op.leaf() {
            if !args.is_empty() {
                return Err(format!("{} takes no operands", op.name()));
            }
            let ty = self
                .leaf_type(leaf)
                .ok_or_else(|| format!("{} index out of range", op.name()))?;
            if let Leaf::Param(p) = leaf
                && self.has_slices(p)
            {
                return Err(format!(
                    "param `{}` has split children and cannot be read",
                    self.params[p as usize].name
                ));
            }
            if let Some(d) = declared
                && *d != ty
            {
                return Err(format!("declared type {d} but {} is {ty}", op.name()));
            }
            return Ok(ty);
        }
        let tys: Vec<&TensorType> = args.iter().map(|a| self.ty(*a)).collect();
        infer_type(op, &tys, declared)
    }

    /// Checks every invariant listed on [`Graph`] and [`Op`]. Returns all
    /// violations found.
    pub fn validate(&self) -> Result<(), Vec<IrError>> {
        let mut errs = Vec::new();
        let mut err = |node: Option<NodeId>, message: String| errs.push(IrError { node, message });

        let mut names = HashSet::new();
        let decls = self
            .params
            .iter()
            .map(|p| (&p.name, &p.ty))
            .chain(self.states.iter().map(|s| (&s.name, &s.ty)))
            .chain(self.inputs.iter().map(|i| (&i.name, &i.ty)));
        for (name, ty) in decls {
            if let Err(m) = ty.check_size() {
                err(None, format!("`{name}`: {m}"));
            }
            if ty.shape.contains(&0) {
                err(None, format!("`{name}` has a zero-sized dim: {ty}"));
            }
            let block = ty.dtype.block();
            if ty.dtype.is_quantized() && !ty.shape.last().is_some_and(|d| d % block == 0) {
                err(
                    None,
                    format!("`{name}` is {ty}, whose last dim is not a multiple of {block}"),
                );
            }
            if !names.insert(name.as_str()) {
                err(None, format!("duplicate name `{name}`"));
            }
        }
        for s in &self.scalars {
            if !names.insert(s.name.as_str()) {
                err(None, format!("duplicate name `{}`", s.name));
            }
        }
        let check_init = |name: &str, ty: &TensorType, init: &Init| match init {
            Init::Values(v) if ty.check_size().is_ok() && v.len() != ty.elems() => {
                Some(format!("`{name}` has {} initial values for {ty}", v.len()))
            }
            Init::Fill(v) if !v.is_finite() => {
                Some(format!("`{name}` starts from {v}, use a finite number"))
            }
            Init::Normal { std } if !std.is_finite() => Some(format!(
                "`{name}` starts from normal({std}), use a finite number"
            )),
            Init::Uniform { most } if !most.is_finite() => Some(format!(
                "`{name}` starts from uniform({most}), use a finite number"
            )),
            _ => None,
        };
        for p in &self.params {
            match &p.source {
                ParamSource::Init(init) => {
                    if let Some(m) = check_init(&p.name, &p.ty, init) {
                        err(None, m);
                    }
                }
                ParamSource::Slice { parent, index } => match self.params.get(*parent as usize) {
                    Some(q) if matches!(q.source, ParamSource::Init(_)) => {
                        let ok = q.ty.rank() >= 1
                            && *index < q.ty.shape[0]
                            && q.ty.dtype == p.ty.dtype
                            && q.ty.shape[1..] == p.ty.shape;
                        if !ok {
                            err(
                                None,
                                format!(
                                    "`{}`: {} is not a valid slice {}[{index}] of {}",
                                    p.name, p.ty, q.name, q.ty
                                ),
                            );
                        }
                    }
                    _ => err(None, format!("`{}`: parent must be a root param", p.name)),
                },
            }
        }
        let decls = self.states.iter().map(|s| (&s.name, &s.ty));
        for (name, ty) in decls.chain(self.inputs.iter().map(|i| (&i.name, &i.ty))) {
            if ty.dtype.is_quantized() {
                err(None, format!("`{name}` is {ty}: only params are quantized"));
            }
        }
        for s in &self.states {
            if let Some(m) = check_init(&s.name, &s.ty, &s.init) {
                err(None, m);
            }
            if s.param.is_some_and(|p| p as usize >= self.params.len()) {
                err(
                    None,
                    format!("state `{}` belongs to a missing param", s.name),
                );
            }
        }

        for (i, n) in self.nodes.iter().enumerate() {
            let id = NodeId(i as u32);
            if let Some(a) = n.args.iter().find(|a| a.index() >= i) {
                err(Some(id), format!("operand {a} is not defined before use"));
                continue;
            }
            if n.ty.shape.contains(&0) {
                err(Some(id), format!("zero-sized dim in {}", n.ty));
            }
            if let Err(m) = self.node_type(&n.op, &n.args, Some(&n.ty)) {
                err(Some(id), m);
            }
        }

        let in_range = |id: NodeId| id.index() < self.nodes.len();
        let mut outs = HashSet::new();
        for o in &self.outputs {
            if !in_range(o.node) {
                err(
                    None,
                    format!("output `{}` refers to missing node {}", o.name, o.node),
                );
            }
            if !outs.insert(o.name.as_str()) {
                err(None, format!("duplicate output `{}`", o.name));
            }
        }
        let mut targets = HashSet::new();
        for u in &self.updates {
            let (name, ty) = match u.target {
                Persistent::Param(p) => match self.params.get(p as usize) {
                    Some(q) => (&q.name, &q.ty),
                    None => {
                        err(None, "update of a missing param".into());
                        continue;
                    }
                },
                Persistent::State(s) => match self.states.get(s as usize) {
                    Some(q) => (&q.name, &q.ty),
                    None => {
                        err(None, "update of a missing state".into());
                        continue;
                    }
                },
            };
            if !targets.insert(u.target) {
                err(None, format!("`{name}` is updated twice"));
            }
            if ty.dtype.is_quantized() {
                err(None, format!("`{name}` is {ty} and cannot be updated"));
            }
            if let Persistent::Param(p) = u.target
                && self.has_slices(p)
            {
                err(
                    None,
                    format!("`{name}` has split children and cannot be updated"),
                );
            }
            if !in_range(u.value) {
                err(
                    None,
                    format!("update of `{name}` refers to missing node {}", u.value),
                );
            } else if self.ty(u.value) != ty {
                err(
                    Some(u.value),
                    format!(
                        "update of `{name}`: value is {}, expected {ty}",
                        self.ty(u.value)
                    ),
                );
            }
        }
        if errs.is_empty() { Ok(()) } else { Err(errs) }
    }
}

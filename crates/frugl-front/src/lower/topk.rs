//! `topk(x, k).values` and `topk(x, k).indices`: the `k` largest values of
//! the last axis of `x`, largest first, and their places. They are the
//! program a user would write by hand. A place ranks by how many values
//! are larger than its own, or equal and at a lower place, and the `j`th
//! pick is the place of rank `j`:
//!
//! ```text
//! let rank = sum(where(other > mine, 1.0, where(other == mine, first, 0.0)), -1);
//! let picks = reshape(rank, .., 1, E) == reshape(arange(k), k, 1);
//! values  = sum(where(picks, reshape(x, .., 1, E), 0.0), -1)
//! indices = sum(where(picks, arange(E), 0.0), -1) as i32
//! ```
//!
//! with `mine` and `other` the reshapes of `x` to `[.., E, 1]` and
//! `[.., 1, E]` and `first` whether a column is left of the row. A NaN
//! counts as larger than every number, as in PyTorch, so that every place
//! has its own rank: where `other == mine` is false the tie term is
//! `where(other != other, where(mine != mine, first, 1.0), 0.0)`. The
//! `.values` and `.indices` of one `x` and `k` share the picks.

use super::{Binding, CallArg, Lowerer, R, Val, err};
use crate::ast::{Arg, BinOp, Expr, ExprKind, Ident};
use crate::diag::Span;
use frugl_ir::DType;

/// The names that hold `x` and the picks while the sums are lowered. They
/// have a space, so no program can write them.
const X: &str = "topk x";
const PICKS: &str = "topk picks";

struct Build(Span);

impl Build {
    fn e(&self, kind: ExprKind) -> Expr {
        Expr { kind, span: self.0 }
    }
    fn int(&self, n: usize) -> Expr {
        self.e(ExprKind::Int(n as i64))
    }
    fn float(&self, v: f64) -> Expr {
        self.e(ExprKind::Float(v))
    }
    fn name(&self, n: &str) -> Expr {
        self.e(ExprKind::Name(n.into()))
    }
    fn call(&self, f: &str, args: Vec<Expr>) -> Expr {
        let f = Ident {
            name: f.into(),
            span: self.0,
        };
        let args = args.into_iter().map(|value| Arg { name: None, value });
        self.e(ExprKind::Call(f, args.collect()))
    }
    fn bin(&self, op: BinOp, a: Expr, b: Expr) -> Expr {
        self.e(ExprKind::Binary(op, Box::new(a), Box::new(b)))
    }
    fn reshape(&self, x: Expr, dims: &[usize]) -> Expr {
        let mut args = vec![x];
        args.extend(dims.iter().map(|&d| self.int(d)));
        self.call("reshape", args)
    }
    fn sum_last(&self, x: Expr) -> Expr {
        let minus_one = self.e(ExprKind::Neg(Box::new(self.int(1))));
        self.call("sum", vec![x, minus_one])
    }
}

impl Lowerer<'_> {
    /// The `f(args)` of `recv.field` when it is a call of the builtin
    /// `topk`, as a function or as a method.
    pub(super) fn topk_call<'e>(&self, recv: &'e Expr) -> Option<(&'e Ident, Vec<CallArg<'e>>)> {
        if self.cx.fns.contains_key("topk") {
            return None;
        }
        let arg = |a: &'e Arg| CallArg {
            name: a.name.as_ref(),
            value: &a.value,
        };
        match &recv.kind {
            ExprKind::Call(f, args) if f.name == "topk" => {
                Some((f, args.iter().map(arg).collect()))
            }
            ExprKind::Method(x, f, args) if f.name == "topk" => {
                let mut all = vec![CallArg {
                    name: None,
                    value: x,
                }];
                all.extend(args.iter().map(arg));
                Some((f, all))
            }
            _ => None,
        }
    }

    /// `topk(x, k).field`, with `span` that of the call.
    pub(super) fn topk(
        &mut self,
        f: &Ident,
        args: &[CallArg],
        field: &Ident,
        span: Span,
    ) -> R<Val> {
        // An elementwise `step` sees one number, so there is no row to
        // pick from.
        if self.elementwise {
            return err(
                f.span,
                "`topk` cannot be used in this `step`: it runs once per element, give its param a type to see the whole tensor, as in `step[R, C](p: f32[R, C], g, t)`",
            );
        }
        self.arity(f, args, 2, 3, &["axis"])?;
        let pos: Vec<&Expr> = args
            .iter()
            .filter(|a| a.name.is_none())
            .map(|a| a.value)
            .collect();
        let named = args.iter().find(|a| a.name.is_some()).map(|a| a.value);
        let x = self.float_tensor(pos[0], "`topk`")?;
        let ty = self.ty(x).clone();
        let Some(&e) = ty.shape.last() else {
            return err(
                pos[0].span,
                "`topk` needs a tensor with an axis, got a number",
            );
        };
        let Some(&k_arg) = pos.get(1) else {
            return err(
                span,
                "`topk` needs how many values to pick, as in `topk(x, 2)`",
            );
        };
        let k = match self.int(k_arg)? {
            k if k >= 1 && k as usize <= e => k as usize,
            k => {
                return err(
                    k_arg.span,
                    format!("`topk` picks 1 to {e} values of the last axis, got k = {k}"),
                );
            }
        };
        let axis = match (named, pos.get(2)) {
            (Some(_), Some(a)) => return err(a.span, "the axis is given twice"),
            (Some(a), None) | (None, Some(&a)) => Some(a),
            (None, None) => None,
        };
        if let Some(a) = axis
            && self.axis(a, &ty)? != ty.rank() - 1
        {
            return err(
                a.span,
                format!(
                    "`topk` works along the last axis, move axis {} there with `permute` first",
                    self.cx.text(a.span)
                ),
            );
        }
        if field.name != "values" && field.name != "indices" {
            return err(
                field.span,
                format!("`topk` has `.values` and `.indices`, not `.{}`", field.name),
            );
        }
        let b = Build(span);
        let lead = &ty.shape[..ty.rank() - 1];
        let dims = |tail: &[usize]| [lead, tail].concat();
        let depth = self.locals.len();
        let saved = std::mem::replace(&mut self.builtins_only, true);
        self.bind(X, Val::Tensor(x), Binding::Let);
        let result = (|| {
            let picks = match self.topk_picks.iter().find(|p| p.0 == x && p.1 == k) {
                Some(p) => p.2,
                None => {
                    let name = |me: &mut Self, n: &str, e: Expr| -> R<Expr> {
                        let v = me.expr(&e)?;
                        me.bind(n, v, Binding::Let);
                        Ok(b.name(n))
                    };
                    let mine = name(self, "topk mine", b.reshape(b.name(X), &dims(&[e, 1])))?;
                    let other = name(self, "topk other", b.reshape(b.name(X), &dims(&[1, e])))?;
                    let columns = b.reshape(b.call("arange", vec![b.int(e)]), &[1, e]);
                    let rows = b.reshape(b.call("arange", vec![b.int(e)]), &[e, 1]);
                    let first = b.e(ExprKind::Cast(
                        Box::new(b.bin(BinOp::Lt, columns, rows)),
                        DType::F32,
                    ));
                    let first = name(self, "topk first", first)?;
                    let nan = |v: &Expr| b.bin(BinOp::Ne, v.clone(), v.clone());
                    let nan_mine = b.call("where", vec![nan(&mine), first.clone(), b.float(1.0)]);
                    let nan_other = b.call("where", vec![nan(&other), nan_mine, b.float(0.0)]);
                    let tie = b.call(
                        "where",
                        vec![
                            b.bin(BinOp::Eq, other.clone(), mine.clone()),
                            first,
                            nan_other,
                        ],
                    );
                    let above = b.call(
                        "where",
                        vec![b.bin(BinOp::Gt, other, mine), b.float(1.0), tie],
                    );
                    let rank = b.sum_last(above);
                    let ks = b.reshape(b.call("arange", vec![b.int(k)]), &[k, 1]);
                    let picks = b.bin(BinOp::Eq, b.reshape(rank, &dims(&[1, e])), ks);
                    let Val::Tensor(p) = self.expr(&picks)? else {
                        unreachable!("the picks of `topk` are a tensor")
                    };
                    self.topk_picks.push((x, k, p));
                    p
                }
            };
            self.bind(PICKS, Val::Tensor(picks), Binding::Let);
            let chosen = match field.name.as_str() {
                "values" => b.reshape(b.name(X), &dims(&[1, e])),
                _ => b.call("arange", vec![b.int(e)]),
            };
            let sum = b.sum_last(b.call("where", vec![b.name(PICKS), chosen, b.float(0.0)]));
            let out = match field.name.as_str() {
                "values" => sum,
                _ => b.e(ExprKind::Cast(Box::new(sum), DType::I32)),
            };
            self.expr(&out)
        })();
        self.locals.truncate(depth);
        self.builtins_only = saved;
        result
    }
}

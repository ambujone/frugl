//! What a kernel asks of a backend.

use frugl_ir::DType;
use frugl_sched::{Access, Inst, Kernel, KernelBody, KernelProgram};
use std::collections::BTreeSet;

/// The parts that `k` is made of, without sizes, counts and addresses. Two
/// kernels with the same parts need the same of a backend.
pub fn of(p: &KernelProgram, k: &Kernel) -> BTreeSet<String> {
    let access = |what: &str, a: &Access| {
        let d = match p.buffer(a.buf).dtype {
            DType::F32 => String::new(),
            d => format!(" {d}"),
        };
        let last = match (&a.index, a.strides.iter().rev().find(|s| **s != 0)) {
            (Some(_), _) => " at an index",
            (_, None | Some(1)) => "",
            _ => " with gaps",
        };
        format!("{what}{d}{last}")
    };
    let mut parts = BTreeSet::new();
    let mut add = |s: String| parts.insert(s);
    match &k.body {
        KernelBody::Loop(l) => {
            if l.ordered > 0 {
                add("iterations in order".into());
            }
            if l.passes.len() > 1 {
                add(format!("{} passes", l.passes.len()));
            }
            for pass in &l.passes {
                for (r, i) in &pass.insts {
                    let d = match l.regs[r.index()] {
                        DType::F32 => String::new(),
                        d => format!(" {d}"),
                    };
                    match i {
                        Inst::Load(a) => add(access("load", a)),
                        Inst::Const(_) => false,
                        Inst::Index(_) => add("index".into()),
                        Inst::Unary(op, _) => add(format!("{op:?}{d}").to_lowercase()),
                        Inst::Binary(op, ..) => add(format!("{op:?}{d}").to_lowercase()),
                        Inst::Select(..) => add("select".into()),
                        Inst::Cast(from) => add(format!(
                            "cast {} to {}",
                            l.regs[from.index()],
                            l.regs[r.index()]
                        )),
                        Inst::Random { .. } => add("random".into()),
                    };
                }
                for r in &pass.reductions {
                    let wide = if r.wide { " in f64" } else { "" };
                    add(format!("reduce {:?}{wide}", r.op).to_lowercase());
                }
                for s in &pass.stores {
                    let what = if s.accumulate { "add to" } else { "store" };
                    add(access(what, &s.access));
                }
            }
        }
        KernelBody::Gemm(g) => {
            add("gemm".into());
            for (yes, name) in [
                (g.batch > 1, "batch"),
                (g.ta, "ta"),
                (g.tb, "tb"),
                (g.alpha != 1.0, "alpha"),
                (g.beta != 0.0, "beta"),
                (g.limits().count() > 0, "limit"),
                (g.pick.is_some(), "pick"),
            ] {
                if yes {
                    add(name.into());
                }
            }
        }
        _ => unreachable!("only the CPU and CUDA have them"),
    }
    parts
}

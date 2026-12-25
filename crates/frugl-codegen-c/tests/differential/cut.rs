//! Cutting a random program that fails down to the nodes that it needs.

use crate::program::{Program, without_unused};
use crate::run::Failure;
use frugl_ir::{DType, NodeId, Op};
use std::time::{Duration, Instant};

/// Cuts `p` down while it fails in `check` in the way `f` says: drops outputs and
/// updates, puts an argument or a constant in the place of a node and drops
/// what nothing reads any more.
pub fn cut_down(
    p: &Program,
    f: Failure,
    check: impl Fn(&Program) -> Result<(), Failure>,
) -> (Program, Failure) {
    let end = Instant::now() + Duration::from_secs(60);
    let (mut p, mut f) = (p.clone(), f);
    let attempt = |p: &mut Program, f: &mut Failure, q: Program| {
        let q = without_unused(&q);
        let smaller = q.graph != p.graph && Instant::now() < end;
        match smaller.then(|| check(&q)) {
            Some(Err(g)) if g.kind == f.kind => {
                (*p, *f) = (q, g);
                true
            }
            _ => false,
        }
    };
    let first = p.clone();
    attempt(&mut p, &mut f, first);
    loop {
        let size = |p: &Program| {
            let g = &p.graph;
            let leaves = g.params.len() + g.inputs.len();
            (g.nodes.len(), g.outputs.len() + g.updates.len(), leaves)
        };
        let before = size(&p);
        for k in (0..p.graph.updates.len()).rev() {
            let mut q = p.clone();
            q.graph.updates.remove(k);
            attempt(&mut p, &mut f, q);
        }
        for k in (0..p.graph.outputs.len()).rev() {
            if p.graph.outputs[k].name != "loss" && p.graph.outputs.len() > 1 {
                let mut q = p.clone();
                q.graph.outputs.remove(k);
                attempt(&mut p, &mut f, q);
            }
        }
        let mut i = p.graph.nodes.len();
        while i > 0 {
            i = (i - 1).min(p.graph.nodes.len() - 1);
            let n = &p.graph.nodes[i];
            let reads_param = matches!(n.op, Op::Param(_));
            let args = n.args.iter().filter(|a| p.graph.ty(**a) == &n.ty);
            let mut with: Vec<Option<NodeId>> = args.map(|&a| Some(a)).collect();
            let narrow = !matches!(n.ty.dtype, DType::F32 | DType::I32 | DType::Bool);
            if !reads_param && !narrow && !matches!(n.op, Op::Const(_)) {
                with.push(None);
            }
            for by in with {
                let mut q = p.clone();
                match by {
                    Some(a) => {
                        let swap = |x: &mut NodeId| {
                            if x.index() == i {
                                *x = a;
                            }
                        };
                        q.graph
                            .nodes
                            .iter_mut()
                            .flat_map(|n| &mut n.args)
                            .for_each(swap);
                        q.graph.outputs.iter_mut().for_each(|o| swap(&mut o.node));
                        q.graph.updates.iter_mut().for_each(|u| swap(&mut u.value));
                    }
                    None => {
                        q.graph.nodes[i].op = Op::Const(1.0);
                        q.graph.nodes[i].args.clear();
                    }
                }
                if attempt(&mut p, &mut f, q) {
                    break;
                }
            }
        }
        if size(&p) == before {
            return (p, f);
        }
    }
}

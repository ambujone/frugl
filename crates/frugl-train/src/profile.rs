//! Where the time of a training step goes.
//!
//! A step that is built with [`crate::COptions::profile`] calls a function
//! after each kernel ([`frugl_codegen_c::emit_watched`]). A kernel names the
//! nodes that it computes, whose spans are places in the program. The backward
//! pass of a node has the node's span.

use frugl_ir::{Graph, NodeId, Op, Phase, Span};
use frugl_sched::{KernelProgram, is_view};
use std::collections::HashSet;
use std::ffi::{c_int, c_void};
use std::time::{Duration, Instant};

/// The function that a watched step calls with the number of kernels that
/// have run, before the first one and after each.
pub(crate) type WatchFn = extern "C" fn(on: *mut c_void, done: c_int);

/// The time of a kernel and where it belongs.
#[derive(Clone, PartialEq, Debug)]
pub struct Spent {
    /// The places in the source that the kernel computes, sorted.
    pub spans: Vec<Span>,
    /// None for the time outside the kernels.
    pub phase: Option<Phase>,
    /// The mean time in a step.
    pub time: Duration,
}

/// The times of the kernels of one model.
pub(crate) struct Clock {
    last: Instant,
    /// The time outside the kernels and then that of each kernel.
    spent: Vec<Duration>,
}

impl Clock {
    pub fn new(p: &KernelProgram) -> Clock {
        Clock {
            last: Instant::now(),
            spent: vec![Duration::ZERO; p.kernels.len() + 1],
        }
    }

    pub fn clear(&mut self) {
        self.spent.fill(Duration::ZERO);
    }

    pub fn start(&mut self) {
        self.last = Instant::now();
    }

    pub fn lap(&mut self, done: usize) {
        let now = Instant::now();
        self.spent[done] += now - self.last;
        self.last = now;
    }

    pub extern "C" fn watch(on: *mut c_void, done: c_int) {
        // SAFETY: the caller of the step gave it this function with a clock
        // that nothing else uses until the step returns.
        unsafe { &mut *on.cast::<Clock>() }.lap(done as usize);
    }

    /// The time of each kernel of `p`, scheduled from `g`, in one of `steps`
    /// steps.
    pub fn spent(&self, p: &KernelProgram, g: &Graph, steps: u32) -> Vec<Spent> {
        let outside = Spent {
            spans: Vec::new(),
            phase: None,
            time: self.spent[0] / steps,
        };
        let mut own = vec![false; g.nodes.len()];
        for n in p.kernels.iter().flat_map(|k| &k.nodes) {
            own[n.index()] = true;
        }
        let kernels = p.kernels.iter().zip(&self.spent[1..]).map(|(k, t)| {
            let mut spans: Vec<Span> = (computed(g, &k.nodes, &own).iter())
                .filter_map(|&n| g.node(n).origin.span)
                .collect();
            spans.sort_by_key(|s| (s.lo, s.hi));
            spans.dedup();
            Spent {
                spans,
                phase: Some(k.origin.phase),
                time: *t / steps,
            }
        });
        std::iter::once(outside).chain(kernels).collect()
    }
}

/// The nodes that a kernel of `nodes` computes. A kernel does not list the
/// ops that it computes where it reads their values, such as those of a sum.
/// They are the ones it reads that no kernel has as its `own`.
fn computed(g: &Graph, nodes: &[NodeId], own: &[bool]) -> Vec<NodeId> {
    let mut found = nodes.to_vec();
    let mut open = nodes.to_vec();
    let mut seen = HashSet::new();
    while let Some(n) = open.pop() {
        for &a in &g.node(n).args {
            let op = &g.node(a).op;
            let read = |op: &Op| {
                matches!(
                    op,
                    Op::Param(_) | Op::State(_) | Op::Input(_) | Op::Scalar(_) | Op::Const(_)
                )
            };
            // Frozen params in fewer bits are cast where a kernel reads them.
            let cast = *op == Op::Cast && read(&g.node(g.node(a).args[0]).op);
            if read(op) || cast || own[a.index()] || !seen.insert(a) {
                continue;
            }
            open.push(a);
            if !is_view(op) {
                found.push(a);
            }
        }
    }
    found
}

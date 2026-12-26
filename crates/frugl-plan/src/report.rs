//! Plan summaries and the budget check.

use crate::live::Peak;
use crate::pack::Plan;
use frugl_sched::{Arena, BufKind, BufferId, KernelProgram, Layout};
use std::fmt::Write;

/// The memory of a planned step.
#[derive(Clone, PartialEq, Debug)]
pub struct Report<'a> {
    p: &'a KernelProgram,
    plan: &'a Plan,
    pub params_bytes: u64,
    pub states_bytes: u64,
    pub copies_bytes: u64,
    /// Transient arena of [`Layout::no_reuse`].
    pub no_reuse_bytes: u64,
    pub peak: Peak,
    /// What the states hold: optimizer state, or the KV cache of a
    /// sampling model.
    states: &'static str,
    /// What [`crate::Fit::outside`] gives.
    outside: u64,
}

impl<'a> Report<'a> {
    pub fn new(p: &'a KernelProgram, plan: &'a Plan) -> Report<'a> {
        let sum = |kind| {
            (p.buffers.iter().zip(&plan.layout.place))
                .filter(|(b, place)| b.kind == kind && place.0 != Arena::Host)
                .map(|(b, _)| b.bytes())
                .sum()
        };
        Report {
            p,
            plan,
            params_bytes: sum(BufKind::Param),
            states_bytes: sum(BufKind::State),
            copies_bytes: sum(BufKind::Copy),
            no_reuse_bytes: Layout::no_reuse(p).transient_bytes,
            peak: plan.liveness.peak(p),
            states: "optimizer state",
            outside: 0,
        }
    }

    /// This report with the states called `name`, such as `KV cache`.
    pub fn naming_states(self, name: &'static str) -> Report<'a> {
        Report {
            states: name,
            ..self
        }
    }

    /// This report with `bytes` that the step takes outside its plan.
    pub(crate) fn with_outside(self, bytes: u64) -> Report<'a> {
        Report {
            outside: bytes,
            ..self
        }
    }

    pub fn persistent_bytes(&self) -> u64 {
        self.plan.layout.persistent_bytes
    }

    pub fn transient_bytes(&self) -> u64 {
        self.plan.layout.transient_bytes
    }

    /// What the GPU holds of the weights that wait in host memory.
    pub fn cache_bytes(&self) -> u64 {
        self.p.cache_bytes()
    }

    /// Persistent plus planned transient bytes, the cache and those outside
    /// the plan.
    pub fn total_bytes(&self) -> u64 {
        self.persistent_bytes() + self.transient_bytes() + self.cache_bytes() + self.outside
    }

    /// Persistent and transient bytes, the peak, and the `top` largest
    /// buffers live at the peak. The lines for the peak add up to it: the
    /// peak counts each buffer rounded up to the alignment, so the padding
    /// gets a line of its own.
    pub fn summary(&self, top: usize) -> String {
        let mut s = String::new();
        let line = |s: &mut String, what: &str, n: u64, rest: &str| {
            writeln!(s, "{what:<20} {:>10}  ({n} bytes){rest}", fmt_bytes(n)).unwrap()
        };
        writeln!(
            s,
            "{} kernels, {} buffers",
            self.p.kernels.len(),
            self.p.buffers.len()
        )
        .unwrap();
        line(&mut s, "persistent", self.persistent_bytes(), &self.split());
        line(&mut s, "transient no reuse", self.no_reuse_bytes, "");
        line(&mut s, "transient planned", self.transient_bytes(), "");
        line(&mut s, "peak live", self.peak.bytes, &self.at_peak());
        if self.outside > 0 {
            line(&mut s, "outside the arena", self.outside, "");
        }
        line(&mut s, "total planned", self.total_bytes(), "");
        writeln!(s, "largest live at the peak:").unwrap();
        self.items(&mut s, top);
        s
    }

    /// Persistent and transient bytes and the peak, then the `top` largest
    /// buffers live at the peak, one per line and indented.
    pub fn breakdown(&self, top: usize) -> String {
        let mut s = String::new();
        row(&mut s, "persistent", self.persistent_bytes(), &self.split());
        s + &self.transient_breakdown(top)
    }

    /// As [`Report::breakdown`], without the persistent bytes.
    pub fn transient_breakdown(&self, top: usize) -> String {
        let mut s = String::new();
        row(&mut s, "transient planned", self.transient_bytes(), "");
        row(&mut s, "peak live", self.peak.bytes, &self.at_peak());
        writeln!(s, "  live at the peak:").unwrap();
        self.items(&mut s, top);
        s.pop();
        s
    }

    /// What the persistent bytes hold. Every buffer starts on an
    /// [`ALIGN`](frugl_sched::ALIGN) boundary, which can leave a gap after
    /// a buffer whose size is not a multiple of it.
    pub fn split(&self) -> String {
        let mut s = format!(
            "  params {}, {} {}",
            fmt_bytes(self.params_bytes),
            self.states,
            fmt_bytes(self.states_bytes)
        );
        if self.copies_bytes > 0 {
            write!(s, ", f16 copies {}", fmt_bytes(self.copies_bytes)).unwrap();
        }
        let padding =
            self.persistent_bytes() - self.params_bytes - self.states_bytes - self.copies_bytes;
        if padding > 0 {
            write!(s, ", alignment padding {}", fmt_bytes(padding)).unwrap();
        }
        s
    }

    fn at_peak(&self) -> String {
        let t = self.peak.time;
        let mut s = format!("  at {}", self.plan.liveness.time_name(t));
        if let Some(k) = t.checked_sub(1).and_then(|i| self.p.kernels.get(i)) {
            write!(s, " ({}", k.label).unwrap();
            if !k.origin.scope.is_empty() {
                write!(s, ", {}", k.origin.scope).unwrap();
            }
            s.push(')');
        }
        s
    }

    fn items(&self, s: &mut String, top: usize) {
        for &b in self.peak.live.iter().take(top) {
            writeln!(s, "    {}", self.item(b)).unwrap();
        }
        let rest = &self.peak.live[top.min(self.peak.live.len())..];
        if !rest.is_empty() {
            let bytes = rest.iter().map(|&b| self.p.buffer(b).bytes()).sum();
            writeln!(
                s,
                "    {:>10}  and {} smaller buffers",
                fmt_bytes(bytes),
                rest.len()
            )
            .unwrap();
        }
        let live: u64 = self
            .peak
            .live
            .iter()
            .map(|&b| self.p.buffer(b).bytes())
            .sum();
        let padding = self.peak.bytes.saturating_sub(live);
        if padding > 0 {
            writeln!(s, "    {:>10}  alignment padding", fmt_bytes(padding)).unwrap();
        }
    }

    fn item(&self, b: BufferId) -> String {
        let buf = self.p.buffer(b);
        let mut s = format!(
            "{:>10}  {} {}[{}]",
            fmt_bytes(buf.bytes()),
            buf.name,
            buf.dtype,
            buf.elems
        );
        match buf.kind {
            BufKind::Input => s.push_str(" input"),
            BufKind::Scalar => s.push_str(" scalar"),
            _ => {}
        }
        if !buf.origin.scope.is_empty() {
            write!(s, "  {}", buf.origin.scope).unwrap();
        }
        if let Some(iv) = self.plan.liveness.live[b.index()] {
            let name = |t| self.plan.liveness.time_name(t);
            write!(s, "  live {}..{}", name(iv.first), name(iv.last)).unwrap();
        }
        s
    }
}

/// A line of [`Report::breakdown`].
fn row(s: &mut String, what: &str, n: u64, rest: &str) {
    writeln!(s, "  {what:<18} {:>10}{rest}", fmt_bytes(n)).unwrap()
}

/// Formats a byte count with a binary unit, such as `474.83 MiB`.
pub fn fmt_bytes(n: u64) -> String {
    const UNITS: [&str; 4] = ["KiB", "MiB", "GiB", "TiB"];
    if n < 1024 {
        return format!("{n} B");
    }
    let mut v = n as f64 / 1024.0;
    let mut unit = 0;
    while v >= 1024.0 && unit + 1 < UNITS.len() {
        v /= 1024.0;
        unit += 1;
    }
    format!("{v:.2} {}", UNITS[unit])
}

//! Placement of buffers in the persistent and transient arenas.

use crate::kir::{BufferId, KernelProgram};
use frugl_ir::sum_bytes;

/// Alignment of every buffer offset, in bytes.
pub const ALIGN: u64 = 64;

#[derive(Copy, Clone, PartialEq, Eq, Hash, Debug)]
pub enum Arena {
    /// Params and optimizer state. Survives across steps and is saved.
    Persistent,
    /// Inputs, scalars and every value computed during a step.
    Transient,
    /// The params of [`KernelProgram::host`], in host memory only.
    Host,
}

/// Byte offset of each buffer within its arena. Offsets and sizes are
/// 64-bit on every target, so that a layout does not depend on the
/// address size of the machine that plans it.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Layout {
    pub place: Vec<(Arena, u64)>,
    pub persistent_bytes: u64,
    pub transient_bytes: u64,
    pub host_bytes: u64,
    /// Where the host arena starts at the earliest, in bytes from the start
    /// of the model's memory. It starts after the transient arena, and the
    /// models that share these params need it at the same place.
    pub host_at: u64,
}

fn align(n: u64) -> u64 {
    n.div_ceil(ALIGN) * ALIGN
}

impl KernelProgram {
    /// Checks that all buffers together, each rounded up to [`ALIGN`], fit in
    /// the memory that a computer can address. A layout or a plan adds up
    /// some of these sizes, each at most once, so no such sum overflows after
    /// this. [`schedule`](crate::schedule) returns only programs that pass.
    pub fn check_size(&self) -> Result<(), String> {
        sum_bytes(self.buffers.iter().map(|b| align(b.bytes()))).map(|_| ())
    }
}

impl Layout {
    /// Gives every buffer its own range, in buffer order, with no reuse.
    /// Panics if the buffers do not pass [`KernelProgram::check_size`].
    pub fn no_reuse(p: &KernelProgram) -> Layout {
        let (mut pers, mut trans, mut host) = (0, 0, 0);
        let place = p
            .buffers
            .iter()
            .enumerate()
            .map(|(i, b)| {
                let (arena, end) = if p.host.contains(&BufferId(i as u32)) {
                    (Arena::Host, &mut host)
                } else if b.kind.is_persistent() {
                    (Arena::Persistent, &mut pers)
                } else {
                    (Arena::Transient, &mut trans)
                };
                let off = *end;
                *end = align(b.bytes())
                    .checked_add(off)
                    .expect("the sizes of a scheduled program add up");
                (arena, off)
            })
            .collect();
        Layout {
            place,
            persistent_bytes: pers,
            transient_bytes: trans,
            host_bytes: host,
            host_at: 0,
        }
    }

    pub fn of(&self, b: BufferId) -> (Arena, u64) {
        self.place[b.index()]
    }
}

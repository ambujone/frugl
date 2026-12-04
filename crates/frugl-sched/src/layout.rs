//! Placement of buffers in the persistent and transient arenas.

use crate::kir::{BufferId, KernelProgram};

/// Alignment of every buffer offset, in bytes.
pub const ALIGN: usize = 64;

#[derive(Copy, Clone, PartialEq, Eq, Hash, Debug)]
pub enum Arena {
    /// Params and optimizer state. Survives across steps and is saved.
    Persistent,
    /// Inputs, scalars and every value computed during a step.
    Transient,
}

/// Byte offset of each buffer within its arena.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Layout {
    pub place: Vec<(Arena, usize)>,
    pub persistent_bytes: usize,
    pub transient_bytes: usize,
}

fn align(n: usize) -> usize {
    n.div_ceil(ALIGN) * ALIGN
}

impl Layout {
    /// Gives every buffer its own range, in buffer order, with no reuse.
    pub fn no_reuse(p: &KernelProgram) -> Layout {
        let (mut pers, mut trans) = (0, 0);
        let place = p
            .buffers
            .iter()
            .map(|b| {
                let (arena, end) = if b.kind.is_persistent() {
                    (Arena::Persistent, &mut pers)
                } else {
                    (Arena::Transient, &mut trans)
                };
                let off = *end;
                *end = align(off + b.bytes());
                (arena, off)
            })
            .collect();
        Layout {
            place,
            persistent_bytes: pers,
            transient_bytes: trans,
        }
    }

    pub fn of(&self, b: BufferId) -> (Arena, usize) {
        self.place[b.index()]
    }
}

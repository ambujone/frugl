//! Placement of buffers in the persistent and transient arenas.

use crate::kir::{BufferId, KernelProgram};
use frugl_ir::sum_bytes;

/// Alignment of every buffer offset, in bytes.
pub const ALIGN: u64 = 64;

/// Alignment of the part of host memory that a file holds: a multiple of the
/// page of every system.
pub const DISK_ALIGN: u64 = 1 << 16;

#[derive(Copy, Clone, PartialEq, Eq, Hash, Debug)]
pub enum Arena {
    /// Params and optimizer state. Survives across steps and is saved.
    Persistent,
    /// Inputs, scalars and every value computed during a step.
    Transient,
    /// What [`KernelProgram::host`] lists, in host memory only.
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
    /// of the model's memory. It starts after the transient arena and the
    /// [slots](KernelProgram::slots_bytes) of a cache, and the models that
    /// share these params need it at the same place.
    pub host_at: u64,
}

pub(crate) fn align(n: u64) -> u64 {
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

    /// Whether this is a program for the CPU whose tables in `host` stay in the
    /// files of the model while the memory holds `cache` matrices of each. The
    /// host arena then has room for those alone.
    pub fn keeps_experts(&self) -> bool {
        self.cache > 0 && self.disk > 0
    }

    /// The matrices of the table `b` that the arena holds and the values of
    /// each, or 1 and all of its values for any other buffer.
    pub fn held(&self, b: BufferId) -> (usize, usize) {
        // A table takes a walk through all kernels, so this asks for it last.
        let keeps = self.keeps_experts() && self.host.contains(&b);
        let table = keeps.then(|| self.table(b)).flatten();
        table.map_or((1, self.buffer(b).elems), |t| (self.cache, t.elems))
    }

    /// Where the GPU keeps the matrices of `cache` for each table in `host`
    /// and the bytes of all of them. The host arena starts at the same
    /// address on the host, so the GPU has none of it and the cache takes no
    /// memory on the host.
    pub fn cache_places(&self) -> (Vec<u64>, u64) {
        let mut end = 0;
        let tables = self.host.iter().filter(|_| self.cache > 0).map(|&b| {
            let at = end;
            let elems = self.table(b).map_or(0, |t| t.elems);
            end += align(self.buffer(b).dtype.bytes(self.cache * elems));
            at
        });
        (tables.collect(), end)
    }

    /// The bytes before the host arena that hold the place in the cache of
    /// each matrix that a GEMM picks. A program that
    /// [keeps experts](KernelProgram::keeps_experts) has there what brings them
    /// from the disk.
    pub fn slots_bytes(&self) -> u64 {
        match self.cache {
            0 => 0,
            _ if self.keeps_experts() => ALIGN,
            _ => align(4 * self.picks_at_once() as u64),
        }
    }

    /// The bytes that the cache takes on the GPU.
    pub fn cache_bytes(&self) -> u64 {
        self.cache_places().1 + self.slots_bytes()
    }
}

impl Layout {
    /// Gives every buffer its own range, in buffer order, with no reuse.
    /// Panics if the buffers do not pass [`KernelProgram::check_size`].
    pub fn no_reuse(p: &KernelProgram) -> Layout {
        let (mut pers, mut trans, mut host) = (0, 0, 0);
        let mut place: Vec<(Arena, u64)> = p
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
        if p.keeps_experts() {
            let (places, end) = p.cache_places();
            for (b, at) in p.host.iter().zip(places) {
                place[b.index()].1 = at;
            }
            host = end;
        // What lies on the disk comes last, so that a file can hold it.
        } else if p.disk > 0 {
            host = 0;
            for (i, b) in p.host.iter().enumerate() {
                if i == p.host.len() - p.disk {
                    host = host.next_multiple_of(DISK_ALIGN);
                }
                place[b.index()].1 = host;
                host += align(p.buffer(*b).bytes());
            }
        }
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

    /// The byte address of every buffer, in buffer order, and the bytes of
    /// all of them, for a chip whose memory holds the persistent tensors from
    /// address 0 on and the transient ones after them.
    pub fn flat(&self) -> (Vec<u64>, u64) {
        let after = align(self.persistent_bytes);
        let at = |&(arena, at): &(Arena, u64)| match arena {
            Arena::Persistent => at,
            Arena::Transient => after + at,
            Arena::Host => unreachable!("only CUDA keeps buffers in host memory"),
        };
        (
            self.place.iter().map(at).collect(),
            after + align(self.transient_bytes),
        )
    }
}

//! Tables of matrices that wait off the GPU, such as the experts of a
//! mixture of experts, with a cache of them on it.
//!
//! A GEMM that picks its B from such a table reads the cache instead. Before
//! it the host reads which matrices it picks, copies those that the cache does
//! not hold over the ones that were not used for the longest time and writes
//! the slot of each to the GPU. Matrix `i` of every table shares a slot, so
//! the GEMMs of an expert that run one after another need this once.

use crate::{BufKind, Buffer, BufferId, KernelBody, KernelProgram, Pick};
use frugl_ir::DType;
use std::sync::Arc;

/// The tables of a program that wait and what brings the matrices that its
/// GEMMs pick to the GPU.
#[derive(Default)]
pub struct Cache {
    pub tables: Vec<Waits>,
    /// The matrices of each table and those that the GPU holds.
    pub matrices: usize,
    pub slots: usize,
    /// The bytes that the GPU holds from the start of the host arena on.
    pub bytes: u64,
    /// What runs before which kernels, in their order.
    keeps: Vec<(usize, Keep)>,
}

/// Where a table lies in bytes: its codes and scales in the host arena, where
/// matrix 0 starts, and those of slot 0 on the GPU. Then the bytes that a
/// matrix has of each. One that is not quantized has only codes.
pub struct Waits {
    pub from: u64,
    pub from_scales: u64,
    pub to: u64,
    pub to_scales: u64,
    pub codes: u64,
    pub scales: u64,
}

/// Brings the matrices that the next GEMMs pick to the GPU and stores the slot
/// of each as an i32 at `to`. Batch `p` picks matrix `first` plus the i32 at
/// `at + 4 * p * stride`, which has to be below `bound`.
#[derive(Clone)]
pub struct Keep {
    pub at: u64,
    pub stride: usize,
    pub batch: usize,
    pub first: usize,
    pub bound: usize,
    pub to: u64,
}

impl Cache {
    /// What runs before kernel `i`, if anything does.
    pub fn keep(&self, i: usize) -> Option<&Keep> {
        let at = self.keeps.binary_search_by_key(&i, |c| c.0).ok()?;
        Some(&self.keeps[at].1)
    }
}

/// Makes the GEMMs of `p` that pick from the tables in host memory pick from
/// the cache. The buffers of `p` are at `addr`, which gets those of the cache.
pub fn through_cache(p: &mut KernelProgram, addr: &mut Vec<u64>) -> Cache {
    let mut cache = Cache::default();
    if p.cache == 0 {
        return cache;
    }
    let slots = p.cache;
    let start = p.host.iter().map(|b| addr[b.index()]).min().unwrap_or(0);
    let (places, bytes) = p.cache_places();
    let before = p.slots_bytes();
    cache.bytes = bytes;
    let tables: Vec<_> = (p.host.iter())
        .map(|&b| p.table(b).expect("the plan checked the tables"))
        .collect();
    (cache.matrices, cache.slots) = (tables[0].count, slots);
    let mut place = |p: &mut KernelProgram, name: &str, dtype, elems, at| {
        p.buffers.push(Buffer {
            kind: BufKind::Temp,
            name: name.into(),
            dtype,
            elems,
            init: None,
            origin: Default::default(),
        });
        addr.push(at);
        BufferId(p.buffers.len() as u32 - 1)
    };
    let picks = p.picks_at_once();
    let slot = place(
        p,
        "the slots of the picks",
        DType::I32,
        picks,
        start - before,
    );
    let mut held = Vec::new();
    for (t, at) in tables.iter().zip(places) {
        let from = p.buffer(t.buf).clone();
        held.push(place(
            p,
            &from.name,
            from.dtype,
            slots * t.elems,
            start + at,
        ));
    }
    cache.tables = (tables.iter().zip(&held))
        .map(|(t, held)| {
            let (d, [from, to]) = (
                p.buffer(t.buf).dtype,
                [t.buf, *held].map(|b| addr[b.index()]),
            );
            let (codes, scales) = match d.is_quantized() {
                true => (d.code_bytes(t.elems), d.scale_bytes(t.elems)),
                false => (d.bytes(t.elems), 0),
            };
            Waits {
                from,
                from_scales: from + t.count as u64 * codes,
                to,
                to_scales: to + slots as u64 * codes,
                codes,
                scales,
            }
        })
        .collect();

    // The picks whose slots the GPU holds.
    let mut now: Option<(Pick, usize, usize)> = None;
    for (i, k) in p.kernels.iter_mut().enumerate() {
        if let KernelBody::Gemm(g) = &k.body
            && let Some(at) = tables.iter().position(|t| t.buf == g.b.buf)
            && let Some(pick) = g.pick
            && let KernelBody::Gemm(g) = &mut Arc::make_mut(k).body
        {
            let first = g.b.offset / tables[at].elems;
            let this = (pick, g.batch, first);
            if now != Some(this) {
                let keep = Keep {
                    at: addr[pick.buf.index()] + 4 * pick.offset as u64,
                    stride: pick.stride,
                    batch: g.batch,
                    first,
                    bound: pick.bound,
                    to: addr[slot.index()],
                };
                cache.keeps.push((i, keep));
                now = Some(this);
            }
            g.b.buf = held[at];
            g.b.offset %= tables[at].elems;
            g.pick = Some(Pick {
                buf: slot,
                offset: 0,
                stride: 1,
                bound: slots,
                among: pick.among,
            });
        }
        if now.is_some_and(|(pick, ..)| k.writes_to(pick.buf)) {
            now = None;
        }
    }
    cache
}

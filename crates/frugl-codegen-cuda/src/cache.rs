//! Tables of matrices that wait in host memory, such as the experts of a
//! mixture of experts, with a cache of them on the GPU.
//!
//! A GEMM that picks its B from such a table reads the cache instead. Before
//! it the host reads which matrices it picks, copies those that the cache does
//! not hold over the ones that were not used for the longest time and writes
//! the slot of each to the GPU (`frugl_cuda_keep` in `frugl_cuda.h`).
//! Matrix `i` of every table shares a slot, so the GEMMs of an expert that
//! run one after another need this once.

use frugl_ir::{DType, QBLOCK};
use frugl_sched::{BufKind, Buffer, BufferId, KernelBody, KernelProgram, Pick};
use std::fmt::Write;
use std::sync::Arc;

/// The tables of a program in host memory as C, and the calls that bring what
/// its GEMMs pick to the GPU.
#[derive(Default)]
pub struct Cache {
    /// Declares `cache_`, or nothing without a cache.
    pub tables: String,
    /// The bytes that the GPU holds from the start of the host arena on.
    pub bytes: u64,
    /// The kernels that need a call before them, in their order.
    calls: Vec<(usize, String)>,
}

impl Cache {
    /// The call before kernel `i`, if it needs one.
    pub fn call(&self, i: usize) -> Option<&str> {
        let at = self.calls.binary_search_by_key(&i, |c| c.0).ok()?;
        Some(&self.calls[at].1)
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
    let matrices = tables[0].count;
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
    let w = &mut cache.tables;
    writeln!(
        w,
        "/* The tables in host memory whose matrices the GPU caches. */\nstatic const frugl_cuda_table cache_[] = {{"
    )
    .unwrap();
    for (t, held) in tables.iter().zip(&held) {
        let (d, [from, to]) = (
            p.buffer(t.buf).dtype,
            [t.buf, *held].map(|b| addr[b.index()]),
        );
        let (codes, scales) = match d.is_quantized() {
            true => (d.code_bytes(t.elems), 2 * (t.elems / QBLOCK) as u64),
            false => (d.bytes(t.elems), 0),
        };
        writeln!(
            w,
            "    {{{from}, {}, {to}, {}, {codes}, {scales}}},",
            from + t.count as u64 * codes,
            to + slots as u64 * codes
        )
        .unwrap();
    }
    writeln!(w, "}};\n").unwrap();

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
                let call = format!(
                    "frugl_cuda_keep(m_, H_, cache_, {}, {matrices}, {slots}, {}, {}, {}, {first}, {}, {}, {});",
                    tables.len(),
                    addr[pick.buf.index()] + 4 * pick.offset as u64,
                    pick.stride,
                    g.batch,
                    pick.bound,
                    addr[slot.index()],
                    crate::gemv::sorts(g) as u8
                );
                cache.calls.push((i, call));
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
        if now.is_some_and(|(pick, ..)| k.writes().contains(&pick.buf)) {
            now = None;
        }
    }
    cache
}

//! A check of any layout against its program, independent of how the layout
//! was packed.

use crate::live::{Interval, liveness};
use frugl_sched::{ALIGN, Arena, BufKind, BufferId, KernelProgram, Layout};
use std::fmt;

#[derive(Clone, PartialEq, Debug)]
pub struct VerifyError(pub String);

impl fmt::Display for VerifyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for VerifyError {}

/// Checks that `layout` is safe for `p`:
///
/// - every buffer has a place, persistent buffers in the persistent arena
///   and all others in the transient arena.
/// - every offset is a multiple of [`ALIGN`] and every buffer fits in its
///   arena.
/// - no two buffers that are live at the same time share a byte, except a
///   buffer that takes over another's memory (see
///   [`Liveness::takes`](crate::Liveness)) at the same offset, from the
///   kernel where the other dies. Persistent buffers are live for the
///   whole step.
/// - no kernel reads a computed buffer before some kernel has written it,
///   since with reuse its bytes may belong to another value.
///
/// Returns the first problem found.
pub fn verify(p: &KernelProgram, layout: &Layout) -> Result<(), VerifyError> {
    let err = |m: String| Err(VerifyError(m));
    if layout.place.len() != p.buffers.len() {
        return err(format!(
            "layout places {} buffers, the program has {}",
            layout.place.len(),
            p.buffers.len()
        ));
    }
    let live = liveness(p);
    let always = Interval {
        first: 0,
        last: live.exit,
    };
    let name = |b: usize| format!("{} `{}`", BufferId(b as u32), p.buffers[b].name);
    let when = |iv: Interval| {
        format!(
            "live {}..{}",
            live.time_name(iv.first),
            live.time_name(iv.last)
        )
    };
    // (offset, end, live interval, buffer) per arena.
    let mut arenas: [Vec<(usize, usize, Interval, usize)>; 2] = [Vec::new(), Vec::new()];
    for (b, buf) in p.buffers.iter().enumerate() {
        let (arena, off) = layout.place[b];
        let (want, size) = if buf.kind.is_persistent() {
            (Arena::Persistent, layout.persistent_bytes)
        } else {
            (Arena::Transient, layout.transient_bytes)
        };
        if arena != want {
            return err(format!("{} is in the {arena:?} arena", name(b)));
        }
        if off % ALIGN != 0 {
            return err(format!("{} is at offset {off}, not aligned", name(b)));
        }
        let end = off + buf.bytes();
        if end > size {
            return err(format!(
                "{} ends at {end}, past the end of the {arena:?} arena ({size} bytes)",
                name(b)
            ));
        }
        let iv = if buf.kind.is_persistent() {
            Some(always)
        } else {
            live.live[b]
        };
        if let Some(iv) = iv
            && end > off
        {
            arenas[buf.kind.is_persistent() as usize].push((off, end, iv, b));
        }
    }
    for mut items in arenas {
        items.sort_unstable_by_key(|x| (x.0, x.3));
        let mut active: Vec<(usize, usize, Interval, usize)> = Vec::new();
        for x in items {
            active.retain(|a| a.1 > x.0);
            let shared = |a: &(usize, usize, Interval, usize)| {
                let takes = |b: usize, o: usize| live.takes[b] == Some(BufferId(o as u32));
                a.0 == x.0
                    && ((takes(x.3, a.3) && a.2.last == x.2.first)
                        || (takes(a.3, x.3) && x.2.last == a.2.first))
            };
            if let Some(a) = active.iter().find(|a| a.2.overlaps(x.2) && !shared(a)) {
                return err(format!(
                    "{} at [{}, {}) {} overlaps {} at [{}, {}) {}",
                    name(a.3),
                    a.0,
                    a.1,
                    when(a.2),
                    name(x.3),
                    x.0,
                    x.1,
                    when(x.2)
                ));
            }
            active.push(x);
        }
    }

    let mut written = vec![false; p.buffers.len()];
    for (i, k) in p.kernels.iter().enumerate() {
        let writes = k.writes();
        for b in k.reads() {
            if p.buffer(b).kind == BufKind::Temp && !written[b.index()] && !writes.contains(&b) {
                return err(format!(
                    "k{i} reads {} before any kernel writes it",
                    name(b.index())
                ));
            }
        }
        for b in writes {
            written[b.index()] = true;
        }
    }
    Ok(())
}

//! Counts the heap memory of a test's process. A file that includes this
//! must hold one test, since tests of a file run at the same time.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};

/// The system allocator, counting the bytes in use and their peak.
struct Counting;

static NOW: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

// SAFETY: every call goes on to `System`. Counting does not allocate.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        // SAFETY: the caller keeps the rules of `alloc`, which are the same.
        let p = unsafe { System.alloc(l) };
        if !p.is_null() {
            PEAK.fetch_max(
                NOW.fetch_add(l.size(), Ordering::SeqCst) + l.size(),
                Ordering::SeqCst,
            );
        }
        p
    }

    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        // SAFETY: `p` came from `System` with this layout, as `alloc` gave it.
        unsafe { System.dealloc(p, l) };
        NOW.fetch_sub(l.size(), Ordering::SeqCst);
    }
}

#[global_allocator]
static ALLOC: Counting = Counting;

/// The result of `f` and the most heap memory it held at once.
pub fn peak<R>(f: impl FnOnce() -> R) -> (R, usize) {
    let base = NOW.load(Ordering::SeqCst);
    PEAK.store(base, Ordering::SeqCst);
    let r = f();
    (r, PEAK.load(Ordering::SeqCst) - base)
}

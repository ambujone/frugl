//! The memory that a page asks for has the size that it gives back.

use frugl_web::abi::{frugl_alloc, frugl_free};
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

/// The system's allocator, which keeps the last size a thread asked for.
struct Sizes;

thread_local! {
    static LAST: Cell<usize> = const { Cell::new(0) };
}

// SAFETY: the system's allocator does the work.
unsafe impl GlobalAlloc for Sizes {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        LAST.set(layout.size());
        // SAFETY: the caller keeps the rules of `alloc`.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, p: *mut u8, layout: Layout) {
        // SAFETY: `p` is from `alloc` with this layout.
        unsafe { System.dealloc(p, layout) }
    }
}

#[global_allocator]
static SIZES: Sizes = Sizes;

/// WebAssembly traps if memory is freed with another size.
#[test]
fn a_string_gets_its_bytes_and_no_more() {
    let p = frugl_alloc(709);
    let size = LAST.get();
    // SAFETY: `p` and its length are from the call above.
    unsafe { frugl_free(p, 709) };
    assert_eq!(size, 709);
}

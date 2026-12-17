//! What the command needs from Windows that the standard library lacks.

use std::ffi::c_void;
use std::fs::File;
use std::os::windows::io::AsRawHandle;

const LOCKFILE_FAIL_IMMEDIATELY: u32 = 1;
const LOCKFILE_EXCLUSIVE_LOCK: u32 = 2;
const ERROR_LOCK_VIOLATION: i32 = 33;

/// `OVERLAPPED`, whose offset of 0 locks from the start of the file.
#[repr(C)]
struct Overlapped {
    internal: [usize; 2],
    offset: [u32; 2],
    event: *mut c_void,
}

/// `MEMORYSTATUSEX`.
#[repr(C)]
struct MemoryStatus {
    length: u32,
    load: u32,
    total: u64,
    /// Free memory, the page file and address space.
    other: [u64; 6],
}

#[link(name = "kernel32")]
unsafe extern "system" {
    fn LockFileEx(
        file: *mut c_void,
        flags: u32,
        reserved: u32,
        bytes_low: u32,
        bytes_high: u32,
        at: *mut Overlapped,
    ) -> i32;
    fn GlobalMemoryStatusEx(status: *mut MemoryStatus) -> i32;
}

/// Locks `file` until it is closed. If another program has it, calls
/// `waiting` and waits. If locking fails for another reason, such as a file
/// system without locks, the file stays unlocked.
pub fn lock(file: &File, waiting: impl FnOnce()) {
    let lock = |flags| {
        let mut at = Overlapped {
            internal: [0; 2],
            offset: [0; 2],
            event: std::ptr::null_mut(),
        };
        // SAFETY: the handle is open. It is not asynchronous, so the call
        // has ended with `at` when it returns.
        unsafe { LockFileEx(file.as_raw_handle(), flags, 0, 1, 0, &mut at) != 0 }
    };
    if !lock(LOCKFILE_EXCLUSIVE_LOCK | LOCKFILE_FAIL_IMMEDIATELY)
        && std::io::Error::last_os_error().raw_os_error() == Some(ERROR_LOCK_VIOLATION)
    {
        waiting();
        lock(LOCKFILE_EXCLUSIVE_LOCK);
    }
}

/// The bytes of memory of this computer.
pub fn memory_bytes() -> Option<u64> {
    let mut status = MemoryStatus {
        length: size_of::<MemoryStatus>() as u32,
        load: 0,
        total: 0,
        other: [0; 6],
    };
    // SAFETY: `length` is the size of the struct.
    (unsafe { GlobalMemoryStatusEx(&mut status) } != 0).then_some(status.total)
}

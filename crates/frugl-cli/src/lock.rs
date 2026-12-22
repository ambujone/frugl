//! Locks on files between processes. The system frees a lock when the
//! process that holds it ends, however it ends.

use std::fs::File;

/// Locks `file` until it is closed, if no other process holds it. A
/// `shared` lock can be held by several processes. Returns whether this
/// process has the lock, or `None` on a file system without locks.
pub fn try_lock(file: &File, shared: bool) -> Option<bool> {
    #[cfg(unix)]
    return flock(file, if shared { LOCK_SH } else { LOCK_EX } | LOCK_NB);
    #[cfg(windows)]
    crate::windows::lock(file, shared, false)
}

/// Locks `file` until it is closed and waits while another process holds
/// it.
pub fn lock(file: &File) {
    #[cfg(unix)]
    flock(file, LOCK_EX);
    #[cfg(windows)]
    crate::windows::lock(file, false, true);
}

#[cfg(unix)]
const LOCK_SH: i32 = 1;
#[cfg(unix)]
const LOCK_EX: i32 = 2;
#[cfg(unix)]
const LOCK_NB: i32 = 4;

#[cfg(unix)]
fn flock(file: &File, op: i32) -> Option<bool> {
    use std::os::fd::AsRawFd;
    unsafe extern "C" {
        fn flock(fd: i32, op: i32) -> i32;
    }
    // SAFETY: `flock` is the C library's and the file is open.
    if unsafe { flock(file.as_raw_fd(), op) } == 0 {
        return Some(true);
    }
    let e = std::io::Error::last_os_error();
    (e.kind() == std::io::ErrorKind::WouldBlock).then_some(false)
}

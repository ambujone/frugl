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

/// Lets the program that `command` starts have the lock on `file` too, so that
/// it holds until both have ended. Windows frees it with this process.
pub fn share(file: &File, command: &mut std::process::Command) {
    #[cfg(unix)]
    {
        use std::os::fd::AsRawFd;
        use std::os::unix::process::CommandExt;
        unsafe extern "C" {
            fn fcntl(fd: i32, cmd: i32, ...) -> i32;
        }
        const F_SETFD: i32 = 2;
        let fd = file.as_raw_fd();
        // SAFETY: `fcntl` may be called between fork and exec. The child has
        // the files of this process, and `file` is open while it starts.
        unsafe {
            command.pre_exec(move || match fcntl(fd, F_SETFD, 0) {
                -1 => Err(std::io::Error::last_os_error()),
                _ => Ok(()),
            });
        }
    }
    #[cfg(windows)]
    let _ = (file, command);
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

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use std::process::{Command, Stdio};

    /// As a curl that goes on after something killed its frugl.
    #[test]
    fn a_shared_lock_holds_until_the_child_ends() {
        let path = std::env::temp_dir().join(format!("frugl-share-{}", std::process::id()));
        let open = || File::create(&path).unwrap();
        for shared in [false, true] {
            let lock = open();
            assert_eq!(try_lock(&lock, false), Some(true));
            let mut c = Command::new("cat");
            c.stdin(Stdio::piped());
            if shared {
                share(&lock, &mut c);
            }
            let mut child = c.spawn().unwrap();
            drop(lock);
            assert_eq!(try_lock(&open(), false), Some(!shared));
            drop(child.stdin.take());
            child.wait().unwrap();
            assert_eq!(try_lock(&open(), false), Some(true));
        }
        std::fs::remove_file(&path).unwrap();
    }
}

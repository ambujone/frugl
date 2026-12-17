//! Ctrl-C during a run that saves what it learned: the first one ends the
//! run after its step and the second one ends the process.

use std::sync::atomic::AtomicBool;

/// Whether Ctrl-C was pressed since [`catch`].
static PRESSED: AtomicBool = AtomicBool::new(false);

/// From now on the first Ctrl-C only sets the flag that this returns.
#[cfg(unix)]
pub fn catch() -> &'static AtomicBool {
    use std::sync::atomic::Ordering;
    const SIGINT: i32 = 2;
    const SIG_DFL: usize = 0;
    const SIG_IGN: usize = 1;
    unsafe extern "C" {
        fn signal(sig: i32, handler: usize) -> usize;
        fn write(fd: i32, text: *const std::ffi::c_void, n: usize) -> isize;
    }
    extern "C" fn pressed(_: i32) {
        let text = b"\nsaving after this step, Ctrl-C again quits without saving\n";
        PRESSED.store(true, Ordering::Relaxed);
        // SAFETY: a signal handler may call these two, and `text` is as
        // long as it says.
        unsafe {
            signal(SIGINT, SIG_DFL);
            write(2, text.as_ptr().cast(), text.len());
        }
    }
    let handler: extern "C" fn(i32) = pressed;
    // SAFETY: `signal` is the C library's and the handler has its type. A
    // process that was started to ignore Ctrl-C goes on doing so.
    unsafe {
        if signal(SIGINT, handler as usize) == SIG_IGN {
            signal(SIGINT, SIG_IGN);
        }
    }
    &PRESSED
}

/// From now on the first Ctrl-C only sets the flag that this returns, and so
/// does Ctrl-Break, which `frugl app` sends.
#[cfg(windows)]
pub fn catch() -> &'static AtomicBool {
    use std::sync::atomic::Ordering;
    const CTRL_BREAK_EVENT: u32 = 1;
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn SetConsoleCtrlHandler(handler: extern "system" fn(u32) -> i32, add: i32) -> i32;
    }
    // Windows calls this on a thread of its own. After a 0 it ends the
    // process.
    extern "system" fn pressed(event: u32) -> i32 {
        if event > CTRL_BREAK_EVENT || PRESSED.swap(true, Ordering::Relaxed) {
            return 0;
        }
        eprintln!("\nsaving after this step, Ctrl-C again quits without saving");
        1
    }
    // SAFETY: the handler has the type that Windows calls.
    unsafe { SetConsoleCtrlHandler(pressed, 1) };
    &PRESSED
}

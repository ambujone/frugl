//! Ctrl-C, `kill` and a closed terminal during a run that saves what it
//! learned: the first one ends the run after its step and a second Ctrl-C ends
//! the process. So does the end of the program that reads the output.

use std::sync::atomic::{AtomicBool, Ordering};

/// Whether the run was told to end since [`catch`].
static PRESSED: AtomicBool = AtomicBool::new(false);

/// Prints a line to the standard error.
pub fn tell(line: &str) {
    use std::io::Write;
    printed(writeln!(std::io::stderr(), "{line}"));
}

/// Looks at how printing went. A run ends after its step if nobody reads its
/// output any more, as when the `frugl app` that started it is gone. It goes
/// on after any other error, such as that of a closed terminal.
pub fn printed(result: std::io::Result<()>) {
    if result.is_err_and(|e| e.kind() == std::io::ErrorKind::BrokenPipe) {
        PRESSED.store(true, Ordering::Relaxed);
    }
}

#[cfg(unix)]
mod sys {
    pub const SIGHUP: i32 = 1;
    pub const SIGINT: i32 = 2;
    pub const SIGPIPE: i32 = 13;
    pub const SIGTERM: i32 = 15;
    /// Those that tell a run to end.
    pub const ENDS: [i32; 3] = [SIGHUP, SIGINT, SIGTERM];
    pub const SIG_DFL: usize = 0;
    pub const SIG_IGN: usize = 1;
    unsafe extern "C" {
        pub fn signal(sig: i32, handler: usize) -> usize;
        pub fn write(fd: i32, text: *const std::ffi::c_void, n: usize) -> isize;
    }

    /// Sets what each of [`ENDS`] does. A process that was started to ignore
    /// one of them, as by `nohup`, goes on doing so.
    pub fn on_end(handler: usize) {
        for sig in ENDS {
            // SAFETY: `signal` is the C library's and the callers give it a
            // handler of its type.
            unsafe {
                if signal(sig, handler) == SIG_IGN {
                    signal(sig, SIG_IGN);
                }
            }
        }
    }
}

/// From now on the first Ctrl-C, `kill` or end of the terminal only sets the
/// flag that this returns. Printing to a program that ended is an error for
/// [`printed`] and does not end the process.
#[cfg(unix)]
pub fn catch() -> &'static AtomicBool {
    use sys::*;
    extern "C" fn pressed(_: i32) {
        let text = b"\nsaving after this step, Ctrl-C again quits without saving\n";
        PRESSED.store(true, Ordering::Relaxed);
        // SAFETY: a signal handler may call these two, and `text` is as
        // long as it says.
        unsafe {
            signal(SIGINT, SIG_DFL);
            // Both the shell and the system send SIGHUP when a terminal
            // closes and `timeout` sends SIGTERM twice.
            signal(SIGHUP, SIG_IGN);
            signal(SIGTERM, SIG_IGN);
            write(2, text.as_ptr().cast(), text.len());
        }
    }
    let handler: extern "C" fn(i32) = pressed;
    on_end(handler as usize);
    // SAFETY: `signal` is the C library's.
    unsafe { signal(SIGPIPE, SIG_IGN) };
    &PRESSED
}

/// The model is saved, so from now on Ctrl-C and the others end the process
/// as they end any other program. After a first one a second may be on its way.
#[cfg(unix)]
pub fn release() {
    if !PRESSED.load(Ordering::Relaxed) {
        sys::on_end(sys::SIG_DFL);
    }
}

/// On Windows a second Ctrl-C ends the process.
#[cfg(windows)]
pub fn release() {}

/// From now on the first Ctrl-C only sets the flag that this returns, and so
/// does Ctrl-Break, which `frugl app` sends.
#[cfg(windows)]
pub fn catch() -> &'static AtomicBool {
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

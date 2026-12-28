//! Ctrl-C, `kill` and a closed terminal during a run that saves what it
//! learned: the first one ends the run after its step and a second Ctrl-C ends
//! the process. So does the end of the program that reads the output.

#[cfg(unix)]
use std::sync::atomic::AtomicI32;
use std::sync::atomic::{AtomicBool, Ordering};

/// Set for the commands of `frugl app`, which has a button to stop them.
pub const APP: &str = "FRUGL_APP";

/// Whether the run was told to end since [`catch`].
static PRESSED: AtomicBool = AtomicBool::new(false);

/// The signals, each as a bit, that the process was started to ignore.
#[cfg(unix)]
static IGNORED: AtomicI32 = AtomicI32::new(0);

/// Whether the run is over and waits until it can save (see [`end_on_kill`]).
#[cfg(unix)]
static WAITS: AtomicBool = AtomicBool::new(false);

/// Whether the run saves what it learned, so that [`catch`] says so.
static SAVES: AtomicBool = AtomicBool::new(true);

/// Whether the run was told to end.
pub fn pressed() -> bool {
    PRESSED.load(Ordering::Relaxed)
}

/// As [`catch`], for a run that saves nothing.
pub fn catch_unsaved() -> &'static AtomicBool {
    SAVES.store(false, Ordering::Relaxed);
    catch()
}

/// What a caught Ctrl-C prints.
fn caught() -> &'static str {
    match SAVES.load(Ordering::Relaxed) {
        true => "\nsaving after this step, Ctrl-C again quits without saving\n",
        false => "\nending after this step, Ctrl-C again quits now\n",
    }
}

/// Prints a line to the standard error.
pub fn tell(line: &str) {
    printed(frugl_train::tell(line));
}

/// Looks at how printing went. A run ends after its step if nobody reads its
/// output any more, as when the `frugl app` that started it is gone. It goes
/// on after any other error, such as that of a closed terminal.
pub fn printed(result: std::io::Result<()>) {
    if result.is_err_and(|e| e.kind() == std::io::ErrorKind::BrokenPipe) {
        PRESSED.store(true, Ordering::Relaxed);
    }
}

/// Whether nobody can see that there is a wait: the standard error is a pipe
/// that nobody reads any more.
#[cfg(unix)]
pub fn unread() -> bool {
    let mut error = sys::PollFd {
        fd: 2,
        // macOS says nothing of a pipe if this is 0.
        events: sys::POLLOUT,
        revents: 0,
    };
    // SAFETY: `poll` is the C library's and gets one entry.
    unsafe { sys::poll(&mut error, 1, 0) };
    error.revents & (sys::POLLERR | sys::POLLHUP) != 0
}

#[cfg(windows)]
pub fn unread() -> bool {
    false
}

#[cfg(unix)]
pub mod sys {
    use super::{IGNORED, Ordering, PRESSED};
    pub const SIGHUP: i32 = 1;
    pub const SIGINT: i32 = 2;
    pub const SIGPIPE: i32 = 13;
    pub const SIGTERM: i32 = 15;
    /// Those that tell a run to end.
    pub const ENDS: [i32; 3] = [SIGHUP, SIGINT, SIGTERM];
    pub const SIG_DFL: usize = 0;
    pub const SIG_IGN: usize = 1;
    pub const POLLOUT: i16 = 4;
    pub const POLLERR: i16 = 8;
    pub const POLLHUP: i16 = 16;
    #[repr(C)]
    pub struct PollFd {
        pub fd: i32,
        pub events: i16,
        pub revents: i16,
    }
    /// The type of the number of entries.
    #[cfg(target_os = "linux")]
    pub type Entries = std::ffi::c_ulong;
    #[cfg(not(target_os = "linux"))]
    pub type Entries = std::ffi::c_uint;
    unsafe extern "C" {
        pub fn poll(files: *mut PollFd, n: Entries, wait: i32) -> i32;
        pub fn _exit(code: i32) -> !;
        pub fn raise(sig: i32) -> i32;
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
                    // After a first one they are ignored as well.
                    if !PRESSED.load(Ordering::Relaxed) {
                        IGNORED.fetch_or(1 << sig, Ordering::Relaxed);
                    }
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
        let text = caught();
        PRESSED.store(true, Ordering::Relaxed);
        let again: extern "C" fn(i32) = again;
        // SAFETY: a signal handler may call these two, and `text` is as
        // long as it says.
        unsafe {
            signal(SIGINT, again as usize);
            // Both the shell and the system send SIGHUP when a terminal
            // closes and `timeout` sends SIGTERM twice.
            if !WAITS.load(Ordering::Relaxed) {
                signal(SIGHUP, SIG_IGN);
                signal(SIGTERM, SIG_IGN);
            }
            write(2, text.as_ptr().cast(), text.len());
        }
    }
    // The commands of `agent` and `reward` have process groups of their own,
    // which Ctrl-C does not reach.
    extern "C" fn again(sig: i32) {
        frugl_train::end_commands();
        // SAFETY: as above.
        unsafe {
            signal(sig, SIG_DFL);
            raise(sig);
        }
    }
    let handler: extern "C" fn(i32) = pressed;
    on_end(handler as usize);
    // SAFETY: `signal` is the C library's.
    unsafe { signal(SIGPIPE, SIG_IGN) };
    &PRESSED
}

/// From now on Ctrl-C, `kill` and a closed terminal remove the file that a
/// write has only begun, which can be as large as a model, and end the process.
#[cfg(unix)]
pub fn leave_no_half() {
    extern "C" fn pressed(sig: i32) {
        if !frugl_train::remove_half(sig) {
            return;
        }
        // SAFETY: a signal handler may call both, which are the C library's.
        unsafe {
            sys::signal(sig, sys::SIG_DFL);
            sys::raise(sig);
        }
    }
    let handler: extern "C" fn(i32) = pressed;
    sys::on_end(handler as usize);
}

#[cfg(windows)]
pub fn leave_no_half() {}

/// Ends the process and its compilers at once with success, whatever its
/// threads do.
pub fn exit_well() -> ! {
    frugl_train::compilers::end(None);
    exit_now()
}

/// Ends the process at once with success.
fn exit_now() -> ! {
    #[cfg(unix)]
    // SAFETY: `_exit` is the C library's and ends the process.
    unsafe {
        sys::_exit(0)
    }
    #[cfg(windows)]
    std::process::exit(0)
}

/// From now on Ctrl-C ends the process with success, as what is left is not
/// what the user asked for. `kill` and a closed terminal end it as before.
/// All three end its compilers too.
#[cfg(unix)]
pub fn end_well() {
    use sys::*;
    extern "C" fn pressed(sig: i32) {
        // If not, this signal comes again.
        if !frugl_train::compilers::end(Some(sig)) {
            return;
        }
        if sig == SIGINT {
            exit_now()
        }
        // SAFETY: a signal handler may call both, which are the C library's.
        unsafe {
            signal(sig, SIG_DFL);
            raise(sig);
        }
    }
    frugl_train::compilers::own();
    let handler: extern "C" fn(i32) = pressed;
    on_end(handler as usize);
}

#[cfg(windows)]
pub fn end_well() {
    extern "system" fn pressed(event: u32) -> i32 {
        const CTRL_BREAK_EVENT: u32 = 1;
        if event > CTRL_BREAK_EVENT {
            return 0;
        }
        exit_well()
    }
    // SAFETY: the handler has the type that Windows calls.
    unsafe { SetConsoleCtrlHandler(pressed, 1) };
}

/// The run is over and waits until it can save, so from now on `kill` and a
/// closed terminal end the process. After the first one it ignored them.
#[cfg(unix)]
pub fn end_on_kill() {
    use sys::*;
    WAITS.store(true, Ordering::Relaxed);
    let ignored = IGNORED.load(Ordering::Relaxed);
    for sig in [SIGHUP, SIGTERM] {
        if ignored & 1 << sig == 0 {
            // SAFETY: `signal` is the C library's.
            unsafe { signal(sig, SIG_DFL) };
        }
    }
}

#[cfg(windows)]
pub fn end_on_kill() {}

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

#[cfg(windows)]
#[link(name = "kernel32")]
unsafe extern "system" {
    fn SetConsoleCtrlHandler(handler: extern "system" fn(u32) -> i32, add: i32) -> i32;
}

/// From now on the first Ctrl-C only sets the flag that this returns, and so
/// does Ctrl-Break, which `frugl app` sends.
#[cfg(windows)]
pub fn catch() -> &'static AtomicBool {
    const CTRL_BREAK_EVENT: u32 = 1;
    // Windows calls this on a thread of its own. After a 0 it ends the
    // process.
    extern "system" fn pressed(event: u32) -> i32 {
        if event > CTRL_BREAK_EVENT || PRESSED.swap(true, Ordering::Relaxed) {
            return 0;
        }
        eprint!("{}", caught());
        1
    }
    // SAFETY: the handler has the type that Windows calls.
    unsafe { SetConsoleCtrlHandler(pressed, 1) };
    &PRESSED
}

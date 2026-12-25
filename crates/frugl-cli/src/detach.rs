//! `frugl train --detach`: training in a process of its own that goes on
//! when the shell ends or is killed.

use std::path::Path;

/// Holds the file that a detached run saves to. Only such a run has it.
#[cfg(unix)]
const DETACHED: &str = "FRUGL_DETACHED";

#[cfg(unix)]
unsafe extern "C" {
    fn setsid() -> i32;
    fn signal(sig: i32, handler: usize) -> usize;
    fn dup2(from: i32, to: i32) -> i32;
    fn getdtablesize() -> i32;
    fn fcntl(fd: i32, cmd: i32, ...) -> i32;
}

/// If [`start`] started this process, takes over the lock that it left as
/// the standard input and begins the status of the run. Must run before
/// anything else.
#[cfg(unix)]
pub fn adopt() {
    use std::os::fd::{AsRawFd, BorrowedFd};
    let Some(save) = std::env::var_os(DETACHED) else {
        return;
    };
    // The commands that training starts are no detached runs.
    // SAFETY: no other thread is running yet.
    unsafe { std::env::remove_var(DETACHED) };
    // They must not get the lock either, or it would outlive this process
    // with them. The copy closes when another program starts.
    // SAFETY: the standard input is open. `start` set it. Rust opens
    // /dev/null there before `main` in a process that has none.
    let Ok(lock) = unsafe { BorrowedFd::borrow_raw(0) }.try_clone_to_owned() else {
        return;
    };
    if let Ok(null) = std::fs::File::open("/dev/null") {
        // SAFETY: both are open.
        unsafe { dup2(null.as_raw_fd(), 0) };
    }
    let save = Path::new(&save);
    let output = crate::status::output_file(save);
    crate::status::begin(save, lock.into(), Some(&output));
    // The command that started this run says at once how to end it early.
    crate::interrupt::catch();
}

#[cfg(windows)]
pub fn adopt() {}

/// Starts this same command again as a process that needs neither the shell
/// nor the terminal, and returns once it has checked the files, the options
/// and the memory or after a few seconds. An error that it finds until then
/// is the error of this command. It saves to `save`.
#[cfg(unix)]
pub fn start(save: &Path) -> Result<(), String> {
    use crate::status::{Status, check_command, claim, output_file, status_file};
    use std::os::unix::process::CommandExt;
    use std::process::Command;
    use std::time::{Duration, Instant};
    const SIGINT: i32 = 2;
    const SIG_DFL: usize = 0;
    const F_SETFD: i32 = 2;
    const FD_CLOEXEC: i32 = 1;
    /// The longest wait for the checks.
    const CHECKS: Duration = Duration::from_secs(5);

    let lock = claim(save)?.ok_or_else(|| {
        format!(
            "--detach needs file locks and the file system of {} has none. Save to another disk",
            save.display()
        )
    })?;
    let path = output_file(save);
    let at = |e: std::io::Error| crate::file_error(&path, &e);
    let output = frugl_train::create(&path).map_err(at)?;
    let program = std::env::current_exe().map_err(|e| frugl_train::io_message(&e))?;
    let mut command = Command::new(program);
    command
        .args(std::env::args_os().skip(1))
        .env(DETACHED, save)
        .stdin(lock)
        .stdout(output.try_clone().map_err(at)?)
        .stderr(output);
    // A session of its own is out of reach of the signals to the shell's
    // process group and of the end of its terminal. A shell can start a
    // command so that it ignores Ctrl-C, which also is how to end a run early.
    // The run keeps no other file of the shell open: who reads a pipe to its
    // end would wait for the training.
    // SAFETY: the calls may be made between fork and exec, and `fcntl` only
    // fails for a number that is no open file.
    unsafe {
        let files = getdtablesize().min(1 << 16);
        command.pre_exec(move || {
            signal(SIGINT, SIG_DFL);
            for fd in 3..files {
                fcntl(fd, F_SETFD, FD_CLOEXEC);
            }
            match setsid() {
                -1 => Err(std::io::Error::last_os_error()),
                _ => Ok(()),
            }
        });
    }
    let mut child = command.spawn().map_err(|e| frugl_train::io_message(&e))?;
    // It has the lock open. From here on only the run holds it.
    drop(command);
    let begin = Instant::now();
    let checked = loop {
        let ended = child.try_wait().map_err(|e| frugl_train::io_message(&e))?;
        // Until the run writes its own, the status is that of the last run.
        let status = Status::read(save).filter(|s| s.pid == child.id());
        if let Some(end) = ended.filter(|e| !e.success()) {
            let text = std::fs::read(&path).map_err(at)?;
            let text = String::from_utf8_lossy(&text);
            let error = status.and_then(|s| s.error);
            // `main` prints the error itself.
            let last = error.as_ref().map(|e| format!("error: {e}\n"));
            let before = last.and_then(|l| text.strip_suffix(l.as_str()));
            eprint!("{}", before.unwrap_or(&text));
            return Err(error.unwrap_or_else(|| format!("the run ended early ({end})")));
        }
        // A run that failed can have the steps of the one before it.
        let trains = status.is_some_and(|s| s.steps.is_some() && s.error.is_none());
        if ended.is_some() || trains {
            break true;
        }
        if begin.elapsed() > CHECKS {
            break false;
        }
        std::thread::sleep(Duration::from_millis(20));
    };
    let pid = child.id();
    println!("training runs in process {pid} and goes on when this shell ends");
    if !checked {
        println!(
            "it is still checking the files, the memory and its compiled step, so an error or a \
             note can come later"
        );
    }
    // Nobody may look into the file for what the run noted before it began.
    let text = std::fs::read(&path).map_err(at)?;
    // A run that ended already repeats them after its losses.
    let text = String::from_utf8_lossy(&text);
    let before = text.lines().take_while(|l| !l.starts_with("step  loss"));
    for line in before.filter(|l| l.starts_with("note: ")) {
        println!("{line}");
    }
    println!("status file: {}", status_file(save).display());
    println!("all that it prints: {}", path.display());
    println!("end it early and save what it learned: kill -INT {pid}");
    println!("check it: {}", check_command(save));
    Ok(())
}

#[cfg(windows)]
pub fn start(_: &Path) -> Result<(), String> {
    Err("--detach works on macOS and Linux, and on Windows in WSL 2".into())
}

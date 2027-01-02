//! What the command needs from Windows that the standard library lacks.

use std::ffi::c_void;
use std::fs::File;
use std::os::windows::io::AsRawHandle;
use std::process::Child;
use std::sync::OnceLock;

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

/// `JOBOBJECT_EXTENDED_LIMIT_INFORMATION` of 64-bit Windows.
#[repr(C)]
struct JobLimits {
    times: [i64; 2],
    flags: u32,
    other: [usize; 15],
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
    fn CreateJobObjectW(security: *const c_void, name: *const u16) -> *mut c_void;
    fn SetInformationJobObject(
        job: *mut c_void,
        class: i32,
        info: *const JobLimits,
        bytes: u32,
    ) -> i32;
    fn AssignProcessToJobObject(job: *mut c_void, process: *mut c_void) -> i32;
    fn TerminateJobObject(job: *mut c_void, code: u32) -> i32;
    fn GenerateConsoleCtrlEvent(event: u32, group: u32) -> i32;
    fn GetConsoleProcessList(list: *mut u32, len: u32) -> u32;
}

#[link(name = "bcrypt")]
unsafe extern "system" {
    fn BCryptGenRandom(algorithm: *mut c_void, bytes: *mut u8, len: u32, flags: u32) -> i32;
}

/// Locks `file` until it is closed, `shared` with others or not. If another
/// program has it, waits with `wait` and returns false without. `None` if
/// locking fails for another reason, such as a file system without locks.
pub fn lock(file: &File, shared: bool, wait: bool) -> Option<bool> {
    let exclusive = if shared { 0 } else { LOCKFILE_EXCLUSIVE_LOCK };
    let at_once = if wait { 0 } else { LOCKFILE_FAIL_IMMEDIATELY };
    let mut at = Overlapped {
        internal: [0; 2],
        offset: [0; 2],
        event: std::ptr::null_mut(),
    };
    // SAFETY: the handle is open. It is not asynchronous, so the call has
    // ended with `at` when it returns.
    if unsafe { LockFileEx(file.as_raw_handle(), exclusive | at_once, 0, 1, 0, &mut at) } != 0 {
        return Some(true);
    }
    let e = std::io::Error::last_os_error().raw_os_error();
    (e == Some(ERROR_LOCK_VIOLATION)).then_some(false)
}

/// Whether the window of this process opened for it alone, as after a double click. In
/// a terminal the shell has the window too.
pub fn has_own_window() -> bool {
    let mut list = [0u32; 2];
    // SAFETY: `list` has room for two numbers.
    unsafe { GetConsoleProcessList(list.as_mut_ptr(), 2) == 1 }
}

/// The bytes of memory of this computer.
pub fn memory_bytes() -> Option<u64> {
    memory().map(|m| m.total)
}

/// Those that no program holds now.
pub fn free_memory() -> Option<u64> {
    memory().map(|m| m.other[0])
}

fn memory() -> Option<MemoryStatus> {
    let mut status = MemoryStatus {
        length: size_of::<MemoryStatus>() as u32,
        load: 0,
        total: 0,
        other: [0; 6],
    };
    // SAFETY: `length` is the size of the struct.
    (unsafe { GlobalMemoryStatusEx(&mut status) } != 0).then_some(status)
}

/// Fills `bytes` with random ones that nobody can guess.
pub fn random(bytes: &mut [u8]) -> Result<(), String> {
    const USE_SYSTEM_PREFERRED_RNG: u32 = 2;
    let len = bytes.len() as u32;
    // SAFETY: `bytes` has `len` bytes.
    let status = unsafe {
        BCryptGenRandom(
            std::ptr::null_mut(),
            bytes.as_mut_ptr(),
            len,
            USE_SYSTEM_PREFERRED_RNG,
        )
    };
    match status {
        0 => Ok(()),
        e => Err(format!("Windows gave no random numbers ({e:#x})")),
    }
}

/// The flag of a process that gets the Ctrl-Break of [`interrupt`] and not
/// the Ctrl-C that the user presses for this process.
pub const CREATE_NEW_PROCESS_GROUP: u32 = 0x200;

/// The job of the processes that [`own`] got and of all that they start.
/// Windows ends them when this process ends, however it does, because that
/// closes the job.
fn job() -> *mut c_void {
    const EXTENDED_LIMIT_INFORMATION: i32 = 9;
    const KILL_ON_JOB_CLOSE: u32 = 0x2000;
    static JOB: OnceLock<usize> = OnceLock::new();
    let job = JOB.get_or_init(|| {
        let limits = JobLimits {
            times: [0; 2],
            flags: KILL_ON_JOB_CLOSE,
            other: [0; 15],
        };
        let bytes = size_of::<JobLimits>() as u32;
        // SAFETY: `bytes` is the size of the struct of this class.
        unsafe {
            let job = CreateJobObjectW(std::ptr::null(), std::ptr::null());
            SetInformationJobObject(job, EXTENDED_LIMIT_INFORMATION, &limits, bytes);
            job as usize
        }
    });
    *job as *mut c_void
}

/// Puts a process that just started in the [`job`].
pub fn own(child: &Child) {
    // SAFETY: the child's handle is open. So is the job's, or it is null if
    // Windows made none, which the call refuses.
    unsafe { AssignProcessToJobObject(job(), child.as_raw_handle()) };
}

/// Ends the processes of the [`job`].
pub fn end_owned() {
    // SAFETY: as in `own`.
    unsafe { TerminateJobObject(job(), 1) };
}

/// Presses Ctrl-Break in a process with [`CREATE_NEW_PROCESS_GROUP`].
pub fn interrupt(child: &Child) {
    const CTRL_BREAK_EVENT: u32 = 1;
    // SAFETY: the call takes two numbers.
    unsafe { GenerateConsoleCtrlEvent(CTRL_BREAK_EVENT, child.id()) };
}

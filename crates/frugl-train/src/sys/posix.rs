//! The system calls of macOS and Linux.

use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::path::Path;

#[cfg(target_os = "macos")]
const RTLD_LOCAL: c_int = 4;
#[cfg(not(target_os = "macos"))]
const RTLD_LOCAL: c_int = 0;
const RTLD_NOW: c_int = 2;

const PROT_READ: c_int = 1;
const PROT_WRITE: c_int = 2;
const MAP_PRIVATE: c_int = 2;
const MAP_FIXED: c_int = 0x10;
#[cfg(target_os = "macos")]
const MAP_ANON: c_int = 0x1000;
#[cfg(not(target_os = "macos"))]
const MAP_ANON: c_int = 0x20;

unsafe extern "C" {
    fn mmap(
        addr: *mut c_void,
        len: usize,
        prot: c_int,
        flags: c_int,
        fd: c_int,
        off: i64,
    ) -> *mut c_void;
    fn munmap(addr: *mut c_void, len: usize) -> c_int;
    fn dlopen(path: *const c_char, mode: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, name: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
    fn dlerror() -> *mut c_char;
}

/// A new zeroed mapping of `bytes` bytes, or null if the system has no
/// room for it. Its pages take memory only once they are touched.
pub fn map(bytes: usize) -> *mut u8 {
    let ptr = unsafe {
        mmap(
            std::ptr::null_mut(),
            bytes,
            PROT_READ | PROT_WRITE,
            MAP_PRIVATE | MAP_ANON,
            -1,
            0,
        )
    };
    // MAP_FAILED is -1.
    if ptr as isize == -1 {
        std::ptr::null_mut()
    } else {
        ptr.cast()
    }
}

/// Frees a mapping.
///
/// # Safety
///
/// `ptr` and `bytes` must be those of a mapping that [`map`] made and
/// nothing may use it afterwards.
pub unsafe fn unmap(ptr: *mut u8, bytes: usize) {
    unsafe { munmap(ptr.cast(), bytes) };
}

/// Gives back the memory of whole pages of a mapping, which then read as
/// zeros.
///
/// # Safety
///
/// The `bytes` bytes at `ptr` must be whole pages of a mapping that
/// [`map`] made and nothing may hold a reference to them.
pub unsafe fn discard(ptr: *mut u8, bytes: usize) {
    // Fresh pages mapped over the old ones replace them. If that fails,
    // the old pages stay until the mapping is freed.
    unsafe {
        mmap(
            ptr.cast(),
            bytes,
            PROT_READ | PROT_WRITE,
            MAP_PRIVATE | MAP_ANON | MAP_FIXED,
            -1,
            0,
        )
    };
}

fn dl_error() -> String {
    let e = unsafe { dlerror() };
    if e.is_null() {
        "unknown error".into()
    } else {
        unsafe { CStr::from_ptr(e) }.to_string_lossy().into_owned()
    }
}

/// Loads the shared library at `path`, or the one the system finds under
/// that name. It stays loaded until [`close`].
pub fn open(path: &Path) -> Result<*mut c_void, String> {
    let c = CString::new(path.as_os_str().as_encoded_bytes())
        .map_err(|_| format!("{}: bad path", path.display()))?;
    match unsafe { dlopen(c.as_ptr(), RTLD_NOW | RTLD_LOCAL) } {
        h if h.is_null() => Err(dl_error()),
        h => Ok(h),
    }
}

/// The address of `name` in a library that [`open`] loaded.
pub fn symbol(lib: *mut c_void, name: &CStr) -> Result<*mut c_void, String> {
    match unsafe { dlsym(lib, name.as_ptr()) } {
        f if f.is_null() => Err(dl_error()),
        f => Ok(f),
    }
}

/// Unloads a library.
///
/// # Safety
///
/// `lib` must come from [`open`] and nothing of the library may be used
/// afterwards.
pub unsafe fn close(lib: *mut c_void) {
    unsafe { dlclose(lib) };
}

/// Marks the file at `path` as used now. A failure is ignored.
pub fn touch(path: &Path) {
    if let Ok(f) = std::fs::File::open(path) {
        let _ = f.set_modified(std::time::SystemTime::now());
    }
}

/// Maps the first `bytes` bytes of `file` to read them, or gives `None` if
/// the system cannot.
#[cfg(unix)]
pub fn map_file(file: &std::fs::File, bytes: usize) -> Option<*const u8> {
    use std::os::fd::AsRawFd;
    let fd = file.as_raw_fd();
    let ptr = unsafe { mmap(std::ptr::null_mut(), bytes, PROT_READ, MAP_PRIVATE, fd, 0) };
    // MAP_FAILED is -1.
    (ptr as isize != -1).then_some(ptr.cast_const().cast())
}

/// Frees a mapping of a file.
///
/// # Safety
///
/// `ptr` and `bytes` must be those of a mapping that [`map_file`] made and
/// nothing may use it afterwards.
#[cfg(unix)]
pub unsafe fn unmap_file(ptr: *const u8, bytes: usize) {
    unsafe { munmap(ptr.cast_mut().cast(), bytes) };
}

/// Fills `buf` with the bytes of `file` from `offset` on.
#[cfg(unix)]
pub fn read_exact_at(file: &std::fs::File, buf: &mut [u8], offset: u64) -> std::io::Result<()> {
    std::os::unix::fs::FileExt::read_exact_at(file, buf, offset)
}

//! The system calls of Windows, from kernel32.

use std::ffi::{CStr, c_char, c_void};
use std::fs::File;
use std::os::windows::ffi::OsStrExt;
use std::os::windows::fs::{FileExt, OpenOptionsExt};
use std::os::windows::io::AsRawHandle;
use std::path::Path;

const MEM_COMMIT: u32 = 0x1000;
const MEM_RESERVE: u32 = 0x2000;
const MEM_DECOMMIT: u32 = 0x4000;
const MEM_RELEASE: u32 = 0x8000;
const PAGE_READONLY: u32 = 2;
const PAGE_READWRITE: u32 = 4;
const FILE_MAP_READ: u32 = 4;
const FILE_WRITE_ATTRIBUTES: u32 = 0x100;

#[link(name = "kernel32")]
unsafe extern "system" {
    fn VirtualAlloc(addr: *mut c_void, size: usize, kind: u32, protect: u32) -> *mut c_void;
    fn VirtualFree(addr: *mut c_void, size: usize, kind: u32) -> i32;
    fn CreateFileMappingW(
        file: *mut c_void,
        security: *const c_void,
        protect: u32,
        size_high: u32,
        size_low: u32,
        name: *const u16,
    ) -> *mut c_void;
    fn MapViewOfFile(
        mapping: *mut c_void,
        access: u32,
        offset_high: u32,
        offset_low: u32,
        bytes: usize,
    ) -> *mut c_void;
    fn UnmapViewOfFile(addr: *const c_void) -> i32;
    fn CloseHandle(handle: *mut c_void) -> i32;
    fn LoadLibraryW(path: *const u16) -> *mut c_void;
    fn GetProcAddress(lib: *mut c_void, name: *const c_char) -> *mut c_void;
    fn FreeLibrary(lib: *mut c_void) -> i32;
    fn GetDiskFreeSpaceExW(
        dir: *const u16,
        available: *mut u64,
        all: *mut u64,
        free: *mut u64,
    ) -> i32;
    fn FileTimeToSystemTime(time: *const u64, out: *mut [u16; 8]) -> i32;
    fn SystemTimeToTzSpecificLocalTime(
        zone: *const c_void,
        time: *const [u16; 8],
        out: *mut [u16; 8],
    ) -> i32;
}

/// The year, month, day, hour, minute and second of now in the time zone of
/// the machine.
pub fn local_time() -> Option<[i64; 6]> {
    let now = std::time::SystemTime::now();
    let since = now.duration_since(std::time::UNIX_EPOCH).ok()?;
    // Windows counts 100 ns steps since 1601.
    let ticks = u64::try_from(since.as_nanos() / 100).ok()? + 116_444_736_000_000_000;
    let (mut utc, mut local) = ([0; 8], [0; 8]);
    // SAFETY: all point to memory of ours of the size that the calls want,
    // and a null zone is that of the machine.
    let done = unsafe {
        FileTimeToSystemTime(&ticks, &mut utc) != 0
            && SystemTimeToTzSpecificLocalTime(std::ptr::null(), &utc, &mut local) != 0
    };
    let [year, month, _, day, hour, minute, second, _] = local.map(i64::from);
    done.then_some([year, month, day, hour, minute, second])
}

/// A new zeroed mapping of `bytes` bytes, or null if the system has no
/// room for it. Its pages take memory only once they are touched, but
/// Windows promises room for all of them now.
pub fn map(bytes: usize, _sparse: bool) -> *mut u8 {
    let kind = MEM_RESERVE | MEM_COMMIT;
    // SAFETY: the system picks the address of new pages, so no memory in use
    // changes.
    unsafe { VirtualAlloc(std::ptr::null_mut(), bytes, kind, PAGE_READWRITE) }.cast()
}

/// Windows has no mapping of a file in the middle of another one.
///
/// # Safety
///
/// It does nothing.
pub unsafe fn lay_on_disk(_ptr: *mut u8, _bytes: usize, _file: &File) -> std::io::Result<()> {
    Err(std::io::Error::other(
        "frugl does that only on Linux and macOS",
    ))
}

/// Without a file there is nothing to write.
///
/// # Safety
///
/// It does nothing.
pub unsafe fn write_out(_ptr: *mut u8, _bytes: usize) -> std::io::Result<()> {
    Err(std::io::Error::other(
        "frugl does that only on Linux and macOS",
    ))
}

/// Only Linux has this advice.
pub fn prefer_huge_pages(_ptr: *mut u8, _bytes: usize, _huge: bool) {}

/// Does nothing: only glibc needs it, see `sys/posix.rs`.
pub fn steady_heap() {}

/// Does nothing, as [`steady_heap`].
pub fn trim_heap() {}

/// Frees a mapping.
///
/// # Safety
///
/// `ptr` must be that of a mapping that [`map`] made and nothing may use it
/// afterwards.
pub unsafe fn unmap(ptr: *mut u8, _bytes: usize) {
    // SAFETY: the caller gives the start of a mapping that nothing uses any
    // more. A size of 0 frees all of it.
    unsafe { VirtualFree(ptr.cast(), 0, MEM_RELEASE) };
}

/// Gives back the memory of whole pages of a mapping, which then read as
/// zeros.
///
/// # Safety
///
/// The `bytes` bytes at `ptr` must be whole pages of a mapping that
/// [`map`] made and nothing may hold a reference to them.
pub unsafe fn discard(ptr: *mut u8, bytes: usize) {
    // SAFETY: the caller gives whole pages of a mapping of `map` that nothing
    // refers to. The address range stays reserved in between, so no other
    // mapping can take it.
    unsafe {
        if VirtualFree(ptr.cast(), bytes, MEM_DECOMMIT) != 0 {
            let p = VirtualAlloc(ptr.cast(), bytes, MEM_COMMIT, PAGE_READWRITE);
            // Another program took the memory in between. The pages are
            // gone, so nothing can go on.
            assert!(!p.is_null(), "out of memory: {}", last_error());
        }
    }
}

fn last_error() -> String {
    crate::io_message(&std::io::Error::last_os_error())
}

/// Loads the shared library at `path`, whatever its extension. It stays
/// loaded until [`close`].
///
/// # Safety
///
/// The code that the library runs when it is loaded must be sound to run.
pub unsafe fn open(path: &Path) -> Result<*mut c_void, String> {
    // Windows looks for a bare name, such as that of the loader of Vulkan, next
    // to frugl.exe and in its own folder. A path needs backslashes, which
    // `absolute` gives.
    let bare = path.parent() == Some(Path::new(""));
    let path = match bare {
        true => path.to_path_buf(),
        false => std::path::absolute(path).map_err(|e| crate::io_message(&e))?,
    };
    let wide: Vec<u16> = path.as_os_str().encode_wide().chain([0]).collect();
    // SAFETY: `wide` ends with a 0. The caller vouches for the library.
    match unsafe { LoadLibraryW(wide.as_ptr()) } {
        h if h.is_null() => Err(format!("{}: {}", path.display(), last_error())),
        h => Ok(h),
    }
}

/// The address of `name` in a library that [`open`] loaded.
///
/// # Safety
///
/// `lib` must come from [`open`] and not be closed.
pub unsafe fn symbol(lib: *mut c_void, name: &CStr) -> Result<*mut c_void, String> {
    // SAFETY: the caller gives an open library. `name` is a C string.
    match unsafe { GetProcAddress(lib, name.as_ptr()) } {
        f if f.is_null() => Err(last_error()),
        f => Ok(f),
    }
}

/// Unloads a library.
///
/// # Safety
///
/// `lib` must come from [`open`] and nothing of the library may be used
/// afterwards, nor may a thread still run in it.
pub unsafe fn close(lib: *mut c_void) {
    // SAFETY: the caller gives an open library that nothing uses any more.
    unsafe { FreeLibrary(lib) };
}

/// Marks the file at `path` as used now. A failure is ignored.
pub fn touch(path: &Path) {
    // Enough to set the time, also while the library is loaded.
    let file = std::fs::OpenOptions::new()
        .access_mode(FILE_WRITE_ATTRIBUTES)
        .open(path);
    if let Ok(f) = file {
        let _ = f.set_modified(std::time::SystemTime::now());
    }
}

/// The bytes that this user can still write to the disk of `dir`, if the
/// system says.
pub fn free_bytes(dir: &Path) -> Option<u64> {
    let dir: Vec<u16> = dir.as_os_str().encode_wide().chain([0]).collect();
    let (mut available, none) = (0, std::ptr::null_mut());
    // SAFETY: the path ends in a zero and the call takes null for what is not
    // wanted.
    let ok = unsafe { GetDiskFreeSpaceExW(dir.as_ptr(), &mut available, none, none) };
    (ok != 0).then_some(available)
}

/// Maps the first `bytes` bytes of `file` to read them, or gives `None` if
/// the system cannot.
pub fn map_file(file: &std::fs::File, bytes: usize) -> Option<*const u8> {
    let (file, none) = (file.as_raw_handle(), std::ptr::null());
    // SAFETY: the file is open, the system picks the address of the view and
    // the handle of the mapping is closed once.
    unsafe {
        // A mapping of size 0 has the size of the file.
        let mapping = CreateFileMappingW(file, none, PAGE_READONLY, 0, 0, std::ptr::null());
        if mapping.is_null() {
            return None;
        }
        let ptr = MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, bytes);
        // The view keeps the mapping open.
        CloseHandle(mapping);
        (!ptr.is_null()).then_some(ptr.cast_const().cast())
    }
}

/// Frees a mapping of a file.
///
/// # Safety
///
/// `ptr` must be that of a mapping that [`map_file`] made and nothing may
/// use it afterwards.
pub unsafe fn unmap_file(ptr: *const u8, _bytes: usize) {
    // SAFETY: the caller gives the start of a view that nothing uses any more.
    unsafe { UnmapViewOfFile(ptr.cast()) };
}

/// Fills `buf` with the bytes of `file` from `offset` on.
pub fn read_exact_at(
    file: &std::fs::File,
    mut buf: &mut [u8],
    mut offset: u64,
) -> std::io::Result<()> {
    while !buf.is_empty() {
        match file.seek_read(buf, offset)? {
            0 => return Err(std::io::ErrorKind::UnexpectedEof.into()),
            n => {
                buf = &mut buf[n..];
                offset += n as u64;
            }
        }
    }
    Ok(())
}

/// Writes `buf` to `file` from `offset` on.
pub fn write_all_at(file: &std::fs::File, mut buf: &[u8], mut offset: u64) -> std::io::Result<()> {
    while !buf.is_empty() {
        let n = file.seek_write(buf, offset)?;
        buf = &buf[n..];
        offset += n as u64;
    }
    Ok(())
}

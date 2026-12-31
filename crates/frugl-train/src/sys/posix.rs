//! The system calls of macOS and Linux.

use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::fs::{File, OpenOptions};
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
#[cfg(target_os = "linux")]
const MAP_NORESERVE: c_int = 0x4000;
#[cfg(not(target_os = "linux"))]
const MAP_NORESERVE: c_int = 0x40;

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
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    fn madvise(addr: *mut c_void, len: usize, advice: c_int) -> c_int;
    fn dlopen(path: *const c_char, mode: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, name: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
    fn dlerror() -> *mut c_char;
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    fn statvfs(path: *const c_char, out: *mut c_void) -> c_int;
    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    fn posix_fadvise(fd: c_int, offset: i64, len: i64, advice: c_int) -> c_int;
    #[cfg(not(target_family = "wasm"))]
    fn localtime_r(time: *const i64, out: *mut c_void) -> *mut c_void;
}

/// The year, month, day, hour, minute and second of now in the time zone of
/// the machine. A web page has none.
pub fn local_time() -> Option<[i64; 6]> {
    #[cfg(target_family = "wasm")]
    {
        None
    }
    #[cfg(not(target_family = "wasm"))]
    {
        let now = std::time::SystemTime::now();
        let since = now.duration_since(std::time::UNIX_EPOCH).ok()?;
        let seconds = i64::try_from(since.as_secs()).ok()?;
        // `struct tm` starts with six numbers from the second to the year and
        // takes 56 bytes.
        let mut tm = [0u64; 16];
        // SAFETY: both point to memory of ours and `tm` has more room than
        // the call writes.
        if unsafe { localtime_r(&seconds, tm.as_mut_ptr().cast()) }.is_null() {
            return None;
        }
        // SAFETY: `tm` holds 32 numbers of this type.
        let t = unsafe { &*tm.as_ptr().cast::<[c_int; 6]>() }.map(i64::from);
        Some([t[5] + 1900, t[4] + 1, t[3], t[2], t[1], t[0]])
    }
}

/// A new zeroed mapping of `bytes` bytes, or null if the system has no
/// room for it. Its pages take memory only once they are touched. With
/// `sparse` it may be larger than the memory, as most of it stays untouched.
pub fn map(bytes: usize, sparse: bool) -> *mut u8 {
    let more = if sparse { MAP_NORESERVE } else { 0 };
    // SAFETY: the system picks the address of a new mapping, so no memory in
    // use changes.
    let ptr = unsafe {
        mmap(
            std::ptr::null_mut(),
            bytes,
            PROT_READ | PROT_WRITE,
            MAP_PRIVATE | MAP_ANON | more,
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

/// Opens the file at `path` as `how` says. Its name goes, so nothing is left of
/// it once it closes and no mapping holds it.
pub fn open_unnamed(how: &mut OpenOptions, path: &Path) -> std::io::Result<File> {
    let file = how.open(path)?;
    std::fs::remove_file(path)?;
    Ok(file)
}

/// Lets `file` hold `bytes` of a mapping that [`map`] made, from `ptr` on. They
/// read as what is in the file, and as zeros after its end. The system writes
/// them to the disk and takes their memory when it needs it.
///
/// # Safety
///
/// These must be whole pages of the mapping and nothing may refer to them.
#[cfg(unix)]
pub unsafe fn lay_on_disk(ptr: *mut u8, bytes: usize, file: &File) -> std::io::Result<()> {
    use std::io::Error;
    use std::os::fd::AsRawFd;
    const MAP_SHARED: c_int = 1;
    // A full disk would end the process at a write to the mapping.
    #[cfg(target_os = "linux")]
    {
        unsafe extern "C" {
            fn posix_fallocate(fd: c_int, off: i64, len: i64) -> c_int;
        }
        // SAFETY: the file is open.
        match unsafe { posix_fallocate(file.as_raw_fd(), 0, bytes as i64) } {
            0 => {}
            e => return Err(Error::from_raw_os_error(e)),
        }
    }
    #[cfg(target_os = "macos")]
    {
        /// `fstore_t` of fcntl.h.
        #[repr(C)]
        struct Store {
            flags: u32,
            from: c_int,
            offset: i64,
            length: i64,
            allocated: i64,
        }
        const F_PREALLOCATE: c_int = 42;
        // All of it or nothing, after the end of the file.
        const F_ALLOCATEALL: u32 = 4;
        const F_PEOFPOSMODE: c_int = 3;
        unsafe extern "C" {
            fn fcntl(fd: c_int, cmd: c_int, ...) -> c_int;
        }
        // The call adds to what the file has, also if that is all of it.
        let has = std::os::unix::fs::MetadataExt::blocks(&file.metadata()?) * 512;
        let mut more = Store {
            flags: F_ALLOCATEALL,
            from: F_PEOFPOSMODE,
            offset: 0,
            length: (bytes as u64).saturating_sub(has) as i64,
            allocated: 0,
        };
        // SAFETY: the file is open and `more` lives through the call.
        if more.length > 0 && unsafe { fcntl(file.as_raw_fd(), F_PREALLOCATE, &raw mut more) } == -1
        {
            return Err(Error::last_os_error());
        }
    }
    file.set_len(bytes as u64)?;
    // SAFETY: the caller gives pages that nothing refers to, so the file
    // replaces no other memory. The mapping keeps the file open.
    let at = unsafe {
        mmap(
            ptr.cast(),
            bytes,
            PROT_READ | PROT_WRITE,
            MAP_SHARED | MAP_FIXED,
            file.as_raw_fd(),
            0,
        )
    };
    match at as isize {
        -1 => Err(Error::last_os_error()),
        _ => Ok(()),
    }
}

/// Writes `bytes` of a mapping of [`lay_on_disk`] to its file and takes them
/// out of the memory of this process. They keep their values.
///
/// # Safety
///
/// These must be whole pages of that mapping.
#[cfg(unix)]
pub unsafe fn write_out(ptr: *mut u8, bytes: usize) -> std::io::Result<()> {
    unsafe extern "C" {
        fn msync(addr: *mut c_void, len: usize, flags: c_int) -> c_int;
    }
    const MS_SYNC: c_int = if cfg!(target_os = "linux") { 4 } else { 0x10 };
    // SAFETY: the caller gives whole pages of a mapping.
    if unsafe { msync(ptr.cast(), bytes, MS_SYNC) } != 0 {
        return Err(std::io::Error::last_os_error());
    }
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    {
        const MADV_DONTNEED: c_int = 4;
        // SAFETY: the file has the values of these pages.
        unsafe { madvise(ptr.cast(), bytes, MADV_DONTNEED) };
    }
    Ok(())
}

/// A web page has no disk.
///
/// # Safety
///
/// It does nothing.
#[cfg(not(unix))]
pub unsafe fn write_out(_ptr: *mut u8, _bytes: usize) -> std::io::Result<()> {
    Err(std::io::Error::other("a web page has no disk"))
}

/// A web page has no disk.
///
/// # Safety
///
/// It does nothing.
#[cfg(not(unix))]
pub unsafe fn lay_on_disk(_ptr: *mut u8, _bytes: usize, _file: &File) -> std::io::Result<()> {
    Err(std::io::Error::other("a web page has no disk"))
}

/// Asks Linux to back a mapping that [`map`] made with huge pages where
/// the system leaves that to each program. A large mapping then takes
/// hundreds of times fewer page faults when it is first written. It holds
/// the same bytes and pages are still taken only once they are touched.
/// Without `huge` it asks for small pages, also where the system always gives
/// huge ones. A mapping that gives parts back then keeps nothing beside them.
/// Other systems and a Linux set to never do so stay as they are.
pub fn prefer_huge_pages(ptr: *mut u8, bytes: usize, huge: bool) {
    #[cfg(target_os = "linux")]
    {
        const MADV_HUGEPAGE: c_int = 14;
        const MADV_NOHUGEPAGE: c_int = 15;
        let advice = if huge { MADV_HUGEPAGE } else { MADV_NOHUGEPAGE };
        // SAFETY: this only advises the system about a mapping. A failure
        // leaves the mapping as it is.
        unsafe { madvise(ptr.cast(), bytes, advice) };
    }
    #[cfg(not(target_os = "linux"))]
    let _ = (ptr, bytes, huge);
}

/// Keeps the memory that `malloc` holds close to what is in use, for a program
/// that runs for long with many threads. glibc gives each thread a heap of its
/// own, up to eight for each core, and raises the size from which it maps a
/// block after each large one, so its heaps keep what a few large requests took.
/// Two heaps and a fixed size end both. The logits of a token stay below that
/// size, as a new mapping for each would cost time.
pub fn steady_heap() {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    {
        unsafe extern "C" {
            fn mallopt(param: c_int, value: c_int) -> c_int;
        }
        const M_MMAP_THRESHOLD: c_int = -3;
        const M_ARENA_MAX: c_int = -8;
        // SAFETY: both only set how `malloc` works from now on.
        unsafe {
            mallopt(M_ARENA_MAX, 2);
            mallopt(M_MMAP_THRESHOLD, 4 << 20);
        }
    }
}

/// Gives the free pages of the heaps of glibc back to the system, such as what
/// reading a tokenizer took.
pub fn trim_heap() {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    {
        unsafe extern "C" {
            fn malloc_trim(pad: usize) -> c_int;
        }
        // SAFETY: it only gives back pages that hold no block.
        unsafe { malloc_trim(0) };
    }
}

/// Frees a mapping.
///
/// # Safety
///
/// `ptr` and `bytes` must be those of a mapping that [`map`] made and
/// nothing may use it afterwards.
pub unsafe fn unmap(ptr: *mut u8, bytes: usize) {
    // SAFETY: the caller gives a whole mapping that nothing uses any more.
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
    // Linux clears the pages in place. If that fails, the old pages stay
    // until the mapping is freed. A failed `mmap` could leave a hole there,
    // which another mapping may fill before `unmap` frees the range.
    #[cfg(target_os = "linux")]
    {
        const MADV_DONTNEED: c_int = 4;
        // SAFETY: the caller gives whole pages of a private mapping without a
        // file. Nothing refers to them.
        unsafe { madvise(ptr.cast(), bytes, MADV_DONTNEED) };
    }
    // `madvise` does not clear pages on macOS. Fresh pages mapped over the
    // old ones replace them.
    // SAFETY: the caller gives whole pages of a mapping of `map` that nothing
    // refers to, so the new pages replace no other memory.
    #[cfg(not(target_os = "linux"))]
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
    // SAFETY: the call takes nothing.
    let e = unsafe { dlerror() };
    if e.is_null() {
        "unknown error".into()
    } else {
        // SAFETY: `e` is a C string that stays until this thread calls the
        // next `dl` function. It is copied before that.
        unsafe { CStr::from_ptr(e) }.to_string_lossy().into_owned()
    }
}

/// Loads the shared library at `path`, or the one the system finds under
/// that name. It stays loaded until [`close`].
///
/// # Safety
///
/// The code that the library runs when it is loaded must be sound to run.
pub unsafe fn open(path: &Path) -> Result<*mut c_void, String> {
    let c = CString::new(path.as_os_str().as_encoded_bytes())
        .map_err(|_| format!("{}: bad path", path.display()))?;
    // SAFETY: `c` is a C string. The caller vouches for the library.
    match unsafe { dlopen(c.as_ptr(), RTLD_NOW | RTLD_LOCAL) } {
        h if h.is_null() => Err(dl_error()),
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
    // SAFETY: the caller gives an open library that nothing uses any more.
    unsafe { dlclose(lib) };
}

/// Marks the file at `path` as used now. A failure is ignored.
pub fn touch(path: &Path) {
    if let Ok(f) = std::fs::File::open(path) {
        let _ = f.set_modified(std::time::SystemTime::now());
    }
}

/// The bytes that this user can still write to the disk of `dir`, if the
/// system says.
#[cfg(all(
    target_pointer_width = "64",
    any(target_os = "linux", target_os = "macos")
))]
pub fn free_bytes(dir: &Path) -> Option<u64> {
    use std::os::unix::ffi::OsStrExt;
    let dir = CString::new(dir.as_os_str().as_bytes()).ok()?;
    // `struct statvfs` has at most 112 bytes. It starts with the size of a
    // block for reading and that of the blocks it counts. Then come the counts
    // of all, the free and the available ones, which are 32 bits on macOS.
    let mut about = [0u64; 32];
    // SAFETY: the path ends in a zero and `about` has room for the struct.
    if unsafe { statvfs(dir.as_ptr(), about.as_mut_ptr().cast()) } != 0 {
        return None;
    }
    let blocks = match cfg!(target_os = "macos") {
        true => about[3] & 0xffff_ffff,
        false => about[4],
    };
    about[1].checked_mul(blocks)
}

/// Other systems are not asked.
#[cfg(not(all(
    target_pointer_width = "64",
    any(target_os = "linux", target_os = "macos")
)))]
pub fn free_bytes(_: &Path) -> Option<u64> {
    None
}

/// Maps the first `bytes` bytes of `file` to read them, or gives `None` if
/// the system cannot.
#[cfg(unix)]
pub fn map_file(file: &std::fs::File, bytes: usize) -> Option<*const u8> {
    use std::os::fd::AsRawFd;
    let fd = file.as_raw_fd();
    // SAFETY: the file is open. The system picks the address of a new
    // mapping, so no memory in use changes.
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
    // SAFETY: the caller gives a whole mapping that nothing uses any more.
    unsafe { munmap(ptr.cast_mut().cast(), bytes) };
}

/// Fills `buf` with the bytes of `file` from `offset` on.
#[cfg(unix)]
pub fn read_exact_at(file: &std::fs::File, buf: &mut [u8], offset: u64) -> std::io::Result<()> {
    std::os::unix::fs::FileExt::read_exact_at(file, buf, offset)
}

/// Asks the system to bring `bytes` bytes of `file` from `offset` on into
/// memory and does not wait for them. Only Linux has a call for this here.
pub fn read_soon(file: &std::fs::File, offset: u64, bytes: usize) {
    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    {
        const POSIX_FADV_WILLNEED: c_int = 3;
        // SAFETY: the file is open, and the call changes no memory of this
        // program. If it fails, the read that needs the bytes waits for them.
        unsafe {
            posix_fadvise(
                std::os::fd::AsRawFd::as_raw_fd(file),
                offset as i64,
                bytes as i64,
                POSIX_FADV_WILLNEED,
            );
        }
    }
    #[cfg(not(all(target_os = "linux", target_pointer_width = "64")))]
    let _ = (file, offset, bytes);
}

/// Fills at least the first `least` bytes of `buf` with those of `file` from
/// `offset` on. It asks for all of `buf`, which may go past the end.
#[cfg(unix)]
pub fn read_most_at(
    file: &std::fs::File,
    buf: &mut [u8],
    offset: u64,
    least: usize,
) -> std::io::Result<()> {
    let mut have = 0;
    while have < least {
        let next = offset + have as u64;
        match std::os::unix::fs::FileExt::read_at(file, &mut buf[have..], next) {
            Ok(0) => return Err(std::io::ErrorKind::UnexpectedEof.into()),
            Ok(n) => have += n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

/// `file` for reads of whole pages that go past the system's cache, which
/// would hold them a second time. The file as it is if the disk cannot do
/// that.
pub fn past_the_cache(file: File) -> File {
    #[cfg(target_os = "linux")]
    {
        use std::os::fd::AsRawFd;
        use std::os::unix::fs::OpenOptionsExt;
        const O_DIRECT: c_int = if cfg!(target_arch = "aarch64") {
            0o200000
        } else {
            0o40000
        };
        let again = OpenOptions::new()
            .read(true)
            .custom_flags(O_DIRECT)
            .open(format!("/proc/self/fd/{}", file.as_raw_fd()));
        again.unwrap_or(file)
    }
    #[cfg(target_os = "macos")]
    {
        use std::os::fd::AsRawFd;
        const F_NOCACHE: c_int = 48;
        unsafe extern "C" {
            fn fcntl(fd: c_int, cmd: c_int, ...) -> c_int;
        }
        // SAFETY: the file is open. If it cannot do that nothing changes.
        unsafe { fcntl(file.as_raw_fd(), F_NOCACHE, 1 as c_int) };
        file
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    file
}

/// WebAssembly has no files to read from.
#[cfg(not(unix))]
pub fn read_most_at(_: &std::fs::File, _: &mut [u8], _: u64, _: usize) -> std::io::Result<()> {
    Err(std::io::ErrorKind::Unsupported.into())
}

/// WebAssembly has no files to read from.
#[cfg(not(unix))]
pub fn read_exact_at(_: &std::fs::File, _: &mut [u8], _: u64) -> std::io::Result<()> {
    Err(std::io::ErrorKind::Unsupported.into())
}

/// Writes `buf` to `file` from `offset` on.
#[cfg(unix)]
pub fn write_all_at(file: &std::fs::File, buf: &[u8], offset: u64) -> std::io::Result<()> {
    std::os::unix::fs::FileExt::write_all_at(file, buf, offset)
}

/// WebAssembly has no files to write to.
#[cfg(not(unix))]
pub fn write_all_at(_: &std::fs::File, _: &[u8], _: u64) -> std::io::Result<()> {
    Err(std::io::ErrorKind::Unsupported.into())
}

#[cfg(all(test, any(target_os = "linux", target_os = "macos")))]
mod tests {
    use super::*;

    /// A file that has its room gets no more of it from the next run.
    #[test]
    fn a_file_takes_its_room_once() {
        use std::os::unix::fs::MetadataExt;
        let path = std::env::temp_dir().join(format!("frugl-room-{}", std::process::id()));
        let bytes = 4 << 20;
        let took = [(); 2].map(|()| {
            let mut to = std::fs::OpenOptions::new();
            let to = to.read(true).write(true).create(true).truncate(false);
            let file = to.open(&path).unwrap();
            let ptr = map(bytes, true);
            // SAFETY: these are all pages of a new mapping, which nothing uses.
            unsafe {
                lay_on_disk(ptr, bytes, &file).unwrap();
                unmap(ptr, bytes);
            }
            let about = file.metadata().unwrap();
            assert_eq!(about.len(), bytes as u64);
            about.blocks() * 512
        });
        assert!(took[0] >= bytes as u64 && took[0] == took[1], "{took:?}");
        std::fs::remove_file(&path).unwrap();
    }
}
